"""Plancher de Pythia sur toutes les tailles et tous les checkpoints, lu dans les seules lignes de remplissage.

Usage :
  uv run python scripts/etendre_pythia.py --extraire [--modeles pythia-12b,...] [--essai DOSSIER]
  uv run python scripts/etendre_pythia.py            # analyse des fichiers déjà extraits

Extension faite après la rédaction (retour de relecture du 2026-12-05) : la mesure est celle de l'étape 5, appliquée aux
lignes de remplissage, qu'aucun token ne peut atteindre (tokenizer de 50 277 entrées). Pour chaque modèle et chacune des
154 révisions publiques, on lit le bloc contigu des lignes ≥ 50 277 de `gpt_neox.embed_in.weight` par une seule requête
partielle : dans un fichier safetensors (en-tête, puis plage), ou dans une archive PyTorch (.bin, zip non compressé :
répertoire central, `data.pkl` décodé par un unpickler qui n'accepte que les reconstructions de tenseurs, puis plage du
stockage). Rien n'est écrit sur le disque hormis les normes et cosinus par ligne.

Sorties : poids_publics/pythia-etendu/<modèle>.npz (par révision : normes des lignes, 1 − cos avec step0) et
poids_publics/pythia-etendu/manifeste.json (révision, commit, fichier, plage, empreinte SHA-256 des octets lus) ;
analyse : rapports/pythia-etendu-valeurs.json et rapports/pythia-etendu.md.

Hyperparamètres : models/<taille>/pythia-<taille>.yml du dépôt EleutherAI/pythia (branche main, lus le 2026-12-05) :
weight-decay 0.1, train-iters 143000, warmup 0.01, cosinus, min_lr = lr/10, no-weight-tying pour les dix tailles.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import pickle
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import etape5_commun as C5  # noqa: E402

RACINE = C5.RACINE
SORTIE = RACINE / "poids_publics" / "pythia-etendu"
CLE = "gpt_neox.embed_in.weight"
N_TOKENIZER = 50277
LAMBDA = 0.1
LIMITE_OCTETS = 20e9
# taille : lr (pythia-<taille>.yml) ; min_lr = lr/10 dans chaque fichier
LR = {"14m": 1e-3, "31m": 1e-3, "70m": 1e-3, "160m": 6e-4, "410m": 3e-4, "1b": 2.5e-4, "1.4b": 2e-4,
      "2.8b": 1.6e-4, "6.9b": 1.2e-4, "12b": 1.2e-4}
SANS_DEDUP = {"14m", "31m"}
MODELES = [f"pythia-{t}" for t in LR] + [f"pythia-{t}-deduped" for t in LR if t not in SANS_DEDUP]
UA = {"User-Agent": "research-reader/0.1"}


def taille(modele: str) -> str:
    return modele.removeprefix("pythia-").removesuffix("-deduped")


def api(url: str):
    for e in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            if e == 5:
                raise
            time.sleep(10 * (e + 1))


# --- lecture par plages ------------------------------------------------------------------------------------------------

class FichierPlages(io.RawIOBase):
    """Fichier distant (ou local) vu comme un flux positionnable ; lit par blocs de 256 ko mis en cache (zipfile lit
    beaucoup de petits morceaux)."""

    BLOC = 1 << 18

    def __init__(self, lecteur, taille_totale: int):
        self.l, self.n, self.pos, self.cache = lecteur, taille_totale, 0, collections.OrderedDict()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.n + off}[whence]
        return self.pos

    def _bloc(self, i):
        if i not in self.cache:
            a = i * self.BLOC
            self.cache[i] = self.l.lire(a, min(self.BLOC, self.n - a))
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        return self.cache[i]

    def read(self, k=-1):
        if k is None or k < 0:
            k = self.n - self.pos
        k = max(0, min(k, self.n - self.pos))
        out = bytearray()
        while len(out) < k:
            i, j = divmod(self.pos, self.BLOC)
            b = self._bloc(i)[j:j + k - len(out)]
            out += b
            self.pos += len(b)
        return bytes(out)

    def readinto(self, b):
        x = self.read(len(b)); b[:len(x)] = x
        return len(x)


class _Stockage(tuple):
    pass


class UnpicklerTenseurs(pickle.Unpickler):
    """N'accepte que ce qu'un état de modèle PyTorch contient : aucun code arbitraire n'est exécuté."""

    TYPES = {"HalfStorage": (np.float16, 2), "FloatStorage": (np.float32, 4), "BFloat16Storage": ("bf16", 2)}

    def find_class(self, mod, nom):
        if (mod, nom) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda st, off, forme, pas, *a: ("tenseur", st, int(off), tuple(forme), tuple(pas))
        if (mod, nom) == ("torch._utils", "_rebuild_parameter"):
            return lambda data, *a: data
        if (mod, nom) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if mod == "torch" and nom in self.TYPES:
            return nom
        raise pickle.UnpicklingError(f"refusé : {mod}.{nom}")

    def persistent_load(self, pid):
        # ('storage', type, clé, emplacement, nombre d'éléments)
        return _Stockage((pid[1], str(pid[2]), int(pid[4])))


def localiser_bin(f: FichierPlages, cle: str) -> dict:
    """Décalage, type et forme du tenseur `cle` dans une archive torch.save (zip non compressé)."""
    z = zipfile.ZipFile(f)
    noms = z.namelist()
    pkl = [n for n in noms if n.endswith("/data.pkl")][0]
    prefixe = pkl[: -len("data.pkl")]
    etat = UnpicklerTenseurs(io.BytesIO(z.read(pkl))).load()
    _, st, off, forme, pas = etat[cle]
    typ, nb = UnpicklerTenseurs.TYPES[st[0]]
    if pas != (forme[1], 1):
        raise ValueError(f"tenseur non contigu : pas {pas}")
    info = z.getinfo(prefixe + "data/" + st[1])
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError("stockage compressé")
    f.seek(info.header_offset)
    h = f.read(30)
    if h[:4] != b"PK\x03\x04":
        raise ValueError("en-tête local inattendu")
    ln, le = struct.unpack("<HH", h[26:30])
    debut = info.header_offset + 30 + ln + le + off * nb
    return {"debut": debut, "dtype": typ, "octets": nb, "forme": forme}


def localiser_st(lect, cle: str) -> dict:
    n, h = C5.entete(lect)
    t = h[cle]
    typ, nb = C5.DTYPES[t["dtype"]]
    return {"debut": 8 + n + t["data_offsets"][0], "dtype": typ, "octets": nb, "forme": tuple(t["shape"])}


def bloc_remplissage(lect, loc: dict) -> tuple[np.ndarray, dict]:
    V, d = loc["forme"]
    a = loc["debut"] + N_TOKENIZER * d * loc["octets"]
    n = (V - N_TOKENIZER) * d * loc["octets"]
    brut = lect.lire(a, n)
    if loc["dtype"] == "bf16":
        x = np.frombuffer(brut, dtype="<u2").astype(np.uint32) << 16
        arr = x.view(np.float32)
    else:
        arr = np.frombuffer(brut, dtype=np.dtype(loc["dtype"]).newbyteorder("<"))
    return arr.reshape(V - N_TOKENIZER, d).astype(np.float64), {"plage": [a, a + n], "sha256_octets_lus": hashlib.sha256(brut).hexdigest()}


class LecteurDirect(C5.LecteurHTTP):
    """Résout une fois la redirection vers le stockage, puis lit les plages à l'adresse finale."""

    def __init__(self, url):
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.taille = int(r.headers["Content-Range"].split("/")[1])
            fin = r.geturl()
        super().__init__(fin)


def localiser(depot: str, rev: str) -> tuple[str, str]:
    commit = api(f"https://huggingface.co/api/models/{depot}/revision/{rev}")["sha"]
    noms = {x["path"] for x in api(f"https://huggingface.co/api/models/{depot}/tree/{commit}")}
    for f in ("model.safetensors", "pytorch_model.bin"):
        if f in noms:
            return commit, f
    for idx in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if idx in noms:
            with urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/{depot}/resolve/{commit}/{idx}", headers=UA), timeout=60) as r:
                return commit, json.loads(r.read())["weight_map"][CLE]
    raise FileNotFoundError(f"{depot}@{rev} : aucun fichier de poids")


def revisions(depot: str) -> list[int]:
    refs = api(f"https://huggingface.co/api/models/{depot}/refs")
    return sorted(int(b["name"][4:]) for b in refs["branches"] if b["name"].startswith("step") and b["name"][4:].isdigit())


def extraire(modeles: list[str], essai: str | None) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    f_man = SORTIE / "manifeste.json"
    man = json.loads(f_man.read_text()) if f_man.exists() else {"checkpoints": []}
    transferes = sum(x["octets_transferes"] for x in man["checkpoints"])
    for m in modeles:
        depot = f"EleutherAI/{m}"
        f_out = SORTIE / f"{m}.npz"
        fait = dict(np.load(f_out)) if f_out.exists() else {}
        pas = [0, 1, 2] if essai else revisions(depot)
        W0 = None
        for t in pas:
            rev = f"step{t}"
            if t > 0 and f"n_{t}" in fait and W0 is not None:
                continue
            if essai:
                d = Path(essai) / m / rev
                fichier = next(p.name for p in d.iterdir())
                lect, commit = C5.LecteurFichier(d / fichier), "essai"
                lect.taille = (d / fichier).stat().st_size
            else:
                commit, fichier = localiser(depot, rev)
                lect = LecteurDirect(f"https://huggingface.co/{depot}/resolve/{commit}/{fichier}")
            loc = localiser_bin(FichierPlages(lect, lect.taille), CLE) if fichier.endswith(".bin") else localiser_st(lect, CLE)
            if transferes + (loc["forme"][0] - N_TOKENIZER) * loc["forme"][1] * loc["octets"] > LIMITE_OCTETS:
                raise SystemExit(f"ARRÊT : limite de {LIMITE_OCTETS / 1e9:.0f} Go")
            W, trace = bloc_remplissage(lect, loc)
            if t == 0:
                W0 = W
            n = np.linalg.norm(W, axis=1)
            cos = (W * W0).sum(1) / (n * np.linalg.norm(W0, axis=1) + 1e-300)
            fait[f"n_{t}"], fait[f"uncos_{t}"] = n, 1.0 - cos
            transferes += lect.transferes
            man["checkpoints"].append({"modele": m, "depot": depot, "revision": rev, "commit": commit, "fichier": fichier,
                                       "forme": list(loc["forme"]), "dtype": str(np.dtype(loc["dtype"])) if loc["dtype"] != "bf16" else "bf16",
                                       **trace, "octets_transferes": lect.transferes, "date": time.strftime("%Y-%m-%d %H:%M:%S")})
            np.savez_compressed(f_out, **fait)
            f_man.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
            print(f"{m:20s} {rev:11s} {fichier:34s} {tuple(loc['forme'])} {lect.transferes / 1e6:7.2f} Mo  cumul {transferes / 1e9:.3f} Go", flush=True)


# --- analyse -------------------------------------------------------------------------------------------------------------

def rho_pub(t: int, lr: float) -> float:
    return LAMBDA * float(C5.taux_pythia(t, lr, lr / 10).sum()) if t else 0.0


def analyser() -> None:
    delta = json.loads((RACINE / "configs/etape5_fige.json").read_text())["B"]["delta_detection"]
    R = {"lambda": LAMBDA, "delta_detection": delta, "seuil_rho_relatif": 0.01, "modeles": {}}
    for m in MODELES:
        f = SORTIE / f"{m}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        n0 = z["n_0"]
        pas = sorted(int(k[2:]) for k in z.files if k.startswith("n_") and k != "n_0")
        cs = np.cumsum(C5.taux_pythia(max(pas), LR[taille(m)], LR[taille(m)] / 10))
        L = []
        for t in pas:
            rp = LAMBDA * float(cs[t - 1])
            rh = -math.log(float(np.median(z[f"n_{t}"] / n0)))
            L.append({"pas": t, "rho_pub": rp, "rho_hat": rh, "abs": rh - rp, "rel": rh / rp - 1 if rp > 0 else math.nan,
                      "max_uncos": float(z[f"uncos_{t}"].max()), "alignees": bool((z[f"uncos_{t}"] <= delta).all())})
        ok = [l for l in L if l["rho_pub"] >= R["seuil_rho_relatif"]]
        R["modeles"][m] = {"n_remplissage": int(n0.size), "n_checkpoints": len(L), "rho_final": L[-1]["rho_pub"],
                           "rel_max": max(abs(l["rel"]) for l in ok), "abs_max": max(abs(l["abs"]) for l in L),
                           "toutes_alignees": all(l["alignees"] for l in L), "checkpoints": L}
    ms = R["modeles"].values()
    R["resume"] = {"n_modeles": len(R["modeles"]), "n_checkpoints": sum(m["n_checkpoints"] for m in ms),
                   "rel_max": max(m["rel_max"] for m in ms), "abs_max": max(m["abs_max"] for m in ms),
                   "rho_final_min": min(m["rho_final"] for m in ms), "rho_final_max": max(m["rho_final"] for m in ms),
                   "n_remplissage_min": min(m["n_remplissage"] for m in ms), "n_remplissage_max": max(m["n_remplissage"] for m in ms),
                   "toutes_alignees": all(m["toutes_alignees"] for m in ms)}
    (RACINE / "rapports/pythia-etendu-valeurs.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n")
    T = ["# Plancher de Pythia, toutes tailles, lignes de remplissage", "",
         "Produit par `uv run python scripts/etendre_pythia.py`. Extension faite après la rédaction ; mesure de l'étape 5 "
         "(ρ̂ = −ln médiane(‖wₜ‖/‖w₀‖)) restreinte aux lignes de remplissage, ρ publié = λ·Σηₜ avec la courbe de gpt-neox "
         f"de l'époque. Erreur relative sur les checkpoints à ρ ≥ {R['seuil_rho_relatif']}, absolue sur tous.", "",
         "| Modèle | lignes | checkpoints | ρ final | erreur relative max | erreur absolue max | alignées sur step0 |", "|---|---|---|---|---|---|---|"]
    for n, m in R["modeles"].items():
        T.append(f"| {n} | {m['n_remplissage']} | {m['n_checkpoints']} | {m['rho_final']:.3f} | {100 * m['rel_max']:.2f} % | "
                 f"{m['abs_max']:.1e} | {'oui' if m['toutes_alignees'] else 'NON'} |")
    (RACINE / "rapports/pythia-etendu.md").write_text("\n".join(T) + "\n")
    print("\n".join(T))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraire", action="store_true")
    ap.add_argument("--modeles", default=None)
    ap.add_argument("--essai", default=None)
    a = ap.parse_args()
    if a.extraire:
        extraire(a.modeles.split(",") if a.modeles else MODELES, a.essai)
    else:
        analyser()


if __name__ == "__main__":
    main()
