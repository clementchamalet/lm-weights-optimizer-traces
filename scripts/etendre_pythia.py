"""Plancher de Pythia sur toutes les tailles et tous les checkpoints, lu dans les seules lignes de remplissage.

Usage :
  uv run python scripts/etendre_pythia.py --extraire [--modeles pythia-12b,...] [--essai DOSSIER]   # première passe
  uv run python scripts/etendre_pythia.py --tous-fichiers [--modeles ...]                         # seconde passe
  uv run python scripts/etendre_pythia.py                                                         # analyse

Extension faite après la rédaction (retour de relecture du 2026-12-05) : la mesure est celle de l'étape 5, appliquée aux
lignes de remplissage, qu'aucun token ne peut atteindre (tokenizer de 50 277 entrées). Pour chaque modèle et chacune des
154 révisions publiques, on lit le bloc contigu des lignes ≥ 50 277 de `gpt_neox.embed_in.weight` par une seule requête
partielle : dans un fichier safetensors (en-tête, puis plage), ou dans une archive PyTorch (.bin, zip non compressé :
répertoire central, `data.pkl` décodé par un unpickler qui n'accepte que les reconstructions de tenseurs, puis plage du
stockage). Rien n'est écrit sur le disque hormis les normes et cosinus par ligne.

Première passe (--extraire) : un fichier par révision, le premier trouvé (model.safetensors, pytorch_model.bin, index) ;
sorties poids_publics/pythia-etendu/<modèle>.npz et manifeste.json (révision, commit, fichier, plage, SHA-256 des octets
lus). Elle a montré que certains fichiers portent le modèle final sous le nom d'une révision antérieure (y compris à step0,
ce qui faussait la référence de pythia-2.8b). Seconde passe (--tous-fichiers) : chaque fichier de poids de chaque
révision, référence = fichier step0 de plus grande norme de remplissage ; les mesures de la première passe sont reprises
quand le fichier et la référence sont les mêmes, et un fichier de même empreinte LFS n'est lu qu'une fois ; sorties
poids_publics/pythia-etendu/fichiers/<modèle>.npz et manifeste.json. L'analyse ne lit que la seconde passe et écrit
rapports/pythia-etendu-valeurs.json et rapports/pythia-etendu.md. Ces fichiers avaient déjà été signalés sur
github.com/EleutherAI/pythia (issues 205, 206, 207, lues le 2026-12-06) ; nos décomptes concordent.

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
import urllib.error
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
SEUIL_REL = 0.01      # erreur relative sur les révisions à ρ publié ≥ 0,01, absolue en dessous
TOL_FINAL = 1e-4      # ρ̂ égal à celui de la révision finale à ce près : le fichier porte le modèle final
# taille : lr (pythia-<taille>.yml) ; min_lr = lr/10 dans chaque fichier
LR = {"14m": 1e-3, "31m": 1e-3, "70m": 1e-3, "160m": 6e-4, "410m": 3e-4, "1b": 2.5e-4, "1.4b": 2e-4,
      "2.8b": 1.6e-4, "6.9b": 1.2e-4, "12b": 1.2e-4}
SANS_DEDUP = {"14m", "31m"}
LARGEUR = {"14m": 128, "31m": 256, "70m": 512, "160m": 768, "410m": 1024, "1b": 2048, "1.4b": 2048, "2.8b": 2560,
           "6.9b": 4096, "12b": 5120}   # hidden-size des fichiers de configuration
SANS_INIT = {"6.9b", "12b"}   # leurs fichiers de configuration ne nomment pas init_method : défaut de gpt-neox, normale σ = 0,02


def norme_init(t: str) -> float:
    """Norme attendue d'une ligne à l'initialisation publiée : small_init (σ = √(2/(5d))) ou, sans init_method dans la
    configuration, le défaut de gpt-neox (normale, init_method_std = 0,02 ; megatron/neox_arguments/neox_args.py)."""
    d = LARGEUR[t]
    return (0.02 if t in SANS_INIT else math.sqrt(2 / (5 * d))) * math.sqrt(d)
MODELES = [f"pythia-{t}" for t in LR] + [f"pythia-{t}-deduped" for t in LR if t not in SANS_DEDUP]
UA = {"User-Agent": "research-reader/0.1"}


def taille(modele: str) -> str:
    return modele.removeprefix("pythia-").removesuffix("-deduped")


def ouvrir(req: urllib.request.Request, essais: int = 30):
    """urlopen avec relances : attente de Retry-After (ou 60 s) sur 429, attente croissante sur les autres erreurs."""
    for e in range(essais):
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as x:
            if x.code not in (429, 500, 502, 503, 504) or e == essais - 1:
                raise
            attente = float(x.headers.get("Retry-After") or 60) if x.code == 429 else min(300, 10 * (e + 1))
            print(f"  HTTP {x.code}, attente {attente:.0f} s", flush=True)
            time.sleep(attente)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if e == essais - 1:
                raise
            time.sleep(min(300, 10 * (e + 1)))


def api(url: str):
    with ouvrir(urllib.request.Request(url, headers=UA)) as r:
        return json.loads(r.read())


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

    TYPES = {"HalfStorage": (np.float16, 2), "FloatStorage": (np.float32, 4), "BFloat16Storage": ("bf16", 2),
             "DoubleStorage": (np.float64, 8), "ByteStorage": (np.uint8, 1), "BoolStorage": (np.bool_, 1),
             "CharStorage": (np.int8, 1), "IntStorage": (np.int32, 4), "LongStorage": (np.int64, 8)}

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
        # première réponse de Hugging Face, sans suivre la redirection : elle porte X-Repo-Commit
        class SansRedirection(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        for e in range(30):
            try:
                r = urllib.request.build_opener(SansRedirection).open(req, timeout=120)
                h = r.headers
                break
            except urllib.error.HTTPError as x:
                if 300 <= x.code < 400:
                    h = x.headers
                    break
                if x.code not in (429, 500, 502, 503, 504) or e == 29:
                    raise
                time.sleep(float(x.headers.get("Retry-After") or 60) if x.code == 429 else min(300, 10 * (e + 1)))
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                if e == 29:
                    raise
                time.sleep(min(300, 10 * (e + 1)))
        self.commit = h.get("X-Repo-Commit")
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with ouvrir(req) as r:
            self.taille = int(r.headers["Content-Range"].split("/")[1])
            fin = r.geturl()
        super().__init__(fin, essais=10)


def localiser(depot: str, rev: str) -> str:
    """Fichier qui contient l'embedding à la révision `rev` (les découpages en morceaux changent d'une révision à l'autre) ;
    le commit est lu ensuite dans l'en-tête X-Repo-Commit de la réponse."""
    noms = {x["path"] for x in api(f"https://huggingface.co/api/models/{depot}/tree/{rev}")}
    for f in ("model.safetensors", "pytorch_model.bin"):
        if f in noms:
            return f
    for idx in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if idx in noms:
            with ouvrir(urllib.request.Request(f"https://huggingface.co/{depot}/resolve/{rev}/{idx}", headers=UA)) as r:
                return json.loads(r.read())["weight_map"][CLE]
    raise FileNotFoundError(f"{depot}@{rev} : aucun fichier de poids")


def revisions(depot: str) -> list[int]:
    refs = api(f"https://huggingface.co/api/models/{depot}/refs")
    return sorted(int(b["name"][4:]) for b in refs["branches"] if b["name"].startswith("step") and b["name"][4:].isdigit())


def extraire(modeles: list[str], essai: str | None, pas_choisis: list[int] | None = None) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    f_man = SORTIE / "manifeste.json"
    man = json.loads(f_man.read_text()) if f_man.exists() else {"checkpoints": []}
    transferes = sum(x["octets_transferes"] for x in man["checkpoints"])
    for m in modeles:
        depot = f"EleutherAI/{m}"
        f_out = SORTIE / f"{m}.npz"
        fait = dict(np.load(f_out)) if f_out.exists() else {}
        pas = [0, 1, 2] if essai else (pas_choisis or revisions(depot))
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
                fichier = localiser(depot, rev)
                lect = LecteurDirect(f"https://huggingface.co/{depot}/resolve/{rev}/{fichier}")
                commit = lect.commit
                time.sleep(0.3)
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


# --- seconde passe : tous les fichiers de poids de chaque révision ------------------------------------------------------

def candidats(depot: str, rev: str) -> dict[str, str | None]:
    """{fichier qui contient l'embedding : empreinte LFS}, pour tous les formats présents à la révision : fichier unique
    safetensors ou .bin, et morceaux désignés par chaque index."""
    arbre = {x["path"]: x.get("lfs", {}).get("oid") for x in api(f"https://huggingface.co/api/models/{depot}/tree/{rev}")}
    out = {f: arbre[f] for f in ("model.safetensors", "pytorch_model.bin") if f in arbre}
    for idx in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if idx in arbre:
            with ouvrir(urllib.request.Request(f"https://huggingface.co/{depot}/resolve/{rev}/{idx}", headers=UA)) as r:
                f = json.loads(r.read())["weight_map"][CLE]
            out[f] = arbre.get(f)
    if not out:
        raise FileNotFoundError(f"{depot}@{rev} : aucun fichier de poids")
    return out


def extraire_tous(modeles: list[str]) -> None:
    """Lit le bloc de remplissage de chaque fichier de poids de chaque révision. Un fichier dont l'empreinte LFS a déjà été
    lue pour ce modèle n'est pas relu (mêmes octets) ; un couple (révision, fichier) lu à la première passe non plus."""
    D = SORTIE / "fichiers"
    D.mkdir(parents=True, exist_ok=True)
    f_man = D / "manifeste.json"
    man = json.loads(f_man.read_text()) if f_man.exists() else {"fichiers": []}
    p1 = json.loads((SORTIE / "manifeste.json").read_text())["checkpoints"]
    transferes = sum(x["octets_transferes"] for x in man["fichiers"])
    for m in modeles:
        depot = f"EleutherAI/{m}"
        f_out = D / f"{m}.npz"
        fait = dict(np.load(f_out)) if f_out.exists() else {}
        z1 = np.load(SORTIE / f"{m}.npz") if (SORTIE / f"{m}.npz").exists() else {}
        lus1 = {x["revision"]: x["fichier"] for x in p1 if x["modele"] == m}
        par_oid = {}
        for x in man["fichiers"]:
            if x["modele"] == m and x.get("lfs"):
                par_oid[x["lfs"]] = x["cle"]
        # référence : parmi les fichiers de step0, celui dont les lignes de remplissage ont la plus grande norme médiane
        # (le weight decay ne fait que réduire la norme d'une ligne jamais vue ; un fichier d'un autre pas est plus petit)
        blocs0 = {}
        for fichier in sorted(candidats(depot, "step0")):
            lect = LecteurDirect(f"https://huggingface.co/{depot}/resolve/step0/{fichier}")
            loc = localiser_bin(FichierPlages(lect, lect.taille), CLE) if fichier.endswith(".bin") else localiser_st(lect, CLE)
            blocs0[fichier] = bloc_remplissage(lect, loc)[0]
            transferes += lect.transferes
        ref0 = max(blocs0, key=lambda f: float(np.median(np.linalg.norm(blocs0[f], axis=1))))
        W0 = blocs0[ref0]
        p1_ok = lus1.get("step0") == ref0     # la première passe a pris la même référence : ses cosinus sont réutilisables
        for t in revisions(depot):
            rev = f"step{t}"
            cand = candidats(depot, rev)
            for fichier in sorted(cand):
                cle = f"{t}|{fichier}"
                if cle in fait and t > 0:
                    continue
                oid = cand[fichier]
                entree = {"modele": m, "revision": rev, "pas": t, "fichier": fichier, "lfs": oid, "cle": cle}
                if t > 0 and oid and oid in par_oid and par_oid[oid] in fait:
                    src = par_oid[oid]
                    fait[f"n|{cle}"], fait[f"uncos|{cle}"] = fait[f"n|{src}"], fait[f"uncos|{src}"]
                    entree.update({"source": "même empreinte que " + src, "octets_transferes": 0})
                elif t > 0 and p1_ok and lus1.get(rev) == fichier:
                    fait[f"n|{cle}"], fait[f"uncos|{cle}"] = z1[f"n_{t}"], z1[f"uncos_{t}"]
                    entree.update({"source": "première passe", "octets_transferes": 0})
                else:
                    lect = LecteurDirect(f"https://huggingface.co/{depot}/resolve/{rev}/{fichier}")
                    time.sleep(0.3)
                    loc = localiser_bin(FichierPlages(lect, lect.taille), CLE) if fichier.endswith(".bin") else localiser_st(lect, CLE)
                    if transferes > LIMITE_OCTETS:
                        raise SystemExit(f"ARRÊT : limite de {LIMITE_OCTETS / 1e9:.0f} Go")
                    W, trace = bloc_remplissage(lect, loc)
                    if t == 0 and fichier == ref0:
                        entree["reference"] = True
                    n = np.linalg.norm(W, axis=1)
                    cos = (W * W0).sum(1) / (n * np.linalg.norm(W0, axis=1) + 1e-300)
                    fait[f"n|{cle}"], fait[f"uncos|{cle}"] = n, 1.0 - cos
                    transferes += lect.transferes
                    entree.update({"source": "lu", "commit": lect.commit, **trace, "octets_transferes": lect.transferes})
                if oid:
                    par_oid.setdefault(oid, cle)
                fait[cle] = np.array(1)
                entree["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
                man["fichiers"].append(entree)
                np.savez_compressed(f_out, **fait)
                f_man.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
                print(f"{m:20s} {rev:11s} {fichier:34s} {entree['source'][:30]:30s} cumul {transferes / 1e9:.3f} Go", flush=True)


# --- analyse -------------------------------------------------------------------------------------------------------------

def rho_pub(t: int, lr: float) -> float:
    return LAMBDA * float(C5.taux_pythia(t, lr, lr / 10).sum()) if t else 0.0


def taux_prose(t: int, lr: float) -> np.ndarray:
    """Lecture usuelle de l'article de Pythia (variante « a » de verifications/revue_etape5.py) : échauffement linéaire
    sur 1 430 pas, puis cosinus interpolé de η à 0,1·η, progression (k − W)/T ; le pas k est fait au taux lr(k − 1)."""
    T, W = 143000, 1430
    k = np.arange(t, dtype=float)
    out = np.empty(t)
    e = k <= W
    out[e] = lr * k[e] / W
    out[~e] = 0.1 * lr + 0.45 * lr * (np.cos(np.pi * (k[~e] - W) / T) + 1)
    return out


def analyser() -> None:
    """Pour chaque fichier de poids de chaque révision (seconde passe) : ρ̂ des lignes de remplissage contre le fichier
    de step0 de plus grande norme, et ρ publié au pas de la révision. Un fichier « porte le modèle final » si son ρ̂ égale
    celui de la révision finale à TOL_FINAL près (dix fois moins que l'écart de ρ publié entre deux révisions voisines
    en fin d'entraînement) ; les écarts au planning sont calculés sur les autres fichiers. Écrit
    rapports/pythia-etendu-valeurs.json et rapports/pythia-etendu.md."""
    D = SORTIE / "fichiers"
    man = json.loads((D / "manifeste.json").read_text())["fichiers"]
    delta = json.loads((RACINE / "configs/etape5_fige.json").read_text())["B"]["delta_detection"]
    R = {"lambda": LAMBDA, "delta_detection": delta, "seuil_rho_relatif": SEUIL_REL, "tol_final": TOL_FINAL, "modeles": {}}
    for m in MODELES:
        f = D / f"{m}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        E = [x for x in man if x["modele"] == m]
        ref = [x["cle"] for x in E if x.get("reference")][-1]
        n0 = z[f"n|{ref}"]
        lr = LR[taille(m)]
        cs = np.concatenate([[0.0], np.cumsum(C5.taux_pythia(143000, lr, lr / 10))])
        cp = np.concatenate([[0.0], np.cumsum(taux_prose(143000, lr))])
        vus, L = set(), []
        for x in E:
            if x["cle"] in vus:
                continue
            vus.add(x["cle"])
            t = x["pas"]
            rh = -math.log(float(np.median(z[f"n|{x['cle']}"] / n0)))
            rp, rq = LAMBDA * float(cs[t]), LAMBDA * float(cp[t])
            L.append({"pas": t, "fichier": x["fichier"], "lfs": x["lfs"], "rho_pub": rp, "rho_hat": rh, "abs": rh - rp,
                      "rel": rh / rp - 1 if rp > 0 else math.nan, "rel_prose": rh / rq - 1 if rq > 0 else math.nan,
                      "max_uncos": float(z[f"uncos|{x['cle']}"].max())})
        tmax = max(l["pas"] for l in L)
        finaux = {l["rho_hat"] for l in L if l["pas"] == tmax}
        assert max(finaux) - min(finaux) < TOL_FINAL, (m, finaux)
        rfin = float(np.mean(list(finaux)))
        h_fin = {l["lfs"] for l in L if l["pas"] == tmax}
        for l in L:
            l["modele_final"] = l["pas"] != tmax and abs(l["rho_hat"] - rfin) < TOL_FINAL
            l["octets_du_final"] = l["modele_final"] and l["lfs"] in h_fin
        n0_att = norme_init(taille(m))
        cles = {}
        for x in E:
            cles.setdefault((x["pas"], x["fichier"]), x["cle"])
        for l in L:
            l["rho_hat_n0"] = math.log(n0_att / float(np.median(z[f"n|{cles[(l['pas'], l['fichier'])]}"])))
            l["abs_n0"] = l["rho_hat_n0"] - l["rho_pub"]
        bons = [l for l in L if not l["modele_final"]]
        rel = [l for l in bons if l["rho_pub"] >= SEUIL_REL]
        fin = [l for l in bons if l["pas"] == tmax]
        par_rev = collections.defaultdict(list)
        for l in L:
            par_rev[l["pas"]].append(l)
        R["modeles"][m] = {
            "n_remplissage": int(n0.size), "n_revisions": len(par_rev), "n_fichiers": len(L), "reference_step0": ref,
            "rho_final": fin[0]["rho_pub"], "rel_max": max(abs(l["rel"]) for l in rel),
            "abs_max_sous_seuil": max(abs(l["abs"]) for l in bons if l["rho_pub"] < SEUIL_REL),
            "rel_fin": max(abs(l["rel"]) for l in fin), "rel_max_prose": max(abs(l["rel_prose"]) for l in rel),
            "uncos_max": max(l["max_uncos"] for l in bons),
            "n_fichiers_final": sum(l["modele_final"] for l in L),
            "n_octets_du_final": sum(l["octets_du_final"] for l in L),
            "n_empreintes_final": len({l["lfs"] for l in L if l["modele_final"]}),
            "n_revisions_final": sum(any(l["modele_final"] for l in v) for v in par_rev.values()),
            "n_revisions_st_final": sum(any(l["modele_final"] and l["fichier"] == "model.safetensors" for l in v)
                                        for v in par_rev.values()),
            "n_revisions_sans_bon": sum(all(l["modele_final"] for l in v) for v in par_rev.values()),
            "fichiers_final": sorted({l["fichier"] for l in L if l["modele_final"]}),
            "largeur": LARGEUR[taille(m)], "n0_attendue": n0_att, "init": "normale 0,02 (défaut)" if taille(m) in SANS_INIT else "small_init",
            "ecart_step0_n0": float(np.median(n0)) / n0_att - 1,
            "n0_rel_max_rho_ge_1": max((abs(l["abs_n0"]) / l["rho_pub"] for l in bons if l["rho_pub"] >= 1), default=None),
            "n0_abs_max": max(abs(l["abs_n0"]) for l in bons),
            "n0_rel_fin": max((l["abs_n0"] / l["rho_pub"] for l in fin), key=abs),
            "n_revisions_bonnes": len({l["pas"] for l in bons}),
            "fichiers": L}
    ms = R["modeles"].values()
    R["resume"] = {
        "n_modeles": len(R["modeles"]), "n_revisions": sum(m["n_revisions"] for m in ms),
        "n_fichiers": sum(m["n_fichiers"] for m in ms), "rel_max": max(m["rel_max"] for m in ms),
        "abs_max_sous_seuil": max(m["abs_max_sous_seuil"] for m in ms), "rel_fin_max": max(m["rel_fin"] for m in ms),
        "rel_max_prose_min": min(m["rel_max_prose"] for m in ms),
        "rho_final_min": min(m["rho_final"] for m in ms), "rho_final_max": max(m["rho_final"] for m in ms),
        "n_remplissage_min": min(m["n_remplissage"] for m in ms), "n_remplissage_max": max(m["n_remplissage"] for m in ms),
        "uncos_max": max(m["uncos_max"] for m in ms),
        "n_fichiers_final": sum(m["n_fichiers_final"] for m in ms), "n_octets_du_final": sum(m["n_octets_du_final"] for m in ms),
        "n_empreintes_final": sum(m["n_empreintes_final"] for m in ms),
        "n_revisions_final": sum(m["n_revisions_final"] for m in ms),
        "n_revisions_st_final": sum(m["n_revisions_st_final"] for m in ms),
        "n_revisions_sans_bon": sum(m["n_revisions_sans_bon"] for m in ms),
        "n_modeles_final": sum(1 for m in ms if m["n_fichiers_final"]),
        "n0_rel_max_rho_ge_1": max(m["n0_rel_max_rho_ge_1"] for m in ms if m["n0_rel_max_rho_ge_1"] is not None),
        "n0_abs_max": max(m["n0_abs_max"] for m in ms), "n0_rel_fin_max": max(abs(m["n0_rel_fin"]) for m in ms),
        "n0_ecart_step0_max": max(abs(m["ecart_step0_n0"]) for m in ms),
        "n0_ecart_step0_sans_init_max": max(abs(m["ecart_step0_n0"]) for n, m in R["modeles"].items() if taille(n) in SANS_INIT),
        "n_revisions_bonnes": sum(m["n_revisions_bonnes"] for m in ms)}
    # Pythia 1B : le plus grand écart absolu (méthode step0), et l'angle de ses lignes de remplissage à ce pas
    p1 = R["modeles"]["pythia-1b"]
    pire = max((l for l in p1["fichiers"] if not l["modele_final"]), key=lambda l: abs(l["abs"]))
    autres = [l["max_uncos"] for n, v in R["modeles"].items() if n != "pythia-1b" for l in v["fichiers"]
              if l["pas"] == pire["pas"] and not l["modele_final"]]
    plus_tard = [l for l in p1["fichiers"] if not l["modele_final"] and l["rho_pub"] >= SEUIL_REL]
    R["pythia_1b"] = {"pas": pire["pas"], "rho_pub": pire["rho_pub"], "rho_hat": pire["rho_hat"], "abs": pire["abs"],
                      "uncos": pire["max_uncos"], "uncos_autres_max": max(autres),
                      "uncos_avant": max(l["max_uncos"] for l in p1["fichiers"] if l["pas"] < pire["pas"] and l["pas"] >= 0),
                      "rel_max_rho_ge_seuil": max(abs(l["rel"]) for l in plus_tard)}
    (RACINE / "rapports/pythia-etendu-valeurs.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n")
    T = ["# Plancher de Pythia, toutes tailles, tous les fichiers de chaque révision", "",
         "Produit par `uv run python scripts/etendre_pythia.py`. ρ̂ = −ln médiane(‖wₜ‖/‖w₀‖) sur les lignes de remplissage, "
         "contre le fichier de step0 de plus grande norme ; ρ publié = λ·Σηₜ avec la courbe codée de gpt-neox. Un fichier "
         f"porte le modèle final si son ρ̂ égale celui de la révision finale à {TOL_FINAL} près ; les écarts sont calculés "
         f"sur les autres fichiers (relatifs à ρ ≥ {SEUIL_REL}, absolus en dessous).", "",
         "| Modèle | lignes | révisions | fichiers | ρ final | écart relatif max | écart absolu max (ρ < 0,01) | écart final | "
         "lecture usuelle de l'article (max) | fichiers portant le modèle final | révisions touchées | dont model.safetensors |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in R["modeles"].items():
        T.append(f"| {n} | {m['n_remplissage']} | {m['n_revisions']} | {m['n_fichiers']} | {m['rho_final']:.3f} | "
                 f"{100 * m['rel_max']:.2f} % | {m['abs_max_sous_seuil']:.1e} | {100 * m['rel_fin']:.3f} % | "
                 f"{100 * m['rel_max_prose']:.1f} % | {m['n_fichiers_final']} | {m['n_revisions_final']} | {m['n_revisions_st_final']} |")
    r = R["resume"]
    T += ["", f"Total : {r['n_fichiers']} fichiers, {r['n_revisions']} révisions ; {r['n_fichiers_final']} fichiers portent le "
          f"modèle final ({r['n_empreintes_final']} empreintes LFS distinctes, {r['n_octets_du_final']} identiques à un fichier de la révision finale), à {r['n_revisions_final']} révisions de "
          f"{r['n_modeles_final']} modèles ; révisions sans aucun fichier conforme : {r['n_revisions_sans_bon']}."]
    (RACINE / "rapports/pythia-etendu.md").write_text("\n".join(T) + "\n")
    print("\n".join(T))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraire", action="store_true")
    ap.add_argument("--tous-fichiers", action="store_true", help="seconde passe : tous les fichiers de chaque révision")
    ap.add_argument("--modeles", default=None)
    ap.add_argument("--essai", default=None)
    ap.add_argument("--pas", default=None, help="liste de pas (essai réel), step0 compris")
    ap.add_argument("--sortie", default=None)
    a = ap.parse_args()
    global SORTIE
    if a.sortie:
        SORTIE = Path(a.sortie)
    if a.tous_fichiers:
        extraire_tous(a.modeles.split(",") if a.modeles else MODELES)
    elif a.extraire:
        extraire(a.modeles.split(",") if a.modeles else MODELES, a.essai, [int(x) for x in a.pas.split(",")] if a.pas else None)
    else:
        analyser()


if __name__ == "__main__":
    main()
