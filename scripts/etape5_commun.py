"""Définitions communes de l'étape 5 (preenregistrement-etape-5.md, sections 3 à 6).

- lecture partielle d'un fichier safetensors (l'en-tête donne la position de chaque tenseur ; on ne lit que les octets
  du tenseur demandé) ;
- statistiques par ligne d'une matrice d'embedding : normes brutes et centrées, cosinus avec la même ligne à step0,
  égalité au bit près avec step0 ;
- courbes de taux publiées, transcrites du code d'époque :
    Pythia : gpt-neox, `megatron/learning_rates.py` (AnnealingLR, révision 72c8071), pas k (1 à t) au taux lr(k − 1) ;
    OLMo 2 1B : OLMo, `olmo/optim.py` (CosWithWarmup, unités : tokens, révision 600a8d0), pas k au taux lr(k·B) ;
- variable du front : Q = κ · (tokens par pas) · Σηₜ², κ ramenant Q à D·η² sur le cosinus de l'étape 3 ;
- fréquences d'un échantillon pondéré par source, fiabilité par moitiés, front restreint au domaine fiable.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

import etape3_commun as C
import etape4_commun as C4
from odometre import courbe

RACINE = C.RACINE

# --- lecture partielle des safetensors ------------------------------------------------------------------------------

DTYPES = {"F32": (np.float32, 4), "F16": (np.float16, 2), "F64": (np.float64, 8)}


class LecteurHTTP:
    """Lit des plages d'octets d'une URL (requêtes Range). Compte les octets transférés."""

    def __init__(self, url: str, essais: int = 5):
        self.url, self.essais, self.transferes = url, essais, 0

    def lire(self, debut: int, n: int) -> bytes:
        for e in range(self.essais):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={debut}-{debut + n - 1}", "User-Agent": "research-reader/0.1"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    b = r.read()
                self.transferes += len(b)
                if len(b) != n:
                    raise IOError(f"plage incomplète : {len(b)} octets au lieu de {n}")
                return b
            except Exception:
                if e == self.essais - 1:
                    raise
                time.sleep(5 * (e + 1))
        raise RuntimeError("inaccessible")


class LecteurFichier:
    """Même interface sur un fichier local (tests)."""

    def __init__(self, chemin: str | Path):
        self.chemin, self.transferes = Path(chemin), 0

    def lire(self, debut: int, n: int) -> bytes:
        with open(self.chemin, "rb") as f:
            f.seek(debut)
            b = f.read(n)
        self.transferes += len(b)
        if len(b) != n:
            raise IOError("plage incomplète")
        return b


def entete(lecteur) -> tuple[int, dict]:
    """(taille de l'en-tête, en-tête JSON) d'un fichier safetensors."""
    n = struct.unpack("<Q", lecteur.lire(0, 8))[0]
    if n > 100_000_000:
        raise ValueError("en-tête invalide")
    return n, json.loads(lecteur.lire(8, n))


def tenseur(lecteur, nom: str, morceau: int = 64 * 2 ** 20) -> tuple[np.ndarray, dict]:
    """Lit le seul tenseur `nom` ; retourne le tableau et sa trace (forme, type, plage, empreinte SHA-256 des octets lus)."""
    n, h = entete(lecteur)
    t = h[nom]
    typ, taille = DTYPES[t["dtype"]]
    a, b = t["data_offsets"]
    attendu = int(np.prod(t["shape"])) * taille
    if b - a != attendu:
        raise ValueError(f"taille incohérente pour {nom} : {b - a} octets, {attendu} attendus")
    sha, parts, pos = hashlib.sha256(), [], 8 + n + a
    while pos < 8 + n + b:
        k = min(morceau, 8 + n + b - pos)
        x = lecteur.lire(pos, k)
        sha.update(x)
        parts.append(x)
        pos += k
    brut = b"".join(parts)
    arr = np.frombuffer(brut, dtype=np.dtype(typ).newbyteorder("<")).reshape(t["shape"])
    trace = {"nom": nom, "forme": list(t["shape"]), "dtype": t["dtype"], "plage": [8 + n + a, 8 + n + b],
             "sha256_octets_lus": sha.hexdigest(), "taille_entete": n,
             "sha256_entete": hashlib.sha256(lecteur.lire(8, n)).hexdigest()}
    return arr, trace


# --- statistiques par ligne ------------------------------------------------------------------------------------------

def stats_lignes(E: np.ndarray, E0: np.ndarray | None = None) -> dict:
    """Normes brutes et centrées (w − moyenne(w)·1) en float64 ; avec step0 : cosinus et égalité au bit près."""
    X = E.astype(np.float64)
    out = {"brut": np.linalg.norm(X, axis=1), "cent": np.linalg.norm(X - X.mean(axis=1, keepdims=True), axis=1)}
    if E0 is not None:
        X0 = E0.astype(np.float64)
        n0 = np.linalg.norm(X0, axis=1)
        out["cos0"] = (X * X0).sum(axis=1) / (out["brut"] * n0 + 1e-300)
        out["identique0"] = np.all(E == E0, axis=1)
        out["rapport0"] = out["brut"] / n0
    return out


def representable_f16(E: np.ndarray) -> bool:
    """Toutes les valeurs d'un tableau float32 sont-elles exactement représentables en float16 ?"""
    return bool(np.array_equal(E.astype(np.float16).astype(np.float32), E))


# --- Pythia : courbe de gpt-neox (AnnealingLR, révision 72c8071) -----------------------------------------------------

def lr_pythia(num_iters: float, start_lr: float, min_lr: float, warmup_iter: float = 1430.0, end_iter: int = 143000) -> float:
    """Transcription de AnnealingLR.get_lr (decay_style « cosine ») : la phase cosinus divise par end_iter, pas par
    end_iter − warmup_iter, et num_iters est plafonné à end_iter − warmup_iter ; plancher min_lr."""
    n_ = min(num_iters, end_iter - warmup_iter)
    if warmup_iter > 0 and num_iters <= warmup_iter:
        return float(start_lr) * n_ / warmup_iter
    n_ = n_ - warmup_iter
    lr = start_lr / 2.0 * (math.cos(math.pi * n_ / end_iter) + 1)
    return max(lr, min_lr)


def taux_pythia(t: int, start_lr: float, min_lr: float) -> np.ndarray:
    """Taux des pas 1 à t : le pas k est fait au taux lr(k − 1) (step(0) à la construction, step() après chaque pas)."""
    return np.array([lr_pythia(k - 1, start_lr, min_lr) for k in range(1, t + 1)], dtype=np.float64)


# --- OLMo 2 1B : CosWithWarmup en tokens (révision 600a8d0) ----------------------------------------------------------

def lr_olmo(tokens: int, lr: float = 4e-4, t_warmup: int = 8_388_608_000, t_max: int = 5_000_000_000_000,
            alpha_f: float = 0.1, warmup_min_lr: float = 0.0) -> float:
    eta_min = lr * alpha_f
    if tokens < t_warmup:
        return warmup_min_lr + (lr - warmup_min_lr) * min(tokens, t_warmup) / t_warmup
    if tokens >= t_max:
        return eta_min
    return eta_min + (lr - eta_min) * (1 + math.cos(math.pi * (tokens - t_warmup) / (t_max - t_warmup))) / 2


B_OLMO = 512 * 4096   # tokens par pas (global_train_batch_size × max_sequence_length)


def taux_olmo(t: int) -> np.ndarray:
    """Taux des pas 1 à t : le compteur de tokens est incrémenté avant le pas, donc le pas k est fait au taux lr(k·B)."""
    return np.array([lr_olmo(k * B_OLMO) for k in range(1, t + 1)], dtype=np.float64)


# --- variable du front ------------------------------------------------------------------------------------------------

def kappa() -> float:
    """κ = pas·η² / Σ(ηₜ^cos)² sur le cosinus de l'étape 3 (5 % d'échauffement) au plus grand budget de E (16 000 pas) :
    Q = κ·(tokens par pas)·Σηₜ² vaut D·η_pic² sur ce cosinus. Sur une trajectoire publique, κ ne change que c."""
    pas, eta = 16000, 2e-3
    t = courbe.tous_les_taux(pas, max(1, round(0.05 * pas)), eta)
    return pas * eta ** 2 / float((t ** 2).sum())


def logQ(tokens_par_pas: float, somme_carres: float, hypothese: str) -> float:
    """log₁₀ Q. `tokens` : tokens par pas × Σηₜ² ; `carres_seuls` : Σηₜ² seul, ramené au lot de l'étape 3 (4 096 tokens)."""
    tp = tokens_par_pas if hypothese == "tokens" else 4096.0
    return math.log10(kappa() * tp * somme_carres)


# --- fréquences ----------------------------------------------------------------------------------------------------

def frequences(comptes: dict, poids: dict, moitie: str | None = None) -> np.ndarray:
    """f = Σ_s w_s · c_s / N_s, w_s part de la source s dans le mélange (tokens). `moitie` : 'A', 'B' ou None (les deux)."""
    f = None
    for s, w in poids.items():
        c = (comptes[f"{s}_A"] + comptes[f"{s}_B"]) if moitie is None else comptes[f"{s}_{moitie}"]
        c = c.astype(np.float64)
        x = w * c / c.sum()
        f = x if f is None else f + x
    return f / sum(poids.values())


def fiabilite_classes(f: np.ndarray, fA: np.ndarray, fB: np.ndarray, largeur: float = 0.25, n_min: int = 30) -> list[dict]:
    """Par classe de `largeur` décade de f (échantillon entier) : effectif et médiane de |log₁₀(f_A / f_B)| (infinie si
    un token manque dans une moitié)."""
    ok = f > 0
    lx = np.log10(f[ok])
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.abs(np.log10(fA[ok] / fB[ok]))
    d[~np.isfinite(d)] = np.inf
    k = np.floor(lx / largeur).astype(int)
    out = []
    for c in np.unique(k):
        sel = k == c
        out.append({"classe": int(c), "centre": (c + 0.5) * largeur, "n": int(sel.sum()), "ecart_moities": float(np.median(d[sel]))})
    return out


def domaine(classes: list[dict], seuil: float = 0.10, n_min: int = 30) -> dict:
    """Domaine fiable : la plus longue suite contiguë de classes fiables (effectif ≥ n_min et écart médian entre
    moitiés ≤ seuil), en partant de la classe fiable la plus fréquente et en descendant vers les rares."""
    fiables = {c["classe"] for c in classes if c["n"] >= n_min and c["ecart_moities"] <= seuil}
    if not fiables:
        return {"classes": [], "centre_min": math.nan, "centre_max": math.nan}
    haut = max(fiables)
    k = haut
    while k - 1 in fiables:
        k -= 1
    ks = list(range(k, haut + 1))
    return {"classes": ks, "centre_min": (k + 0.5) * 0.25, "centre_max": (haut + 0.5) * 0.25,
            "log10f_min": k * 0.25, "log10f_max": (haut + 1) * 0.25}


def front_domaine(normes_centrees: np.ndarray, n0: float, f: np.ndarray, dom: dict, seuils=C.SEUILS_FORME) -> dict:
    """x_f(s*) par les définitions de l'étape 3 (s = ln(n/n̂₀), classes de 0,25 décade, 30 tokens au moins, premier
    franchissement montant depuis la classe la plus rare), sur les seules classes du domaine fiable."""
    s = np.log(normes_centrees / n0)
    cc, mm, ee = C.courbe(s, f)
    garde = np.isin(np.round(cc / 0.25 - 0.5).astype(int), dom["classes"])
    cc, mm = cc[garde], mm[garde]
    return {str(t): C.front(cc, mm, t) for t in seuils} | {"centres": cc.tolist(), "medianes": mm.tolist()}


def sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""):
            h.update(b)
    return h.hexdigest()


predire, inverser = C4.predire, C4.inverser
