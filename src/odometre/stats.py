"""Statistiques calculées sur les poids seuls (thèse, section 6.2 ; préenregistrement, section 4)."""
from __future__ import annotations

import math

import numpy as np

STATS = ("frobenius", "spectrale", "rang_stable", "rang_effectif", "alpha_hill", "alpha_ks", "kurtosis")
INVARIANTES_ECHELLE = ("rang_stable", "rang_effectif", "alpha_hill", "alpha_ks", "kurtosis")
TYPES_COUCHE = ("q", "k", "v", "attn_proj", "mlp_fc", "mlp_proj")
UNIQUES = ("emb", "pos", "sortie")


# --- spectre -----------------------------------------------------------------

def valeurs_singulieres(w: np.ndarray) -> np.ndarray:
    return np.linalg.svd(np.asarray(w, dtype=np.float64), compute_uv=False)


def rang_stable(s: np.ndarray) -> float:
    return float(np.sum(s ** 2) / s.max() ** 2)


def rang_effectif(s: np.ndarray) -> float:
    """exp de l'entropie de pᵢ = σᵢ/Σσⱼ (Roy & Vetterli, 2007)."""
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def alpha_hill(valeurs_propres: np.ndarray, k: int | None = None) -> float:
    """Estimateur de Hill de l'exposant de la densité p(λ) ∝ λ^(−α), sur les k plus grandes valeurs."""
    x = np.sort(np.asarray(valeurs_propres, dtype=np.float64))[::-1]
    n = len(x)
    k = n // 2 if k is None else k
    return float(1.0 + k / np.sum(np.log(x[:k] / x[k])))


def alpha_ks(valeurs_propres: np.ndarray, queue_min: int = 10) -> tuple[float, float, float]:
    """Maximum de vraisemblance d'une loi de puissance continue, seuil choisi par distance KS minimale
    (Clauset, Shalizi & Newman, 2009). Retourne (α, seuil, distance KS)."""
    x = np.sort(np.asarray(valeurs_propres, dtype=np.float64))
    x = x[x > 0]
    n = len(x)
    meilleur = (math.nan, math.nan, math.inf)
    for i in range(0, n - queue_min):
        xmin = x[i]
        queue = x[i:]
        nq = len(queue)
        somme = np.sum(np.log(queue / xmin))
        if somme <= 0:
            continue
        alpha = 1.0 + nq / somme
        theorique = 1.0 - (queue / xmin) ** (1.0 - alpha)
        empirique_haut = np.arange(1, nq + 1) / nq
        empirique_bas = np.arange(0, nq) / nq
        ks = max(np.max(np.abs(empirique_haut - theorique)), np.max(np.abs(empirique_bas - theorique)))
        if ks < meilleur[2]:
            meilleur = (float(alpha), float(xmin), float(ks))
    return meilleur


def kurtosis_exces(w: np.ndarray) -> float:
    x = np.asarray(w, dtype=np.float64).ravel()
    c = x - x.mean()
    m2 = np.mean(c ** 2)
    return float(np.mean(c ** 4) / m2 ** 2 - 3.0)


def stats_matrice(w: np.ndarray) -> dict[str, float]:
    w = np.asarray(w, dtype=np.float64)
    s = valeurs_singulieres(w)
    vp = s ** 2
    return {
        "frobenius": float(np.sqrt(np.sum(s ** 2))),
        "spectrale": float(s.max()),
        "rang_stable": rang_stable(s),
        "rang_effectif": rang_effectif(s),
        "alpha_hill": alpha_hill(vp),
        "alpha_ks": alpha_ks(vp)[0],
        "kurtosis": kurtosis_exces(w),
    }


# --- extraction sur un modèle ------------------------------------------------

def matrices(etat: dict, d: int, couches: int) -> dict[str, np.ndarray]:
    """Toutes les matrices du modèle, par nom court. `etat` : state_dict (tenseurs ou tableaux)."""
    def a(nom):
        v = etat[nom]
        return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

    out = {"emb": a("emb.weight"), "pos": a("pos.weight"), "sortie": a("sortie.weight")}
    for i in range(couches):
        qkv = a(f"blocs.{i}.attn.qkv.weight")
        out[f"q.c{i}"], out[f"k.c{i}"], out[f"v.c{i}"] = qkv[:d], qkv[d:2 * d], qkv[2 * d:]
        out[f"attn_proj.c{i}"] = a(f"blocs.{i}.attn.proj.weight")
        out[f"mlp_fc.c{i}"] = a(f"blocs.{i}.fc.weight")
        out[f"mlp_proj.c{i}"] = a(f"blocs.{i}.proj.weight")
    return out


def extraire(etat: dict, d: int, couches: int) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Scalaires (« type.stat », « type.cI.stat ») et tableaux (normes de lignes) d'un modèle."""
    mats = matrices(etat, d, couches)
    scal: dict[str, float] = {}
    for nom, w in mats.items():
        for k, v in stats_matrice(w).items():
            scal[f"{nom}.{k}"] = v
    for t in TYPES_COUCHE:  # moyenne sur les couches : statistiques primaires
        for k in STATS:
            scal[f"{t}.{k}"] = float(np.mean([scal[f"{t}.c{i}.{k}"] for i in range(couches)]))

    def gains(nom):
        v = etat[nom]
        v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        return float(np.mean(v))

    for i in range(couches):
        scal[f"gain_ln1.c{i}.moyenne"] = gains(f"blocs.{i}.ln1.weight")
        scal[f"gain_ln2.c{i}.moyenne"] = gains(f"blocs.{i}.ln2.weight")
    scal["gain_ln_f.moyenne"] = gains("ln_f.weight")
    tabs = {
        "normes_emb": np.linalg.norm(mats["emb"].astype(np.float64), axis=1),
        "normes_sortie": np.linalg.norm(mats["sortie"].astype(np.float64), axis=1),
    }
    return scal, tabs


# --- embeddings d'entrée -----------------------------------------------------

def plancher_population(normes: np.ndarray, comptes: np.ndarray) -> float:
    """Médiane des normes des lignes dont le compte est nul (exact ou référence, selon `comptes`)."""
    z = np.asarray(comptes) == 0
    return float(np.median(normes[z])) if z.any() else math.nan


def plancher_poids(normes: np.ndarray, q: float = 0.005, bas: float = 0.05, haut: float = 0.30) -> float:
    """Plancher lu sur les poids seuls, en deux temps : quantile bas des normes de lignes pour localiser
    l'amas, puis médiane des lignes situées entre e^(−bas) et e^(haut) fois ce quantile.

    Les lignes jamais vues gardent la dispersion de leur norme initiale (1/√(2d) en logarithme) :
    le quantile seul tombe dans la queue basse de l'amas et sous-estime le plancher.
    Valide seulement si plus de q du vocabulaire n'a jamais été vu."""
    p0 = float(np.quantile(normes, q))
    amas = (normes >= p0 * math.exp(-bas)) & (normes <= p0 * math.exp(haut))
    return float(np.median(normes[amas]))


def rho_estime(plancher: float, sigma_init: float, d: int) -> float:
    return float(math.log(sigma_init * math.sqrt(d) / plancher))


def au_plancher(normes: np.ndarray, plancher: float, tol: float = 0.15) -> np.ndarray:
    return np.abs(np.log(normes / plancher)) < tol


def courbe_mediane(normes: np.ndarray, x: np.ndarray, largeur: float = 0.25, n_min: int = 30):
    """Médiane des normes par classe de `largeur` décade de x (x > 0). Retourne (centres log10, médianes, effectifs)."""
    ok = np.asarray(x) > 0
    lx = np.log10(np.asarray(x, dtype=np.float64)[ok])
    v = normes[ok]
    classe = np.floor(lx / largeur).astype(int)
    centres, med, eff = [], [], []
    for c in np.unique(classe):
        m = classe == c
        if m.sum() >= n_min:
            centres.append((c + 0.5) * largeur)
            med.append(float(np.median(v[m])))
            eff.append(int(m.sum()))
    return np.array(centres), np.array(med), np.array(eff)


def front_maturation(normes: np.ndarray, x: np.ndarray, plancher: float) -> float:
    """Abscisse (même unité que x) où la médiane par classe franchit, en logarithme,
    le milieu entre le plancher et son maximum. NaN si la courbe est déjà au-dessus à la première classe."""
    centres, med, _ = courbe_mediane(normes, x)
    if len(centres) < 2:
        return math.nan
    lm = np.log(med)
    milieu = 0.5 * (math.log(plancher) + lm.max())
    if lm[0] >= milieu:
        return math.nan
    for i in range(1, len(lm)):
        if lm[i - 1] < milieu <= lm[i]:
            f = (milieu - lm[i - 1]) / (lm[i] - lm[i - 1])
            return float(10 ** (centres[i - 1] + f * (centres[i] - centres[i - 1])))
    return math.nan


def tokens_jamais_vus_attendus(freq: np.ndarray, D: float) -> float:
    """Nombre attendu de tokens jamais vus après D tirages : Σ exp(−f·D)."""
    return float(np.sum(np.exp(-np.asarray(freq, dtype=np.float64) * D)))


def D_par_comptage(n_plancher: float, freq: np.ndarray, d_min: float = 1e3, d_max: float = 1e13) -> float:
    """D̂ tel que Σ exp(−f·D̂) = n_plancher. inf si n_plancher ≤ nombre de tokens de fréquence nulle."""
    freq = np.asarray(freq, dtype=np.float64)
    if n_plancher <= np.sum(freq == 0):
        return math.inf
    if n_plancher >= tokens_jamais_vus_attendus(freq, d_min):
        return d_min
    a, b = math.log(d_min), math.log(d_max)
    for _ in range(80):
        m = 0.5 * (a + b)
        if tokens_jamais_vus_attendus(freq, math.exp(m)) > n_plancher:
            a = m
        else:
            b = m
    return float(math.exp(0.5 * (a + b)))
