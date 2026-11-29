"""Définitions communes de l'étape 6 (preenregistrement-etape-6.md, sections 3 à 6).

- hypothèses de la partie A, chacune ramenée à D·η_pic² sur le cosinus de E au même budget (où la loi F est étalonnée) :
    N (d = 512)       « coordonnée » : log₁₀ Q ;        « pas par ligne » : log₁₀ Q − log₁₀ 2 ;
    S (σ_init × 2)    « marche aléatoire » : log₁₀ Q − 2·log₁₀ 2 ;   « sans σ_init » : log₁₀ Q ;
    K, L (lot)        « tokens par pas × Σηₜ² » ;       « Σηₜ² seul » (étape 5) ;
- exposant β du lot : pente de log₁₀ Q̂ − log₁₀ Σηₜ² contre log₁₀ B, à effets fixes par budget ;
- OLMo 7B April 2024 (OLMo 1.7) : courbe de taux du code d'époque (allenai/OLMo, olmo/optim.py, CosWithWarmup en
  tokens, révision 2130338) et deux transcriptions usuelles en contrôle.
"""
from __future__ import annotations

import math

import numpy as np

import etape3_commun as C
import etape4_commun as C4

RACINE = C.RACINE
LOG2 = math.log10(2.0)
HYPOTHESES = {
    "N": {"coordonnee": 0.0, "ligne": -LOG2},
    "S": {"marche": -2 * LOG2, "sans_sigma": 0.0},
    "K": {"tokens": None, "carres_seuls": None},
    "L": {"tokens": None, "carres_seuls": None},
}
NOMS = {"coordonnee": "pas par coordonnée (marche aléatoire)", "ligne": "pas par ligne",
        "marche": "marche aléatoire (Q / σ_init²)", "sans_sigma": "sans dépendance à σ_init",
        "tokens": "tokens par pas × Σηₜ²", "carres_seuls": "Σηₜ² seul"}
PREDITE = {"N": "coordonnee", "S": "marche", "K": "tokens", "L": "tokens"}   # prédiction de la marche aléatoire


def logQ_hypotheses(niveau: str, D: float, eta: float, lot: int, s2: float, lot_E: int, s2_E: float) -> dict:
    """log₁₀ Q de chaque hypothèse. s2 = Σηₜ² du run, s2_E = Σηₜ² de E au même budget (cosinus, 5 % d'échauffement)."""
    base = math.log10(D * eta ** 2)
    if niveau in ("K", "L"):
        return {"tokens": base + math.log10(lot * s2 / (lot_E * s2_E)), "carres_seuls": base + math.log10(s2 / s2_E)}
    q = base + math.log10(s2 / s2_E)   # N et S ont la courbe et le lot de E : q = base
    return {h: q + dec for h, dec in HYPOTHESES[niveau].items()}


def beta_effets_fixes(y: np.ndarray, logB: np.ndarray, budgets: np.ndarray) -> float:
    """Pente commune de y contre log₁₀ B, à constante propre à chaque budget (moindres carrés intra-budget)."""
    yc, xc = y.astype(float).copy(), logB.astype(float).copy()
    for b in np.unique(budgets):
        m = budgets == b
        yc[m] -= yc[m].mean()
        xc[m] -= xc[m].mean()
    return float((xc * yc).sum() / (xc * xc).sum())


def beta_ic(y, logB, budgets, cellules, rng_seed: int, n_boot: int) -> dict:
    """β̂ et IC à 95 % : rééchantillonnage des runs dans chaque cellule (recette, budget), avec remise, n_boot tirages."""
    y, logB, budgets = np.asarray(y, float), np.asarray(logB, float), np.asarray(budgets)
    cel = np.asarray([str(c) for c in cellules])
    idx = [np.where(cel == u)[0] for u in sorted(set(cel))]
    rng = np.random.default_rng(rng_seed)
    bs = np.empty(n_boot)
    for t in range(n_boot):
        tir = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in idx])
        bs[t] = beta_effets_fixes(y[tir], logB[tir], budgets[tir])
    return {"beta": beta_effets_fixes(y, logB, budgets), "ic95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "n": int(len(y)), "n_cellules": len(idx)}


# --- OLMo 7B April 2024 : CosWithWarmup en tokens, révision 2130338 (17 avril 2024) ---------------------------------

LR_0424, ALPHA_F, T_WARMUP, T_MAX = 3.0e-4, 0.1, 10_485_760_000, 3_000_000_000_000
B_0424 = 1024 * 4096          # tokens par pas : global_train_batch_size × max_sequence_length (configs/official, v0.5.0)
LAMBDA_0424 = 0.1


def lr_0424(tokens: float, forme: str = "code") -> float:
    """Taux au compteur `tokens`.
    code : CosWithWarmup.get_lr et Scheduler._linear_warmup du code d'époque : échauffement linéaire de 0,1·η (warmup_min_lr
           absent de la recette, donc initial_lr·0,10) à η sur t_warmup tokens, puis η_min + (η − η_min)·(1 + cos(π·(t − t_w)
           / (t_max − t_w)))/2, η_min = α_f·η ; η_min au-delà de t_max ;
    usuelle_a : description de la fiche du modèle (« warmup of 2500 steps … cosine decay to 3e-5 after 3T tokens ») :
           échauffement depuis 0, même cosinus ;
    usuelle_b : échauffement depuis 0, cosinus sur la progression t / t_max."""
    eta_min = LR_0424 * ALPHA_F
    if tokens < T_WARMUP:
        bas = 0.1 * LR_0424 if forme == "code" else 0.0
        return bas + (LR_0424 - bas) * min(tokens, T_WARMUP) / T_WARMUP
    if tokens >= T_MAX:
        return eta_min
    if forme == "usuelle_b":
        return eta_min + (LR_0424 - eta_min) * (1 + math.cos(math.pi * tokens / T_MAX)) / 2
    return eta_min + (LR_0424 - eta_min) * (1 + math.cos(math.pi * (tokens - T_WARMUP) / (T_MAX - T_WARMUP))) / 2


def taux_0424(t: int, forme: str = "code") -> np.ndarray:
    """Taux des pas 1 à t : le compteur de tokens est incrémenté avant le pas (olmo/train.py, fit), le pas k est fait au
    taux lr(k·B)."""
    return np.array([lr_0424(k * B_0424, forme) for k in range(1, t + 1)], dtype=np.float64)


def simuler_arrondi_decroissance(taux: np.ndarray, lam: float, d: int, n_lignes: int, pas_ckpt: list[int], rng) -> dict:
    """1 − cos(w_t, w_0) d'une ligne sans gradient sous AdamW découplé en float32 : w ← w·float32(1 − ηₖλ) à chaque pas,
    arrondi au plus proche ; lignes initiales en normale tronquée à 3σ, σ = 1/√d (init « mitchell »), float32."""
    sig = 1 / math.sqrt(d)
    w0 = np.clip(rng.normal(0, sig, size=(n_lignes, d)), -3 * sig, 3 * sig).astype(np.float32)
    w = w0.copy()
    a = w0.astype(np.float64)
    out, cible = {}, set(pas_ckpt)
    fac = (1.0 - taux * lam).astype(np.float32)
    for k in range(1, len(taux) + 1):
        w *= fac[k - 1]
        if k in cible:
            b = w.astype(np.float64)
            uncos = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            out[k] = float(uncos.max())
    return out


predire, inverser = C4.predire, C4.inverser
