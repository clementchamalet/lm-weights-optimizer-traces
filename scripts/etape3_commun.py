"""Définitions communes de l'étape 3 (preenregistrement-etape-3.md, sections 3, 4, 7 à 9).

État d'une ligne, détection « jamais vu », trois modèles de comptage, front, AUC, rééchantillonnage des groupes de graine.
Tout ce qui est « poids seuls » ne lit que les normes des lignes et les fréquences d'un corpus ; les versions « oracle »
lisent les comptes d'exposition et ne servent qu'au diagnostic.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from odometre import stats as S

RACINE = Path(__file__).resolve().parent.parent
TOL = 0.15                 # détection : |s| < TOL (au_plancher, étape 0)
S_ETOILE = 0.25            # seuil du front pour la décision ; 0,1 et 0,5 en contrôle de forme
SEUILS_FORME = (0.1, 0.25, 0.5)
D_MIN, D_MAX = 1e3, 1e13
CTX = 256
N_BOOT = 10_000
GRAINE_BOOT = 20261120
D1 = 1000 * 16 * 256       # D au budget 1×


NOMS = {"jetons:ref": "jetons, référence, poids (décisif)", "fenetres:ref": "fenêtres, référence, poids (décisif)",
        "jetons:train": "jetons, entraînement, poids", "exact:train": "exact, entraînement, poids",
        "jetons:ref_q4": "jetons, quart de la référence, poids", "jetons:ref_q16": "jetons, seizième de la référence, poids",
        "jetons:ref:brut": "jetons, référence, poids, lignes brutes (étape 0)",
        "jetons:ref:oracle": "jetons, référence, détection exacte", "fenetres:ref:oracle": "fenêtres, référence, détection exacte",
        "jetons:train:oracle": "jetons, entraînement, détection exacte", "exact:train:oracle": "exact, entraînement, détection exacte",
        "perte": "inversion de la perte (figée, étape 2)"}


# --- corpus ----------------------------------------------------------------------------------------------------

class Corpus:
    """Fréquences de jetons et de fenêtres des corpus de référence et d'entraînement."""

    def __init__(self):
        F = RACINE / "frequences"
        z = np.load(F / "fenetres.npz")
        self.N_train = int(z["n_train"])
        self.fen_train = z["fen_train"].astype(np.float64)
        self.c_ref = np.load(F / "comptes_ref.npy").astype(np.float64)
        self.c_train = np.load(F / "comptes_train.npy").astype(np.float64)
        self.f = {"ref": self.c_ref / self.c_ref.sum(), "train": self.c_train / self.c_train.sum()}
        self.p = {"ref": z["fen_ref"] / float(z["n_ref"])}
        for q in (4, 16):
            j = z[f"jet_ref_q{q}"].astype(np.float64)
            self.f[f"ref_q{q}"] = j / j.sum()


# --- modèles de comptage ---------------------------------------------------------------------------------------

def M_jetons(D: float, f: np.ndarray) -> float:
    return float(np.sum(np.exp(-f * D)))


def M_fenetres(D: float, p: np.ndarray) -> float:
    k = D / CTX
    with np.errstate(divide="ignore"):
        l = np.log1p(-np.minimum(p, 1.0))
    return float(np.sum(np.exp(k * l)))


def M_exact(D: float, N: int, nv: np.ndarray) -> float:
    """Espérance exacte du nombre de tokens absents de k = D/256 fenêtres tirées sans remise parmi N."""
    k = D / CTX
    if k >= N:
        return float(np.sum(nv == 0))
    ok = (N - nv) >= k
    a = N - nv[ok]
    lp = gammaln(a + 1) - gammaln(a - k + 1) - gammaln(N + 1) + gammaln(N - k + 1)
    return float(np.sum(np.exp(lp)))


def inverser(M, n: float, d_max: float = D_MAX) -> float:
    """D̂ tel que M(D̂) = n ; +inf si n ≤ M(d_max) (tokens de fréquence nulle) ; D_MIN si n ≥ M(D_MIN)."""
    if n <= M(d_max) + 1e-9:
        return math.inf
    if n >= M(D_MIN):
        return D_MIN
    a, b = math.log(D_MIN), math.log(d_max)
    for _ in range(80):
        m = 0.5 * (a + b)
        if M(math.exp(m)) > n:
            a = m
        else:
            b = m
    return math.exp(0.5 * (a + b))


def estimateurs_comptage(corpus: Corpus) -> dict:
    """Nom -> (fonction M, D maximal). Les variantes « oracle » ont la même M, seule la détection change."""
    out = {
        "jetons:ref": (lambda D: M_jetons(D, corpus.f["ref"]), D_MAX),
        "fenetres:ref": (lambda D: M_fenetres(D, corpus.p["ref"]), D_MAX),
        "jetons:train": (lambda D: M_jetons(D, corpus.f["train"]), D_MAX),
        "exact:train": (lambda D: M_exact(D, corpus.N_train, corpus.fen_train), corpus.N_train * CTX),
        "jetons:ref_q4": (lambda D: M_jetons(D, corpus.f["ref_q4"]), D_MAX),
        "jetons:ref_q16": (lambda D: M_jetons(D, corpus.f["ref_q16"]), D_MAX),
    }
    return out


# --- état, détection, front ------------------------------------------------------------------------------------

def etat(normes: np.ndarray) -> tuple[np.ndarray, float]:
    n0 = S.plancher_poids(normes)
    return np.log(normes / n0), n0


def detectes(s: np.ndarray) -> np.ndarray:
    return np.abs(s) < TOL


def courbe(s: np.ndarray, f_ref: np.ndarray):
    """Centres (log₁₀ f), médianes de s, effectifs : classes de 0,25 décade, 30 tokens au moins."""
    ok = f_ref > 0
    lx = np.log10(f_ref[ok])
    v = s[ok]
    classe = np.floor(lx / 0.25).astype(int)
    c, m, e = [], [], []
    for k in np.unique(classe):
        sel = classe == k
        if sel.sum() >= 30:
            c.append((k + 0.5) * 0.25)
            m.append(float(np.median(v[sel])))
            e.append(int(sel.sum()))
    return np.array(c), np.array(m), np.array(e)


def front(centres: np.ndarray, med: np.ndarray, seuil: float = S_ETOILE) -> float:
    """log₁₀ f du premier franchissement montant de `seuil`, en partant de la classe la plus rare ; NaN sinon."""
    if len(med) < 2 or med[0] >= seuil:
        return math.nan
    for i in range(1, len(med)):
        if med[i - 1] < seuil <= med[i]:
            t = (seuil - med[i - 1]) / (med[i] - med[i - 1])
            return float(centres[i - 1] + t * (centres[i] - centres[i - 1]))
    return math.nan


def auc(score: np.ndarray, positif: np.ndarray) -> float:
    """Aire sous la courbe ROC (rangs moyens, ex aequo compris) : P(score d'un positif > score d'un négatif)."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = int(positif.sum()), int((~positif).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    return float((r[positif].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score_magikarp(lignes_centrees: np.ndarray, c_ref: np.ndarray) -> np.ndarray:
    """cos(w̃ᵥ − m, r − m) : m moyenne des lignes centrées, r moyenne des lignes des tokens absents de la référence."""
    m = lignes_centrees.mean(axis=0)
    r = lignes_centrees[c_ref == 0].mean(axis=0) - m
    x = lignes_centrees - m
    return (x @ r) / (np.linalg.norm(x, axis=1) * np.linalg.norm(r) + 1e-30)


# --- erreurs et rééchantillonnage ------------------------------------------------------------------------------

def erreur(D_hat: float, D: float) -> float:
    """log₂(D̂/D), signée ; +inf si D̂ infini."""
    return math.inf if not math.isfinite(D_hat) else math.log2(D_hat / D)


def resume(err: np.ndarray, groupes: list, rng_seed: int = GRAINE_BOOT, n_boot: int = N_BOOT) -> dict:
    """Médiane et maximum de |erreur|, IC 95 % de la médiane et P(médiane > 0,5) par rééchantillonnage des groupes."""
    a = np.abs(np.asarray(err, dtype=np.float64))
    g = np.asarray([str(x) for x in groupes])
    uniq = sorted(set(g))
    idx = [np.where(g == u)[0] for u in uniq]
    rng = np.random.default_rng(rng_seed)
    meds = np.empty(n_boot)
    for t in range(n_boot):
        tir = rng.integers(0, len(uniq), len(uniq))
        meds[t] = np.median(np.concatenate([a[idx[i]] for i in tir]))
    med, mx = float(np.median(a)), float(np.max(a))
    return {"n": int(len(a)), "mediane": med, "max": mx, "n_infini": int(np.sum(~np.isfinite(a))),
            "ic95": [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))],
            "p_sup_05": float(np.mean(meds > 0.5)), "survit": bool(med <= 0.5 and mx < 2),
            "signee_moyenne": float(np.mean(err)) if np.all(np.isfinite(err)) else math.inf}


def diff_appariee(d: np.ndarray, groupes: list, rng_seed: int = GRAINE_BOOT, n_boot: int = N_BOOT) -> dict:
    """Moyenne d'une différence appariée (un élément par groupe) et son IC 95 % par rééchantillonnage des groupes."""
    d = np.asarray(d, dtype=np.float64)
    if not np.all(np.isfinite(d)):
        return {"moyenne": math.nan, "ic95": [math.nan, math.nan], "n": int(len(d)), "n_non_fini": int(np.sum(~np.isfinite(d)))}
    rng = np.random.default_rng(rng_seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"moyenne": float(d.mean()), "ic95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], "n": int(len(d)), "n_non_fini": 0}


def bat_la_perte(err_est: np.ndarray, err_perte: np.ndarray, groupes: list, rng_seed: int = GRAINE_BOOT, n_boot: int = N_BOOT) -> dict:
    """Définition de l'étape 2 : médiane plus faible, et IC 95 % de la différence moyenne d'erreur absolue
    (estimateur − perte, moyennée par groupe de graine) entièrement négatif."""
    ae, ap = np.abs(np.asarray(err_est, float)), np.abs(np.asarray(err_perte, float))
    g = np.asarray([str(x) for x in groupes])
    uniq = sorted(set(g))
    dg = np.array([np.mean(ae[g == u] - ap[g == u]) for u in uniq])
    out = {"mediane_est": float(np.median(ae)), "mediane_perte": float(np.median(ap))}
    if not np.all(np.isfinite(dg)):
        out.update({"diff_moyenne": math.inf, "ic95": [math.inf, math.inf], "bat": False})
        return out
    rng = np.random.default_rng(rng_seed)
    b = np.array([dg[rng.integers(0, len(dg), len(dg))].mean() for _ in range(n_boot)])
    ic = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
    out.update({"diff_moyenne": float(dg.mean()), "ic95": ic, "bat": bool(out["mediane_est"] < out["mediane_perte"] and ic[1] < 0)})
    return out


def combiner(u_est: np.ndarray, u_perte: np.ndarray, w_est: float, w_perte: float) -> np.ndarray:
    """Moyenne pondérée de log₂ D̂ ; une estimation non finie laisse la combinaison à l'autre."""
    out = np.empty(len(u_est))
    for i, (a, b) in enumerate(zip(u_est, u_perte)):
        if math.isfinite(a) and math.isfinite(b):
            out[i] = (w_est * a + w_perte * b) / (w_est + w_perte)
        else:
            out[i] = b if math.isfinite(b) else a
    return out


# --- fichiers figés (ajout du 21 novembre 2026, deviations.md, E41) ----------------------------------------------------------------------------------------------

def sans(d: dict, cles: tuple) -> dict:
    return {k: v for k, v in d.items() if k not in cles}


def ecrire_fige(chemin: Path, contenu: dict | str, ignorer: tuple = ("date",)) -> str:
    """Écrit un fichier figé s'il n'existe pas ; sinon le relit et s'arrête s'il diffère (clés `ignorer` exceptées,
    pour un JSON). Ne réécrit jamais un fichier existant. Retourne « écrit » ou « identique »."""
    chemin = Path(chemin)
    if isinstance(contenu, dict):
        texte = json.dumps(contenu, indent=1, ensure_ascii=False, default=float) + "\n"
    else:
        texte = contenu
    if chemin.exists():
        ancien = chemin.read_text()
        if isinstance(contenu, dict):
            a = sans(json.loads(ancien), ignorer)
            n = sans(json.loads(texte), ignorer)
            egal = json.dumps(a, sort_keys=True, default=float) == json.dumps(n, sort_keys=True, default=float)
        else:
            egal = ancien == texte
        if not egal:
            raise SystemExit(f"ARRÊT : le fichier figé {chemin.relative_to(RACINE)} diffère de ce que ce script écrirait ; "
                             f"il n'est pas réécrit (revue de l'étape 3, R5)")
        return "identique"
    chemin.write_text(texte)
    return "écrit"


def lire_json(f: Path) -> dict:
    return json.loads(f.read_text())
