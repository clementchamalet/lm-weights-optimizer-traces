"""Définitions communes aux scripts de l'étape 2 : jeux de statistiques, chargement des runs, estimateurs.

Jeux (preenregistrement-etape-2.md, section 2) :
    brut        les 67 statistiques de l'étape 1 (stats.json et normes des lignes d'embedding brutes)
    replie      81 statistiques : sept grandeurs sur les neuf types de matrices repliées et sur les deux formes
                bilinéaires par tête (QK, VO), plus les quatre statistiques d'embedding sur les lignes centrées
    invariant   sous-ensemble du jeu replié invariant à toutes les symétries S1 à S7 de scripts/jauge.py
    jauge       variables de jauge : gains de LayerNorm (norme, moyenne), ligne moyenne de la matrice de sortie,
                composante sur 1 des lignes d'embedding
Échelle d'analyse (préenregistrement de l'étape 1, section 4) : logarithme népérien pour les normes, le rang stable,
le rang effectif, les normes de gains et de variables de jauge ; valeur brute pour le reste.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import grille as G
import jauge
from analyser_etape0 import NOMS_EMB, NOMS_STATS, NOMS_TYPES
from odometre import stats as S

RACINE = Path(__file__).resolve().parent.parent
EN_LOG = ("frobenius", "spectrale", "rang_stable", "rang_effectif", "norme", "sortie_ligne_moyenne", "emb_composante_1")
EMB = ("emb.rho_poids", "emb.fraction_plancher", "emb.log10_front_ref", "emb.log2_D_comptage")
BUDGETS = (1, 2, 4, 8, 16)

CLES = {
    "brut": [f"{t}.{s}" for t in S.TYPES_COUCHE + S.UNIQUES for s in S.STATS] + list(EMB),
    "replie": [f"{t}.{s}" for t in jauge.TYPES_REPLIES + jauge.TYPES_BILINEAIRES for s in S.STATS] + list(EMB),
    "jauge": [f"gain_{f}.{s}" for f in jauge.FAMILLES_GAINS for s in jauge.STATS_GAINS]
             + ["jauge_s6.sortie_ligne_moyenne", "jauge_s5.emb_composante_1"],
}


def invariante_totale(cle: str) -> bool:
    """Statistique du jeu replié invariante à S1–S7 (S7 : seulement si la statistique est invariante à l'échelle)."""
    if cle in EMB:
        return cle != "emb.rho_poids"          # le plancher est une norme : S7 le déplace
    t, s = cle.rsplit(".", 1)
    inv = jauge.INVARIANCES[t]
    return all(x is True for x in inv[:6]) and (inv[6] is True or (inv[6] == "échelle" and s in S.INVARIANTES_ECHELLE))


CLES["invariant"] = [k for k in CLES["replie"] if invariante_totale(k)]

NOMS_JEUX = {"brut": "brut", "replie": "replié", "invariant": "invariant total", "jauge": "variables de jauge"}
NOMS_TYPES2 = NOMS_TYPES | {"qk": "forme bilinéaire QK par tête", "vo": "forme bilinéaire VO par tête"}
NOMS_JAUGE = {"gain_ln1.norme": "norme du gain de LN1 (÷√d)", "gain_ln2.norme": "norme du gain de LN2 (÷√d)",
              "gain_ln_f.norme": "norme du gain de LN final (÷√d)", "gain_ln1.moyenne": "moyenne du gain de LN1",
              "gain_ln2.moyenne": "moyenne du gain de LN2", "gain_ln_f.moyenne": "moyenne du gain de LN final",
              "jauge_s6.sortie_ligne_moyenne": "norme de la ligne moyenne de la matrice de sortie (S6)",
              "jauge_s5.emb_composante_1": "composante sur 1 des lignes d'embedding (S5)"}


def nom(cle: str, jeu: str = "brut") -> str:
    if cle in NOMS_JAUGE:
        return NOMS_JAUGE[cle]
    suffixe = "" if jeu == "brut" or cle.split(".")[0] in ("qk", "vo") else " (replié)"
    if cle in NOMS_EMB:
        return NOMS_EMB[cle] + ("" if jeu == "brut" else " (lignes centrées)")
    t, s = cle.rsplit(".", 1)
    return f"{NOMS_STATS[s]}, {NOMS_TYPES2[t]}{suffixe}"


def echelle(cle: str, v: float) -> float:
    """Valeur sur l'échelle d'analyse."""
    if cle in EMB or not math.isfinite(v):
        return v
    return math.log(v) if cle.rsplit(".", 1)[1] in EN_LOG else v


def stats_embeddings(normes: np.ndarray, c_ref: np.ndarray, f_ref: np.ndarray, sigma: float, d: int) -> dict[str, float]:
    """Les quatre statistiques d'embedding de l'étape 1 (et ρ̂ référence), sur leur échelle d'analyse."""
    p = S.plancher_poids(normes)
    au = S.au_plancher(normes, p)
    fr = S.front_maturation(normes, f_ref, S.plancher_population(normes, c_ref))
    dc = S.D_par_comptage(int(au.sum()), f_ref)
    return {"emb.rho_poids": S.rho_estime(p, sigma, d), "emb.fraction_plancher": float(au.mean()),
            "emb.log10_front_ref": math.log10(fr) if fr > 0 else math.nan,
            "emb.log2_D_comptage": math.log2(dc) if math.isfinite(dc) else math.nan,
            "emb.rho_ref": S.rho_estime(S.plancher_population(normes, c_ref), sigma, d)}


class Frequences:
    def __init__(self):
        self.c_ref = np.load(RACINE / "frequences" / "comptes_ref.npy")
        self.f_ref = self.c_ref / self.c_ref.sum()


def charger_run(dossier: Path, fr: Frequences) -> dict | None:
    """Résultat, statistiques des trois jeux (échelle d'analyse) et perte d'un run terminé."""
    if not (dossier / "resultat.json").exists() or not (dossier / "stats_replie.json").exists():
        return None
    res = json.loads((dossier / "resultat.json").read_text())
    cm = json.loads((dossier / "config.json").read_text())["cfg"]["modele"]
    brut_s = json.loads((dossier / "stats.json").read_text())
    rep_s = json.loads((dossier / "stats_replie.json").read_text())
    eb = stats_embeddings(np.load(dossier / "lignes.npz")["normes_emb"], fr.c_ref, fr.f_ref, cm["sigma_init"], cm["d"])
    er = stats_embeddings(np.load(dossier / "lignes_replie.npz")["normes_emb"], fr.c_ref, fr.f_ref, cm["sigma_init"], cm["d"])
    return {"nom": dossier.name, "res": res, "valeurs": valeurs(brut_s, rep_s, eb, er), "perte": res["perte_eval"],
            "rho_poids": {"brut": eb["emb.rho_poids"], "replie": er["emb.rho_poids"]},
            "rho_ref": {"brut": eb["emb.rho_ref"], "replie": er["emb.rho_ref"]}}


def valeurs(brut_s: dict, rep_s: dict, emb_brut: dict, emb_rep: dict) -> dict[str, dict[str, float]]:
    """Valeurs des quatre jeux sur l'échelle d'analyse, à partir des scalaires bruts et repliés."""
    out = {"brut": {}, "replie": {}, "jauge": {}}
    for k in CLES["brut"]:
        out["brut"][k] = emb_brut[k] if k in EMB else echelle(k, brut_s[k])
    for k in CLES["replie"]:
        out["replie"][k] = emb_rep[k] if k in EMB else echelle(k, rep_s[k])
    for k in CLES["jauge"]:
        out["jauge"][k] = echelle(k, rep_s[k])
    out["invariant"] = {k: out["replie"][k] for k in CLES["invariant"]}
    return out


# --- estimateurs ---------------------------------------------------------------------------------------------

def courbe(y: np.ndarray, u: np.ndarray):
    """Courbe d'étalonnage de l'étape 1 (moyennes par budget, linéaire par morceaux) ; None si non monotone."""
    return G.courbe_etalonnage(y, np.round(u, 2))


def lire_courbe(c, v: float) -> float:
    return G.lire_courbe(c, v) if c is not None and math.isfinite(v) else math.nan


def regression(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, u, rcond=None)[0]


def predire_lineaire(coef: np.ndarray, x) -> float:
    return float(np.r_[1.0, np.atleast_1d(x)] @ coef)


def transfert_six_paires(niveau: np.ndarray, u: np.ndarray, X: np.ndarray, niveaux: list[str]) -> float:
    """Critère de sélection de l'étape 2 : erreur médiane |û − u| (bornée) d'une régression ajustée sur un niveau et
    appliquée à un autre, réunie sur les six paires ordonnées de niveaux."""
    err = []
    for src in niveaux:
        coef = regression(X[niveau == src], u[niveau == src])
        for dst in niveaux:
            if dst != src:
                err += [abs(G.borner(predire_lineaire(coef, X[i])) - u[i]) for i in np.where(niveau == dst)[0]]
    return float(np.median(err))


def choisir_six_paires(niveau, u, stats: dict[str, np.ndarray], niveaux: list[str]) -> tuple[list[str], list[float]]:
    """Sélection ascendante d'au plus deux statistiques (étape 1, section 5.3, point 2) avec le critère à six paires.
    La seconde n'est gardée que si elle réduit le critère d'au moins 20 %."""
    noms = list(stats)
    e1 = {n: transfert_six_paires(niveau, u, stats[n][:, None], niveaux) for n in noms}
    j1 = min(noms, key=lambda n: e1[n])
    e2 = {n: transfert_six_paires(niveau, u, np.column_stack([stats[j1], stats[n]]), niveaux) for n in noms if n != j1}
    j2 = min(e2, key=lambda n: e2[n])
    if e2[j2] <= (1.0 - G.GAIN_MIN_2E_STAT) * e1[j1]:
        return [j1, j2], [e1[j1], e2[j2]]
    return [j1], [e1[j1]]
