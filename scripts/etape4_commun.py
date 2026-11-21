"""Définitions communes de l'étape 4 (preenregistrement-etape-4.md, sections 2 à 4).

- Variables de la courbe de taux pour les trois hypothèses du front, ramenées à D·η² sur le cosinus ;
- loi du front : interpolation linéaire par morceaux de x_f en fonction de log₁₀ Q, prolongement linéaire ;
- écriture des fichiers figés : un fichier figé n'est jamais réécrit ; s'il existe, il est relu et le script s'arrête
  s'il diffère de ce qui serait écrit (revue de l'étape 3, R5).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

import etape3_commun as C
from odometre import courbe

RACINE = C.RACINE
HYPOTHESES = ("pic", "somme", "carres")
NOMS_HYP = {"pic": "η_pic²·D", "somme": "(Σηₜ)² (D·⟨η⟩²)", "carres": "tokens par pas × Σηₜ² (D·⟨η²⟩)"}


# --- fichiers figés : C.ecrire_fige (scripts/etape3_commun.py) --------------------------------------------

ecrire_fige = C.ecrire_fige


# --- courbes de taux et variables des hypothèses ------------------------------------------------------------------

def taux_de_config(optim: dict, pas: int, eta_pic: float) -> np.ndarray:
    """Courbe exacte d'un run, mêmes règles que odometre.entrainer."""
    chauffe = max(1, round(optim["frac_chauffe"] * pas))
    forme = optim.get("forme", "cosinus")
    fin = courbe.fin_palier(pas, optim["frac_palier"]) if forme == "palier" else None
    return courbe.tous_les_taux(pas, chauffe, eta_pic, forme, fin)


def variables(optim: dict, pas: int, eta_pic: float, D: float) -> dict:
    """log₁₀ Q pour chaque hypothèse. Chaque Q est ramené à D·η_pic² sur le cosinus au même nombre de pas :
    pic : η_pic²·D ; somme : D·η_pic²·(Σηₜ / Σηₜ^cos)² ; carres : D·η_pic²·Σηₜ² / Σ(ηₜ^cos)²."""
    t = taux_de_config(optim, pas, eta_pic)
    tc = taux_de_config({"frac_chauffe": optim["frac_chauffe"]}, pas, eta_pic)
    s1, s2, c1, c2 = float(t.sum()), float((t ** 2).sum()), float(tc.sum()), float((tc ** 2).sum())
    base = math.log10(D * eta_pic ** 2)
    return {"somme_taux": s1, "somme_carres": s2, "rapport_somme": s1 / c1, "rapport_carres": s2 / c2,
            "logQ": {"pic": base, "somme": base + 2 * math.log10(s1 / c1), "carres": base + math.log10(s2 / c2)}}


# --- loi du front -------------------------------------------------------------------------------------------------

def polyligne(logQ: np.ndarray, x: np.ndarray, arrondi: int = 3) -> dict:
    """Niveaux distincts de log₁₀ Q (arrondis à 10⁻³ décade), moyenne de x_f par niveau (fronts indéfinis exclus).
    Strictement décroissante, sinon `monotone` faux."""
    L = np.round(np.asarray(logQ, float), arrondi)
    ok = np.isfinite(x)
    niv = np.unique(L[ok])
    moy = np.array([float(np.mean(np.asarray(x)[ok & (L == l)])) for l in niv])
    n = [int(np.sum(ok & (L == l))) for l in niv]
    return {"niveaux": niv.tolist(), "moyennes": moy.tolist(), "n": n, "monotone": bool(np.all(np.diff(moy) < 0))}


def predire(p: dict, logQ: float) -> float:
    """x_f prédit : interpolation linéaire par morceaux, prolongement linéaire par le segment extrême."""
    L, M = np.array(p["niveaux"]), np.array(p["moyennes"])
    if not math.isfinite(logQ):
        return math.nan
    if logQ <= L[0]:
        return float(M[0] + (logQ - L[0]) * (M[1] - M[0]) / (L[1] - L[0]))
    if logQ >= L[-1]:
        return float(M[-1] + (logQ - L[-1]) * (M[-1] - M[-2]) / (L[-1] - L[-2]))
    return float(np.interp(logQ, L, M))


def inverser(p: dict, x: float) -> float:
    """log₁₀ Q̂ à partir de x_f : la même polyligne lue dans l'autre sens."""
    if not math.isfinite(x):
        return math.nan
    L, M = np.array(p["niveaux"])[::-1], np.array(p["moyennes"])[::-1]   # M croissante
    if x <= M[0]:
        return float(L[0] + (x - M[0]) * (L[1] - L[0]) / (M[1] - M[0]))
    if x >= M[-1]:
        return float(L[-1] + (x - M[-1]) * (L[-1] - L[-2]) / (M[-1] - M[-2]))
    return float(np.interp(x, M, L))


def fronts(normes_centrees: np.ndarray, f_ref: np.ndarray) -> dict:
    """x_f(s*) aux trois seuils, définitions de l'étape 3 (lignes centrées, n̂₀ par plancher_poids)."""
    s, _ = C.etat(normes_centrees)
    cc, mm, _ = C.courbe(s, f_ref)
    return {str(t): C.front(cc, mm, t) for t in C.SEUILS_FORME}


def lire_plan() -> dict:
    return yaml.safe_load((RACINE / "configs/plan_etape4.yaml").read_text())
