"""Courbe de taux d'apprentissage : échauffement linéaire, puis cosinus jusqu'à zéro (défaut) ou palier puis chute.

Formes (clé de recette `optim.forme`, `cosinus` si absente) :
- `cosinus` : η_pic·(1 + cos(π·p))/2, p = (t − chauffe)/(pas − chauffe). Code identique à celui du commit 7d38e3f.
- `palier` : η_pic jusqu'au pas `fin_palier` exclu, puis décroissance linéaire η_pic·(pas − t)/(pas − fin_palier),
  qui atteindrait zéro au pas `pas` (étape 4, `deviations.md`, E43).
"""
from __future__ import annotations

import math

import numpy as np

FORMES = ("cosinus", "palier")


def fin_palier(pas: int, frac_palier: float) -> int:
    """Premier pas de la chute pour la forme `palier`."""
    return int(round(frac_palier * pas))


def taux(t: int, pas: int, chauffe: int, eta_pic: float, forme: str = "cosinus", fin: int | None = None) -> float:
    """Taux appliqué au pas t (0 ≤ t < pas). Le cosinus et la chute linéaire atteindraient zéro au pas `pas`."""
    if t < chauffe:
        return eta_pic * (t + 1) / chauffe
    if forme == "cosinus":
        p = (t - chauffe) / (pas - chauffe)
        return eta_pic * 0.5 * (1.0 + math.cos(math.pi * p))
    if forme == "palier":
        if fin is None or not chauffe <= fin < pas:
            raise ValueError(f"fin de palier invalide : {fin} (chauffe {chauffe}, pas {pas})")
        if t < fin:
            return eta_pic
        return eta_pic * (pas - t) / (pas - fin)
    raise ValueError(f"forme de courbe inconnue : {forme}")


def tous_les_taux(pas: int, chauffe: int, eta_pic: float, forme: str = "cosinus", fin: int | None = None) -> np.ndarray:
    return np.array([taux(t, pas, chauffe, eta_pic, forme, fin) for t in range(pas)], dtype=np.float64)


def somme_palier(pas: int, chauffe: int, eta_pic: float, fin: int) -> float:
    """Forme fermée de Σηₜ pour la forme `palier` : échauffement (c+1)/2, palier fin − c, chute (L+1)/2, L = pas − fin."""
    return eta_pic * ((chauffe + 1) / 2 + (fin - chauffe) + (pas - fin + 1) / 2)


def rho(taux_par_pas: np.ndarray, lam: float) -> float:
    """Profondeur d'oubli ρ = λ·Σηₜ."""
    return float(lam * np.sum(taux_par_pas, dtype=np.float64))


def log_produit(taux_par_pas: np.ndarray, lam: float) -> float:
    """ln Π(1 − ηₜ·λ) : facteur exact appliqué à un paramètre sans gradient."""
    return float(np.sum(np.log1p(-np.asarray(taux_par_pas, dtype=np.float64) * lam)))
