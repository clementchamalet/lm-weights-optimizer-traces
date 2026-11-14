"""Courbe de taux d'apprentissage : échauffement linéaire puis cosinus jusqu'à zéro."""
from __future__ import annotations

import math

import numpy as np


def taux(t: int, pas: int, chauffe: int, eta_pic: float) -> float:
    """Taux appliqué au pas t (0 ≤ t < pas). Le cosinus atteindrait zéro au pas `pas`."""
    if t < chauffe:
        return eta_pic * (t + 1) / chauffe
    p = (t - chauffe) / (pas - chauffe)
    return eta_pic * 0.5 * (1.0 + math.cos(math.pi * p))


def tous_les_taux(pas: int, chauffe: int, eta_pic: float) -> np.ndarray:
    return np.array([taux(t, pas, chauffe, eta_pic) for t in range(pas)], dtype=np.float64)


def rho(taux_par_pas: np.ndarray, lam: float) -> float:
    """Profondeur d'oubli ρ = λ·Σηₜ."""
    return float(lam * np.sum(taux_par_pas, dtype=np.float64))


def log_produit(taux_par_pas: np.ndarray, lam: float) -> float:
    """ln Π(1 − ηₜ·λ) : facteur exact appliqué à un paramètre sans gradient."""
    return float(np.sum(np.log1p(-np.asarray(taux_par_pas, dtype=np.float64) * lam)))
