"""Le test de forme détecte-t-il un weight decay couplé ? Simulation exacte des lignes de remplissage.

Une ligne de remplissage ne reçoit aucun gradient des données. Adam et AdamW agissant coordonnée par coordonnée, son
évolution ne dépend que de son propre état : on peut donc la simuler seule, avec l'optimiseur de PyTorch lui-même, sur
toute la longueur du planning documenté, sans entraîner le modèle.
  - découplé : torch.optim.AdamW(weight_decay=λ), gradient nul → w ← (1 − ηₜλ)·w, changement d'échelle pur ;
  - couplé   : torch.optim.Adam(weight_decay=λ), gradient nul + λw, normalisé par Adam → pas d'environ ηₜ par coordonnée.
Recettes : StableLM-3B-4E1T (27 lignes de 2560, σ = 0,02, cosinus de gpt-neox après #1011, β = (0,9 ; 0,95), ε = 1e-6,
configs/stablelm-3b-4e1t.yml) et Phi-1.5 (905 lignes de 2048, σ = 0,02, taux constant 2e-4, 35 763 pas, β = (0,9 ; 0,98),
ε = 1e-7, arXiv:2309.05463 §2.3). Mêmes statistiques que sur les poids publiés (plancher_familles.stats_forme).

Usage : uv run python scripts/decroissance_couplee.py   (CPU, quelques minutes) → rapports/decroissance-couplee.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE / "scripts")]
from plancher_familles import stats_forme  # noqa: E402

SORTIE = RACINE / "rapports" / "decroissance-couplee.json"


def taux_stablelm() -> np.ndarray:
    M, m, T, W = 3.2e-4, 1.28e-5, 955000, 4775
    n = np.arange(T, dtype=np.float64)
    d = m + (M - m) * (1 + np.cos(np.pi * (n - W) / (T - W))) / 2
    return np.where(n <= W, M * n / W, d)


RECETTES = {
    "stabilityai/stablelm-3b-4e1t": {"n": 27, "d": 2560, "sigma": 0.02, "lam": 0.1, "betas": (0.9, 0.95), "eps": 1e-6, "taux": taux_stablelm},
    "microsoft/phi-1_5": {"n": 905, "d": 2048, "sigma": 0.02, "lam": 0.1, "betas": (0.9, 0.98), "eps": 1e-7,
                          "taux": lambda: np.full(round(150e9 / (2048 * 2048)), 2e-4)},
}


def simuler(r: dict, couple: bool, graine: int = 0) -> dict:
    torch.manual_seed(graine)
    w0 = torch.randn(r["n"], r["d"], dtype=torch.float32) * r["sigma"]
    p = torch.nn.Parameter(w0.clone())
    opt = (torch.optim.Adam if couple else torch.optim.AdamW)([p], lr=0.0, betas=r["betas"], eps=r["eps"], weight_decay=r["lam"])
    taux = r["taux"]()
    zero = torch.zeros_like(p)
    t0 = time.time()
    for eta in taux:
        opt.param_groups[0]["lr"] = float(eta)
        p.grad = zero.clone()
        opt.step()
    w = p.detach().numpy().astype(np.float64)
    st = stats_forme(w)
    n0 = r["sigma"] * math.sqrt(r["d"])
    rho_doc = r["lam"] * float(taux.sum())
    rho_hat = math.log(n0 / st["mediane"])
    chi = st["dispersion_chi_95"]
    return {"couple": couple, "pas": int(len(taux)), "rho_doc": rho_doc, "rho_hat": rho_hat, "ecart_rel": (rho_hat - rho_doc) / rho_doc,
            "kurtosis_z": st["kurtosis_exces"] / st["kurtosis_se"], "dispersion_dans_chi_95": chi[0] <= st["dispersion"] <= chi[1],
            "dispersion_sur_chi": st["dispersion"] / ((chi[0] + chi[1]) / 2),
            "cos_min_a_w0": float(torch.nn.functional.cosine_similarity(torch.tensor(w), w0.double(), dim=1).min()),
            "forme": st, "duree_s": time.time() - t0}


def main() -> None:
    torch.set_num_threads(1)
    out = {}
    for nom, r in RECETTES.items():
        out[nom] = {}
        for couple in (False, True):
            res = simuler(r, couple)
            out[nom]["couple" if couple else "decouple"] = res
            print(nom, "couplé" if couple else "découplé", {k: res[k] for k in ("rho_doc", "rho_hat", "kurtosis_z", "dispersion_dans_chi_95",
                                                                                   "dispersion_sur_chi", "cos_min_a_w0", "duree_s")}, flush=True)
    SORTIE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
