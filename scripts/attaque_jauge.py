"""Attaque à coût nul (étape 2, partie A.3) : reparamétrisations exactes appliquées aux modèles de la grille.

Usage : uv run python scripts/attaque_jauge.py [--n_eval 512] [--noms b01_g0,...] [--refaire]
Pour chaque modèle de la grille de l'étape 1 et chaque attaque :
    repli       gains repliés : γ = 1, lecteurs · diag(γ)            (S2, exacte)
    gains_x2    γ × 2, lecteurs ÷ 2                                  (S2, exacte)
    gains_x0.5  γ × 0,5, lecteurs × 2                                (S2, exacte)
    residuel_x2 tout ce qui écrit dans le flux résiduel × 2           (S7, exacte à ε de LayerNorm près ; exploratoire)
mesure la perte sur les n_eval premières fenêtres du jeu d'évaluation (MPS, comme à l'entraînement), son écart
fenêtre par fenêtre à eval.npy (perte enregistrée à la fin de l'entraînement, mêmes fenêtres), et recalcule les
statistiques brutes (src/odometre/stats.py) et repliées (scripts/jauge.py). Aucun ajustement des poids.
Sortie : runs/<nom>/attaque_jauge.json (statistiques primaires seulement, pas les valeurs par couche).
Durée : environ 4 s de MPS par évaluation de 512 fenêtres et 5 s de CPU par jeu de statistiques.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

import jauge
from odometre import stats as S
from odometre.donnees import Fenetres
from odometre.entrainer import evaluer
from odometre.modele import ConfigModele, Decodeur
from sante_etape1 import cellules

RACINE = Path(__file__).resolve().parent.parent
ATTAQUES = {"repli": lambda e, c: jauge.replier_gains(e, c), "gains_x2": lambda e, c: jauge.multiplier_gains(e, 2.0, c),
            "gains_x0.5": lambda e, c: jauge.multiplier_gains(e, 0.5, c), "residuel_x2": lambda e, c: jauge.echelle_residuelle(e, 2.0, c)}


def stats_embeddings(normes: np.ndarray, c_ref: np.ndarray, f_ref: np.ndarray, sigma: float, d: int) -> dict[str, float]:
    """Les quatre statistiques d'embedding de l'étape 1, sur leur échelle d'analyse."""
    p = S.plancher_poids(normes)
    au = S.au_plancher(normes, p)
    fr = S.front_maturation(normes, f_ref, S.plancher_population(normes, c_ref))
    dc = S.D_par_comptage(int(au.sum()), f_ref)
    return {"emb.rho_poids": S.rho_estime(p, sigma, d), "emb.fraction_plancher": float(au.mean()),
            "emb.log10_front_ref": math.log10(fr) if fr > 0 else math.nan,
            "emb.log2_D_comptage": math.log2(dc) if math.isfinite(dc) else math.nan,
            "emb.rho_ref": S.rho_estime(S.plancher_population(normes, c_ref), sigma, d)}


def primaires(scal: dict) -> dict:
    return {k: v for k, v in scal.items() if ".c" not in k}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="configs/plan_etape1.yaml")
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--noms", default=None)
    ap.add_argument("--refaire", action="store_true")
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / a.plan).read_text())
    cel = cellules(plan)
    noms = a.noms.split(",") if a.noms else sorted({cel[(n, b, k)] for n in ("r025", "r1", "r4") for b in (1, 2, 4, 8, 16) for k in (0, 1, 2)})
    c_ref = np.load(RACINE / "frequences" / "comptes_ref.npy")
    f_ref = c_ref / c_ref.sum()
    app = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    for nom in noms:
        d = RACINE / "runs" / nom
        f_out = d / "attaque_jauge.json"
        if f_out.exists() and not a.refaire:
            continue
        cfg = json.loads((d / "config.json").read_text())["cfg"]
        cm = cfg["modele"]
        fen = Fenetres(RACINE / cfg["donnees"]["eval"], cm["ctx"])
        ref = np.load(d / "eval.npy")[:a.n_eval]
        etat = torch.load(d / "poids_final.pt", map_location="cpu", weights_only=True)
        out = {"n_eval": a.n_eval, "appareil": str(app), "perte_eval_npy": float(ref.mean()), "attaques": {}}
        for nom_att, f in [("aucune", lambda e, c: e)] + list(ATTAQUES.items()):
            e = f(etat, cm["couches"])
            m = Decodeur(ConfigModele(**cm))
            m.load_state_dict(e)
            m.to(app)
            p = evaluer(m, fen, a.n_eval, cfg["divers"].get("lot_eval", 16), app)
            scal, tabs = S.extraire({k: v.float() for k, v in e.items()}, cm["d"], cm["couches"])
            rep, normes_c = jauge.extraire_replie(e, cm["d"], cm["couches"], cm["tetes"])
            brut = primaires(scal) | stats_embeddings(tabs["normes_emb"], c_ref, f_ref, cm["sigma_init"], cm["d"])
            replie = primaires(rep) | stats_embeddings(normes_c, c_ref, f_ref, cm["sigma_init"], cm["d"])
            out["attaques"][nom_att] = {"perte": float(p.mean()), "ecart_moyen": float(p.mean() - ref.mean()),
                                        "ecart_max_fenetre": float(np.max(np.abs(p - ref))), "brut": brut, "replie": replie}
            print(f"{nom} {nom_att:12s} perte {p.mean():.6f} écart max {np.max(np.abs(p - ref)):.2e}", flush=True)
        f_out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
