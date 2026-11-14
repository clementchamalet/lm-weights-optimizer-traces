"""Calcule les statistiques des poids finaux d'un ou de tous les runs d'un dossier.

Usage : uv run python scripts/extraire_stats.py --racine runs [--nom b01_g0] [--refaire]
Sorties par run : stats.json (scalaires), lignes.npz (normes des lignes d'embedding d'entrée et de sortie).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from odometre import stats

RACINE = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default="runs")
    ap.add_argument("--nom", default=None)
    ap.add_argument("--refaire", action="store_true")
    a = ap.parse_args()
    dossiers = [RACINE / a.racine / a.nom] if a.nom else sorted(p.parent for p in (RACINE / a.racine).glob("*/poids_final.pt"))
    for d in dossiers:
        if (d / "stats.json").exists() and not a.refaire:
            continue
        cm = json.loads((d / "config.json").read_text())["cfg"]["modele"]
        etat = torch.load(d / "poids_final.pt", map_location="cpu")
        scal, tabs = stats.extraire(etat, cm["d"], cm["couches"])
        (d / "stats.json").write_text(json.dumps(scal, indent=1))
        np.savez_compressed(d / "lignes.npz", **tabs)
        print(d.name, len(scal), "scalaires", flush=True)


if __name__ == "__main__":
    main()
