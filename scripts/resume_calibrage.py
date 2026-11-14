"""Résume les pilotes de calibrage dans calibrage/resume.md.

Usage : uv run python scripts/resume_calibrage.py
"""
import json
import math
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
CAL = RACINE / "calibrage"


def main() -> None:
    L = ["# Calibrage : pilotes\n", "Produit par `uv run python scripts/resume_calibrage.py`. Ne pas modifier à la main.\n",
         "| Pilote | η_pic | λ | Pas | ρ | Perte d'éval. (nats) | ± err. type | Perte d'entraînement (100 derniers pas) | Débit (tok/s) | Durée (min) | Écart au produit Π(1−ηλ) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for d in sorted(CAL.glob("pilote_*")):
        r = json.loads((d / "resultat.json").read_text())
        res[d.name] = r
        n = np.load(d / "lignes.npz")["normes_emb"]
        j = np.load(d / "expositions.npz")["entree"] == 0
        ecart = float(np.median(n[j] / np.load(d / "normes_init.npy")[j]) / math.exp(r["log_produit"]) - 1)
        L.append(f"| {d.name} | {r['eta_pic']:g} | {r['lam']:g} | {r['pas']} | {r['rho']:.4f} | {r['perte_eval']:.4f} | {r['perte_eval_erreur_type']:.4f} | "
                 f"{r['perte_train_finale']:.4f} | {r['tokens_par_s']:.0f} | {r['duree_s'] / 60:.1f} | {ecart:.1e} |")
    noms = sorted(res)
    if len(noms) == 2:
        a, b = (np.load(CAL / n / "eval.npy") for n in noms)
        diff = a - b
        L.append(f"\nDifférence appariée de perte d'évaluation, {noms[0]} − {noms[1]}, sur les mêmes {len(diff)} fenêtres : "
                 f"{diff.mean():+.4f} ± {diff.std(ddof=1) / math.sqrt(len(diff)):.4f} nats (erreur type).")
        meilleur = min(noms, key=lambda n: res[n]["perte_eval"])
        L.append(f"\nRègle du préenregistrement (section 8, point 3) : on garde la perte la plus basse, soit **{meilleur}**.")
    d_moy = sum(r["tokens_D"] for r in res.values()) / sum(r["duree_s"] for r in res.values())
    L.append(f"\nDébit moyen sur les pilotes : {d_moy:.0f} tokens/s. À ce débit, 110 unités de 4 096 000 tokens demandent {110 * 4096000 / d_moy / 3600:.1f} h.")
    nd = CAL / "non_determinisme_mps_test.json"
    if nd.exists():
        m = json.loads(nd.read_text())
        L.append(f"\nNon-déterminisme MPS sur le mini-modèle des tests ({m['pas']} pas, `tests/test_apprentissage.py`) : écart relatif de norme entre deux "
                 f"lancements à graine égale {m['meme_graine']['ecart_relatif_norme']:.1e}, contre {m['graines_differentes']['ecart_relatif_norme']:.2f} entre deux graines.")
    (CAL / "resume.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
