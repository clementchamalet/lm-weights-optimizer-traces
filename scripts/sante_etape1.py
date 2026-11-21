"""Critères de santé des niveaux de ρ (preenregistrement-etape-1.md, section 3).

Usage : uv run python scripts/sante_etape1.py [--echelles 0] [--plan configs/plan_etape1.yaml]
Lit runs/<nom>/resultat.json et frequences/comptes_eval.npy. N'écrit rien.
--echelles : numéros d'échelle à prendre en compte (défaut : toutes celles dont le niveau est complet).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = (1, 2, 4, 8, 16)


def cellules(plan: dict) -> dict:
    """(niveau, budget, échelle) -> nom du run, cellules existantes de l'étape 0 comprises."""
    out = {}
    for e in plan["existants"]:
        out[(e["niveau"], e["facteur"], e["echelle"])] = e["nom"]
    for r in plan["runs"]:
        out[(r["niveau"], r["facteur"], (r["graine"] - r["facteur"]) // 1000)] = r["nom"]
    return out


def sante(plan: dict, racine: Path, entropie: float, echelles: list[int] | None = None) -> dict:
    cel = cellules(plan)
    res = {}
    for niveau in plan["niveaux"]:
        pertes, echec = {}, []
        for (n, b, k), nom in cel.items():
            if n != niveau or (echelles is not None and k not in echelles):
                continue
            if (racine / nom / "ECHEC").exists():
                echec.append(nom)
            f = racine / nom / "resultat.json"
            if f.exists():
                pertes[(b, k)] = json.loads(f.read_text())["perte_eval"]
        budgets = tuple(plan["niveaux"][niveau].get("budgets", BUDGETS))   # étape 4 : H n'a que 1× à 8×
        ks = sorted({k for (_, k) in pertes})
        complets = [k for k in ks if all((b, k) in pertes for b in budgets)]
        d = {"echelles_completes": complets, "runs_en_echec": echec, "n_runs": len(pertes),
             "pertes": {f"{b}x_g{k}": v for (b, k), v in sorted(pertes.items())}}
        if complets:
            M = np.array([[pertes[(b, k)] for k in complets] for b in budgets])
            moy = M.mean(axis=1)
            ecarts = np.abs(np.diff(moy))
            sd = M.std(axis=1, ddof=1) if len(complets) > 1 else np.full(len(budgets), math.nan)
            d.update({
                "moyennes": moy.tolist(), "ecarts_types": sd.tolist(),
                "S1_sous_entropie_unigramme": bool((M < entropie).all()), "perte_max": float(M.max()),
                "S2_decroissance_stricte": bool(np.all(np.diff(moy) < 0)),
                "S3_bruit_sous_ecart": (bool(np.nanmax(sd) < ecarts.min()) if len(complets) > 1 else None),
                "plus_petit_ecart": float(ecarts.min()), "ecart_type_max": float(np.nanmax(sd)) if len(complets) > 1 else None,
            })
        d["S4_aucune_perte_non_finie"] = not echec
        crit = [d.get("S1_sous_entropie_unigramme"), d.get("S2_decroissance_stricte"), d.get("S3_bruit_sous_ecart"), d["S4_aucune_perte_non_finie"]]
        d["sain"] = None if not complets else bool(all(c for c in crit if c is not None))
        res[niveau] = d
    return res


def entropie_unigramme(racine_freq: Path) -> float:
    c = np.load(racine_freq / "comptes_eval.npy")
    p = c / c.sum()
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="configs/plan_etape1.yaml")
    ap.add_argument("--echelles", default=None)
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / a.plan).read_text())
    ent = entropie_unigramme(RACINE / "frequences")
    ech = [int(x) for x in a.echelles.split(",")] if a.echelles else None
    res = sante(plan, RACINE / plan["racine"], ent, ech)
    print(f"entropie unigramme du jeu d'évaluation : {ent:.4f} nats")
    for niveau, d in res.items():
        print(f"\n== niveau {niveau} (ρ = {plan['niveaux'][niveau]['rho']:.4f}) : {d['n_runs']} runs, échelles complètes {d['echelles_completes']}")
        print("   pertes :", ", ".join(f"{k} {v:.4f}" for k, v in d["pertes"].items()))
        if d["echelles_completes"]:
            print("   moyennes par budget :", ", ".join(f"{x:.4f}" for x in d["moyennes"]))
            print(f"   S1 sous l'entropie unigramme : {d['S1_sous_entropie_unigramme']} (perte max {d['perte_max']:.4f})")
            print(f"   S2 décroissance stricte : {d['S2_decroissance_stricte']}")
            print(f"   S3 bruit de graine sous le plus petit écart : {d['S3_bruit_sous_ecart']} (écart-type max {d['ecart_type_max']}, plus petit écart {d['plus_petit_ecart']:.4f})")
        print(f"   S4 aucune perte non finie : {d['S4_aucune_perte_non_finie']}   =>  sain : {d['sain']}")


if __name__ == "__main__":
    main()
