"""Écrit configs/plan_etape2.yaml : trois recettes hors de la famille de l'étape 1 (preenregistrement-etape-2.md, section 3).

Usage : uv run python scripts/generer_plan_etape2.py
    A  η_pic = 2·10⁻³, ρ = 2,0005 (ρ journalisé de b08, λ = 0,25), gains avec weight decay   configs/etape0.yaml
    B  η_pic = 1·10⁻³, mêmes λ que A (donc ρ moitié de celui de A), gains avec weight decay    configs/etape0.yaml
    C  η_pic = 2·10⁻³, λ du niveau r1 de l'étape 1 (ρ = 1,0005), gains SANS weight decay        configs/etape2_sans_wd_gains.yaml
λ = ρ_cible / Σηₜ, Σηₜ sommé sur la courbe exacte du budget, comme scripts/generer_plan_etape1.py.
Graines jamais utilisées : 1000 × échelle + budget, échelles 3 et 4 (et 5 pour A seulement, si le temps le permet).
À budget et échelle égaux, A, B et C partagent initialisation et ordre des données.
"""
import json
from pathlib import Path

import yaml

from odometre import courbe

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = (1, 2, 4, 8, 16)
CONFIG = {"A": "configs/etape0.yaml", "B": "configs/etape0.yaml", "C": "configs/etape2_sans_wd_gains.yaml"}
ETA = {"A": 2e-3, "B": 1e-3, "C": 2e-3}


def main() -> None:
    cfg = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())
    unite, frac = cfg["budget"]["pas_unite"], cfg["optim"]["frac_chauffe"]

    def somme_taux(b: int, eta: float) -> float:
        pas = unite * b
        return float(courbe.tous_les_taux(pas, max(1, round(frac * pas)), eta).sum())

    def rho_journalise(nom: str) -> float:
        return json.loads((RACINE / "runs" / nom / "resultat.json").read_text())["rho"]

    rho_A = rho_journalise("b08_g0")                     # ρ = 2,0005 : λ = 0,25 au budget 8×
    rho_C = rho_journalise("b04_g0")                     # ρ = 1,0005 : niveau r1 de l'étape 1
    assert {rho_journalise(f"b08_g{k}") for k in (0, 1, 2)} == {rho_A} and {rho_journalise(f"b04_g{k}") for k in (0, 1, 2)} == {rho_C}
    lam = {"A": {b: rho_A / somme_taux(b, ETA["A"]) for b in BUDGETS}, "C": {b: rho_C / somme_taux(b, ETA["C"]) for b in BUDGETS}}
    lam["B"] = dict(lam["A"])
    rho = {r: {b: lam[r][b] * somme_taux(b, ETA[r]) for b in BUDGETS} for r in "ABC"}
    # contrôle : les λ de C sont ceux du niveau r1 de l'étape 1
    p1 = yaml.safe_load((RACINE / "configs/plan_etape1.yaml").read_text())
    for r in p1["runs"]:
        if r["niveau"] == "r1":
            assert abs(r["lam"] / lam["C"][r["facteur"]] - 1) < 1e-15

    L = ["# Plan de l'étape 2 : recettes A, B, C, 5 budgets, graines nouvelles. Produit par scripts/generer_plan_etape2.py ; ne pas modifier à la main.",
         "config: configs/etape0.yaml   # recette par défaut ; chaque run donne la sienne",
         "racine: runs", "limite_h: 40",
         "niveaux:   # une « recette » par entrée, pour scripts/sante_etape1.py"]
    for r in "ABC":
        L.append(f"  {r}: {{rho: {rho[r][1]!r}, eta_pic: {ETA[r]!r}, config: {CONFIG[r]}}}")
    L.append("rho_par_budget:")
    for r in "ABC":
        L.append(f"  {r}: {{" + ", ".join(f"{b}: {rho[r][b]!r}" for b in BUDGETS) + "}")
    L += ["existants: []", "runs:"]
    # ordre : échelle 3, puis 4, puis 5 (A seul) ; dans une échelle, budgets croissants, A, B, C à chaque budget
    for k, recettes in ((3, "ABC"), (4, "ABC"), (5, "A")):
        for b in BUDGETS:
            for r in recettes:
                L.append(f"  - {{nom: {r}_b{b:02d}_g{k}, groupe: e{k}, niveau: {r}, facteur: {b}, graine: {1000 * k + b}, "
                         f"lam: {lam[r][b]!r}, eta: {ETA[r]!r}, config: {CONFIG[r]}}}")
    (RACINE / "configs/plan_etape2.yaml").write_text("\n".join(L) + "\n")
    plan = yaml.safe_load((RACINE / "configs/plan_etape2.yaml").read_text())
    for k in (3, 4, 5):
        rr = [r for r in plan["runs"] if r["groupe"] == f"e{k}"]
        print(f"échelle {k} : {len(rr)} runs, {sum(r['facteur'] for r in rr)} unités")
    graines_anciennes = {1000 * k + b for k in (0, 1, 2) for b in BUDGETS} | {902}
    assert not graines_anciennes & {r["graine"] for r in plan["runs"]}


if __name__ == "__main__":
    main()
