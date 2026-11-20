"""Écrit configs/plan_etape3.yaml : trois recettes d'embeddings (preenregistrement-etape-3.md, section 5).

Usage : uv run python scripts/generer_plan_etape3.py
    E  η_pic = 2·10⁻³, embeddings d'entrée non liés SANS weight decay          configs/etape3_sans_wd_emb.yaml
    F  η_pic = 1·10⁻³, même recette que E : seul η change                       configs/etape3_sans_wd_emb.yaml
    G  η_pic = 2·10⁻³, embeddings liés, weight decay sur la matrice partagée    configs/etape3_lies.yaml
λ du niveau r1 de l'étape 1 (ρ = 1,0005 à η_pic = 2·10⁻³), identique pour E, F et G à budget égal (comme la recette C).
Gains de LayerNorm avec weight decay. Graines jamais utilisées : 1000 × échelle + budget, échelles 6 et 7
(6001 à 6016, 7001 à 7016 ; les graines 5001 à 5016 ont servi à la recette A de l'étape 2).
À budget et échelle égaux, E, F et G partagent l'ordre des données ; E et F partagent toute l'initialisation ;
G partage celle des embeddings, des positions et des blocs (la matrice de sortie de E et F est tirée en dernier).
"""
from pathlib import Path

import yaml

from odometre import courbe

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = (1, 2, 4, 8, 16)
CONFIG = {"E": "configs/etape3_sans_wd_emb.yaml", "F": "configs/etape3_sans_wd_emb.yaml", "G": "configs/etape3_lies.yaml"}
ETA = {"E": 2e-3, "F": 1e-3, "G": 2e-3}
ECHELLES = (6, 7)


def main() -> None:
    cfg = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())
    unite, frac = cfg["budget"]["pas_unite"], cfg["optim"]["frac_chauffe"]

    def somme_taux(b: int, eta: float) -> float:
        pas = unite * b
        return float(courbe.tous_les_taux(pas, max(1, round(frac * pas)), eta).sum())

    p1 = yaml.safe_load((RACINE / "configs/plan_etape1.yaml").read_text())
    lam_r1 = {r["facteur"]: r["lam"] for r in p1["runs"] if r["niveau"] == "r1"}
    p2 = yaml.safe_load((RACINE / "configs/plan_etape2.yaml").read_text())
    lam_C = {r["facteur"]: r["lam"] for r in p2["runs"] if r["niveau"] == "C"}
    lam = {}
    for b in BUDGETS:   # niveau r1 : λ exact de l'étape 1 quand la cellule existe, sinon celui de la recette C (même règle)
        lam[b] = lam_r1.get(b, lam_C[b])
        assert abs(lam[b] / lam_C[b] - 1) < 1e-15
    rho = {R: {b: lam[b] * somme_taux(b, ETA[R]) for b in BUDGETS} for R in "EFG"}

    L = ["# Plan de l'étape 3 : recettes E, F, G, 5 budgets, graines nouvelles. Produit par scripts/generer_plan_etape3.py ; ne pas modifier à la main.",
         "config: configs/etape3_sans_wd_emb.yaml   # recette par défaut ; chaque run donne la sienne",
         "racine: runs", "limite_h: 40",
         "niveaux:   # une « recette » par entrée, pour scripts/sante_etape1.py"]
    for R in "EFG":
        L.append(f"  {R}: {{rho: {rho[R][1]!r}, eta_pic: {ETA[R]!r}, config: {CONFIG[R]}}}")
    L.append("rho_par_budget:   # ρ = λ·Σηₜ des paramètres avec weight decay (sans les embeddings pour E et F)")
    for R in "EFG":
        L.append(f"  {R}: {{" + ", ".join(f"{b}: {rho[R][b]!r}" for b in BUDGETS) + "}")
    L += ["existants: []", "runs:"]
    for k in ECHELLES:   # échelle 6 puis 7 ; budgets croissants ; E, F, G à chaque budget
        for b in BUDGETS:
            for R in "EFG":
                L.append(f"  - {{nom: {R}_b{b:02d}_g{k}, groupe: e{k}, niveau: {R}, facteur: {b}, graine: {1000 * k + b}, "
                         f"lam: {lam[b]!r}, eta: {ETA[R]!r}, config: {CONFIG[R]}}}")
    (RACINE / "configs/plan_etape3.yaml").write_text("\n".join(L) + "\n")
    plan = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    for k in ECHELLES:
        rr = [r for r in plan["runs"] if r["groupe"] == f"e{k}"]
        print(f"échelle {k} : {len(rr)} runs, {sum(r['facteur'] for r in rr)} unités")
    anciennes = {r["graine"] for r in p1["runs"]} | {r["graine"] for r in p2["runs"]} | {1000 * k + b for k in (0, 1, 2) for b in BUDGETS} | {902}
    assert not anciennes & {r["graine"] for r in plan["runs"]}, "graine déjà utilisée"
    print("λ :", {b: lam[b] for b in BUDGETS})
    print("ρ :", {R: rho[R][1] for R in "EFG"})


if __name__ == "__main__":
    main()
