"""Écrit configs/plan_etape1.yaml : la grille budget × ρ de l'étape 1 (preenregistrement-etape-1.md, section 2).

Usage : uv run python scripts/generer_plan_etape1.py
Le λ de chaque cellule est calculé pour que ρ = λ·Σηₜ égale le ρ journalisé de la cellule de l'étape 0
du même niveau (λ = 0,25) : λ = ρ_cible / Σηₜ, avec Σηₜ sommé sur la courbe exacte du budget.
"""
import json
from pathlib import Path

import yaml

from odometre import courbe

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = (1, 2, 4, 8, 16)
ECHELLES = (0, 1, 2)
# niveau -> budget de la cellule de l'étape 0 (λ = 0,25) qui fixe le ρ cible
NIVEAUX = {"r025": 1, "r1": 4, "r4": 16}
REPLI = {"r2": 8}
# ordre de lancement à l'intérieur d'une échelle (préenregistrement, section 2.4)
ORDRE = {"a": [("r4", 1), ("r1", 1)],
         "b": [("r4", 2), ("r4", 4), ("r4", 8)],
         "c": [("r1", 2), ("r025", 2), ("r025", 4), ("r1", 8), ("r025", 8), ("r1", 16), ("r025", 16)]}


def main() -> None:
    cfg = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())
    eta, unite, frac = cfg["optim"]["eta_pic"], cfg["budget"]["pas_unite"], cfg["optim"]["frac_chauffe"]

    def somme_taux(b: int) -> float:
        pas = unite * b
        return float(courbe.tous_les_taux(pas, max(1, round(frac * pas)), eta).sum())

    def rho_cible(b_ref: int) -> float:
        rhos = {json.loads((RACINE / "runs" / f"b{b_ref:02d}_g{k}" / "resultat.json").read_text())["rho"] for k in ECHELLES}
        assert len(rhos) == 1, rhos
        return rhos.pop()

    cibles = {n: rho_cible(b) for n, b in {**NIVEAUX, **REPLI}.items()}

    def ligne(niveau: str, b: int, k: int, groupe: str) -> str:
        lam = cibles[niveau] / somme_taux(b)
        assert abs(lam * somme_taux(b) / cibles[niveau] - 1) < 1e-15
        return (f"  - {{nom: {niveau}_b{b:02d}_g{k}, groupe: {groupe}, niveau: {niveau}, facteur: {b}, "
                f"graine: {1000 * k + b}, lam: {lam!r}}}")

    L = ["# Plan de l'étape 1 : grille 5 budgets × 3 niveaux de ρ. Produit par scripts/generer_plan_etape1.py ; ne pas modifier à la main.",
         "# Graine = 1000 × numéro d'échelle + facteur de budget, comme à l'étape 0 : une cellule partage",
         "# l'initialisation et l'ordre des données du modèle de l'étape 0 de même budget et de même échelle.",
         "config: configs/etape0.yaml", "racine: runs", "limite_h: 40",
         "niveaux:   # ρ cible = ρ journalisé de la cellule de l'étape 0 du niveau"]
    for n in list(NIVEAUX) + list(REPLI):
        L.append(f"  {n}: {{rho: {cibles[n]!r}, budget_existant: {({**NIVEAUX, **REPLI})[n]}, repli: {'true' if n in REPLI else 'false'}}}")
    L.append("existants:   # cellules de la grille déjà entraînées à l'étape 0 (λ = 0,25), réutilisées telles quelles")
    for n, b in {**NIVEAUX, **REPLI}.items():
        for k in ECHELLES:
            L.append(f"  - {{nom: b{b:02d}_g{k}, niveau: {n}, facteur: {b}, echelle: {k}}}")
    L.append("hors_grille:   # modèles de l'étape 0 hors de la grille (ρ = 0,5 et 2) ; b08 entre dans la grille si le repli est déclenché")
    for b in (2, 8):
        for k in ECHELLES:
            L.append(f"  - {{nom: b{b:02d}_g{k}, facteur: {b}, echelle: {k}}}")
    L.append("exploratoire:   # extrapolation hors de la plage de ρ et de λ de la grille")
    L.append("  - {nom: b16_g0_lam_faible, facteur: 16, echelle: 0}")
    L.append("runs:")
    for k in ECHELLES:
        for sous in "abc":
            for niveau, b in ORDRE[sous]:
                L.append(ligne(niveau, b, k, f"e{k}{sous}"))
    L.append("  # Repli (préenregistrement, section 3) : lancé seulement si le niveau r4 échoue aux critères de santé.")
    for k in ECHELLES:
        for b in (1, 2, 4, 16):
            L.append(ligne("r2", b, k, f"repli{k}"))
    (RACINE / "configs/plan_etape1.yaml").write_text("\n".join(L) + "\n")
    plan = yaml.safe_load((RACINE / "configs/plan_etape1.yaml").read_text())
    princ = [r for r in plan["runs"] if not r["groupe"].startswith("repli")]
    print(len(princ), "runs principaux,", sum(r["facteur"] for r in princ), "unités ;",
          len(plan["runs"]) - len(princ), "runs de repli,", sum(r["facteur"] for r in plan["runs"]) - sum(r["facteur"] for r in princ), "unités")


if __name__ == "__main__":
    main()
