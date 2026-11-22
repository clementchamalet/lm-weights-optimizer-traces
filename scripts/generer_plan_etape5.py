"""Écrit configs/plan_etape5.yaml : recette L de l'étape 5, partie A (preenregistrement-etape-5.md, section 3).

Usage : uv run python scripts/generer_plan_etape5.py
    L   cosinus, η_pic = 2·10⁻³, embeddings non liés sans weight decay, lot de 8 × 256 (2 000 pas par unité),
        budgets 1×, 2×, 4×                                                     configs/etape5_lot8.yaml
λ de L : celui de E à budget égal divisé par deux (Σηₜ double avec le nombre de pas ; consigne de l'étape 5). Le ρ des
autres paramètres reste celui de E à 10⁻⁴ près (écrit dans le plan).
Graines jamais utilisées : 10000 + budget et 11000 + budget (échelles 10 et 11), vérifiées contre tous les plans et tous
les runs existants (runs/ et calibrage/).
Ordre : l1 (L_b01_g10 seul, débit), puis l (le reste : échelle 10, puis 11, budgets croissants).
"""
import json
from pathlib import Path

import yaml

from odometre import courbe

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = (1, 2, 4)
CONFIG = "configs/etape5_lot8.yaml"
ETA = 2e-3
ECHELLES = (10, 11)


def taux_exacts(config: str, b: int, eta: float):
    """Courbe exacte d'un run (mêmes règles que odometre.entrainer)."""
    cfg = yaml.safe_load((RACINE / config).read_text())
    o, pas = cfg["optim"], cfg["budget"]["pas_unite"] * b
    chauffe = max(1, round(o["frac_chauffe"] * pas))
    return courbe.tous_les_taux(pas, chauffe, eta)


def graines_utilisees() -> set[int]:
    g = set()
    for f in (RACINE / "configs").glob("plan_*.yaml"):
        if f.name == "plan_etape5.yaml":
            continue
        p = yaml.safe_load(f.read_text())
        g |= {r["graine"] for r in p.get("runs", [])} | {e["graine"] for e in p.get("existants", []) or [] if "graine" in e}
    for f in list((RACINE / "runs").glob("*/config.json")) + list((RACINE / "calibrage").glob("*/config.json")):
        g.add(json.loads(f.read_text())["graine"])
    return g


def main() -> None:
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    lam_E = {r["facteur"]: r["lam"] for r in p3["runs"] if r["niveau"] == "E"}
    rho_E = {b: courbe.rho(taux_exacts("configs/etape3_sans_wd_emb.yaml", b, ETA), lam_E[b]) for b in BUDGETS}
    lam = {b: lam_E[b] / 2 for b in BUDGETS}
    rho = {b: courbe.rho(taux_exacts(CONFIG, b, ETA), lam[b]) for b in BUDGETS}
    for b in BUDGETS:
        assert abs(rho[b] / rho_E[b] - 1) < 1e-3, (b, rho[b], rho_E[b])

    L = ["# Plan de l'étape 5, partie A : recette L (lot de 8 × 256) ; graines nouvelles. Produit par scripts/generer_plan_etape5.py ; ne pas modifier à la main.",
         f"config: {CONFIG}", "racine: runs", "limite_h: 6",
         "niveaux:   # une « recette » par entrée, pour scripts/sante_etape1.py",
         f"  L: {{rho: {rho[1]!r}, eta_pic: {ETA!r}, forme: cosinus, config: {CONFIG}, budgets: {list(BUDGETS)}}}",
         "rho_par_budget:   # ρ = λ·Σηₜ des paramètres avec weight decay (sans les embeddings)",
         "  L: {" + ", ".join(f"{b}: {rho[b]!r}" for b in BUDGETS) + "}",
         "rho_E_par_budget:   # ρ de E au même budget (configs/plan_etape3.yaml), pour comparaison",
         "  E: {" + ", ".join(f"{b}: {rho_E[b]!r}" for b in BUDGETS) + "}",
         "existants: []", "runs:"]

    def ligne(b, k, groupe):
        return (f"  - {{nom: L_b{b:02d}_g{k}, groupe: {groupe}, niveau: L, facteur: {b}, graine: {1000 * k + b}, "
                f"lam: {lam[b]!r}, eta: {ETA!r}, config: {CONFIG}}}")
    L.append(ligne(1, 10, "l1"))
    for k in ECHELLES:
        for b in BUDGETS:
            if (b, k) != (1, 10):
                L.append(ligne(b, k, "l"))
    (RACINE / "configs/plan_etape5.yaml").write_text("\n".join(L) + "\n")

    plan = yaml.safe_load((RACINE / "configs/plan_etape5.yaml").read_text())
    for g in ("l1", "l"):
        rr = [r for r in plan["runs"] if r["groupe"] == g]
        print(f"groupe {g} : {len(rr)} runs, {sum(r['facteur'] for r in rr)} unités")
    deja = graines_utilisees()
    nouvelles = {r["graine"] for r in plan["runs"]}
    assert not deja & nouvelles, f"graine déjà utilisée : {sorted(deja & nouvelles)}"
    print(f"graines : {sorted(nouvelles)} ; aucune parmi les {len(deja)} graines déjà utilisées")
    print("λ :", {b: round(v, 6) for b, v in lam.items()}, "; ρ de L / ρ de E :", {b: round(rho[b] / rho_E[b], 6) for b in BUDGETS})


if __name__ == "__main__":
    main()
