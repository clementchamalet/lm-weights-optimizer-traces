"""Écrit configs/plan_etape6.yaml : recettes N, S, K et L à 8× de l'étape 6, partie A (preenregistrement-etape-6.md, section 3).

Usage : uv run python scripts/generer_plan_etape6.py
    N   largeur d = 512 (A1)                       budgets 1×, 2×, 4×      configs/etape6_largeur.yaml
    S   σ_init = 0,04 (A2)                         budgets 1×, 2×, 4×      configs/etape6_sigma.yaml
    K   lot de 32 × 256 en deux micro-lots (A3)    budgets 1×, 2×, 4×, 8×  configs/etape6_accumulation.yaml
    L   lot de 8 × 256, budget 8× (A3)             budget 8×               configs/etape5_lot8.yaml
Toutes partent de E : cosinus, η_pic = 2·10⁻³, sans weight decay sur les embeddings. λ des autres paramètres : celui
de E au même budget (configs/plan_etape3.yaml), multiplié par le rapport des nombres de pas (×2 pour K, ×½ pour L), pour
garder le ρ de E ; le ρ obtenu est écrit dans le plan.
Graines jamais utilisées : 12000 + budget et 13000 + budget (échelles 12 et 13), vérifiées contre tous les plans et tous
les runs existants (runs/ et calibrage/). Un groupe de graine est partagé par les quatre recettes, comme aux étapes 3 à 5.
Ordre : n1 (N_b01_g12 seul, débit de la recette la plus lente), puis g12 (le reste de l'échelle 12), puis g13 ; dans
chaque échelle, recettes N, S, K, L et budgets croissants.
"""
import json
from pathlib import Path

import yaml

from odometre import courbe

RACINE = Path(__file__).resolve().parent.parent
ETA = 2e-3
ECHELLES = (12, 13)
RECETTES = {   # niveau : (recette, budgets, facteur de λ)
    "N": ("configs/etape6_largeur.yaml", (1, 2, 4), 1.0),
    "S": ("configs/etape6_sigma.yaml", (1, 2, 4), 1.0),
    "K": ("configs/etape6_accumulation.yaml", (1, 2, 4, 8), 2.0),
    "L": ("configs/etape5_lot8.yaml", (8,), 0.5),
}


def taux_exacts(config: str, b: int, eta: float):
    """Courbe exacte d'un run (mêmes règles que odometre.entrainer)."""
    cfg = yaml.safe_load((RACINE / config).read_text())
    o, pas = cfg["optim"], cfg["budget"]["pas_unite"] * b
    chauffe = max(1, round(o["frac_chauffe"] * pas))
    return courbe.tous_les_taux(pas, chauffe, eta)


def graines_utilisees() -> set[int]:
    g = set()
    for f in (RACINE / "configs").glob("plan_*.yaml"):
        if f.name == "plan_etape6.yaml":
            continue
        p = yaml.safe_load(f.read_text())
        g |= {r["graine"] for r in p.get("runs", [])} | {e["graine"] for e in p.get("existants", []) or [] if "graine" in e}
    for f in list((RACINE / "runs").glob("*/config.json")) + list((RACINE / "calibrage").glob("*/config.json")):
        g.add(json.loads(f.read_text())["graine"])
    return g


def main() -> None:
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    lam_E = {r["facteur"]: r["lam"] for r in p3["runs"] if r["niveau"] == "E"}
    rho, lam = {}, {}
    for niv, (cfg, budgets, f_lam) in RECETTES.items():
        lam[niv] = {b: lam_E[b] * f_lam for b in budgets}
        rho[niv] = {b: courbe.rho(taux_exacts(cfg, b, ETA), lam[niv][b]) for b in budgets}
        for b in budgets:
            rho_E = courbe.rho(taux_exacts("configs/etape3_sans_wd_emb.yaml", b, ETA), lam_E[b])
            assert abs(rho[niv][b] / rho_E - 1) < 2e-3, (niv, b, rho[niv][b], rho_E)

    L = ["# Plan de l'étape 6, partie A : recettes N (d = 512), S (σ_init = 0,04), K (lot de 32 × 256 par accumulation) et L à 8× ;",
         "# graines nouvelles. Produit par scripts/generer_plan_etape6.py ; ne pas modifier à la main.",
         "config: configs/etape6_accumulation.yaml   # recette par défaut ; chaque run donne la sienne (clé config)",
         "racine: runs", "limite_h: 15",
         "niveaux:   # une « recette » par entrée, pour scripts/sante_etape1.py (L à 8× seul : contrôle propre, enchaîneur)"]
    for niv, (cfg, budgets, _) in RECETTES.items():
        L.append(f"  {niv}: {{rho: {rho[niv][budgets[0]]!r}, eta_pic: {ETA!r}, forme: cosinus, config: {cfg}, budgets: {list(budgets)}}}")
    L.append("rho_par_budget:   # ρ = λ·Σηₜ des paramètres avec weight decay (sans les embeddings)")
    for niv in RECETTES:
        L.append(f"  {niv}: {{" + ", ".join(f"{b}: {v!r}" for b, v in rho[niv].items()) + "}")
    L += ["existants: []", "runs:"]

    def ligne(niv, b, k, groupe):
        return (f"  - {{nom: {niv}_b{b:02d}_g{k}, groupe: {groupe}, niveau: {niv}, facteur: {b}, graine: {1000 * k + b}, "
                f"lam: {lam[niv][b]!r}, eta: {ETA!r}, config: {RECETTES[niv][0]}}}")
    L.append(ligne("N", 1, 12, "n1"))
    for k in ECHELLES:
        for niv, (_, budgets, _) in RECETTES.items():
            for b in budgets:
                if (niv, b, k) != ("N", 1, 12):
                    L.append(ligne(niv, b, k, f"g{k}"))
    (RACINE / "configs/plan_etape6.yaml").write_text("\n".join(L) + "\n")

    plan = yaml.safe_load((RACINE / "configs/plan_etape6.yaml").read_text())
    for g in ("n1", "g12", "g13"):
        rr = [r for r in plan["runs"] if r["groupe"] == g]
        print(f"groupe {g} : {len(rr)} runs, {sum(r['facteur'] for r in rr)} unités")
    deja = graines_utilisees()
    nouvelles = {r["graine"] for r in plan["runs"]}
    assert not deja & nouvelles, f"graine déjà utilisée : {sorted(deja & nouvelles)}"
    print(f"graines : {sorted(nouvelles)} ; aucune parmi les {len(deja)} graines déjà utilisées")
    print("ρ :", {niv: {b: round(v, 5) for b, v in r.items()} for niv, r in rho.items()})


if __name__ == "__main__":
    main()
