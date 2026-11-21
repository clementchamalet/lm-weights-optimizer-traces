"""Écrit configs/plan_etape4.yaml : recettes H, W, V de l'étape 4 (preenregistrement-etape-4.md, section 5).

Usage : uv run python scripts/generer_plan_etape4.py
    H   cosinus, η_pic = 4·10⁻³, embeddings non liés sans weight decay, budgets 1× à 8×    configs/etape3_sans_wd_emb.yaml
    H3  repli de H (η_pic = 3·10⁻³), lancé seulement si H_b01_g8 échoue au contrôle de repli (section 5)
    W   palier puis chute, η_pic = 2·10⁻³, non liés sans weight decay, 1× à 16×            configs/etape4_palier_sans_wd_emb.yaml
    V   palier puis chute, η_pic = 2·10⁻³, non liés AVEC weight decay, λ tel que ρ = 1, 1× à 16×   configs/etape4_palier.yaml
λ de H, H3 et W : celui de la recette E à budget égal (configs/plan_etape3.yaml). λ de V : 1 / Σηₜ de sa courbe exacte.
Graines jamais utilisées : 8000 + budget et 9000 + budget (échelles 8 et 9), vérifiées contre tous les plans et tous
les runs existants (runs/ et calibrage/). À budget et échelle égaux, H, W et V partagent l'ordre des données et toute
l'initialisation, et les partagent avec rien d'antérieur.
Ordre : h1 (H_b01_g8 seul), h (le reste de H, ou h3 en repli), e8 (W et V, échelle 8), e9 (échelle 9).
"""
import json
from pathlib import Path

import yaml

from odometre import courbe

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = {"H": (1, 2, 4, 8), "H3": (1, 2, 4, 8), "W": (1, 2, 4, 8, 16), "V": (1, 2, 4, 8, 16)}
CONFIG = {"H": "configs/etape3_sans_wd_emb.yaml", "H3": "configs/etape3_sans_wd_emb.yaml",
          "W": "configs/etape4_palier_sans_wd_emb.yaml", "V": "configs/etape4_palier.yaml"}
ETA = {"H": 4e-3, "H3": 3e-3, "W": 2e-3, "V": 2e-3}
ECHELLES = (8, 9)


def taux_exacts(R: str, b: int, eta: float | None = None):
    """Courbe exacte d'un run de la recette R au budget b (mêmes règles que odometre.entrainer)."""
    cfg = yaml.safe_load((RACINE / CONFIG[R]).read_text())
    o, pas = cfg["optim"], cfg["budget"]["pas_unite"] * b
    chauffe = max(1, round(o["frac_chauffe"] * pas))
    forme = o.get("forme", "cosinus")
    fin = courbe.fin_palier(pas, o["frac_palier"]) if forme == "palier" else None
    return courbe.tous_les_taux(pas, chauffe, ETA[R] if eta is None else eta, forme, fin), forme, fin


def graines_utilisees() -> set[int]:
    g = set()
    for f in (RACINE / "configs").glob("plan_*.yaml"):
        if f.name == "plan_etape4.yaml":
            continue
        p = yaml.safe_load(f.read_text())
        g |= {r["graine"] for r in p.get("runs", [])} | {e["graine"] for e in p.get("existants", []) or [] if "graine" in e}
    for f in list((RACINE / "runs").glob("*/config.json")) + list((RACINE / "calibrage").glob("*/config.json")):
        g.add(json.loads(f.read_text())["graine"])
    return g


def main() -> None:
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    lam_E = {r["facteur"]: r["lam"] for r in p3["runs"] if r["niveau"] == "E"}
    lam, rho, forme = {}, {}, {}
    for R in BUDGETS:
        lam[R], rho[R] = {}, {}
        for b in BUDGETS[R]:
            t, forme[R], _ = taux_exacts(R, b)
            lam[R][b] = 1.0 / float(t.sum()) if R == "V" else lam_E[b]
            rho[R][b] = courbe.rho(t, lam[R][b])

    L = ["# Plan de l'étape 4 : recettes H (et son repli H3), W, V ; graines nouvelles. Produit par scripts/generer_plan_etape4.py ; ne pas modifier à la main.",
         "config: configs/etape3_sans_wd_emb.yaml   # recette par défaut ; chaque run donne la sienne",
         "racine: runs", "limite_h: 40",
         "niveaux:   # une « recette » par entrée, pour scripts/sante_etape1.py (budgets propres à chaque recette)"]
    for R in BUDGETS:
        L.append(f"  {R}: {{rho: {rho[R][BUDGETS[R][0]]!r}, eta_pic: {ETA[R]!r}, forme: {forme[R]}, config: {CONFIG[R]}, budgets: {list(BUDGETS[R])}}}")
    L.append("rho_par_budget:   # ρ = λ·Σηₜ des paramètres avec weight decay (sans les embeddings pour H, H3 et W)")
    for R in BUDGETS:
        L.append(f"  {R}: {{" + ", ".join(f"{b}: {rho[R][b]!r}" for b in BUDGETS[R]) + "}")
    L += ["existants: []", "runs:"]

    def ligne(R, b, k, groupe):
        return (f"  - {{nom: {R}_b{b:02d}_g{k}, groupe: {groupe}, niveau: {R}, facteur: {b}, graine: {1000 * k + b}, "
                f"lam: {lam[R][b]!r}, eta: {ETA[R]!r}, config: {CONFIG[R]}}}")
    L.append(ligne("H", 1, 8, "h1"))
    for k in ECHELLES:
        for b in BUDGETS["H"]:
            if (b, k) != (1, 8):
                L.append(ligne("H", b, k, "h"))
    for k in ECHELLES:
        for b in BUDGETS["H3"]:
            L.append(ligne("H3", b, k, "h3"))
    for k in ECHELLES:
        for b in BUDGETS["W"]:
            for R in ("W", "V"):
                L.append(ligne(R, b, k, f"e{k}"))
    (RACINE / "configs/plan_etape4.yaml").write_text("\n".join(L) + "\n")

    plan = yaml.safe_load((RACINE / "configs/plan_etape4.yaml").read_text())
    for g in ("h1", "h", "h3", "e8", "e9"):
        rr = [r for r in plan["runs"] if r["groupe"] == g]
        print(f"groupe {g} : {len(rr)} runs, {sum(r['facteur'] for r in rr)} unités")
    deja = graines_utilisees()
    nouvelles = {r["graine"] for r in plan["runs"]}
    assert not deja & nouvelles, f"graine déjà utilisée : {sorted(deja & nouvelles)}"
    print(f"graines : {sorted(nouvelles)} ; aucune parmi les {len(deja)} graines déjà utilisées")
    print("λ :", {R: {b: round(v, 6) for b, v in lam[R].items()} for R in lam})
    print("ρ :", {R: {b: round(v, 4) for b, v in rho[R].items()} for R in rho})


if __name__ == "__main__":
    main()
