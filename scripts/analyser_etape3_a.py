"""Partie A de l'étape 3 : ρ̂ et comptage des tokens jamais vus sur les 88 modèles existants (preenregistrement-etape-3.md, section 4).

Usage : uv run python scripts/analyser_etape3_a.py
Lit, par run : resultat.json, config.json, lignes.npz (lignes brutes), lignes_replie.npz (lignes centrées), expositions.npz
(versions « oracle » et diagnostic seulement) ; frequences/ ; configs/estimateurs_etape2.json (perte figée).
Écrit : rapports/etape-3-a-valeurs.json, rapports/etape-3-a-tableaux.md, rapports/figures/etape-3-a-comptage.png,
        configs/estimateurs_etape3.json (poids de la combinaison de P3, section 8, figés avant tout entraînement).
"""
from __future__ import annotations

import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import etape2_commun as C2
import etape3_commun as C
from odometre import stats as S

RACINE = C.RACINE
RECETTES = ("grille", "A", "B", "C")
DECISIFS = ("jetons:ref", "fenetres:ref")
VARIANTES_POIDS = ("jetons:ref", "fenetres:ref", "jetons:train", "exact:train", "jetons:ref_q4", "jetons:ref_q16")
VARIANTES_ORACLE = ("jetons:ref", "fenetres:ref", "jetons:train", "exact:train")
BUDGETS = (1, 2, 4, 8, 16)


def recette(nom: str) -> str:
    return nom[0] if nom[:2] in ("A_", "B_", "C_") else "grille"


def fmt(x, spec=".2f") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return format(x, spec).replace(".", ",")


def main() -> None:
    corpus = C.Corpus()
    M = C.estimateurs_comptage(corpus)
    EST2 = json.loads((RACINE / "configs/estimateurs_etape2.json").read_text())["estimateurs"]
    perte_courbe = (np.array(EST2["perte"]["moyennes"]), np.array(EST2["perte"]["cibles_u"]))
    noms = sorted(p.parent.name for p in (RACINE / "runs").glob("*/stats_replie.json"))
    noms = [n for n in noms if not n[:2] in ("E_", "F_", "G_")]
    V: dict = {"date_analyse": time.strftime("%Y-%m-%d"), "n_modeles": len(noms)}
    runs = []
    for nom in noms:
        d = RACINE / "runs" / nom
        res = json.loads((d / "resultat.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        cm = cfg["cfg"]["modele"]
        assert cfg["cfg"]["optim"]["wd_emb"] and not cm["lie"]
        brut = np.load(d / "lignes.npz")["normes_emb"]
        cent = np.load(d / "lignes_replie.npz")["normes_emb"]
        entree = np.load(d / "expositions.npz")["entree"]
        jamais = entree == 0
        D = float(res["tokens_D"])
        r = {"nom": nom, "recette": recette(nom), "b": res["facteur"], "groupe": f"{res['facteur']}_{cfg['graine'] // 1000}",
             "D": D, "rho": res["rho"], "eta": res["eta_pic"], "lam": res["lam"], "n_jamais": int(jamais.sum())}
        # A.1 : ρ̂ sur les lignes brutes (étape 0), versions poids seuls, exacte, référence
        r["rho_poids"] = S.rho_estime(S.plancher_poids(brut), cm["sigma_init"], cm["d"])
        r["rho_exact"] = S.rho_estime(float(np.median(brut[jamais])), cm["sigma_init"], cm["d"])
        r["rho_ref"] = S.rho_estime(float(np.median(brut[corpus.c_ref == 0])), cm["sigma_init"], cm["d"])
        # A.2 : détection sur les poids seuls (lignes centrées, décision ; brutes, rapportées)
        s, _ = C.etat(cent)
        det = C.detectes(s)
        s_b, _ = C.etat(brut)
        det_b = C.detectes(s_b)
        r["n_det"], r["n_det_brut"] = int(det.sum()), int(det_b.sum())
        r["faux_positifs"], r["manques"] = int((det & ~jamais).sum()), int((~det & jamais).sum())
        r["err"] = {}
        for v in VARIANTES_POIDS:
            f, dmax = M[v]
            r["err"][v] = C.erreur(C.inverser(f, r["n_det"], dmax), D)
        r["err"]["jetons:ref:brut"] = C.erreur(C.inverser(M["jetons:ref"][0], r["n_det_brut"]), D)
        for v in VARIANTES_ORACLE:
            f, dmax = M[v]
            r["err"][v + ":oracle"] = C.erreur(C.inverser(f, r["n_jamais"], dmax), D)
        u = C2.lire_courbe(perte_courbe, res["perte_eval"])
        r["err"]["perte"] = u - math.log2(D / C.D1)
        # AUC de détection (section 7, rapportées aussi pour les 88 modèles)
        ok = corpus.c_ref > 0
        r["auc_norme"] = C.auc(-np.abs(s)[ok], jamais[ok])
        runs.append(r)
        print(nom, r["recette"], r["n_jamais"], r["n_det"], {k: round(v, 2) for k, v in r["err"].items()}, flush=True)

    estimateurs = list(runs[0]["err"])
    V["estimateurs"] = estimateurs

    # ---------------------------------------------------------------- A.1 ρ̂
    rho = {}
    for R in RECETTES:
        rr = [r for r in runs if r["recette"] == R]
        ge1 = [r for r in rr if r["rho"] >= 1 - 1e-9]
        rel = lambda x, k: abs(x[k] / x["rho"] - 1)
        rho[R] = {"n": len(rr), "n_rho_ge_1": len(ge1),
                  "abs_max": max(abs(r["rho_poids"] - r["rho"]) for r in rr),
                  "rel_max": max(rel(r, "rho_poids") for r in rr),
                  "rel_max_rho_ge_1": max((rel(r, "rho_poids") for r in ge1), default=math.nan),
                  "rel_max_exact": max(rel(r, "rho_exact") for r in rr), "rel_max_ref": max(rel(r, "rho_ref") for r in rr),
                  "se_lit": bool(ge1) and max(rel(r, "rho_poids") for r in ge1) <= 0.05,
                  "rhos": sorted({round(r["rho"], 4) for r in rr})}
    par_rho = {}
    for x in sorted({round(r["rho"], 3) for r in runs}):
        rr = [r for r in runs if round(r["rho"], 3) == x]
        par_rho[str(x)] = {"n": len(rr), "rel_max": max(abs(r["rho_poids"] / r["rho"] - 1) for r in rr),
                           "faux_positifs_moyen": float(np.mean([r["faux_positifs"] for r in rr])),
                           "manques_moyen": float(np.mean([r["manques"] for r in rr])),
                           "n_det_moyen": float(np.mean([r["n_det"] for r in rr])), "n_jamais_moyen": float(np.mean([r["n_jamais"] for r in rr])),
                           "err_jetons_ref_moyenne": float(np.mean([r["err"]["jetons:ref"] for r in rr])),
                           "err_jetons_ref_oracle_moyenne": float(np.mean([r["err"]["jetons:ref:oracle"] for r in rr]))}
    ge1 = [r for r in runs if r["rho"] >= 1 - 1e-9]
    lt1 = [r for r in runs if r["rho"] < 1 - 1e-9]
    V["rho"] = {"par_recette": rho, "par_rho": par_rho, "n_rho_ge_1": len(ge1),
                "erreur_relative_max_rho_ge_1": max(abs(r["rho_poids"] / r["rho"] - 1) for r in ge1),
                "erreur_relative_max_rho_lt_1": max(abs(r["rho_poids"] / r["rho"] - 1) for r in lt1),
                "se_lit_partout": all(rho[R]["se_lit"] for R in RECETTES)}

    # ---------------------------------------------------------------- A.2 comptage
    comp = {}
    for e in estimateurs:
        comp[e] = {}
        for R in RECETTES:
            rr = [r for r in runs if r["recette"] == R]
            x = C.resume(np.array([r["err"][e] for r in rr]), [r["groupe"] for r in rr])
            x["signee_par_budget"] = {b: (float(np.mean([r["err"][e] for r in rr if r["b"] == b]))
                                          if all(math.isfinite(r["err"][e]) for r in rr if r["b"] == b) else math.inf) for b in BUDGETS}
            comp[e][R] = x
    V["comptage"] = comp
    V["survit_partout_A"] = {e: all(comp[e][R]["survit"] for R in RECETTES) for e in estimateurs}
    dA = [r for r in runs if r["recette"] == "A"]
    dB = {r["groupe"]: r for r in runs if r["recette"] == "B"}
    V["diff_B_moins_A"] = {e: C.diff_appariee(np.array([dB[r["groupe"]]["err"][e] - r["err"][e] for r in dA if r["groupe"] in dB]),
                                              [r["groupe"] for r in dA if r["groupe"] in dB]) for e in estimateurs}
    V["detection_par_recette"] = {R: {"faux_positifs_moyen": float(np.mean([r["faux_positifs"] for r in runs if r["recette"] == R])),
                                      "manques_moyen": float(np.mean([r["manques"] for r in runs if r["recette"] == R])),
                                      "auc_norme_min": float(np.min([r["auc_norme"] for r in runs if r["recette"] == R])),
                                      "auc_norme_mediane": float(np.median([r["auc_norme"] for r in runs if r["recette"] == R]))} for R in RECETTES}

    # ---------------------------------------------------------------- A.3 grand D
    grilleD = np.logspace(5, 13, 161)
    gd = {}
    for v in ("jetons:ref", "jetons:ref_q4", "jetons:ref_q16", "fenetres:ref"):
        f, _ = M[v]
        base = f(1e30) if v.startswith("jetons") else float(np.sum(corpus.p["ref"] == 0))
        info = np.array([f(D) - base for D in grilleD])
        sous = np.where(info < 10)[0]
        gd[v] = {"tokens_frequence_nulle": base, "D_sat": float(grilleD[sous[0]]) if len(sous) else math.inf,
                 "info_a_D": {f"{D:.0e}": float(i) for D, i in zip(grilleD[::20], info[::20])}}
    gd["taille_reference_tokens"] = {k: float(corpus.c_ref.sum()) / q for k, q in (("ref", 1), ("ref_q4", 4), ("ref_q16", 16))}
    gd["vocab"] = int(len(corpus.c_ref))
    V["grand_D"] = gd

    # ---------------------------------------------------------------- A.4 poids de la combinaison (P3), et P3 exploratoire
    abc = [r for r in runs if r["recette"] in ("A", "B", "C")]
    poids = {}
    for e in DECISIFS + ("perte",):
        x = np.array([r["err"][e] for r in abc])
        fin = np.isfinite(x)
        poids[e] = {"mse": float(np.mean(x[fin] ** 2)), "n_fini": int(fin.sum()), "n": int(len(x))}
        poids[e]["poids"] = 1.0 / poids[e]["mse"]
    V["poids_combinaison"] = poids
    p3 = {}
    for e in DECISIFS:
        p3[e] = {}
        for R in ("A", "B", "C"):
            rr = [r for r in runs if r["recette"] == R]
            ee, ep = np.array([r["err"][e] for r in rr]), np.array([r["err"]["perte"] for r in rr])
            g = [r["groupe"] for r in rr]
            uc = C.combiner(ee, ep, poids[e]["poids"], poids["perte"]["poids"])
            fin = np.isfinite(ee)
            p3[e][R] = {"bat": C.bat_la_perte(ee, ep, g), "complete": C.bat_la_perte(uc, ep, g),
                        "corr": float(np.corrcoef(ee[fin], ep[fin])[0, 1]) if fin.sum() > 2 else math.nan}
    V["p3_exploratoire"] = p3
    fig = {"date": V["date_analyse"], "regle": "preenregistrement-etape-3.md, section 8",
           "poids": {e: poids[e]["poids"] for e in poids}, "mse": {e: poids[e]["mse"] for e in poids},
           "n_fini": {e: poids[e]["n_fini"] for e in poids}, "modeles": "A, B, C (35 modèles)"}
    (RACINE / "configs" / "estimateurs_etape3.json").write_text(json.dumps(fig, indent=1, ensure_ascii=False) + "\n")

    # carte
    c = comp["jetons:ref"]
    V["comptage"]["resume_carte"] = (" / ".join(f"{R} {fmt(c[R]['mediane'])}" for R in RECETTES)
                                     + f" (jetons) ; avec détection exacte : " + " / ".join(f"{fmt(comp['jetons:ref:oracle'][R]['mediane'])}" for R in RECETTES))

    V["runs"] = runs
    (RACINE / "rapports" / "etape-3-a-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))

    # ---------------------------------------------------------------- tableaux
    noms_e = {"jetons:ref": "jetons, référence, poids (décisif)", "fenetres:ref": "fenêtres, référence, poids (décisif)",
              "jetons:train": "jetons, entraînement, poids", "exact:train": "exact, entraînement, poids",
              "jetons:ref_q4": "jetons, quart de la référence, poids", "jetons:ref_q16": "jetons, seizième de la référence, poids",
              "jetons:ref:brut": "jetons, référence, poids, lignes brutes (étape 0)",
              "jetons:ref:oracle": "jetons, référence, détection exacte", "fenetres:ref:oracle": "fenêtres, référence, détection exacte",
              "jetons:train:oracle": "jetons, entraînement, détection exacte", "exact:train:oracle": "exact, entraînement, détection exacte",
              "perte": "inversion de la perte (figée, étape 2)"}
    V["noms_estimateurs"] = noms_e
    T = ["# Étape 3, partie A : tableaux", "", f"Produit par `uv run python scripts/analyser_etape3_a.py` le {V['date_analyse']}.", "",
         "## A.1 ρ̂ par les poids seuls", "", "| Recette | n | ρ | erreur abs. max | erreur rel. max | rel. max à ρ ≥ 1 | exacte, rel. max | référence, rel. max | ρ se lit |", "|---|---|---|---|---|---|---|---|---|"]
    for R in RECETTES:
        x = rho[R]
        T.append(f"| {R} | {x['n']} | {', '.join(fmt(v, '.3g') for v in x['rhos'])} | {fmt(x['abs_max'], '.3f')} | {fmt(100 * x['rel_max'], '.1f')} % | "
                 f"{fmt(100 * x['rel_max_rho_ge_1'], '.2f')} % | {fmt(100 * x['rel_max_exact'], '.2f')} % | {fmt(100 * x['rel_max_ref'], '.2f')} % | {'oui' if x['se_lit'] else 'non'} |")
    T += ["", "Par niveau de ρ (tous les modèles) :", "", "| ρ | n | ρ̂ : erreur rel. max | lignes jamais vues | lignes détectées | faux positifs | manquées | erreur signée, jetons réf. | idem, détection exacte |", "|---|---|---|---|---|---|---|---|---|"]
    for x, y in par_rho.items():
        T.append(f"| {fmt(float(x), '.3g')} | {y['n']} | {fmt(100 * y['rel_max'], '.1f')} % | {fmt(y['n_jamais_moyen'], '.0f')} | {fmt(y['n_det_moyen'], '.0f')} | "
                 f"{fmt(y['faux_positifs_moyen'], '.0f')} | {fmt(y['manques_moyen'], '.0f')} | {fmt(y['err_jetons_ref_moyenne'], '+.2f')} | {fmt(y['err_jetons_ref_oracle_moyenne'], '+.2f')} |")
    T += ["", "## A.2 Comptage, sans étalonnage", "", "Erreur |log₂(D̂/D)| non bornée : médiane [IC 95 %] / maximum ; ✓ survit (médiane ≤ 0,5, maximum < 2).", "",
          "| Estimateur | " + " | ".join(RECETTES) + " | survit partout |", "|---|" + "---|" * (len(RECETTES) + 1)]
    for e in estimateurs:
        T.append(f"| {noms_e[e]} | " + " | ".join(f"{fmt(comp[e][R]['mediane'])} [{fmt(comp[e][R]['ic95'][0])} ; {fmt(comp[e][R]['ic95'][1])}] / {fmt(comp[e][R]['max'])}{' ✓' if comp[e][R]['survit'] else ''}" for R in RECETTES)
                 + f" | {'oui' if V['survit_partout_A'][e] else 'non'} |")
    T += ["", "Erreur signée moyenne log₂(D̂/D) par budget :", "", "| Estimateur | Recette | " + " | ".join(f"{b}×" for b in BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
    for e in ("jetons:ref", "fenetres:ref", "jetons:ref:oracle", "fenetres:ref:oracle", "exact:train:oracle", "perte"):
        for R in RECETTES:
            T.append(f"| {noms_e[e]} | {R} | " + " | ".join(fmt(comp[e][R]["signee_par_budget"][b], "+.2f") for b in BUDGETS) + " |")
    T += ["", "B − A (mêmes D, λ et graines ; η et ρ divisés par deux), différence appariée moyenne de log₂ D̂ [IC 95 %] :", ""]
    T += [f"- {noms_e[e]} : {fmt(V['diff_B_moins_A'][e]['moyenne'], '+.2f')} [{fmt(V['diff_B_moins_A'][e]['ic95'][0], '+.2f')} ; {fmt(V['diff_B_moins_A'][e]['ic95'][1], '+.2f')}]" for e in estimateurs]
    T += ["", "Détection sur les poids, par recette : faux positifs et lignes manquées (moyennes), AUC de −|s| (min / médiane) :", ""]
    T += [f"- {R} : {fmt(x['faux_positifs_moyen'], '.0f')} faux positifs, {fmt(x['manques_moyen'], '.0f')} manquées ; AUC {fmt(x['auc_norme_min'], '.3f')} / {fmt(x['auc_norme_mediane'], '.3f')}" for R, x in V["detection_par_recette"].items()]
    T += ["", "## A.3 Grand D", "", "| Fréquences | tokens de fréquence nulle | D_sat (moins de 10 tokens jamais vus informatifs attendus) |", "|---|---|---|"]
    for v in ("jetons:ref", "jetons:ref_q4", "jetons:ref_q16", "fenetres:ref"):
        T.append(f"| {v} | {fmt(gd[v]['tokens_frequence_nulle'], '.0f')} | {gd[v]['D_sat']:.2e} |")
    T += ["", "## A.4 Poids de la combinaison (P3), figés dans `configs/estimateurs_etape3.json`", ""]
    T += [f"- {noms_e[e]} : erreur quadratique moyenne {fmt(poids[e]['mse'], '.3f')} sur {poids[e]['n_fini']} estimations finies sur {poids[e]['n']}" for e in poids]
    T += ["", "P3 sur A, B, C (exploratoire : poids ajustés sur ces mêmes modèles) :", "", "| Estimateur | Recette | médiane est. / perte | bat la perte | combinaison : médiane | complète | r des erreurs |", "|---|---|---|---|---|---|---|"]
    for e in DECISIFS:
        for R in ("A", "B", "C"):
            x = p3[e][R]
            T.append(f"| {noms_e[e]} | {R} | {fmt(x['bat']['mediane_est'])} / {fmt(x['bat']['mediane_perte'])} | {'oui' if x['bat']['bat'] else 'non'} | {fmt(x['complete']['mediane_est'])} | {'oui' if x['complete']['bat'] else 'non'} | {fmt(x['corr'])} |")
    (RACINE / "rapports" / "etape-3-a-tableaux.md").write_text("\n".join(T) + "\n")

    # ---------------------------------------------------------------- figure
    fig_, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    couleurs = {"grille": "#4e79a7", "A": "#f28e2b", "B": "#59a14f", "C": "#e15759"}
    for ax, e in zip(axes, ("jetons:ref", "fenetres:ref", "jetons:ref:oracle")):
        for R in RECETTES:
            rr = [r for r in runs if r["recette"] == R]
            y = [r["err"][e] if math.isfinite(r["err"][e]) else 6 for r in rr]
            ax.scatter([r["rho"] for r in rr], y, s=18, color=couleurs[R], label=R, alpha=0.8)
        ax.axhline(0, color="k", lw=0.6); ax.axhspan(-0.5, 0.5, color="0.9")
        ax.set_xscale("log"); ax.set_xlabel("ρ"); ax.set_title(noms_e[e], fontsize=9)
    axes[0].set_ylabel("log₂(D̂/D)  (∞ tracé à 6)"); axes[0].legend(fontsize=8)
    fig_.tight_layout(); (RACINE / "rapports" / "figures").mkdir(exist_ok=True)
    fig_.savefig(RACINE / "rapports" / "figures" / "etape-3-a-comptage.png", dpi=120); plt.close(fig_)
    print(json.dumps({"rho_se_lit": {R: rho[R]["se_lit"] for R in RECETTES}, "survit_partout": V["survit_partout_A"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
