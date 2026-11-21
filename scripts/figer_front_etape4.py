"""Partie A de l'étape 4 : loi du front figée sur E et F, prédictions pour chaque run de la partie B, préenregistrement.

Usage : uv run python scripts/figer_front_etape4.py
Lit : runs/{E,F}_*/ (lignes_replie.npz, resultat.json, config.json), rapports/etape-3-valeurs.json (contrôle des fronts),
      configs/plan_etape4.yaml, configs/estimateurs_etape3.json (poids de la perte), frequences/.
Écrit : configs/front_etape4.json (FIGÉ : loi, seuils, poids de P3), rapports/etape-4-a-valeurs.json,
        rapports/etape-4-a-tableaux.md, preenregistrement-etape-4.md (FIGÉ : preenregistrement-etape-4.gabarit.md rempli).
Un fichier figé n'est jamais réécrit : s'il existe, il est relu et le script s'arrête en cas de différence.
"""
from __future__ import annotations

import json
import math
import re
import time

import numpy as np
import yaml

import etape3_commun as C
import etape4_commun as C4
from analyser_etape0 import fmt

RACINE = C.RACINE
SEUIL_ECART = 0.10       # décade : seuil de l'écart absolu médian (borne haute de son IC 95 %), sections 4 et 6
LOG2 = math.log10(2)


def main() -> None:
    corpus = C.Corpus()
    f_ref = corpus.f["ref"]
    V3 = json.loads((RACINE / "rapports/etape-3-valeurs.json").read_text())
    P3 = json.loads((RACINE / "configs/estimateurs_etape3.json").read_text())
    plan = C4.lire_plan()
    V: dict = {"date": time.strftime("%Y-%m-%d")}

    # ------------------------------------------------------------ fronts de E et F (définitions de l'étape 3)
    ef = []
    for d in sorted((RACINE / "runs").glob("[EF]_b*_g*")):
        res = json.loads((d / "resultat.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        fr = C4.fronts(np.load(d / "lignes_replie.npz")["normes_emb"], f_ref)
        assert abs(fr["0.25"] - V3["front_par_modele"][d.name]) < 1e-12, d.name     # mêmes fronts que le rapport de l'étape 3
        var = C4.variables(cfg["cfg"]["optim"], res["pas"], res["eta_pic"], res["tokens_D"])
        ef.append({"nom": d.name, "recette": d.name[0], "b": res["facteur"], "groupe": f"{res['facteur']}_{res['graine'] // 1000}",
                   "D": float(res["tokens_D"]), "eta": res["eta_pic"], "front": fr, "logQ": var["logQ"]["pic"],
                   "rapport_somme": var["rapport_somme"], "rapport_carres": var["rapport_carres"]})
    assert len(ef) == 20
    assert all(abs(r["rapport_somme"] - 1) < 1e-15 and abs(r["rapport_carres"] - 1) < 1e-15 for r in ef)

    # ------------------------------------------------------------ loi figée, trois seuils
    lois = {}
    for t in C.SEUILS_FORME:
        st = str(t)
        lois[st] = C4.polyligne(np.array([r["logQ"] for r in ef]), np.array([r["front"][st] for r in ef]))
        assert lois[st]["monotone"], f"loi non monotone à s* = {t}"
    loi = lois[str(C.S_ETOILE)]
    # dans l'échantillon : résidus du front et erreur de l'estimateur inverse (doublements)
    for r in ef:
        r["residu"] = r["front"]["0.25"] - C4.predire(loi, r["logQ"])
        r["err_front_pic"] = (C4.inverser(loi, r["front"]["0.25"]) - r["logQ"]) / LOG2
    res_abs = np.abs([r["residu"] for r in ef])
    err = np.array([r["err_front_pic"] for r in ef])
    V["dans_echantillon"] = {"residu_median": float(np.median(res_abs)), "residu_max": float(np.max(res_abs)),
                             "err_median": float(np.median(np.abs(err))), "err_max": float(np.max(np.abs(err))),
                             "mse": float(np.mean(err ** 2))}
    # écart E − F aux niveaux communs
    ecarts = []
    for l in loi["niveaux"]:
        xe = [r["front"]["0.25"] for r in ef if r["recette"] == "E" and round(r["logQ"], 3) == l]
        xf = [r["front"]["0.25"] for r in ef if r["recette"] == "F" and round(r["logQ"], 3) == l]
        if xe and xf:
            ecarts.append(abs(np.mean(xe) - np.mean(xf)))
    V["ecart_E_F_niveaux_communs"] = {"n": len(ecarts), "max": float(max(ecarts))}
    pentes = np.diff(loi["moyennes"]) / np.diff(loi["niveaux"])
    V["pentes_loi"] = pentes.tolist()
    V["decalage_k1_min"] = float(LOG2 * np.min(np.abs(pentes)))      # front de H sous f·D·η (k = 1) : Q divisé par 2
    V3A = json.loads((RACINE / "rapports/etape-3-a-valeurs.json").read_text())
    V["borne_rho_etape3"] = V3A["rho"]["erreur_relative_max_rho_ge_1"]
    rv = json.loads((RACINE / "verifications/revue-etape-3.json").read_text())
    V["revue"] = {"k": rv["regression_front"]["k=a/b"], "k_ic": rv["regression_front"]["k_ic95"],
                  "ecart_k2": rv["test_D_eta_k"]["k=2"]["x_f_ecart_abs_median"]}
    V["n_ref_r1"] = sum(1 for m in V3A["runs"] if m["recette"] == "grille" and abs(m["rho"] - 1.0005) < 1e-3)

    # ------------------------------------------------------------ prédictions pour la partie B
    cfgs = {}
    pred = []
    for x in plan["runs"]:
        if x["niveau"] not in cfgs:
            cfgs[x["niveau"]] = yaml.safe_load((RACINE / x["config"]).read_text())
        cfg = cfgs[x["niveau"]]
        pas = cfg["budget"]["pas_unite"] * x["facteur"]
        D = float(pas * cfg["budget"]["lot"] * cfg["modele"]["ctx"])
        var = C4.variables(cfg["optim"], pas, x["eta"], D)
        p = {"nom": x["nom"], "recette": x["niveau"], "b": x["facteur"], "k": x["graine"] // 1000, "D": D, "eta": x["eta"],
             "forme": cfg["optim"].get("forme", "cosinus"), "wd_emb": cfg["optim"]["wd_emb"],
             "somme_taux": var["somme_taux"], "somme_carres": var["somme_carres"],
             "rapport_somme": var["rapport_somme"], "rapport_carres": var["rapport_carres"], "logQ": var["logQ"]}
        if not cfg["optim"]["wd_emb"]:      # la loi est celle des embeddings sans weight decay : H, H3, W
            p["x_f"] = {h: {st: C4.predire(lois[st], var["logQ"][h]) for st in lois} for h in C4.HYPOTHESES}
            p["extrapolation"] = {h: bool(not loi["niveaux"][0] <= round(var["logQ"][h], 3) <= loi["niveaux"][-1]) for h in C4.HYPOTHESES}
        pred.append(p)
    V["predictions"] = pred
    W = [p for p in pred if p["recette"] == "W"]
    V["facteurs_W"] = {"somme_min": min(p["rapport_somme"] for p in W), "somme_max": max(p["rapport_somme"] for p in W),
                       "carres_min": min(p["rapport_carres"] for p in W), "carres_max": max(p["rapport_carres"] for p in W)}
    sep = []
    for p in W:
        xs = p["x_f"]
        sep += [abs(xs["pic"]["0.25"] - xs["carres"]["0.25"]), abs(xs["carres"]["0.25"] - xs["somme"]["0.25"]),
                abs(xs["pic"]["0.25"] - xs["somme"]["0.25"])]
    V["separation_min_W"] = float(min(sep))
    V["separation_min_W_somme_carres"] = float(min(abs(p["x_f"]["somme"]["0.25"] - p["x_f"]["carres"]["0.25"]) for p in W))
    V["separation_min_W_pic_carres"] = float(min(abs(p["x_f"]["pic"]["0.25"] - p["x_f"]["carres"]["0.25"]) for p in W))
    H = [p for p in pred if p["recette"] == "H"]
    V["H_niveaux_E"] = {p["nom"]: p["logQ"]["pic"] for p in H}

    # ------------------------------------------------------------ fichier figé
    fige = {"date": V["date"], "regle": "preenregistrement-etape-4.md, sections 2 à 4",
            "variable": "log10(D·η_pic²) sur le cosinus ; hypothèses pic, somme, carres ramenées à cette variable (scripts/etape4_commun.py)",
            "modeles": [r["nom"] for r in ef], "s_etoile": C.S_ETOILE, "lois": lois,
            "seuil_ecart_decade": SEUIL_ECART,
            "poids_p3": {"front_pic": 1.0 / V["dans_echantillon"]["mse"], "perte": P3["poids"]["perte"],
                         "source": "front : erreur quadratique sur E et F (son étalonnage, optimiste) ; perte : configs/estimateurs_etape3.json"}}
    V["fige"] = fige
    etat_fige = C4.ecrire_fige(RACINE / "configs/front_etape4.json", fige)

    # ------------------------------------------------------------ tableaux
    def ligne_pred(p, h):
        return fmt(p["x_f"][h]["0.25"], ".2f") + ("\\*" if p["extrapolation"][h] else "")
    T = ["| Run | D (tokens) | η_pic | forme | Σηₜ / Σηₜ^cos | Σηₜ² / Σ(ηₜ^cos)² | log₁₀ Q : pic / somme / carres | x_f prédit : pic | somme | carres |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for p in pred:
        if "x_f" not in p or p["recette"] == "H3":
            continue
        T.append(f"| {p['nom']} | {p['D']:.3g} | {fmt(p['eta'], '.0e')} | {p['forme']} | {fmt(p['rapport_somme'], '.4f')} | {fmt(p['rapport_carres'], '.4f')} | "
                 + " / ".join(fmt(p["logQ"][h], ".3f") for h in C4.HYPOTHESES) + " | " + " | ".join(ligne_pred(p, h) for h in C4.HYPOTHESES) + " |")
    V["tableau_predictions"] = "\n".join(T)
    T = ["| Run | log₁₀ Q | x_f prédit |", "|---|---|---|"]
    for p in pred:
        if p["recette"] == "H3":
            T.append(f"| {p['nom']} | {fmt(p['logQ']['pic'], '.3f')} | {ligne_pred(p, 'pic')} |")
    V["tableau_predictions_H3"] = "\n".join(T)
    T = ["| log₁₀(D·η²) | x_f(0,10) (n) | x_f(0,25) (n) | x_f(0,50) (n) |", "|---|---|---|---|"]
    for l in loi["niveaux"]:
        cel = []
        for t in C.SEUILS_FORME:
            q = lois[str(t)]
            cel.append(f"{fmt(q['moyennes'][q['niveaux'].index(l)], '.3f')} ({q['n'][q['niveaux'].index(l)]})" if l in q["niveaux"] else "— (0)")
        T.append(f"| {fmt(l, '.3f')} | " + " | ".join(cel) + " |")
    V["tableau_loi"] = "\n".join(T)
    T = ["| Run | log₁₀(D·η²) | x_f(0,25) | résidu | erreur de D̂ (doublements) |", "|---|---|---|---|---|"]
    for r in ef:
        T.append(f"| {r['nom']} | {fmt(r['logQ'], '.3f')} | {fmt(r['front']['0.25'], '.3f')} | {fmt(r['residu'], '+.3f')} | {fmt(r['err_front_pic'], '+.2f')} |")
    V["tableau_dans_echantillon"] = "\n".join(T)
    (RACINE / "rapports/etape-4-a-tableaux.md").write_text("\n".join(
        ["# Étape 4, partie A : tableaux", "", f"Produit par `uv run python scripts/figer_front_etape4.py` le {V['date']}.", "",
         "## Loi du front figée", "", V["tableau_loi"], "", "## Dans l'échantillon (E, F)", "", V["tableau_dans_echantillon"], "",
         "## Prédictions (s* = 0,25 ; \\* : extrapolation)", "", V["tableau_predictions"], "", "Repli de H (η_pic = 3·10⁻³) :", "",
         V["tableau_predictions_H3"]]) + "\n")
    (RACINE / "rapports/etape-4-a-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))

    # ------------------------------------------------------------ préenregistrement
    gab = RACINE / "preenregistrement-etape-4.gabarit.md"
    if gab.exists():
        def remplacer(m):
            chemin, _, f = m.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else (v[p] if p in v else v[int(p)])
            if isinstance(v, bool):
                return "oui" if v else "non"
            return fmt(v, f.strip() or ".3g") if isinstance(v, (int, float)) else str(v)
        texte = re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text())
        etat_pre = C4.ecrire_fige(RACINE / "preenregistrement-etape-4.md", texte)
    else:
        etat_pre = "gabarit absent"
    print(json.dumps({"fige": etat_fige, "preenregistrement": etat_pre, "dans_echantillon": V["dans_echantillon"],
                      "ecart_E_F": V["ecart_E_F_niveaux_communs"], "facteurs_W": V["facteurs_W"],
                      "separation_min_W": V["separation_min_W"], "sep_somme_carres": V["separation_min_W_somme_carres"],
                      "sep_pic_carres": V["separation_min_W_pic_carres"], "pentes": V["pentes_loi"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
