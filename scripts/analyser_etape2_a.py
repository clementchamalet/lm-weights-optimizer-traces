"""Étape 2, partie A : analyse seule, sur les modèles existants, avant tout entraînement de l'étape 2.

Usage : uv run python scripts/analyser_etape2_a.py [--n_boot 10000]
Entrées : runs/<nom>/{resultat.json, stats.json, stats_replie.json, lignes.npz, lignes_replie.npz, attaque_jauge.json}
          (scripts/extraire_stats_replie.py, scripts/attaque_jauge.py) ; configs/plan_etape1.yaml
Sorties : rapports/etape-2-a-valeurs.json, rapports/etape-2-a-tableaux.md

A.2  Rejeu des analyses 5.2 (classement) et 5.3 (recette non vue) de l'étape 1, règles inchangées
     (scripts/grille.py), sur le jeu brut, le jeu replié, le jeu invariant total et les variables de jauge.
A.3  Attaque à coût nul : déplacement de chaque estimateur de l'étape 1 sous les reparamétrisations exactes.
Tout ce qui est ici est postérieur aux résultats de l'étape 1 : exploratoire au sens de l'étape 1.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import yaml

import etape2_commun as C
import grille as G
from analyser_etape0 import fmt
from sante_etape1 import cellules

RACINE = C.RACINE
NIVEAUX = ["r025", "r1", "r4"]
JEUX = ["brut", "replie", "invariant", "jauge"]
ATTAQUES = ["repli", "gains_x2", "gains_x0.5", "residuel_x2"]
CLASSES = ("horloge de durée", "mesure de ρ", "mesure de la recette", "mixte", "insensible")
MOD = {"horloge de durée": "MD", "mesure de ρ": "Mrho", "mesure de la recette": "Mlam"}


def charger():
    plan = yaml.safe_load((RACINE / "configs/plan_etape1.yaml").read_text())
    cfg = yaml.safe_load((RACINE / plan["config"]).read_text())
    fr = C.Frequences()
    cel = cellules(plan)
    modeles = [(n, b, k) for n in NIVEAUX for b in C.BUDGETS for k in (0, 1, 2)]
    runs = [C.charger_run(RACINE / "runs" / cel[m], fr) for m in modeles]
    assert all(r is not None for r in runs)
    g = G.Grille([m[0] for m in modeles], [m[1] for m in modeles], [m[2] for m in modeles],
                 [r["res"]["rho"] for r in runs], [r["res"]["lam"] for r in runs])
    dans = {cel[m] for m in modeles}
    hors = [(e["facteur"], e["echelle"], C.charger_run(RACINE / "runs" / e["nom"], fr)) for e in plan["hors_grille"] if e["nom"] not in dans]
    return plan, cfg, g, runs, hors


def analyser_jeu(g, runs, hors, jeu, cfg, n_boot) -> dict:
    eta, unite = cfg["optim"]["eta_pic"], cfg["budget"]["pas_unite"]
    cles = C.CLES[jeu]
    Y = {k: np.array([r["valeurs"][jeu][k] for r in runs]) for k in cles}
    exclues = [k for k in cles if not np.all(np.isfinite(Y[k]))]
    Y = {k: v for k, v in Y.items() if k not in exclues}
    perte = np.array([r["perte"] for r in runs])
    src = "brut" if jeu == "jauge" else ("replie" if jeu == "invariant" else jeu)
    rho_p = np.array([r["rho_poids"][src] for r in runs])
    rho_r = np.array([r["rho_ref"][src] for r in runs])

    # --- 5.2
    A2 = {}
    for k, y in Y.items():
        vc = G.validation_croisee(g, y)
        c = G.classer(vc["E"], vc["R2"])
        pts = [{"b": b, "k": kk, "rho": r["res"]["rho"], "lam": r["res"]["lam"], "y": r["valeurs"][jeu][k]} for b, kk, r in hors]
        hg = G.hors_grille(g, y, vc["s"], pts)
        conf = None
        if c["variable"] is not None:
            mod = {v: m for m, v in G.VARIABLE.items()}[c["variable"]]
            conf = bool(hg["E"][mod] == min(hg["E"][m] for m in G.VARIABLE))
        A2[k] = {"E": vc["E"], "R2": vc["R2"], "s": vc["s"], **c, "hors_grille_E": hg["E"], "confirme_hors_grille": conf}

    # --- 5.3
    est = G.estimer_recette_non_vue(g, Y, perte, rho_p, rho_r, eta, unite)
    U, choix = est["u_hat"], est["choix"]
    R = {e: G.resume_erreurs(g, U[e]) for e in U}
    Cp = {e: G.comparer_a_la_perte(g, U[e], U["perte"], n_boot) for e in U if e != "perte"}
    K = {e: G.complete_la_perte(g, U[e], U["perte"], n_boot) for e in U if e != "perte"}
    decisifs = [f"stat:{k}" for k in Y] + (["multi", "compose_poids"] if jeu != "jauge" else ["multi"])
    survivants = [e for e in decisifs if R[e]["survit"]]
    battent = [e for e in survivants if Cp[e]["bat"]]
    completent = [e for e in survivants if K[e]["complete"]]
    decision = ("RÉSULTAT POSITIF" if battent or completent else "SURVIE SANS AVANTAGE" if survivants else "CARTE DE L'IDENTIFIABLE")

    # estimations non bornées : plusieurs statistiques et statistiques seules (même étalonnage que 5.3)
    nb = {"multi": np.full(len(g), np.nan)}
    for test in NIVEAUX:
        etal = g.niveau != test
        X = np.column_stack([Y[k] for k in choix[test]["multi"]])
        for i in np.where(g.niveau == test)[0]:
            m = etal & (g.groupe != g.groupe[i])
            nb["multi"][i] = C.predire_lineaire(C.regression(X[m], g.u[m]), X[i])
            for k in Y:
                nb.setdefault(f"stat:{k}", np.full(len(g), np.nan))[i] = C.lire_courbe(C.courbe(Y[k][m], g.u[m]), Y[k][i])
            nb.setdefault("perte", np.full(len(g), np.nan))[i] = C.lire_courbe(C.courbe(perte[m], g.u[m]), perte[i])

    def non_borne(e):
        if e not in nb or not np.all(np.isfinite(nb[e])):
            return None
        err = np.abs(nb[e] - g.u)
        return {"mediane": float(np.median(err)), "max": float(err.max()),
                "par_rotation": {n: float(np.median(err[g.niveau == n])) for n in NIVEAUX}}

    # incertitude des médianes par rotation : rééchantillonnage des 15 groupes de graine
    rng = np.random.default_rng(G.GRAINE_BOOT)
    grs = np.unique(g.groupe)
    tirages = rng.integers(0, len(grs), size=(n_boot, len(grs)))

    def boot(e):
        err = np.abs(U[e] - g.u)
        if not np.all(np.isfinite(err)):
            return None
        out = {}
        for n in NIVEAUX:
            par_gr = [err[(g.groupe == x) & (g.niveau == n)] for x in grs]
            meds = np.array([np.median(np.concatenate([par_gr[j] for j in t])) for t in tirages])
            out[n] = {"ic95": [float(np.quantile(meds, .025)), float(np.quantile(meds, .975))], "p_sup_05": float(np.mean(meds > G.SEUIL_MEDIANE))}
        return out

    def fiche(e):
        r = R[e]
        f = {"nom": e if not e.startswith("stat:") else C.nom(e[5:], jeu), "etalonnable": r["etalonnable"], "mediane": r["mediane"], "max": r["max"],
             "survit": r["survit"], "par_rotation": {n: r["par_rotation"][n]["mediane"] for n in NIVEAUX},
             "n_bornes": int(np.sum((U[e] <= G.BORNES_U[0]) | (U[e] >= G.BORNES_U[1]))), "non_borne": non_borne(e)}
        if e in Cp and Cp[e]["defini"]:
            f.update({"difference_moyenne": Cp[e]["difference_moyenne"], "ic95": list(Cp[e]["ic95"]), "bat": Cp[e]["bat"], "complete": K[e]["complete"]})
        return f

    etal = sorted((k for k in Y if R[f"stat:{k}"]["etalonnable"]), key=lambda k: R[f"stat:{k}"]["mediane"])
    V = {"jeu": jeu, "n_stats": len(cles), "exclues": exclues, "decision": decision,
         "n_classe": {c: sum(1 for k in Y if A2[k]["classe"] == c) for c in CLASSES},
         "classees": {c: sorted((k for k in Y if A2[k]["classe"] == c), key=lambda k: A2[k]["E"][MOD[c]]) for c in CLASSES[:3]},
         "survivants": survivants, "battent": battent, "completent": completent,
         "choix": {n: {"multi": choix[n]["multi"], "lecteur_lambda": choix[n]["lecteur_lambda"], "multi_groupe": choix[n]["multi_groupe"]} for n in NIVEAUX},
         "est": {e: fiche(e) for e in ["perte", "ne_sait_rien", "multi", "multi_groupe"] + (["compose_poids"] if jeu != "jauge" else [])},
         "meilleures": [fiche(f"stat:{k}") | {"cle": k, "classe": A2[k]["classe"]} for k in etal[:6]],
         "n_etalonnables": len(etal), "bootstrap_multi": boot("multi"),
         "lectures": {k: {kk: A2[k][kk] for kk in ("E", "R2", "classe", "mention", "confirme_hors_grille")} for k in Y}}
    for k in ("q.frobenius", "k.frobenius", "qk.frobenius", "mlp_fc.frobenius", "sortie.kurtosis") + tuple(C.CLES["jauge"]):
        if k in Y:
            V["est"][f"stat:{k}"] = fiche(f"stat:{k}")
    return V, {"Y": Y, "U": U, "choix": choix, "perte": perte, "rho_p": rho_p}


def deplacements(g, runs, interne: dict, cfg) -> dict:
    """A.3 : pour chaque estimateur de 5.3 et chaque attaque, û(attaqué) − û(original), même étalonnage."""
    eta, unite = cfg["optim"]["eta_pic"], cfg["budget"]["pas_unite"]
    att = [json.loads((RACINE / "runs" / r["nom"] / "attaque_jauge.json").read_text()) for r in runs]
    out = {"perte": {}, "invariance_max": {}, "estimateurs": {}, "n_eval": att[0]["n_eval"]}
    for a in ATTAQUES:
        out["perte"][a] = {"ecart_moyen_max": float(max(abs(x["attaques"][a]["perte"] - x["attaques"]["aucune"]["perte"]) for x in att)),
                           "ecart_fenetre_max": float(max(x["attaques"][a]["ecart_max_fenetre"] for x in att)),
                           "aucune_ecart_fenetre_max": float(max(x["attaques"]["aucune"]["ecart_max_fenetre"] for x in att))}
    for jeu in ("brut", "replie", "invariant"):
        src = "replie" if jeu == "invariant" else jeu
        I = interne[jeu]
        Y = I["Y"]
        for a in ATTAQUES:
            Ya = {k: np.array([C.echelle(k, x["attaques"][a][src][k]) if k not in C.EMB else x["attaques"][a][src][k] for x in att]) for k in Y}
            Y0 = {k: np.array([C.echelle(k, x["attaques"]["aucune"][src][k]) if k not in C.EMB else x["attaques"]["aucune"][src][k] for x in att]) for k in Y}
            # contrôle : la statistique recalculée sans attaque égale celle de l'analyse
            out.setdefault("controle_recalcul", {})[jeu] = float(max(np.nanmax(np.abs(Y0[k] - Y[k])) for k in Y))
            if a != "residuel_x2":
                out["invariance_max"].setdefault(jeu, {})[a] = float(max(np.nanmax(np.abs(Ya[k] - Y[k])) for k in Y))
            rho_a = np.array([x["attaques"][a][src]["emb.rho_poids"] for x in att])
            perte_a = I["perte"] + np.array([x["attaques"][a]["perte"] - x["attaques"]["aucune"]["perte"] for x in att])
            d = {e: np.full(len(g), np.nan) for e in ("multi", "stat:q.frobenius", "stat:k.frobenius", "compose_poids", "perte")}
            for test in NIVEAUX:
                etal = g.niveau != test
                sel, lect = I["choix"][test]["multi"], I["choix"][test]["lecteur_lambda"]
                X, Xa = np.column_stack([Y[k] for k in sel]), np.column_stack([Ya[k] for k in sel])
                for i in np.where(g.niveau == test)[0]:
                    m = etal & (g.groupe != g.groupe[i])
                    coef = C.regression(X[m], g.u[m])
                    d["multi"][i] = C.predire_lineaire(coef, Xa[i]) - C.predire_lineaire(coef, X[i])
                    for k in ("q.frobenius", "k.frobenius"):
                        if k in Y:
                            c = C.courbe(Y[k][m], g.u[m])
                            d[f"stat:{k}"][i] = C.lire_courbe(c, Ya[k][i]) - C.lire_courbe(c, Y[k][i])
                    c = C.courbe(I["perte"][m], g.u[m])
                    d["perte"][i] = C.lire_courbe(c, perte_a[i]) - C.lire_courbe(c, I["perte"][i])
                    if lect is not None:
                        c = G.courbe_etalonnage(Y[lect][m], g.cle["lam"][m])
                        if c is not None:
                            d["compose_poids"][i] = (G.u_compose(rho_a[i], G.lire_courbe(c, Ya[lect][i]), eta, unite)
                                                     - G.u_compose(I["rho_p"][i], G.lire_courbe(c, Y[lect][i]), eta, unite))
            for e, v in d.items():
                if np.all(np.isfinite(v)):
                    out["estimateurs"].setdefault(jeu, {}).setdefault(e, {})[a] = {
                        "mediane_abs": float(np.median(np.abs(v))), "max_abs": float(np.max(np.abs(v))), "moyenne": float(np.mean(v))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=G.N_BOOT)
    a = ap.parse_args()
    t0 = time.time()
    plan, cfg, g, runs, hors = charger()
    V = {"date": time.strftime("%Y-%m-%d"), "n_modeles": len(g), "jeux": {}, "n_cles": {j: len(C.CLES[j]) for j in JEUX}}
    interne = {}
    for jeu in JEUX:
        V["jeux"][jeu], interne[jeu] = analyser_jeu(g, runs, hors, jeu, cfg, a.n_boot)
        print(jeu, V["jeux"][jeu]["decision"], V["jeux"][jeu]["n_classe"], V["jeux"][jeu]["choix"], flush=True)

    # contrôle : le rejeu brut reproduit l'étape 1
    e1 = json.loads((RACINE / "rapports/etape-1-valeurs.json").read_text())
    b = V["jeux"]["brut"]
    V["reproduit_etape1"] = bool(b["decision"] == e1["decision"] and abs(b["est"]["multi"]["mediane"] - e1["est"]["multi"]["mediane"]) < 1e-12
                                 and abs(b["est"]["perte"]["mediane"] - e1["est"]["perte"]["mediane"]) < 1e-12
                                 and b["n_classe"] == e1["n_classe"])
    V["attaque"] = deplacements(g, runs, interne, cfg)
    V["invariances"] = {t: list(v) for t, v in __import__("jauge").INVARIANCES.items()}
    V["invariances_brutes"] = {t: list(v) for t, v in __import__("jauge").INVARIANCES_BRUTES.items()}
    V["duree_s"] = time.time() - t0
    (RACINE / "rapports/etape-2-a-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    tableaux(V)
    print("reproduit l'étape 1 :", V["reproduit_etape1"], "| durée", round(V["duree_s"]), "s")


def tableaux(V: dict) -> None:
    T = ["# Étape 2, partie A — tableaux complets", "", "Produit par `uv run python scripts/analyser_etape2_a.py`. Ne pas modifier à la main.", ""]
    for jeu in JEUX:
        J = V["jeux"][jeu]
        T += [f"## Jeu {C.NOMS_JEUX[jeu]} : ce que lit chaque statistique (5.2)", "",
              "| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Confirmé hors grille |", "|---|" + "---|" * 11]
        for k, x in sorted(J["lectures"].items(), key=lambda kv: (CLASSES.index(kv[1]["classe"]), -max(v for v in kv[1]["R2"].values() if math.isfinite(v)))):
            T.append(f"| {C.nom(k, jeu)} | {x['classe']}{' (' + x['mention'] + ')' if x['mention'] else ''} | " + " | ".join(fmt(x["E"][m], ".3g") for m in G.MODELES)
                     + " | " + " | ".join(fmt(x["R2"][m], ".3f") for m in ("MD", "Mrho", "Mlam", "M2")) + f" | {'—' if x['confirme_hors_grille'] is None else ('oui' if x['confirme_hors_grille'] else 'non')} |")
        T += ["", f"## Jeu {C.NOMS_JEUX[jeu]} : recette non vue (5.3)", "",
              "| Estimateur | Médiane r025 | r1 | r4 | Ensemble | Maximum | Aux bornes | Médiane non bornée | Maximum non borné | Survit | Écart à la perte [IC 95 %] | Bat la perte |", "|---|" + "---|" * 11]
        for f in list(J["est"].values()) + J["meilleures"]:
            nb = f.get("non_borne")
            T.append(f"| {f['nom']} | " + " | ".join(fmt(f["par_rotation"][n], ".3f") for n in NIVEAUX) + f" | {fmt(f['mediane'], '.3f')} | {fmt(f['max'], '.3f')} | {f['n_bornes']} | "
                     f"{fmt(nb['mediane'], '.3f') if nb else '—'} | {fmt(nb['max'], '.3f') if nb else '—'} | {'oui' if f['survit'] else 'non'} | "
                     + (f"{fmt(f['difference_moyenne'], '+.3f')} [{fmt(f['ic95'][0], '+.3f')} ; {fmt(f['ic95'][1], '+.3f')}] | {'oui' if f['bat'] else 'non'} |" if "bat" in f else "— | — |"))
        T.append("")
    T += ["## Attaque : déplacement des estimateurs (doublements, non borné)", "", "| Jeu | Estimateur | Attaque | Médiane |Δ| | Maximum |Δ| | Moyenne Δ |", "|---|---|---|---|---|---|"]
    for jeu, E in V["attaque"]["estimateurs"].items():
        for e, A in E.items():
            for a, x in A.items():
                T.append(f"| {C.NOMS_JEUX[jeu]} | {e} | {a} | {fmt(x['mediane_abs'], '.3g')} | {fmt(x['max_abs'], '.3g')} | {fmt(x['moyenne'], '+.3g')} |")
    (RACINE / "rapports/etape-2-a-tableaux.md").write_text("\n".join(T) + "\n")


if __name__ == "__main__":
    main()
