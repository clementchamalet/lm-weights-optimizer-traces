"""Analyse de l'étape 1, selon preenregistrement-etape-1.md (sections 3 à 7).

Usage : uv run python scripts/analyser_etape1.py [--niveaux r025,r1,r4]
Entrées : configs/plan_etape1.yaml ; runs/<nom>/{resultat.json, stats.json, lignes.npz, expositions.npz,
          normes_init.npy, taux.npy, eval.npy, config.json, lancement.json} ; frequences/ ; verifications/tests/
Sorties : rapports/etape-1-valeurs.json   toutes les valeurs nommées
          rapports/etape-1-tableaux.md    tableaux complets
          rapports/figures/etape-1-*.png
          rapports/etape-1.md             rapports/etape-1.gabarit.md avec les {{valeurs}} remplacées
Les calculs sont dans scripts/grille.py (testés sur données synthétiques, tests/test_grille.py).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import grille as G
from analyser_etape0 import (CATEG, DISCRET, ENCRE, ENCRE2, NOMS_EMB, charger, fmt, maj, mesures_embeddings, nom_lisible)
from enregistrer_tests import CHEMINS_ENTRAINEMENT_ETAPE1 as CHEMINS_ENTRAINEMENT, git  # chemins contrôlés à l'étape 1
from odometre import stats
from sante_etape1 import cellules, entropie_unigramme, sante

RACINE = Path(__file__).resolve().parent.parent
COMMIT_ETAPE0 = "08b0b76"
BUDGETS = (1, 2, 4, 8, 16)
EN_LOG = ("frobenius", "spectrale", "rang_stable", "rang_effectif")
EMB = ("emb.rho_poids", "emb.fraction_plancher", "emb.log10_front_ref", "emb.log2_D_comptage")
NORMES = ("frobenius", "spectrale")
COULEUR_NIVEAU = {"r025": "#86b6ef", "r1": "#2a78d6", "r2": "#1c5cab", "r4": "#0d366b"}
NOMS_MODELES = {"M0": "constante", "MD": "D seul", "Mrho": "ρ seul", "Mlam": "λ seul", "M2": "deux variables"}
NOMS_EST = {"perte": "inversion de la perte d'évaluation", "multi": "plusieurs statistiques (préenregistré)",
            "multi_groupe": "plusieurs statistiques, sélection groupée (exploratoire, E16)",
            "compose_poids": "composé, ρ̂ poids seuls", "compose_ref": "composé, ρ̂ référence",
            "compose_vrai_lambda": "diagnostic : ρ̂ poids seuls et vrai λ", "compose_vrai_rho": "diagnostic : vrai ρ et λ̂",
            "ne_sait_rien": "ne sait rien (budget médian)"}


def valeur_stat(r: dict, k: str) -> float:
    """Valeur d'une statistique sur son échelle d'analyse (préenregistrement, section 4)."""
    if k == "perte":
        return r["res"]["perte_eval"]
    if k == "emb.rho_poids":
        return r["emb"]["rho_poids"]
    if k == "emb.fraction_plancher":
        return r["emb"]["fraction_plancher"]
    if k == "emb.log10_front_ref":
        v = r["emb"]["front_ref"]
        return math.log10(v) if v and v > 0 else math.nan
    if k == "emb.log2_D_comptage":
        v = r["emb"]["D_comptage"]
        return math.log2(v) if math.isfinite(v) and v > 0 else math.nan
    v = r["stats"][k]
    return math.log(v) if k.rsplit(".", 1)[1] in EN_LOG else v


def nom_est(e: str) -> str:
    return nom_lisible(e[5:]) if e.startswith("stat:") else NOMS_EST[e]


def ouinon(b) -> str:
    return "—" if b is None else ("oui" if b else "non")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="configs/plan_etape1.yaml")
    ap.add_argument("--niveaux", default="r025,r1,r4", help="niveaux de la grille analysée (r025,r1,r2 si le repli est déclenché)")
    ap.add_argument("--racine", default=None, help="dossier des runs (défaut : celui du plan)")
    ap.add_argument("--sorties", default="etape-1")
    ap.add_argument("--dossier_sorties", default=None, help="défaut : rapports/")
    ap.add_argument("--n_boot", type=int, default=G.N_BOOT)
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / a.plan).read_text())
    cfg = yaml.safe_load((RACINE / plan["config"]).read_text())
    racine = Path(a.racine) if a.racine else RACINE / plan["racine"]
    rapports = Path(a.dossier_sorties) if a.dossier_sorties else RACINE / "rapports"
    fig_dir = rapports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    niveaux = a.niveaux.split(",")
    sigma, d = cfg["modele"]["sigma_init"], cfg["modele"]["d"]
    eta, unite = cfg["optim"]["eta_pic"], cfg["budget"]["pas_unite"]
    c_ref = np.load(RACINE / "frequences" / "comptes_ref.npy")
    f_ref = c_ref / c_ref.sum()
    V: dict = {"date_analyse": time.strftime("%Y-%m-%d"), "niveaux": niveaux, "repli": niveaux != ["r025", "r1", "r4"]}
    # ajout du 18 novembre 2026 (deviations.md, E21) : valeurs de la revérification citées par le rapport
    f_revue = RACINE / "verifications" / "revue-etape-1.json"
    V["revue"] = json.loads(f_revue.read_text()) if f_revue.exists() else {}

    # ------------------------------------------------------------------ chargement
    cel = cellules(plan)                                   # (niveau, budget, échelle) -> nom
    noms_nouveaux = {r["nom"] for r in plan["runs"]}
    cache: dict[str, dict] = {}

    def lire(nom: str) -> dict | None:
        if nom not in cache:
            r = charger(racine, nom)
            if r is not None:
                r["emb"] = mesures_embeddings(r, c_ref, f_ref, sigma, d)
                r["config"] = json.loads((racine / nom / "config.json").read_text())
            cache[nom] = r
        return cache[nom]

    echelles = sorted({k for (_, _, k) in cel})
    completes = [k for k in echelles if all(lire(cel[(n, b, k)]) is not None for n in niveaux for b in BUDGETS)]
    V["echelles_completes"], V["n_echelles"] = completes, len(completes)
    if len(completes) < 2:
        raise SystemExit(f"échelles complètes : {completes} ; il en faut deux pour analyser (préenregistrement, 2.4)")
    modeles = [(n, b, k) for n in niveaux for b in BUDGETS for k in completes]
    runs = [lire(cel[m]) for m in modeles]
    g = G.Grille([m[0] for m in modeles], [m[1] for m in modeles], [m[2] for m in modeles],
                 [r["res"]["rho"] for r in runs], [r["res"]["lam"] for r in runs])
    V["n_modeles_grille"], V["n_groupes_graine"], V["n_cellules"] = len(g), len(np.unique(g.groupe)), len(np.unique(g.cellule))
    nouveaux_tous = [lire(n) for n in sorted(noms_nouveaux) if lire(n) is not None]       # tous les runs entraînés à l'étape 1
    nouveaux = [r for r, m in zip(runs, modeles) if cel[m] in noms_nouveaux]
    V["n_runs_etape1"], V["n_runs_etape1_dans_grille"] = len(nouveaux_tous), len(nouveaux)
    V["n_runs_reutilises"] = len(runs) - len(nouveaux)
    V["runs_hors_analyse"] = sorted(r["nom"] for r in nouveaux_tous if r["nom"] not in {x["nom"] for x in runs})
    V["duree_etape1_h"] = sum(r["res"]["duree_s"] for r in nouveaux_tous) / 3600
    V["debit_moyen"] = sum(r["res"]["tokens_D"] for r in nouveaux_tous) / sum(r["res"]["duree_s"] for r in nouveaux_tous)
    V["limite_h"] = plan["limite_h"]
    V["parametres"] = runs[0]["config"]["parametres"]
    V["parametres_M"] = V["parametres"] / 1e6
    V["parametres_corps_M"] = (V["parametres"] - 2 * cfg["modele"]["vocab"] * d) / 1e6
    D1 = unite * cfg["budget"]["lot"] * cfg["modele"]["ctx"]
    V["tokens_par_parametre_min"], V["tokens_par_parametre_max"] = D1 / V["parametres"], 16 * D1 / V["parametres"]
    V["eta_pic"] = eta
    V["lam_min"], V["lam_max"] = float(g.lam.min()), float(g.lam.max())
    V["fenetre_oubli_min_pas"] = 1.0 / (eta * V["lam_max"])
    V["rho_niveaux"] = {n: float(plan["niveaux"][n]["rho"]) for n in niveaux}

    # points hors grille : modèles de l'étape 0 (λ = 0,25) qui ne sont pas dans la grille ; point exploratoire
    dans_grille = {cel[m] for m in modeles}
    hors = [(e["facteur"], e["echelle"], lire(e["nom"])) for e in plan["hors_grille"] + [x for x in plan["existants"]]
            if e["nom"] not in dans_grille and e["echelle"] in completes and lire(e["nom"]) is not None]
    hors = list({r["nom"]: (b, k, r) for b, k, r in hors}.values())
    explo = [(e["facteur"], e["echelle"], lire(e["nom"])) for e in plan.get("exploratoire", []) if lire(e["nom"]) is not None]
    V["hors_grille"] = sorted(r["nom"] for _, _, r in hors)
    V["hors_grille_budgets"] = sorted({b for b, _, _ in hors})
    V["liste_hors_grille_budgets"] = " et ".join(f"{b}×" for b in V["hors_grille_budgets"])
    V["n_niveaux"] = len(niveaux)
    V["hors_grille_rho"] = sorted({round(r["res"]["rho"], 4) for _, _, r in hors})

    # ------------------------------------------------------------------ chaîne de mesure (section 7)
    ref_emp = {c: git("rev-parse", f"{COMMIT_ETAPE0}:{c}") for c in CHEMINS_ENTRAINEMENT}
    tests = {}
    for f in sorted((RACINE / "verifications" / "tests").glob("*.json")):
        tests[str(f.relative_to(RACINE))] = json.loads(f.read_text())
    pb = {i: [] for i in range(1, 7)}
    lancements_sales, reprises, n_lanc = [], [], 0
    ecart_chaine, ecart_rho = 0.0, 0.0
    for r in nouveaux_tous:
        nom, res = r["nom"], r["res"]
        niveau = next(x["niveau"] for x in plan["runs"] if x["nom"] == nom)
        b, k = res["facteur"], (res["graine"] - res["facteur"]) // 1000
        ecart_chaine = max(ecart_chaine, abs(r["emb"]["chaine_ecart_median"]))
        if abs(r["emb"]["chaine_ecart_median"]) > 1e-3:
            pb[1].append(nom)
        if int(r["expo"]["entree"].sum()) != res["tokens_D"]:
            pb[2].append(nom)
        e_rho = abs(res["rho"] / plan["niveaux"][niveau]["rho"] - 1)
        ecart_rho = max(ecart_rho, e_rho)
        if e_rho > 1e-9:
            pb[3].append(nom)
        jumeau = charger(racine, f"b{b:02d}_g{k}")
        if jumeau is None or not all(np.array_equal(r["expo"][c], jumeau["expo"][c]) for c in r["expo"]) \
                or not np.array_equal(r["init"], jumeau["init"]):
            pb[4].append(nom)
        f_l = racine / nom / "lancement.json"
        if not f_l.exists():
            pb[6].append(nom)
            pb[5].append(nom)
            continue
        lanc = json.loads(f_l.read_text())
        n_lanc += len(lanc)
        commit_run = r["config"]["commit"]
        ok5 = "+modifs" not in commit_run and "+modifs" not in res["commit"]
        for x in lanc:
            t = tests.get(x["enregistrement_tests"])
            ok5 = ok5 and x["empreintes"] == ref_emp and t is not None and t["reussi"] and t["empreintes"] == ref_emp
            if not x["arbre_propre_hors_sorties_de_runs"]:
                lancements_sales.append({"run": nom, "date": x["date"], "suivis_modifies": x["suivis_modifies"],
                                         "non_suivis": [p for p in x["non_suivis"] if not p.startswith(("runs/", "verifications/"))]})
            if x["reprise"]:
                reprises.append(nom)
        ok5 = ok5 and all(git("rev-parse", f"{commit_run[:40]}:{c}") == ref_emp[c] for c in CHEMINS_ENTRAINEMENT)
        for cle in ("torch", "numpy", "python", "appareil"):
            ok5 = ok5 and r["config"][cle] == lire("b01_g0")["config"][cle]
        if not ok5:
            pb[5].append(nom)
    libelles = {1: "1. lignes jamais vues contre Π(1 − ηλ)", 2: "2. comptes d'entrée = pas × lot × contexte",
                3: "3. ρ journalisé = ρ cible du niveau", 4: "4. appariement : mêmes expositions et même initialisation que le modèle de l'étape 0",
                5: f"5. code d'entraînement identique à {COMMIT_ETAPE0}, testé, versions identiques", 6: "6. trace de lancement présente"}
    details = {1: f"écart médian relatif max {ecart_chaine:.1e}", 2: "vérifié sur tous les runs", 3: f"écart relatif max {ecart_rho:.1e}",
               4: "comptes d'exposition et normes initiales identiques", 5: "empreintes git de src, de la recette et des dépendances ; enregistrement de tests réussi",
               6: f"{n_lanc} lancements tracés"}
    V["criteres"] = [{"critere": libelles[i], "casse": bool(pb[i]), "detail": details[i] if not pb[i] else "en défaut : " + ", ".join(pb[i])} for i in range(1, 7)]
    V["chaine_cassee"] = any(pb[i] for i in pb)
    V["chaine_ecart_median_max"], V["rho_ecart_relatif_max"] = ecart_chaine, ecart_rho
    V["n_lancements"], V["n_lancements_arbre_non_propre"] = n_lanc, len(lancements_sales)
    V["lancements_arbre_non_propre"] = lancements_sales
    V["liste_lancements_arbre_non_propre"] = " ; ".join(f"{x['run']} ({', '.join(x['suivis_modifies'] + x['non_suivis'])})" for x in lancements_sales) or "aucun"
    V["runs_repris"] = sorted(set(reprises))
    V["liste_runs_repris"] = ", ".join(V["runs_repris"]) or "aucun"
    V["commits_des_runs"] = sorted({r["config"]["commit"][:7] for r in nouveaux_tous})
    V["liste_commits_des_runs"] = ", ".join(f"`{c}`" for c in V["commits_des_runs"])
    t_ok = [t for t in tests.values() if t["reussi"] and t["empreintes"] == ref_emp]
    V["tests"] = {"n_enregistrements": len(tests), "n_reussis_pour_ce_code": len(t_ok),
                  "resume": t_ok[0]["resume"] if t_ok else "aucun", "commit": t_ok[0]["commit"][:7] if t_ok else "—",
                  "date": t_ok[0]["date"] if t_ok else "—",
                  "ne_modifient_aucun_fichier_suivi": all(t["tests_ne_modifient_aucun_fichier_suivi"] for t in t_ok) if t_ok else None,
                  "non_determinisme_ecart_relatif_norme": (t_ok[0]["non_determinisme_mps"] or {}).get("meme_graine", {}).get("ecart_relatif_norme") if t_ok else None}

    # ------------------------------------------------------------------ santé des niveaux (section 3)
    entropie = entropie_unigramme(RACINE / "frequences")
    V["entropie_unigramme_eval"] = entropie
    S = sante(plan, racine, entropie, completes)
    V["sante"] = {n: S[n] for n in niveaux}
    V["niveaux_malsains"] = [n for n in niveaux if not S[n]["sain"]]
    V["tous_niveaux_sains"] = not V["niveaux_malsains"]
    perte = np.array([r["res"]["perte_eval"] for r in runs])
    P = {n: {b: perte[(g.niveau == n) & (g.b == b)] for b in BUDGETS} for n in niveaux}
    V["perte"] = {n: {"moyennes": [float(P[n][b].mean()) for b in BUDGETS], "ecarts_types": [float(P[n][b].std(ddof=1)) for b in BUDGETS]} for n in niveaux}

    # ------------------------------------------------------------------ statistiques
    cles = [f"{t}.{s}" for t in stats.TYPES_COUCHE + stats.UNIQUES for s in stats.STATS] + list(EMB)
    Y = {k: np.array([valeur_stat(r, k) for r in runs]) for k in cles}
    exclues = [k for k in cles if not np.all(np.isfinite(Y[k]))]
    retenues = [k for k in cles if k not in exclues]
    V["n_stats"], V["n_stats_retenues"], V["stats_exclues"] = len(cles), len(retenues), exclues
    V["liste_stats_exclues"] = " ; ".join(nom_lisible(k) for k in exclues) or "aucune"

    # --- 5.1 effet de D à ρ fixe, effet de la recette à D égal
    A1 = {k: {n: G.separation_dans_niveau(g, Y[k], n) for n in niveaux} for k in retenues}
    V["n_separent_par_niveau"] = {n: sum(1 for k in retenues if A1[k][n]["separe"]) for n in niveaux}
    V["n_separent_trois_niveaux"] = sum(1 for k in retenues if all(A1[k][n]["separe"] for n in niveaux))
    V["n_separent_aucun_niveau"] = sum(1 for k in retenues if not any(A1[k][n]["separe"] for n in niveaux))
    paires = list(zip(niveaux[:-1], niveaux[1:]))
    A1b = {k: {f"{x}-{y}": G.effet_recette_apparie(g, Y[k], x, y) for x, y in paires} for k in retenues}
    V["n_effet_recette"] = {p: sum(1 for k in retenues if min(A1b[k][p]["effet_reduit"]) >= G.SEUIL_DPRIME) for p in A1b[retenues[0]]}
    V["n_effet_recette_toutes_paires"] = sum(1 for k in retenues if all(min(A1b[k][p]["effet_reduit"]) >= G.SEUIL_DPRIME for p in A1b[k]))

    # --- 5.2 ce que la statistique lit
    def lecture(y: np.ndarray, cle) -> dict:
        vc = G.validation_croisee(g, y)
        c = G.classer(vc["E"], vc["R2"])
        pts = lambda L: [{"b": b, "k": k, "rho": r["res"]["rho"], "lam": r["res"]["lam"], "y": valeur_stat(r, cle)} for b, k, r in L]
        hg = G.hors_grille(g, y, vc["s"], pts(hors)) if hors else {"E": {m: math.nan for m in G.MODELES}}
        ex = G.hors_grille(g, y, vc["s"], pts(explo)) if explo else {"E": {m: math.nan for m in G.MODELES}}
        conf = None
        if c["variable"] is not None and hors:
            mod = {v: m for m, v in G.VARIABLE.items()}[c["variable"]]
            conf = bool(hg["E"][mod] == min(hg["E"][m] for m in G.VARIABLE))
        return {"s": vc["s"], "E": vc["E"], "R2": vc["R2"], **c, "hors_grille_E": hg["E"], "exploratoire_E": ex["E"], "confirme_hors_grille": conf}

    A2 = {k: lecture(Y[k], k) for k in retenues}
    A2_perte = lecture(perte, "perte")
    V["ddl_s"] = int(G.ecart_type_groupe(perte, g.cellule)[1])
    classes = ("horloge de durée", "mesure de ρ", "mesure de la recette", "mixte", "insensible")
    V["n_classe"] = {c: sum(1 for k in retenues if A2[k]["classe"] == c) for c in classes}
    V["n_classe_pure"] = {c: sum(1 for k in retenues if A2[k]["classe"] == c and A2[k]["mention"] == "pure") for c in classes[:3]}
    V["liste_classe"] = {c: " ; ".join(nom_lisible(k) for k in sorted((k for k in retenues if A2[k]["classe"] == c), key=lambda k: A2[k]["E"][{"horloge de durée": "MD", "mesure de ρ": "Mrho", "mesure de la recette": "Mlam"}.get(c, "M2")])) or "aucune" for c in classes}
    V["n_classees_une_variable"] = sum(V["n_classe"][c] for c in classes[:3])
    V["n_confirmees_hors_grille"] = sum(1 for k in retenues if A2[k]["confirme_hors_grille"])
    V["n_mixtes_M2_adequat"] = sum(1 for k in retenues if A2[k]["classe"] == "mixte" and A2[k]["E"]["M2"] <= G.SEUIL_E)
    V["n_mixtes_M2_R2_090"] = sum(1 for k in retenues if A2[k]["classe"] == "mixte" and A2[k]["R2"]["M2"] >= G.SEUIL_R2)
    normes = [k for k in retenues if k.rsplit(".", 1)[1] in NORMES]
    V["n_normes"] = len(normes)
    V["n_normes_classe"] = {c: sum(1 for k in normes if A2[k]["classe"] == c) for c in classes}
    V["perte_lecture"] = {kk: vv for kk, vv in A2_perte.items()}

    # --- 5.3 estimer D à recette non vue
    rho_poids = np.array([r["emb"]["rho_poids"] for r in runs])
    rho_ref = np.array([r["emb"]["rho_ref"] for r in runs])
    est = G.estimer_recette_non_vue(g, {k: Y[k] for k in retenues}, perte, rho_poids, rho_ref, eta, unite)
    U, choix = est["u_hat"], est["choix"]
    R = {e: G.resume_erreurs(g, U[e]) for e in U}
    C = {e: G.comparer_a_la_perte(g, U[e], U["perte"], a.n_boot) for e in U if e != "perte"}
    K = {e: G.complete_la_perte(g, U[e], U["perte"], a.n_boot) for e in U if e != "perte"}
    decisifs = [f"stat:{k}" for k in retenues] + ["multi", "compose_poids"]
    survivants = [e for e in decisifs if R[e]["survit"]]
    V["n_stats_survivent"] = sum(1 for e in survivants if e.startswith("stat:"))
    V["survivants"] = survivants
    V["liste_survivants"] = " ; ".join(nom_est(e) for e in sorted(survivants, key=lambda e: R[e]["mediane"])) or "aucun"
    V["n_survivants"] = len(survivants)
    V["survivants_battent"] = [e for e in survivants if C[e]["bat"]]
    V["survivants_completent"] = [e for e in survivants if K[e]["complete"]]
    V["n_survivants_battent"], V["n_survivants_completent"] = len(V["survivants_battent"]), len(V["survivants_completent"])
    V["n_stats_etalonnables"] = sum(1 for k in retenues if R[f"stat:{k}"]["etalonnable"])
    V["n_stats_mieux_que_rien"] = sum(1 for k in retenues if R[f"stat:{k}"]["etalonnable"] and R[f"stat:{k}"]["mediane"] < R["ne_sait_rien"]["mediane"])
    etal = sorted((k for k in retenues if R[f"stat:{k}"]["etalonnable"]), key=lambda k: R[f"stat:{k}"]["mediane"])
    V["meilleure_stat"] = ({"cle": etal[0], "nom": nom_lisible(etal[0]), "mediane": R[f"stat:{etal[0]}"]["mediane"], "max": R[f"stat:{etal[0]}"]["max"],
                            "survit": R[f"stat:{etal[0]}"]["survit"], "classe": A2[etal[0]]["classe"]} if etal else None)

    def aux_bornes(e: str) -> int:
        """Ajout après résultats (deviations.md, E19) : estimations ramenées à une borne de [0,5× ; 32×]."""
        return int(np.sum((U[e] <= G.BORNES_U[0]) | (U[e] >= G.BORNES_U[1])))

    def fiche(e: str) -> dict:
        r = R[e]
        out = {"nom": nom_est(e), "etalonnable": r["etalonnable"], "mediane": r["mediane"], "max": r["max"], "survit": r["survit"],
               "par_rotation": {n: r["par_rotation"][n] for n in niveaux}, "n_bornes": aux_bornes(e)}
        if e in C and C[e]["defini"]:
            out.update({"difference_moyenne": C[e]["difference_moyenne"], "ic95": list(C[e]["ic95"]), "bat": C[e]["bat"],
                        "mediane_combinaison": K[e]["mediane_combinaison"], "complete": K[e]["complete"], "ic95_combinaison": list(K[e]["ic95"])})
        return out

    principaux = ["perte", "ne_sait_rien", "multi", "compose_poids", "compose_ref", "multi_groupe", "compose_vrai_lambda", "compose_vrai_rho"]
    V["est"] = {e: fiche(e) for e in principaux}
    V["choix"] = {n: {"etalonnage": choix[n]["etalonnage"], "multi": [nom_lisible(k) for k in choix[n]["multi"]],
                      "multi_groupe": [nom_lisible(k) for k in choix[n]["multi_groupe"]],
                      "lecteur_lambda": nom_lisible(choix[n]["lecteur_lambda"]) if choix[n]["lecteur_lambda"] else "aucune",
                      "lecteur_lambda_classe": (A2[choix[n]["lecteur_lambda"]]["classe"] if choix[n]["lecteur_lambda"] else "—"),
                      "lecteur_lambda_critere": choix[n]["lecteur_lambda_critere"], "multi_critere": choix[n]["multi_critere"][-1],
                      "multi_groupe_critere": choix[n]["multi_groupe_critere"]} for n in niveaux}
    V["compose_existe"] = all(choix[n]["lecteur_lambda"] is not None for n in niveaux)

    # --- 5.4 corrélation des erreurs
    pour_corr = ["multi", "compose_poids"] + sorted((e for e in survivants if e.startswith("stat:")), key=lambda e: R[e]["mediane"])[:6]
    COR = {e: G.correlation_erreurs(g, U[e], U["perte"], a.n_boot) for e in pour_corr}
    V["correlation"] = {e: ({"nom": nom_est(e), **{kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in COR[e].items()}}) for e in pour_corr}

    # --- décision (section 6)
    if V["chaine_cassee"]:
        V["decision"] = "CHAÎNE CASSÉE : aucun résultat interprété"
    elif V["survivants_battent"] or V["survivants_completent"]:
        V["decision"] = "RÉSULTAT POSITIF"
    elif survivants:
        V["decision"] = "SURVIE SANS AVANTAGE"
    else:
        V["decision"] = "CARTE DE L'IDENTIFIABLE"
    normes_horloges = [k for k in normes if A2[k]["classe"] == "horloge de durée" and R[f"stat:{k}"]["survit"]]
    V["P1_refutee"] = bool(normes_horloges)
    V["P1"] = "réfutée" if normes_horloges else "non réfutée"
    V["liste_normes_horloges"] = " ; ".join(nom_lisible(k) for k in normes_horloges) or "aucune"
    V["exploratoire_seul_survit"] = bool(not survivants and R["multi_groupe"]["survit"])

    # ------------------------------------------------------------------ tableaux du rapport
    ent = " | ".join(f"{b}×" for b in BUDGETS)
    V["tableau_grille"] = "\n".join(
        [f"| Niveau | ρ | | {ent} |", "|---|---|---|" + "---|" * len(BUDGETS)]
        + [ligne for n in niveaux for ligne in (
            f"| {n} | {fmt(V['rho_niveaux'][n], '.4f')} | λ | " + " | ".join(fmt(float(g.lam[(g.niveau == n) & (g.b == b)][0]), ".4g") for b in BUDGETS) + " |",
            f"| | | perte | " + " | ".join(f"{fmt(float(P[n][b].mean()), '.3f')} ± {fmt(float(P[n][b].std(ddof=1)), '.3f')}" for b in BUDGETS) + " |")])
    V["tableau_criteres"] = "\n".join(["| Critère | Cassé | Mesure |", "|---|---|---|"] + [f"| {c['critere']} | {'OUI' if c['casse'] else 'non'} | {c['detail'].replace('.', ',')} |" for c in V["criteres"]])
    V["tableau_sante"] = "\n".join(
        ["| Niveau | ρ | S1 : perte maximale (entropie unigramme " + fmt(entropie, ".3f") + ") | S2 : décroissance stricte | S3 : écart-type max / plus petit écart | S4 : pertes finies | Sain |", "|---|---|---|---|---|---|---|"]
        + [f"| {n} | {fmt(V['rho_niveaux'][n], '.4f')} | {fmt(S[n]['perte_max'], '.3f')} | {ouinon(S[n]['S2_decroissance_stricte'])} | {fmt(S[n]['ecart_type_max'], '.3f')} / {fmt(S[n]['plus_petit_ecart'], '.3f')} | {ouinon(S[n]['S4_aucune_perte_non_finie'])} | {ouinon(S[n]['sain'])} |" for n in niveaux])
    lettres = {"horloge de durée": "D", "mesure de ρ": "ρ", "mesure de la recette": "λ"}
    V["tableau_classes"] = "\n".join(
        ["| Classe | Statistiques | dont pures | dont normes |", "|---|---|---|---|"]
        + [f"| {maj(c)} | {V['n_classe'][c]} | {V['n_classe_pure'].get(c, '—')} | {V['n_normes_classe'][c]} |" for c in classes])

    def ligne_lecture(nom: str, x: dict) -> str:
        return (f"| {nom} | {x['classe']}{' (' + x['mention'] + ')' if x['mention'] else ''} | " + " | ".join(fmt(x["E"][m], ".3g") for m in G.MODELES)
                + " | " + " | ".join(fmt(x["R2"][m], ".3f") for m in ("MD", "Mrho", "Mlam", "M2"))
                + " | " + " | ".join(fmt(x["hors_grille_E"][m], ".3g") for m in ("MD", "Mrho", "Mlam", "M2")) + f" | {ouinon(x['confirme_hors_grille'])} |")

    entete_lecture = ["| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Hors grille : E D | E ρ | E λ | E deux var. | Confirmé hors grille |",
                      "|---|" + "---|" * 15]
    remarquables = []
    for c in classes[:3]:
        mod = {"horloge de durée": "MD", "mesure de ρ": "Mrho", "mesure de la recette": "Mlam"}[c]
        remarquables += sorted((k for k in retenues if A2[k]["classe"] == c), key=lambda k: A2[k]["E"][mod])[:4]
    remarquables += sorted((k for k in retenues if A2[k]["classe"] == "mixte"), key=lambda k: -A2[k]["R2"]["M2"])[:4]
    if "emb.rho_poids" in retenues and "emb.rho_poids" not in remarquables:
        remarquables.append("emb.rho_poids")
    V["tableau_lectures"] = "\n".join(entete_lecture + [ligne_lecture(nom_lisible(k), A2[k]) for k in remarquables]
                                      + [ligne_lecture("*perte d'évaluation (repère)*", A2_perte)])

    def ligne_est(e: str) -> str:
        r = R[e]
        rot = " | ".join((fmt(r["par_rotation"][n]["mediane"], ".3f") if r["par_rotation"][n]["etalonnable"] else "non étal.") for n in niveaux)
        cmp = "—"
        if e in C and C[e]["defini"]:
            cmp = f"{fmt(C[e]['difference_moyenne'], '+.3f')} [{fmt(C[e]['ic95'][0], '+.3f')} ; {fmt(C[e]['ic95'][1], '+.3f')}]"
        return (f"| {nom_est(e)} | {rot} | {fmt(r['mediane'], '.3f')} | {fmt(r['max'], '.3f')} | {aux_bornes(e)} | {ouinon(r['survit']) if e not in ('perte', 'ne_sait_rien') else '—'} | {cmp} | "
                f"{ouinon(C[e]['bat']) if e in C and C[e]['defini'] else '—'} | {fmt(K[e]['mediane_combinaison'], '.3f') if e in K and K[e]['defini'] else '—'} | {ouinon(K[e]['complete']) if e in K and K[e]['defini'] else '—'} |")

    entete_est = ["| Estimateur | " + " | ".join(f"Médiane, test {n}" for n in niveaux) + " | Médiane, ensemble | Maximum | Aux bornes | Survit | Écart à la perte, moyenne [IC 95 %] | Bat la perte | Médiane combinée à la perte | Complète la perte |",
                  "|---|" + "---|" * (len(niveaux) + 8)]
    meilleures = [f"stat:{k}" for k in etal[:8]]
    V["tableau_estimateurs"] = "\n".join(entete_est + [ligne_est(e) for e in ["perte", "ne_sait_rien", "multi", "compose_poids"]]
                                         + [ligne_est(e) for e in meilleures])
    V["tableau_estimateurs_annexes"] = "\n".join(entete_est + [ligne_est(e) for e in ["compose_ref", "compose_vrai_lambda", "compose_vrai_rho", "multi_groupe"]])
    # ajout après résultats (deviations.md, E19) : erreur signée moyenne par niveau de test et par budget
    def ligne_signee(e: str, n: str) -> str:
        return f"| {nom_est(e)} | {n} | " + " | ".join(fmt(float(np.mean((U[e] - g.u)[(g.niveau == n) & (g.b == b)])), "+.2f") for b in BUDGETS) + " |"

    V["tableau_erreurs_signees"] = "\n".join(
        ["| Estimateur | Niveau de test | " + " | ".join(f"{b}×" for b in BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
        + [ligne_signee(e, n) for e in ("perte", "multi") for n in niveaux])
    V["n_estimations"] = int(len(g.u))
    V["tableau_choix"] = "\n".join(
        ["| Niveau de test | Étalonnage | Plusieurs statistiques : choix | Statistique choisie pour λ̂ | Sa classe (5.2) | Erreur de transfert sur log₂ λ | Sélection groupée (exploratoire) |", "|---|---|---|---|---|---|---|"]
        + [f"| {n} | {' + '.join(choix[n]['etalonnage'])} | {' ; '.join(V['choix'][n]['multi'])} | {V['choix'][n]['lecteur_lambda']} | {V['choix'][n]['lecteur_lambda_classe']} | {fmt(choix[n]['lecteur_lambda_critere'], '.3f')} | {' ; '.join(V['choix'][n]['multi_groupe'])} |" for n in niveaux])
    V["tableau_correlation"] = "\n".join(
        ["| Estimateur par les poids | Pearson [IC 95 %] | Spearman [IC 95 %] | Médiane seul | Médiane de la combinaison | Médiane de la perte seule |", "|---|---|---|---|---|---|"]
        + [(f"| {nom_est(e)} | {fmt(COR[e]['pearson'], '+.2f')} [{fmt(COR[e]['pearson_ic95'][0], '+.2f')} ; {fmt(COR[e]['pearson_ic95'][1], '+.2f')}] | "
            f"{fmt(COR[e]['spearman'], '+.2f')} [{fmt(COR[e]['spearman_ic95'][0], '+.2f')} ; {fmt(COR[e]['spearman_ic95'][1], '+.2f')}] | {fmt(R[e]['mediane'], '.3f')} | {fmt(K[e]['mediane_combinaison'], '.3f')} | {fmt(R['perte']['mediane'], '.3f')} |"
            if COR[e]["defini"] else f"| {nom_est(e)} | non défini | non défini | — | — | — |") for e in pour_corr])

    # ------------------------------------------------------------------ tableaux complets
    T = [f"# Étape 1 — tableaux complets\n\nProduit par `uv run python scripts/analyser_etape1.py`. Ne pas modifier à la main.\n"]
    T.append("## Modèles de la grille\n\n| Run | Niveau | Budget | Échelle | Graine | λ | ρ | Perte d'éval. | ± err. type | ρ̂ poids | ρ̂ référence | Entraîné à l'étape | Durée (min) | Commit |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, r in zip(modeles, runs):
        s = r["res"]
        T.append(f"| {r['nom']} | {m[0]} | {m[1]}× | {m[2]} | {s['graine']} | {fmt(s['lam'], '.5g')} | {fmt(s['rho'], '.4f')} | {fmt(s['perte_eval'], '.4f')} | {fmt(s['perte_eval_erreur_type'], '.4f')} | "
                 f"{fmt(r['emb']['rho_poids'], '.4f')} | {fmt(r['emb']['rho_ref'], '.4f')} | {1 if r['nom'] in noms_nouveaux else 0} | {fmt(s['duree_s'] / 60, '.1f')} | {r['config']['commit'][:7]} |")
    if V["runs_hors_analyse"]:
        T.append("\n## Runs de l'étape 1 hors analyse\n\n| Run | λ | ρ | Perte d'éval. |\n|---|---|---|---|")
        for r in nouveaux_tous:
            if r["nom"] in V["runs_hors_analyse"]:
                T.append(f"| {r['nom']} | {fmt(r['res']['lam'], '.5g')} | {fmt(r['res']['rho'], '.4f')} | {fmt(r['res']['perte_eval'], '.4f')} |")
    T.append("\n## Lancements\n\n| Run | Date | Commit | Arbre propre | Propre hors sorties de runs | Fichiers suivis modifiés | Reprise | Enregistrement de tests |\n|---|---|---|---|---|---|---|---|")
    for r in nouveaux_tous:
        f_l = racine / r["nom"] / "lancement.json"
        for x in (json.loads(f_l.read_text()) if f_l.exists() else []):
            T.append(f"| {r['nom']} | {x['date']} | {x['commit'][:7]} | {ouinon(x['arbre_propre'])} | {ouinon(x['arbre_propre_hors_sorties_de_runs'])} | {', '.join(x['suivis_modifies']) or '—'} | {ouinon(x['reprise'])} | {x['enregistrement_tests'].split('/')[-1]} |")
    T.append("\n## 5.1 Effet de D à ρ fixe\n\nd′ minimal sur les quatre paires de budgets adjacents, par niveau ; « sépare » : monotone et d′ ≥ 3 partout.\n\n| Statistique | " + " | ".join(f"d′ min {n} | monotone {n} | sépare {n}" for n in niveaux) + " |\n|---|" + "---|" * (3 * len(niveaux)))
    for k in retenues:
        T.append(f"| {nom_lisible(k)} | " + " | ".join(f"{fmt(min(A1[k][n]['dprime']), '.3g')} | {ouinon(A1[k][n]['monotone'])} | {ouinon(A1[k][n]['separe'])}" for n in niveaux) + " |")
    T.append("\n## 5.1 Effet de la recette à D égal (différences appariées)\n\nEffet réduit minimal sur les cinq budgets : |différence moyenne| / écart-type groupé des différences.\n\n| Statistique | " + " | ".join(p for p in A1b[retenues[0]]) + " |\n|---|" + "---|" * len(paires))
    for k in retenues:
        T.append(f"| {nom_lisible(k)} | " + " | ".join(fmt(min(A1b[k][p]["effet_reduit"]), ".3g") for p in A1b[k]) + " |")
    T.append("\n## 5.2 Ce que chaque statistique lit\n\nE : racine de la moyenne des erreurs réduites au carré (1 = bruit de graine). R² : part expliquée au-delà du bruit de graine.\n\n" + "\n".join(entete_lecture))
    ordre_classe = {c: i for i, c in enumerate(classes)}
    for k in sorted(retenues, key=lambda k: (ordre_classe[A2[k]["classe"]], -max(A2[k]["R2"][m] if math.isfinite(A2[k]["R2"][m]) else -9 for m in ("MD", "Mrho", "Mlam")))):
        T.append(ligne_lecture(nom_lisible(k), A2[k]))
    T.append(ligne_lecture("*perte d'évaluation (repère)*", A2_perte))
    if explo:
        T.append("\n## 5.2 Point exploratoire (" + ", ".join(r["nom"] for _, _, r in explo) + ")\n\nErreur réduite de chaque modèle, hors de la plage de la grille.\n\n| Statistique | Classe | E D | E ρ | E λ | E deux var. |\n|---|---|---|---|---|---|")
        for k in retenues:
            T.append(f"| {nom_lisible(k)} | {A2[k]['classe']} | " + " | ".join(fmt(A2[k]["exploratoire_E"][m], ".3g") for m in ("MD", "Mrho", "Mlam", "M2")) + " |")
    T.append("\n## 5.3 Estimer D à recette non vue\n\n|log₂(D̂/D)| en doublements.\n\n" + "\n".join(entete_est))
    for e in ["perte", "ne_sait_rien", "multi", "compose_poids", "compose_ref", "compose_vrai_lambda", "compose_vrai_rho", "multi_groupe"]:
        T.append(ligne_est(e))
    for k in sorted(retenues, key=lambda k: (not R[f"stat:{k}"]["etalonnable"], R[f"stat:{k}"]["mediane_sur_etalonnables"])):
        T.append(ligne_est(f"stat:{k}"))
    T.append("\n## 5.3 Erreur signée log₂(D̂/D) par modèle\n\n| Run | Niveau | Budget | perte | plusieurs stat. | composé (poids) | composé (réf.) | sélection groupée |\n|---|---|---|---|---|---|---|---|")
    for i, (m, r) in enumerate(zip(modeles, runs)):
        T.append(f"| {r['nom']} | {m[0]} | {m[1]}× | " + " | ".join(fmt(float(U[e][i] - g.u[i]), "+.3f") for e in ("perte", "multi", "compose_poids", "compose_ref", "multi_groupe")) + " |")
    T.append("\n## Critères de chaîne cassée\n\n" + V["tableau_criteres"])
    (rapports / f"{a.sorties}-tableaux.md").write_text("\n".join(T) + "\n")

    # ------------------------------------------------------------------ figures
    xb = np.array(BUDGETS, dtype=float)

    def axe_budget(ax):
        ax.set_xscale("log", base=2)
        ax.set_xticks(xb)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("budget D")

    def etiq(n):
        return f"ρ = {fmt(V['rho_niveaux'][n], '.2f')}"

    # perte par niveau
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    for n in niveaux:
        m = g.niveau == n
        ax.scatter(g.b[m], perte[m], s=12, color=COULEUR_NIVEAU[n], alpha=0.5, linewidths=0)
        ax.plot(xb, V["perte"][n]["moyennes"], color=COULEUR_NIVEAU[n], marker="o", label=etiq(n))
    if hors:
        ax.scatter([b for b, _, _ in hors], [r["res"]["perte_eval"] for _, _, r in hors], s=22, marker="D", facecolors="none", edgecolors=CATEG[1], linewidths=1.0, label="hors grille (λ = 0,25)", zorder=3)
    axe_budget(ax); ax.set_ylabel("perte d'évaluation (nats/token)"); ax.set_title("Perte d'évaluation sur la grille budget × ρ")
    ax.legend(fontsize=7.5); fig.tight_layout(); fig.savefig(fig_dir / f"{a.sorties}-perte.png"); plt.close(fig)

    # une statistique vue dans les trois directions
    def figure_trois_vues(k: str, y: np.ndarray, titre: str, chemin: Path):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
        rampe_b = ["#f4c9b5", "#f0a07c", "#eb6834", "#b84a1d", "#7a2f10"]
        for n in niveaux:                                        # contre D, une courbe par niveau de ρ
            m = g.niveau == n
            axes[0].scatter(g.b[m], y[m], s=10, color=COULEUR_NIVEAU[n], alpha=0.45, linewidths=0)
            axes[0].plot(xb, [y[m & (g.b == b)].mean() for b in BUDGETS], color=COULEUR_NIVEAU[n], marker="o", markersize=3.5, label=etiq(n))
        for j, b in enumerate(BUDGETS):                          # contre ρ et contre λ, une courbe par budget
            m = g.b == b
            for ax, x in ((axes[1], g.rho), (axes[2], g.lam)):
                o = np.argsort(x[m])
                xs, ys = x[m][o], y[m][o]
                ax.scatter(xs, ys, s=10, color=rampe_b[j], alpha=0.45, linewidths=0)
                niv = np.unique(np.round(np.log2(xs), 2))
                ax.plot([2 ** v for v in niv], [ys[np.round(np.log2(xs), 2) == v].mean() for v in niv], color=rampe_b[j], marker="o", markersize=3.5, label=f"{b}×")
        axe_budget(axes[0]); axes[0].set_title("contre D"); axes[0].legend(fontsize=7, title="niveau", title_fontsize=7)
        for ax, t, xl in ((axes[1], "contre ρ", "ρ"), (axes[2], "contre λ", "λ")):
            ax.set_xscale("log", base=2); ax.set_title(t); ax.set_xlabel(xl)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, ".3g")))
        axes[2].legend(fontsize=7, title="budget", title_fontsize=7, ncol=2)
        axes[0].set_ylabel(titre)
        fig.suptitle(f"{maj(titre)} : les mêmes modèles vus contre D, contre ρ et contre λ", fontsize=8.5, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(chemin); plt.close(fig)

    V["figures_vues"] = []
    for c in classes[:4]:
        mod = {"horloge de durée": "MD", "mesure de ρ": "Mrho", "mesure de la recette": "Mlam", "mixte": "M2"}[c]
        cand = sorted((k for k in retenues if A2[k]["classe"] == c), key=lambda k: -A2[k]["R2"][mod] if c == "mixte" else A2[k]["E"][mod])
        if cand:
            k = cand[0]
            nomf = f"{a.sorties}-vues-{k.replace('.', '_')}.png"
            figure_trois_vues(k, Y[k], nom_lisible(k) + (" (log)" if k.rsplit(".", 1)[1] in EN_LOG else ""), fig_dir / nomf)
            V["figures_vues"].append({"classe": c, "cle": k, "nom": nom_lisible(k), "fichier": nomf})
    figure_trois_vues("perte", perte, "perte d'évaluation", fig_dir / f"{a.sorties}-vues-perte.png")
    V["bloc_figures_vues"] = "\n\n".join(f"**{maj(x['classe'])}** — exemple : {x['nom']}.\n\n![{x['nom']}](figures/{x['fichier']})" for x in V["figures_vues"])

    # carte des lectures : R² des quatre modèles pour chaque statistique
    ordre = sorted(retenues, key=lambda k: (ordre_classe[A2[k]["classe"]], -max(A2[k]["R2"][m] if math.isfinite(A2[k]["R2"][m]) else -9 for m in ("MD", "Mrho", "Mlam"))))
    M = np.array([[A2[k]["R2"][m] for m in ("MD", "Mrho", "Mlam", "M2")] for k in ordre])
    fig, ax = plt.subplots(figsize=(4.9, 0.17 * len(ordre) + 1.3))
    im = ax.imshow(np.clip(np.nan_to_num(M, nan=0.0), 0, 1), aspect="auto", vmin=0, vmax=1,
                   cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#cde2fb", "#3987e5", "#0d366b"]))
    ax.set_yticks(range(len(ordre))); ax.set_yticklabels([f"{k}  [{A2[k]['classe']}]" for k in ordre], fontsize=5.3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["D seul", "ρ seul", "λ seul", "deux var."], fontsize=7)
    for i in range(M.shape[0]):
        for j in range(4):
            v = M[i, j]
            ax.text(j, i, "—" if not math.isfinite(v) else fmt(max(v, -9.99), ".2f"), ha="center", va="center", fontsize=4.8,
                    color="#fcfcfb" if math.isfinite(v) and v > 0.6 else ENCRE, fontweight="bold" if math.isfinite(v) and v >= G.SEUIL_R2 else "normal")
    ax.grid(False); ax.set_title(f"Part expliquée au-delà du bruit de graine (R², en gras ≥ {fmt(G.SEUIL_R2, 'g')})", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(fig_dir / f"{a.sorties}-lectures.png", dpi=200); plt.close(fig)

    # erreurs des estimateurs à recette non vue
    montres = ["ne_sait_rien", "perte", "multi", "compose_poids", "compose_ref"] + ([f"stat:{etal[0]}"] if etal else [])
    fig, ax = plt.subplots(figsize=(7.2, 0.52 * len(montres) + 1.3))
    for j, e in enumerate(montres):
        for q, n in enumerate(niveaux):
            m = g.niveau == n
            v = np.abs(U[e][m] - g.u[m])
            ax.scatter(v, np.full(m.sum(), j + (q - 1) * 0.2), s=13, color=COULEUR_NIVEAU[n], alpha=0.7, linewidths=0, label=f"test {etiq(n)}" if j == 0 else None)
            if np.all(np.isfinite(v)):
                ax.plot([np.median(v)] * 2, [j + (q - 1) * 0.2 - 0.09, j + (q - 1) * 0.2 + 0.09], color=ENCRE, linewidth=1.4)
    ax.axvline(G.SEUIL_MEDIANE, color=DISCRET, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_yticks(range(len(montres))); ax.set_yticklabels([nom_est(e) for e in montres], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("|log₂(D̂/D)| à recette non vue, en doublements")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, "g")))
    ax.set_title("Erreur d'estimation de D quand le niveau de ρ est absent de l'étalonnage\n(trait : médiane de la rotation ; pointillé : seuil de survie)", fontsize=8.5)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / f"{a.sorties}-estimateurs.png"); plt.close(fig)

    # erreurs signées : poids contre perte
    paires_fig = [e for e in ("multi", "compose_poids") if np.all(np.isfinite(U[e]))]
    if paires_fig:
        fig, axes = plt.subplots(1, len(paires_fig), figsize=(4.3 * len(paires_fig), 3.9), squeeze=False)
        for ax, e in zip(axes[0], paires_fig):
            for n in niveaux:
                m = g.niveau == n
                ax.scatter(U["perte"][m] - g.u[m], U[e][m] - g.u[m], s=16, color=COULEUR_NIVEAU[n], alpha=0.75, linewidths=0, label=f"test {etiq(n)}")
            ax.axhline(0, color=DISCRET, linewidth=0.7); ax.axvline(0, color=DISCRET, linewidth=0.7)
            ax.set_xlabel("erreur signée de l'inversion de la perte (doublements)"); ax.set_ylabel("erreur signée par les poids")
            ax.set_title(nom_est(e), fontsize=8.5)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fig_dir / f"{a.sorties}-erreurs-croisees.png"); plt.close(fig)

    # ------------------------------------------------------------------ valeurs et rapport
    V["lectures"] = {k: {kk: vv for kk, vv in A2[k].items()} for k in retenues}
    V["estimation"] = {e: {"etalonnable": R[e]["etalonnable"], "mediane": R[e]["mediane"], "max": R[e]["max"], "survit": R[e]["survit"],
                           "par_rotation": R[e]["par_rotation"]} for e in U}
    V["separation"] = {k: {n: {kk: A1[k][n][kk] for kk in ("dprime", "monotone", "separe")} for n in niveaux} for k in retenues}
    (rapports / f"{a.sorties}-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))

    gabarit = RACINE / "rapports" / f"{a.sorties}.gabarit.md"
    if gabarit.exists():
        def remplacer(m):
            chemin, _, f = m.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else v[p]
            if isinstance(v, bool):
                return "oui" if v else "non"
            return fmt(v, f.strip() or ".3g") if isinstance(v, (int, float)) else str(v)
        (rapports / f"{a.sorties}.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, gabarit.read_text()))
    print(json.dumps({k: V[k] for k in ("decision", "P1", "echelles_completes", "chaine_cassee", "tous_niveaux_sains", "n_classe", "n_survivants",
                                         "liste_survivants", "n_survivants_battent", "n_survivants_completent")}, ensure_ascii=False, indent=1))
    print("perte :", {kk: V["est"]["perte"][kk] for kk in ("mediane", "max")}, "| multi :", {kk: V["est"]["multi"][kk] for kk in ("mediane", "max", "survit")},
          "| composé :", {kk: V["est"]["compose_poids"][kk] for kk in ("mediane", "max", "survit")})


if __name__ == "__main__":
    main()
