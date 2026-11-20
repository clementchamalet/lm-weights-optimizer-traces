"""Analyse de l'étape 2, selon preenregistrement-etape-2.md (sections 5 à 10).

Usage : uv run python scripts/analyser_etape2.py [--racine runs] [--dossier_sorties rapports] [--n_boot 10000]
Entrées : configs/plan_etape2.yaml, configs/estimateurs_etape2.json (estimateurs figés), rapports/etape-2-a-valeurs.json
          (partie A), runs/<nom>/{resultat.json, config.json, stats.json, stats_replie.json, lignes.npz, lignes_replie.npz,
          expositions.npz, normes_init.npy, lancement.json} ; runs/<grille>/attaque_jauge.json ; verifications/tests/
Sorties : rapports/etape-2-valeurs.json, rapports/etape-2-tableaux.md, rapports/etape-2.md (rapports/etape-2.gabarit.md
          avec les {{valeurs}} remplacées).
Aucun estimateur n'est réétalonné : ils sont lus dans configs/estimateurs_etape2.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import yaml

import etape2_commun as C
import grille as G
from analyser_etape0 import charger as charger_e0, fmt, mesures_embeddings
from enregistrer_tests import CHEMINS_ENTRAINEMENT, CHEMINS_ENTRAINEMENT_ETAPE1, git
from sante_etape1 import entropie_unigramme, sante

RACINE = C.RACINE
RECETTES = ("A", "B", "C")
COMMIT_ETAPE0 = "7d38e3f"
DECISIFS = ["multi_brut", "multi_replie", "multi_invariant", "seule:brut:q.frobenius", "seule:brut:k.frobenius",
            "seule:replie:q.frobenius", "seule:replie:k.frobenius"]
SECONDAIRES = ["seule:brut:sortie.kurtosis", "seule:replie:sortie.kurtosis"]
FAMILLE_BRUTE = [e for e in DECISIFS if e == "multi_brut" or e.startswith("seule:brut")]
FAMILLE_REPLIEE = [e for e in DECISIFS if e not in FAMILLE_BRUTE]
GRAINE_BOOT = 20261118
NOMS = {"multi_brut": "plusieurs statistiques, jeu brut", "multi_replie": "plusieurs statistiques, jeu replié",
        "multi_invariant": "plusieurs statistiques, jeu invariant total", "perte": "inversion de la perte d'évaluation",
        "ne_sait_rien": "ne sait rien (budget 4×)"}


def nom_est(e: str, EST: dict) -> str:
    if e in NOMS:
        return NOMS[e]
    _, jeu, k = e.split(":")
    return EST[e]["noms"][0] + (" (brute)" if jeu == "brut" and not k.startswith("sortie") else "")


def appliquer(e: dict, r: dict) -> float:
    """û = log₂(D̂/D_1×) d'un estimateur figé sur un run (non borné)."""
    if e["type"] == "constante":
        return e["u"]
    if e["type"] == "lineaire":
        x = [r["valeurs"][e["jeu"]][k] for k in e["stats"]]
        return C.predire_lineaire(np.array(e["coef"]), x) if all(math.isfinite(v) for v in x) else math.nan
    if not e["etalonnable"]:
        return math.nan
    v = r["perte"] if e["jeu"] == "perte" else r["valeurs"][e["jeu"]][e["stats"][0]]
    return C.lire_courbe((np.array(e["moyennes"]), np.array(e["cibles_u"])), v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=None)
    ap.add_argument("--dossier_sorties", default=None)
    ap.add_argument("--n_boot", type=int, default=G.N_BOOT)
    ap.add_argument("--essai", action="store_true", help="données factices : ne pas appliquer les critères de chaîne liés à git")
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / "configs/plan_etape2.yaml").read_text())
    FIG = json.loads((RACINE / "configs/estimateurs_etape2.json").read_text())
    EST = FIG["estimateurs"]
    racine = Path(a.racine) if a.racine else RACINE / plan["racine"]
    sorties = Path(a.dossier_sorties) if a.dossier_sorties else RACINE / "rapports"
    fr = C.Frequences()
    V: dict = {"date_analyse": time.strftime("%Y-%m-%d"), "essai": a.essai}
    # ajout du 20 novembre 2026 (deviations.md, E28) : valeurs de la revérification citées par le rapport (section 7)
    f_revue = RACINE / "verifications" / "revue-etape-2.json"
    V["revue"] = json.loads(f_revue.read_text()) if f_revue.exists() else {}
    if V["revue"]:
        paires = V["revue"]["sensibilite_paires"]
        survit = lambda p, R: p[R][0] <= 0.5 and p[R][1] < 2          # critère « survit » de l'étape 2, section 9
        V["revue_R1_suivantes"] = " ; ".join(
            f"{C.nom(p['stats'][1], 'replie')}, échoue sur {', '.join(R for R in RECETTES if not survit(p, R)) or 'aucune'}"
            for p in paires[1:])
        V["revue_R1_n_suivantes_echouent"] = sum(1 for p in paires[1:] if not all(survit(p, R) for R in RECETTES))

    # ------------------------------------------------------------------ chargement
    info = {r["nom"]: r for r in plan["runs"]}
    runs = []
    for x in plan["runs"]:
        r = C.charger_run(racine / x["nom"], fr)
        if r is not None:
            r.update({"recette": x["niveau"], "b": x["facteur"], "k": (x["graine"] - x["facteur"]) // 1000, "plan": x,
                      "config": json.loads((racine / x["nom"] / "config.json").read_text())})
            runs.append(r)
    ent = entropie_unigramme(RACINE / "frequences")
    echelles = sorted({r["k"] for r in runs})
    completes = {R: [k for k in echelles if all(any(r["recette"] == R and r["b"] == b and r["k"] == k for r in runs) for b in C.BUDGETS)] for R in RECETTES}
    V["n_runs"], V["echelles_completes"] = len(runs), completes
    V["minimum_atteint"] = all({3, 4} <= set(completes[R]) for R in RECETTES)
    V["n_runs_par_recette"] = {R: sum(1 for r in runs if r["recette"] == R) for R in RECETTES}
    V["duree_h"] = sum(r["res"]["duree_s"] for r in runs) / 3600
    V["debit_moyen"] = sum(r["res"]["tokens_D"] for r in runs) / max(1e-9, sum(r["res"]["duree_s"] for r in runs))
    V["debit_min"] = min((r["res"]["tokens_par_s"] for r in runs), default=math.nan)   # par run (E27)
    V["debit_max"] = max((r["res"]["tokens_par_s"] for r in runs), default=math.nan)
    V["min_par_unite"] = sum(r["res"]["duree_s"] for r in runs) / 60 / max(1, sum(r["b"] for r in runs))
    V["n_runs_plan"] = len(plan["runs"])
    V["runs_non_faits"] = sorted(set(info) - {r["nom"] for r in runs})
    V["liste_runs_non_faits"] = ", ".join(V["runs_non_faits"]) or "aucun"

    # ------------------------------------------------------------------ chaîne de mesure (section 6)
    pb = {i: [] for i in range(1, 7)}
    ref_emp = {c: git("rev-parse", f"{COMMIT_ETAPE0}:{c}") for c in CHEMINS_ENTRAINEMENT_ETAPE1}
    emp_C = FIG["empreinte_recette_C"]
    tests = {str(f.relative_to(RACINE)): json.loads(f.read_text()) for f in sorted((RACINE / "verifications" / "tests").glob("*.json"))}
    ecart_chaine = ecart_rho = 0.0
    reprises, sales, n_lanc = [], [], 0
    groupes: dict = {}
    for r in runs:
        nom, res, cfgr = r["nom"], r["res"], r["config"]["cfg"]
        e0 = charger_e0(racine, nom)
        emb = mesures_embeddings(e0, fr.c_ref, fr.f_ref, cfgr["modele"]["sigma_init"], cfgr["modele"]["d"])
        ecart_chaine = max(ecart_chaine, abs(emb["chaine_ecart_median"]))
        if abs(emb["chaine_ecart_median"]) > 1e-3:
            pb[1].append(nom)
        if int(e0["expo"]["entree"].sum()) != res["tokens_D"]:
            pb[2].append(nom)
        cible = plan["rho_par_budget"][r["recette"]][r["b"]]
        ecart_rho = max(ecart_rho, abs(res["rho"] / cible - 1))
        if abs(res["rho"] / cible - 1) > 1e-9:
            pb[3].append(nom)
        x = r["plan"]
        if not (cfgr["optim"]["eta_pic"] == x["eta"] and cfgr["optim"]["lam"] == x["lam"] and cfgr["optim"]["wd_gains"] == (r["recette"] != "C")):
            pb[4].append(nom)
        groupes.setdefault((r["b"], r["k"]), []).append(e0)
        f_l = racine / nom / "lancement.json"
        if not f_l.exists():
            pb[6].append(nom)
            if not a.essai:
                pb[5].append(nom)
            continue
        lanc = json.loads(f_l.read_text())
        n_lanc += len(lanc)
        if a.essai:
            continue
        commit = r["config"]["commit"]
        ok = "+modifs" not in commit and "+modifs" not in res["commit"]
        ok = ok and all(git("rev-parse", f"{commit[:40]}:{c}") == ref_emp[c] for c in CHEMINS_ENTRAINEMENT_ETAPE1)
        ok = ok and git("rev-parse", f"{commit[:40]}:configs/etape2_sans_wd_gains.yaml") == emp_C
        for l in lanc:
            t = tests.get(l["enregistrement_tests"])
            ok = ok and t is not None and t["reussi"] and t["empreintes"] == l["empreintes"] \
                and all(l["empreintes"][c] == ref_emp[c] for c in CHEMINS_ENTRAINEMENT_ETAPE1) and l["empreintes"].get("configs/etape2_sans_wd_gains.yaml") == emp_C
            if not l["arbre_propre_hors_sorties_de_runs"]:
                sales.append(f"{nom} ({', '.join(l['suivis_modifies'] + [p for p in l['non_suivis'] if not p.startswith(('runs/', 'verifications/'))])})")
            if l["reprise"]:
                reprises.append(nom)
        if not ok:
            pb[5].append(nom)
    for (b, k), L in groupes.items():
        for e0 in L[1:]:
            if not (all(np.array_equal(e0["expo"][c], L[0]["expo"][c]) for c in e0["expo"]) and np.array_equal(e0["init"], L[0]["init"])):
                pb[4].append(e0["nom"])
    lib = {1: "1. lignes jamais vues contre Π(1 − ηλ)", 2: "2. comptes d'entrée = pas × lot × contexte", 3: "3. ρ journalisé = ρ cible de la recette",
           4: "4. appariement dans les groupes de graine ; η, λ, wd_gains du plan", 5: f"5. code identique à {COMMIT_ETAPE0}, recette C à son empreinte, tests enregistrés",
           6: "6. trace de lancement présente"}
    det = {1: f"écart médian relatif max {ecart_chaine:.1e}", 2: "vérifié sur tous les runs", 3: f"écart relatif max {ecart_rho:.1e}",
           4: "expositions et normes initiales identiques dans chaque groupe ; paramètres conformes", 5: "empreintes git et enregistrement de tests vérifiés" if not a.essai else "non vérifié (essai)",
           6: f"{n_lanc} lancements tracés"}
    V["criteres"] = [{"critere": lib[i], "casse": bool(pb[i]), "detail": det[i] if not pb[i] else "en défaut : " + ", ".join(sorted(set(pb[i])))} for i in range(1, 7)]
    V["chaine_cassee"] = any(pb[i] for i in pb)
    V["runs_repris"] = ", ".join(sorted(set(reprises))) or "aucun"
    V["lancements_arbre_non_propre"] = " ; ".join(sales) or "aucun"
    V["n_lancements"] = n_lanc
    V["commits"] = ", ".join(f"`{c}`" for c in sorted({r["config"]["commit"][:7] for r in runs})) or "—"
    V["tableau_criteres"] = "\n".join(["| Critère | Cassé | Mesure |", "|---|---|---|"] + [f"| {c['critere']} | {'OUI' if c['casse'] else 'non'} | {c['detail'].replace('.', ',')} |" for c in V["criteres"]])

    # ------------------------------------------------------------------ santé (section 5)
    toutes = sorted({k for R in RECETTES for k in completes[R]})
    S = sante(plan, racine, ent, toutes) if runs else {R: {"sain": None} for R in RECETTES}
    V["sante"] = {R: S[R] for R in RECETTES}
    saines = [R for R in RECETTES if S[R].get("sain")]
    V["recettes_saines"], V["recettes_malsaines"] = saines, [R for R in RECETTES if R not in saines]
    V["liste_malsaines"] = ", ".join(V["recettes_malsaines"]) or "aucune"
    V["entropie"] = ent
    V["tableau_sante"] = "\n".join(
        ["| Recette | S1 : perte maximale (entropie unigramme " + fmt(ent, ".3f") + ") | S2 : décroissance stricte | S3 : écart-type max / plus petit écart | S4 : pertes finies | Sain |", "|---|---|---|---|---|---|"]
        + [f"| {R} | {fmt(S[R].get('perte_max'), '.3f')} | {'oui' if S[R].get('S2_decroissance_stricte') else 'non'} | {fmt(S[R].get('ecart_type_max'), '.3f')} / {fmt(S[R].get('plus_petit_ecart'), '.3f')} | "
           f"{'oui' if S[R].get('S4_aucune_perte_non_finie') else 'non'} | {'oui' if S[R].get('sain') else 'non'} |" for R in RECETTES])
    V["tableau_pertes"] = "\n".join(
        ["| Recette | η_pic | ρ | " + " | ".join(f"{b}×" for b in C.BUDGETS) + " |", "|---|---|---|" + "---|" * 5]
        + [f"| {R} | {fmt(plan['niveaux'][R]['eta_pic'], 'g')} | {fmt(plan['niveaux'][R]['rho'], '.4g')} | " + " | ".join(
            (lambda v: f"{fmt(np.mean(v), '.3f')} ± {fmt(np.std(v, ddof=1), '.3f')} (n = {len(v)})" if len(v) > 1 else (fmt(v[0], '.3f') if v else "—"))(
                [r["perte"] for r in runs if r["recette"] == R and r["b"] == b]) for b in C.BUDGETS) + " |" for R in RECETTES])

    # ------------------------------------------------------------------ estimations (sections 7 à 9)
    u = np.array([math.log2(r["b"]) for r in runs])
    rec = np.array([r["recette"] for r in runs])
    grp = np.array([r["b"] * 1000 + r["k"] for r in runs])
    noms_est = DECISIFS + SECONDAIRES + ["perte", "ne_sait_rien"]
    U = {e: np.array([appliquer(EST[e], r) for r in runs]) for e in noms_est}
    rng = np.random.default_rng(GRAINE_BOOT)

    def par_recette(e: str, R: str) -> dict:
        m = rec == R
        if not m.any():
            return {"n": 0, "etalonnable": False, "survit": False}
        err = np.abs(U[e][m] - u[m])
        errb = np.abs(np.clip(U[e][m], *G.BORNES_U) - u[m])
        if not np.all(np.isfinite(err)):
            return {"n": int(m.sum()), "etalonnable": False, "survit": False, "mediane": math.nan, "max": math.nan}
        gr = grp[m]
        ug = np.unique(gr)
        meds = np.array([np.median(np.concatenate([err[gr == ug[j]] for j in t])) for t in rng.integers(0, len(ug), size=(a.n_boot, len(ug)))])
        med, mx = float(np.median(err)), float(err.max())
        return {"n": int(m.sum()), "etalonnable": True, "mediane": med, "max": mx, "mediane_bornee": float(np.median(errb)), "max_borne": float(errb.max()),
                "n_bornes": int(np.sum((U[e][m] <= G.BORNES_U[0]) | (U[e][m] >= G.BORNES_U[1]))),
                "ic95": [float(np.quantile(meds, .025)), float(np.quantile(meds, .975))], "p_sup_05": float(np.mean(meds > G.SEUIL_MEDIANE)),
                "survit": bool(med <= G.SEUIL_MEDIANE and mx < G.SEUIL_MAX),
                "signee": {b: float(np.mean((U[e] - u)[m & (u == math.log2(b))])) if np.any(m & (u == math.log2(b))) else math.nan for b in C.BUDGETS}}

    Rz = {e: {R: par_recette(e, R) for R in RECETTES} for e in noms_est}

    def bat(e: str) -> dict:
        m = np.isin(rec, saines)
        ea, ep = np.abs(U[e][m] - u[m]), np.abs(U["perte"][m] - u[m])
        if not m.any() or not (np.all(np.isfinite(ea)) and np.all(np.isfinite(ep))):
            return {"defini": False, "bat": False}
        gr = grp[m]
        ug = np.unique(gr)
        d = np.array([np.mean(ea[gr == x] - ep[gr == x]) for x in ug])
        moy = d[np.random.default_rng(GRAINE_BOOT).integers(0, len(d), size=(a.n_boot, len(d)))].mean(axis=1)
        ic = [float(np.quantile(moy, .025)), float(np.quantile(moy, .975))]
        return {"defini": True, "mediane": float(np.median(ea)), "mediane_perte": float(np.median(ep)), "difference_moyenne": float(d.mean()), "ic95": ic,
                "bat": bool(np.median(ea) < np.median(ep) and ic[1] < 0)}

    B = {e: bat(e) for e in DECISIFS + SECONDAIRES}
    surv = {e: {R: bool(Rz[e][R]["survit"] and R in saines) for R in RECETTES} for e in DECISIFS}
    tout = [e for e in DECISIFS if all(surv[e].values())]
    if V["chaine_cassee"] and not a.essai:
        issue, mention = "CHAÎNE CASSÉE : aucun résultat interprété", ""
    elif not V["minimum_atteint"] and not a.essai:
        issue, mention = "MINIMUM NON ATTEINT : échelles 3 et 4 incomplètes", ""
    elif [e for e in tout if B[e]["bat"]]:
        issue = "CONFIRMÉ HORS FAMILLE"
        mention = "dans la fonction" if any(e in FAMILLE_REPLIEE for e in tout if B[e]["bat"]) else "par la jauge"
    elif tout:
        issue, mention = "SURVIE SANS AVANTAGE HORS FAMILLE", ""
    elif any(surv[e]["A"] and surv[e]["B"] and not surv[e]["C"] for e in FAMILLE_BRUTE) and not any(any(surv[e].values()) for e in FAMILLE_REPLIEE):
        issue, mention = "ARTEFACT DE JAUGE", ""
    elif any(surv[e]["A"] for e in DECISIFS) and not any(surv[e]["A"] and surv[e]["B"] for e in DECISIFS):
        issue, mention = "LIMITÉ À LA FAMILLE λ", ""
    elif not any(any(surv[e].values()) for e in DECISIFS):
        issue, mention = "RIEN NE SURVIT", ""
    else:
        issue, mention = "ISSUE PARTIELLE", ""
    V["issue"], V["mention"] = issue, mention
    V["issue_complete"] = issue + (f" ({mention})" if mention else "")
    V["survivants_partout"] = [nom_est(e, EST) for e in tout]
    V["liste_survivants_partout"] = " ; ".join(V["survivants_partout"]) or "aucun"
    V["survie"] = {e: surv[e] for e in DECISIFS}
    V["P1"] = ("réfutée" if any(e in FAMILLE_REPLIEE for e in tout) else "non réfutée")
    V["est"] = {e: {"nom": nom_est(e, EST), "par_recette": Rz[e], **({"bat": B[e]} if e in B else {})} for e in noms_est}

    # exploratoire, ajouté après lecture des résultats (deviations.md, E27) : probabilité que la survie tienne sur les
    # trois recettes à la fois, en rééchantillonnant ensemble les groupes de graine (budget, échelle), communs aux recettes
    ug_all = np.unique(grp)
    tirages = np.random.default_rng(GRAINE_BOOT + 1).integers(0, len(ug_all), size=(a.n_boot, len(ug_all)))
    V["explo"] = {"p_survie": {}}
    for e in DECISIFS:
        err = np.abs(U[e] - u)
        if not np.all(np.isfinite(err)):
            continue
        ok = np.ones(a.n_boot, bool)
        okR = {R: np.ones(a.n_boot, bool) for R in RECETTES}
        for t, tir in enumerate(tirages):
            for R in RECETTES:
                x = np.concatenate([err[(rec == R) & (grp == ug_all[j])] for j in tir])
                okR[R][t] = x.size > 0 and np.median(x) <= G.SEUIL_MEDIANE and x.max() < G.SEUIL_MAX
            ok[t] = all(okR[R][t] for R in RECETTES)
        V["explo"]["p_survie"][e] = {"trois": float(ok.mean()), **{R: float(okR[R].mean()) for R in RECETTES}}
    V["tableau_explo_survie"] = "\n".join(
        ["| Estimateur | P(survit sur A) | P(survit sur B) | P(survit sur C) | P(survit sur les trois) |", "|---|---|---|---|---|"]
        + [f"| {nom_est(e, EST)} | " + " | ".join(fmt(V['explo']['p_survie'][e][R], '.2f') for R in RECETTES) + f" | {fmt(V['explo']['p_survie'][e]['trois'], '.2f')} |"
           for e in V["explo"]["p_survie"] if e != "multi_invariant"])

    def ligne(e: str) -> str:
        cel = []
        for R in RECETTES:
            x = Rz[e][R]
            if not x.get("etalonnable"):
                cel.append("non étal." if x.get("n") else "—")
            else:
                cel.append(f"{fmt(x['mediane'], '.3f')} [{fmt(x['ic95'][0], '.2f')} ; {fmt(x['ic95'][1], '.2f')}] / {fmt(x['max'], '.2f')}{' ✓' if surv.get(e, {}).get(R) else ''}")
        b_ = B.get(e, {})
        cmp = f"{fmt(b_['difference_moyenne'], '+.3f')} [{fmt(b_['ic95'][0], '+.3f')} ; {fmt(b_['ic95'][1], '+.3f')}] {'oui' if b_['bat'] else 'non'}" if b_.get("defini") else "—"
        return f"| {nom_est(e, EST)} | " + " | ".join(cel) + f" | {cmp} |"

    V["tableau_estimateurs"] = "\n".join(
        ["| Estimateur | A : médiane [IC 95 %] / max | B | C | Écart à la perte [IC 95 %], bat |", "|---|---|---|---|---|"]
        + [ligne(e) for e in ["perte", "ne_sait_rien"] + DECISIFS] + ["| *secondaires* | | | | |"] + [ligne(e) for e in SECONDAIRES])
    V["tableau_bornes"] = "\n".join(
        ["| Estimateur | " + " | ".join(f"{R} : médiane bornée / max borné / aux bornes" for R in RECETTES) + " |", "|---|---|---|---|"]
        + [f"| {nom_est(e, EST)} | " + " | ".join((f"{fmt(Rz[e][R]['mediane_bornee'], '.3f')} / {fmt(Rz[e][R]['max_borne'], '.3f')} / {Rz[e][R]['n_bornes']}" if Rz[e][R].get("etalonnable") else "—") for R in RECETTES) + " |"
           for e in ["perte"] + DECISIFS + SECONDAIRES])
    V["tableau_signees"] = "\n".join(
        ["| Estimateur | Recette | " + " | ".join(f"{b}×" for b in C.BUDGETS) + " |", "|---|---|" + "---|" * 5]
        + [f"| {nom_est(e, EST)} | {R} | " + " | ".join(fmt(Rz[e][R]["signee"][b], "+.2f") for b in C.BUDGETS) + " |"
           for e in ["perte"] + DECISIFS for R in RECETTES if Rz[e][R].get("etalonnable")])
    V["tableau_survie"] = "\n".join(["| Estimateur | Famille | A | B | C | Bat la perte |", "|---|---|---|---|---|---|"]
                                    + [f"| {nom_est(e, EST)} | {'brute' if e in FAMILLE_BRUTE else 'repliée'} | " + " | ".join("survit" if surv[e][R] else "échoue" for R in RECETTES)
                                       + f" | {'oui' if B[e]['bat'] else 'non'} |" for e in DECISIFS])

    # ------------------------------------------------------------------ analyses secondaires (section 10)
    # A contre B : différences appariées par groupe de graine, pour les statistiques des estimateurs décisifs
    cles_dec = sorted({(EST[e]["jeu"], k) for e in DECISIFS + SECONDAIRES for k in EST[e]["stats"]})
    paires = [(ra, rb) for ra in runs if ra["recette"] == "A" for rb in runs if rb["recette"] == "B" and (rb["b"], rb["k"]) == (ra["b"], ra["k"])]
    V["tableau_A_B"] = "\n".join(
        ["| Statistique | Jeu | " + " | ".join(f"B − A à {b}×" for b in C.BUDGETS) + " |", "|---|---|" + "---|" * 5]
        + [f"| {C.nom(k, j)} | {C.NOMS_JEUX[j]} | " + " | ".join(fmt(float(np.mean([rb["valeurs"][j][k] - ra["valeurs"][j][k] for ra, rb in paires if ra["b"] == b])), "+.3f")
                                                               if any(ra["b"] == b for ra, _ in paires) else "—" for b in C.BUDGETS) + " |" for j, k in cles_dec]
        + ["| perte d'évaluation | — | " + " | ".join(fmt(float(np.mean([rb["perte"] - ra["perte"] for ra, rb in paires if ra["b"] == b])), "+.3f") if any(ra["b"] == b for ra, _ in paires) else "—" for b in C.BUDGETS) + " |"])
    # C contre le niveau r1 de l'étape 1 : variables de jauge
    p1 = yaml.safe_load((RACINE / "configs/plan_etape1.yaml").read_text())
    from sante_etape1 import cellules
    cel1 = cellules(p1)
    r1 = [C.charger_run(RACINE / "runs" / cel1[("r1", b, k)], fr) | {"b": b} for b in C.BUDGETS for k in (0, 1, 2)]
    V["tableau_C_r1"] = "\n".join(
        ["| Statistique | Recette | " + " | ".join(f"{b}×" for b in C.BUDGETS) + " |", "|---|---|" + "---|" * 5]
        + [f"| {C.nom(k, j)}{' (brute)' if j == 'brut' else ''} | {lab} | " + " | ".join(
            fmt(float(np.mean([math.exp(x["valeurs"][j][k]) if k.rsplit('.', 1)[1] in C.EN_LOG else x["valeurs"][j][k] for x in L if x["b"] == b])), ".4g") if any(x["b"] == b for x in L) else "—" for b in C.BUDGETS) + " |"
           for j, k in [("jauge", "gain_ln1.norme"), ("jauge", "gain_ln_f.norme"), ("jauge", "jauge_s6.sortie_ligne_moyenne"), ("brut", "q.frobenius"), ("replie", "q.frobenius")]
           for lab, L in (("ρ = 1, étape 1", r1), ("C", [r for r in runs if r["recette"] == "C"]))])
    # déplacement des estimateurs figés sous l'attaque de la partie A (grille de l'étape 1)
    dep = {}
    for nm in FIG["etalonnage"]["modeles"]:
        f = RACINE / "runs" / nm / "attaque_jauge.json"
        if not f.exists():
            continue
        att = json.loads(f.read_text())["attaques"]
        for e in DECISIFS + SECONDAIRES:
            x = EST[e]
            if x["type"] == "courbe" and not x["etalonnable"]:
                continue
            src = "replie" if x["jeu"] == "invariant" else x["jeu"]

            def u_att(nom_att):
                vals = {k: (att[nom_att][src][k] if k in C.EMB else C.echelle(k, att[nom_att][src][k])) for k in x["stats"]}
                fake = {"valeurs": {x["jeu"]: vals}, "perte": math.nan}
                return appliquer(x, fake)
            for nom_att in ("repli", "gains_x2", "gains_x0.5", "residuel_x2"):
                dep.setdefault(e, {}).setdefault(nom_att, []).append(u_att(nom_att) - u_att("aucune"))
    V["deplacement"] = {e: {k: {"mediane_abs": float(np.median(np.abs(v))), "max_abs": float(np.max(np.abs(v)))} for k, v in A.items()} for e, A in dep.items()}
    V["tableau_deplacement"] = "\n".join(
        ["| Estimateur figé | Repli (γ = 1) | γ × 2 | γ × 0,5 | Flux résiduel × 2 (exploratoire) |", "|---|---|---|---|---|"]
        + [f"| {nom_est(e, EST)} | " + " | ".join(f"{fmt(V['deplacement'][e][k]['mediane_abs'], '.3g')} / {fmt(V['deplacement'][e][k]['max_abs'], '.3g')}" for k in ("repli", "gains_x2", "gains_x0.5", "residuel_x2")) + " |"
           for e in V["deplacement"]])
    f_a = RACINE / "rapports/etape-2-a-valeurs.json"
    V["A"] = json.loads(f_a.read_text()) if f_a.exists() else {}
    if V["A"]:
        tableaux_partie_a(V)
    V["estimateurs_figes"] = {e: {"stats": EST[e].get("stats"), "noms": EST[e].get("noms")} for e in DECISIFS + SECONDAIRES}
    V["liste_multi"] = {j: " ; ".join(EST[f"multi_{j}"]["noms"]) for j in ("brut", "replie", "invariant")}

    # ------------------------------------------------------------------ tableaux complets, valeurs, rapport
    T = ["# Étape 2 — tableaux complets", "", "Produit par `uv run python scripts/analyser_etape2.py`. Ne pas modifier à la main.", "",
         "## Runs", "", "| Run | Recette | Budget | Échelle | Graine | η_pic | λ | ρ | Perte d'éval. | Durée (min) | Commit |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        s = r["res"]
        T.append(f"| {r['nom']} | {r['recette']} | {r['b']}× | {r['k']} | {s['graine']} | {fmt(s['eta_pic'], 'g')} | {fmt(s['lam'], '.5g')} | {fmt(s['rho'], '.5g')} | {fmt(s['perte_eval'], '.4f')} | {fmt(s['duree_s'] / 60, '.1f')} | {r['config']['commit'][:7]} |")
    T += ["", "## Estimations par modèle (log₂(D̂/D), non borné)", "", "| Run | " + " | ".join(nom_est(e, EST) for e in ["perte"] + DECISIFS + SECONDAIRES) + " |", "|---|" + "---|" * (1 + len(DECISIFS) + len(SECONDAIRES))]
    for i, r in enumerate(runs):
        T.append(f"| {r['nom']} | " + " | ".join(fmt(float(U[e][i] - u[i]), "+.3f") for e in ["perte"] + DECISIFS + SECONDAIRES) + " |")
    T += ["", "## Erreurs bornées", "", V["tableau_bornes"], "", "## Chaîne de mesure", "", V["tableau_criteres"]]
    sorties.mkdir(parents=True, exist_ok=True)
    (sorties / "etape-2-tableaux.md").write_text("\n".join(T) + "\n")
    (sorties / "etape-2-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    if a.essai:   # textes d'interprétation écrits après les résultats : absents pendant l'essai
        for k in ("PARTIE_B_RESUME", "PARTIE_B_LECTURE", "PARTIE_B_LIMITES", "PARTIE_B_ECARTS"):
            V.setdefault(k, "*(texte écrit après les résultats)*")
    gab = RACINE / "rapports" / "etape-2.gabarit.md"
    if gab.exists():
        def remplacer(m):
            chemin, _, f = m.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) or (p not in v and p.isdigit()) else v[p]   # budgets : clés entières
            if isinstance(v, bool):
                return "oui" if v else "non"
            return fmt(v, f.strip() or ".3g") if isinstance(v, (int, float)) else str(v)
        (sorties / "etape-2.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    print(json.dumps({k: V[k] for k in ("issue_complete", "P1", "chaine_cassee", "recettes_saines", "n_runs", "liste_survivants_partout")}, ensure_ascii=False, indent=1))


def tableaux_partie_a(V: dict) -> None:
    """Partie A, côte à côte (préenregistrement de l'étape 2, section 3) : valeurs de rapports/etape-2-a-valeurs.json."""
    A = V["A"]
    J = A["jeux"]
    jeux = ["brut", "replie", "invariant", "jauge"]
    niv = ["r025", "r1", "r4"]

    def ligne(lib, f):
        return f"| {lib} | " + " | ".join(f(J[j], j) for j in jeux) + " |"

    def est(x, cle, champ, spec=".3f"):
        e = x["est"].get(cle)
        if e is None:
            return "—"
        v = e
        for c in champ:
            v = v.get(c) if isinstance(v, dict) else None
            if v is None:
                return "—"
        return fmt(v, spec) if isinstance(v, (int, float)) and not isinstance(v, bool) else ("oui" if v is True else "non" if v is False else str(v))

    L = ["| | brut | replié | invariant total | variables de jauge |", "|---|---|---|---|---|",
         ligne("Statistiques", lambda x, j: str(A["n_cles"][j])),
         ligne("Décision de l'étape 1 rejouée", lambda x, j: x["decision"].lower())]
    for c in ("horloge de durée", "mesure de ρ", "mesure de la recette", "mixte", "insensible"):
        L.append(ligne(f"Classe « {c} »", lambda x, j, c=c: str(x["n_classe"][c])))
    L.append(ligne("Horloges de durée", lambda x, j: " ; ".join(C.nom(k, j) for k in x["classees"]["horloge de durée"]) or "aucune"))
    for n in niv:
        L.append(ligne(f"Plusieurs statistiques : choix au test {n}", lambda x, j, n=n: " ; ".join(C.nom(k, j) for k in x["choix"][n]["multi"])))
    for n in niv:
        L.append(ligne(f"Plusieurs statistiques : médiane au test {n} (bornée)", lambda x, j, n=n: est(x, "multi", ["par_rotation", n])))
    L += [ligne("Plusieurs statistiques : médiane d'ensemble, bornée / non bornée", lambda x, j: est(x, "multi", ["mediane"]) + " / " + est(x, "multi", ["non_borne", "mediane"])),
          ligne("Plusieurs statistiques : maximum, borné / non borné", lambda x, j: est(x, "multi", ["max"]) + " / " + est(x, "multi", ["non_borne", "max"])),
          ligne("Plusieurs statistiques : estimations aux bornes", lambda x, j: est(x, "multi", ["n_bornes"], ".0f")),
          ligne("Plusieurs statistiques : survit / bat la perte", lambda x, j: est(x, "multi", ["survit"]) + " / " + est(x, "multi", ["bat"])),
          ligne("Plusieurs statistiques : test r4, IC 95 % de la médiane ; P(médiane > 0,5)",
                lambda x, j: (f"[{fmt(x['bootstrap_multi']['r4']['ic95'][0], '.2f')} ; {fmt(x['bootstrap_multi']['r4']['ic95'][1], '.2f')}] ; {fmt(x['bootstrap_multi']['r4']['p_sup_05'], '.2f')}" if x.get("bootstrap_multi") else "—")),
          ligne("Norme de Frobenius de Q seule : médiane, bornée / non bornée", lambda x, j: est(x, "stat:q.frobenius", ["mediane"]) + " / " + est(x, "stat:q.frobenius", ["non_borne", "mediane"])),
          ligne("Norme de Frobenius de K seule : médiane, bornée / non bornée", lambda x, j: est(x, "stat:k.frobenius", ["mediane"]) + " / " + est(x, "stat:k.frobenius", ["non_borne", "mediane"])),
          ligne("Forme bilinéaire QK, norme de Frobenius seule : médiane", lambda x, j: est(x, "stat:qk.frobenius", ["mediane"])),
          ligne("Composé (ρ̂ du plancher, λ̂ lu) : médiane", lambda x, j: est(x, "compose_poids", ["mediane"])),
          ligne("Inversion de la perte : médiane", lambda x, j: est(x, "perte", ["mediane"])),
          ligne("Statistiques seules étalonnables / qui survivent", lambda x, j: f"{x['n_etalonnables']} / {sum(1 for e in x['survivants'] if e.startswith('stat:'))}")]
    V["tableau_A_cote"] = "\n".join(L)
    Aa = A["attaque"]
    noms_att = {"repli": "repli (γ = 1)", "gains_x2": "γ × 2", "gains_x0.5": "γ × 0,5", "residuel_x2": "flux résiduel × 2 (exploratoire)"}
    V["tableau_A_perte"] = "\n".join(["| Attaque | Écart maximal de la perte moyenne (nats) | Écart maximal par fenêtre (nats) |", "|---|---|---|"]
                                      + [f"| {noms_att[k]} | {fmt(x['ecart_moyen_max'], '.2g')} | {fmt(x['ecart_fenetre_max'], '.2g')} |" for k, x in Aa["perte"].items()])
    lib = {"multi": "plusieurs statistiques (étape 1)", "stat:q.frobenius": "norme de Frobenius de Q seule", "stat:k.frobenius": "norme de Frobenius de K seule",
           "compose_poids": "composé", "perte": "inversion de la perte"}
    V["tableau_A_attaque"] = "\n".join(
        ["| Jeu | Estimateur | " + " | ".join(noms_att[k] for k in noms_att) + " |", "|---|---|" + "---|" * 4]
        + [f"| {C.NOMS_JEUX[j]} | {lib[e]} | " + " | ".join(f"{fmt(Aa['estimateurs'][j][e][k]['mediane_abs'], '.3g')} / {fmt(Aa['estimateurs'][j][e][k]['max_abs'], '.3g')}" if k in Aa["estimateurs"][j].get(e, {}) else "—" for k in noms_att) + " |"
           for j in Aa["estimateurs"] for e in lib if e in Aa["estimateurs"][j]])
    V["A_horloges_repliees"] = " ; ".join(C.nom(k, "replie") for k in J["replie"]["classees"]["horloge de durée"]) or "aucune"
    V["A_n_eval"] = Aa["n_eval"]
    V["A_invariance_max"] = max(v for d in Aa["invariance_max"].get("replie", {}).values() for v in [d])


if __name__ == "__main__":
    main()
