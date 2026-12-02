"""Analyse de l'étape 3, partie B, et rapport (preenregistrement-etape-3.md, sections 6 à 10).

Usage : uv run python scripts/analyser_etape3.py [--racine runs] [--essai]
Lit : configs/plan_etape3.yaml ; par run E, F, G : resultat.json, config.json, lancement.json, expositions.npz,
      normes_init.npy, lignes.npz, lignes_replie.npz, poids_final.pt ; rapports/etape-3-a-valeurs.json (partie A) ;
      configs/estimateurs_etape2.json (perte figée) ; configs/estimateurs_etape3.json (poids de la combinaison) ;
      verifications/tests/ ; frequences/.
Écrit : rapports/etape-3-valeurs.json, rapports/etape-3-tableaux.md, rapports/figures/etape-3-*.png,
        rapports/etape-3.md (rapports/etape-3.gabarit.md avec les {{valeurs}} remplacées).
--essai : données factices (runs d'autres étapes renommés) ; les critères de chaîne liés à git et à l'initialisation
          ne sont pas appliqués.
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
import torch
import yaml

import etape2_commun as C2
import etape3_commun as C
from analyser_etape0 import fmt
from enregistrer_tests import CHEMINS_ENTRAINEMENT_ETAPE1, git
from odometre import courbe as courbe_taux
from odometre.modele import ConfigModele, Decodeur
from sante_etape1 import entropie_unigramme, sante

RACINE = C.RACINE
RECETTES = ("E", "F", "G")
SIX = ("grille", "A", "B", "C", "E", "F")
COMMIT_ETAPE0 = "08b0b76"
RECETTES_ETAPE3 = ("configs/etape3_sans_wd_emb.yaml", "configs/etape3_lies.yaml")
DECISIFS = ("jetons:ref", "fenetres:ref")
VARIANTES_POIDS = ("jetons:ref", "fenetres:ref", "jetons:train", "exact:train", "jetons:ref_q4", "jetons:ref_q16")
VARIANTES_ORACLE = ("jetons:ref", "fenetres:ref", "jetons:train", "exact:train")
BUDGETS = (1, 2, 4, 8, 16)
BANDES = {"f·D": (-0.5, 0.5), "f·D·η": (0.5, 1.5), "f·D·η²": (1.5, 2.5)}


def contenu(ic, bande) -> bool:
    return all(math.isfinite(x) for x in ic) and bande[0] <= ic[0] and ic[1] <= bande[1]


def init_reconstruite(cm: dict, graine: int) -> torch.Tensor:
    torch.manual_seed(graine)
    return Decodeur(ConfigModele(**cm)).emb.weight.detach().clone()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=None)
    ap.add_argument("--dossier_sorties", default=None)
    ap.add_argument("--essai", action="store_true")
    ap.add_argument("--n_boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    racine = Path(a.racine) if a.racine else RACINE / plan["racine"]
    sorties = Path(a.dossier_sorties) if a.dossier_sorties else RACINE / "rapports"
    (sorties / "figures").mkdir(parents=True, exist_ok=True)
    VA = json.loads((RACINE / "rapports/etape-3-a-valeurs.json").read_text())
    EST2 = json.loads((RACINE / "configs/estimateurs_etape2.json").read_text())["estimateurs"]
    POIDS = json.loads((RACINE / "configs/estimateurs_etape3.json").read_text())
    perte_courbe = (np.array(EST2["perte"]["moyennes"]), np.array(EST2["perte"]["cibles_u"]))
    corpus = C.Corpus()
    M = C.estimateurs_comptage(corpus)
    f_ref = corpus.f["ref"]
    V: dict = {"date_analyse": time.strftime("%Y-%m-%d"), "essai": a.essai, "A": VA}
    # ajout du 21 novembre 2026 (deviations.md, E38) : valeurs de la revérification citées par le rapport (sections 1 et 5)
    f_revue = RACINE / "verifications" / "revue-etape-3.json"
    V["revue"] = json.loads(f_revue.read_text()) if f_revue.exists() else {}
    if V["revue"]:
        V["revue_R3"] = " ; ".join(f"{R} {fmt(100 * x['med_rel_rho_ge_1'], '.1f')} % / {fmt(100 * x['max_rel_rho_ge_1'], '.1f')} %" for R, x in V["revue"]["resume_rho"].items())
        V["revue_R2"] = " ; ".join(f"{R} {fmt(x['detectes_sur_jamais_vus'], '.1f')}" for R, x in V["revue"]["resume_comptage"].items() if R in ("E", "F"))

    # ------------------------------------------------------------------ chargement
    runs = []
    for x in plan["runs"]:
        d = racine / x["nom"]
        if not (d / "resultat.json").exists() or not (d / "lignes_replie.npz").exists():
            continue
        res = json.loads((d / "resultat.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        cm = cfg["cfg"]["modele"]
        etat = torch.load(d / "poids_final.pt", map_location="cpu", weights_only=True)
        E = etat["emb.weight"].double().numpy()
        Ec = E - E.mean(axis=1, keepdims=True)
        r = {"nom": x["nom"], "recette": x["niveau"], "b": x["facteur"], "k": x["graine"] // 1000, "groupe": f"{x['facteur']}_{x['graine'] // 1000}",
             "plan": x, "res": res, "cfg": cfg, "D": float(res["tokens_D"]), "eta": res["eta_pic"], "lam": res["lam"], "rho": res["rho"]}
        expo = np.load(d / "expositions.npz")
        r["entree"] = expo["entree"]
        r["jamais"] = expo["entree"] == 0
        r["normes_init"] = np.load(d / "normes_init.npy")
        r["brut"] = np.linalg.norm(E, axis=1)
        r["cent"] = np.load(d / "lignes_replie.npz")["normes_emb"]
        r["ecart_lignes_centrees"] = float(np.max(np.abs(np.linalg.norm(Ec, axis=1) - r["cent"])))
        r["magikarp"] = C.score_magikarp(Ec, corpus.c_ref)
        r["E_final"] = etat["emb.weight"]
        r["perte"] = res["perte_eval"]
        runs.append(r)
    V["n_runs"], V["n_runs_plan"] = len(runs), len(plan["runs"])
    V["runs_non_faits"] = sorted({x["nom"] for x in plan["runs"]} - {r["nom"] for r in runs})
    V["liste_runs_non_faits"] = ", ".join(V["runs_non_faits"]) or "aucun"
    completes = {R: [k for k in (6, 7) if all(any(r["recette"] == R and r["b"] == b and r["k"] == k for r in runs) for b in BUDGETS)] for R in RECETTES}
    V["echelles_completes"] = completes
    V["minimum_atteint"] = all(completes[R] == [6, 7] for R in RECETTES)
    V["duree_h"] = sum(r["res"]["duree_s"] for r in runs) / 3600
    V["min_par_unite"] = sum(r["res"]["duree_s"] for r in runs) / 60 / max(1, sum(r["b"] for r in runs))
    V["debit_moyen"] = sum(r["D"] for r in runs) / max(1e-9, sum(r["res"]["duree_s"] for r in runs))
    V["parametres"] = {R: next((r["cfg"]["parametres"] for r in runs if r["recette"] == R), None) for R in RECETTES}

    # ------------------------------------------------------------------ chaîne de mesure (section 6)
    pb = {i: [] for i in range(1, 7)}
    groupes = {}
    for r in runs:
        groupes.setdefault(r["groupe"], {})[r["recette"]] = r
        cm = r["cfg"]["cfg"]["modele"]
        if not a.essai:
            init = init_reconstruite(cm, r["cfg"]["graine"])
            if not np.array_equal(init.norm(dim=1).double().numpy(), r["normes_init"]):
                pb[1].append(r["nom"])
            if r["recette"] in ("E", "F") and not torch.equal(r["E_final"][torch.from_numpy(r["jamais"])], init[torch.from_numpy(r["jamais"])]):
                pb[1].append(r["nom"])
        if int(r["entree"].sum()) != r["res"]["pas"] * r["res"]["lot"] * r["res"]["ctx"]:
            pb[2].append(r["nom"])
        rho_att = plan["rho_par_budget"][r["recette"]][r["b"]]
        if abs(r["rho"] / rho_att - 1) > 1e-9:
            pb[3].append(r["nom"])
        o, mo = r["cfg"]["cfg"]["optim"], r["cfg"]["cfg"]["modele"]
        if not a.essai and (o["eta_pic"] != r["plan"]["eta"] or o["lam"] != r["plan"]["lam"] or o["wd_emb"] != (r["recette"] == "G")
                            or mo["lie"] != (r["recette"] == "G")):
            pb[4].append(r["nom"])
        f_l = racine / r["nom"] / "lancement.json"
        if not f_l.exists():
            pb[6].append(r["nom"])
    for g, rr in groupes.items():
        lst = list(rr.values())
        if any(not np.array_equal(lst[0]["entree"], x["entree"]) or not np.array_equal(lst[0]["normes_init"], x["normes_init"]) for x in lst[1:]):
            pb[4] += [x["nom"] for x in lst]
    # critère 5 : code et recettes
    tests = {str(f.relative_to(RACINE)): json.loads(f.read_text()) for f in (RACINE / "verifications/tests").glob("*.json")}
    commit_prereg = git("log", "--diff-filter=A", "--format=%H", "--", "preenregistrement-etape-3.md").splitlines()[-1] if not a.essai else ""
    V["commit_preenregistrement"] = commit_prereg[:7]
    commits, sales, reprises = set(), [], []
    if not a.essai:
        ref_emp = {c: git("rev-parse", f"{COMMIT_ETAPE0}:{c}") for c in CHEMINS_ENTRAINEMENT_ETAPE1}
        emp_rec = {c: git("rev-parse", f"{commit_prereg}:{c}") for c in RECETTES_ETAPE3}
        for r in runs:
            f_l = racine / r["nom"] / "lancement.json"
            if not f_l.exists():
                continue
            commit = r["cfg"]["commit"]
            commits.add(commit[:7])
            ok = "+modifs" not in commit and "+modifs" not in r["res"]["commit"]
            ok = ok and all(git("rev-parse", f"{commit[:40]}:{c}") == ref_emp[c] for c in CHEMINS_ENTRAINEMENT_ETAPE1)
            ok = ok and all(git("rev-parse", f"{commit[:40]}:{c}") == emp_rec[c] for c in RECETTES_ETAPE3)
            for l in json.loads(f_l.read_text()):
                t = tests.get(l["enregistrement_tests"])
                ok = ok and t is not None and t["reussi"] and t["empreintes"] == l["empreintes"]
                if not l["arbre_propre_hors_sorties_de_runs"]:
                    sales.append(r["nom"])
                if l["reprise"]:
                    reprises.append(r["nom"])
            if not ok:
                pb[5].append(r["nom"])
    V["criteres"] = {i: sorted(set(v)) for i, v in pb.items()}
    V["chaine_cassee"] = any(V["criteres"].values())
    V["commits"] = ", ".join(f"`{c}`" for c in sorted(commits)) or "—"
    V["lancements_sales"] = ", ".join(sorted(set(sales))) or "aucun"
    V["runs_repris"] = ", ".join(sorted(set(reprises))) or "aucun"
    lib = {1: "1. E, F : lignes jamais vues = initialisation au bit près ; normes initiales reconstruites (E, F, G)",
           2: "2. comptes d'entrée = pas × lot × contexte", 3: "3. ρ journalisé = λ·Σηₜ du plan",
           4: "4. appariement dans les groupes de graine ; η, λ, wd_emb, lie du plan",
           5: "5. code identique à 08b0b76, recettes de l'étape 3 à leur empreinte, tests enregistrés", 6: "6. trace de lancement"}
    V["tableau_criteres"] = "\n".join(["| Critère | Cassé | Runs en cause |", "|---|---|---|"]
                                      + [f"| {lib[i]} | {'oui' if V['criteres'][i] else 'non'} | {', '.join(V['criteres'][i]) or '—'} |" for i in lib])
    V["max_ecart_lignes_centrees"] = max((r["ecart_lignes_centrees"] for r in runs), default=math.nan)

    # ------------------------------------------------------------------ santé
    ent = entropie_unigramme(RACINE / "frequences")
    S = sante(plan, racine, ent, [6, 7]) if runs else {}
    V["sante"] = S
    V["recettes_malsaines"] = [R for R in RECETTES if not S.get(R, {}).get("sain", False)]
    V["liste_malsaines"] = ", ".join(V["recettes_malsaines"]) or "aucune"
    V["entropie"] = ent
    L = [f"| Recette | S1 : perte maximale (entropie unigramme {fmt(ent, '.3f')}) | S2 | S3 : écart-type max / plus petit écart | S4 | Sain |", "|---|---|---|---|---|---|"]
    for R in RECETTES:
        s = S.get(R, {})
        pm = max((r["perte"] for r in runs if r["recette"] == R), default=math.nan)
        L.append(f"| {R} | {fmt(pm, '.3f')} | {'oui' if s.get('S2_decroissance_stricte') else 'non'} | {fmt(s.get('ecart_type_max') or math.nan, '.3f')} / {fmt(s.get('plus_petit_ecart') or math.nan, '.3f')} | "
                 f"{'oui' if s.get('S4_aucune_perte_non_finie') else 'non'} | {'oui' if s.get('sain') else 'non'} |")
    V["tableau_sante"] = "\n".join(L)
    L = ["| Recette | η_pic | " + " | ".join(f"{b}×" for b in BUDGETS) + " |", "|---|---|" + "---|" * 5]
    for R in RECETTES:
        cel = []
        for b in BUDGETS:
            p = [r["perte"] for r in runs if r["recette"] == R and r["b"] == b]
            cel.append(f"{fmt(np.mean(p), '.3f')} ± {fmt(np.std(p, ddof=1) if len(p) > 1 else math.nan, '.3f')} (n = {len(p)})" if p else "—")
        L.append(f"| {R} | {fmt(plan['niveaux'][R]['eta_pic'], '.0e')} | " + " | ".join(cel) + " |")
    V["tableau_pertes"] = "\n".join(L)

    # ------------------------------------------------------------------ état, détection, comptage
    for r in runs:
        s, n0 = C.etat(r["cent"])
        r["s"], r["n0"] = s, n0
        det = C.detectes(s)
        r["n_det"], r["n_jamais"] = int(det.sum()), int(r["jamais"].sum())
        r["faux_positifs"], r["manques"] = int((det & ~r["jamais"]).sum()), int((~det & r["jamais"]).sum())
        r["err"] = {}
        for v in VARIANTES_POIDS:
            fM, dmax = M[v]
            r["err"][v] = C.erreur(C.inverser(fM, r["n_det"], dmax), r["D"])
        s_b, _ = C.etat(r["brut"])
        r["err"]["jetons:ref:brut"] = C.erreur(C.inverser(M["jetons:ref"][0], int(C.detectes(s_b).sum())), r["D"])
        for v in VARIANTES_ORACLE:
            fM, dmax = M[v]
            r["err"][v + ":oracle"] = C.erreur(C.inverser(fM, r["n_jamais"], dmax), r["D"])
        u = C2.lire_courbe(perte_courbe, r["perte"])
        r["err"]["perte"] = u - math.log2(r["D"] / C.D1)
        ok = corpus.c_ref > 0
        r["auc_norme"] = C.auc(-np.abs(s)[ok], r["jamais"][ok])
        r["auc_magikarp"] = C.auc(r["magikarp"][ok], r["jamais"][ok])
        r["rho_poids_emb"] = math.log(0.02 * math.sqrt(256) / C.S.plancher_poids(r["brut"]))
        cc, mm, _ = C.courbe(s, f_ref)
        r["courbe"] = (cc, mm)
        r["front"] = {str(t): C.front(cc, mm, t) for t in C.SEUILS_FORME}
    estimateurs = list(runs[0]["err"]) if runs else []
    comp = {}
    for e in estimateurs:
        comp[e] = {}
        for R in RECETTES:
            rr = [r for r in runs if r["recette"] == R]
            if rr:
                x = C.resume(np.array([r["err"][e] for r in rr]), [r["groupe"] for r in rr], n_boot=a.n_boot)
                x["signee_par_budget"] = {b: (float(np.mean([r["err"][e] for r in rr if r["b"] == b])) if all(math.isfinite(r["err"][e]) for r in rr if r["b"] == b) else math.inf) for b in BUDGETS}
                comp[e][R] = x
    V["comptage"] = comp
    dE = {r["groupe"]: r for r in runs if r["recette"] == "E"}
    dF = [r for r in runs if r["recette"] == "F" and r["groupe"] in dE]
    V["diff_F_moins_E"] = {e: C.diff_appariee(np.array([r["err"][e] - dE[r["groupe"]]["err"][e] for r in dF]), [r["groupe"] for r in dF], n_boot=a.n_boot) for e in estimateurs}
    V["detection"] = {R: {"faux_positifs_moyen": float(np.mean([r["faux_positifs"] for r in runs if r["recette"] == R])),
                          "manques_moyen": float(np.mean([r["manques"] for r in runs if r["recette"] == R])),
                          "n_jamais_moyen": float(np.mean([r["n_jamais"] for r in runs if r["recette"] == R])),
                          "n_det_moyen": float(np.mean([r["n_det"] for r in runs if r["recette"] == R])),
                          "auc_norme": [float(np.min([r["auc_norme"] for r in runs if r["recette"] == R])), float(np.median([r["auc_norme"] for r in runs if r["recette"] == R]))],
                          "auc_magikarp": [float(np.min([r["auc_magikarp"] for r in runs if r["recette"] == R])), float(np.median([r["auc_magikarp"] for r in runs if r["recette"] == R]))],
                          "rho_poids_emb": [float(np.min([r["rho_poids_emb"] for r in runs if r["recette"] == R])), float(np.max([r["rho_poids_emb"] for r in runs if r["recette"] == R]))]}
                      for R in RECETTES if any(r["recette"] == R for r in runs)}

    # composante 2 : comptage, sur les six recettes (grille, A, B, C de la partie A ; E, F)
    def survit6(e: str) -> dict:
        out = {R: VA["comptage"][e][R]["survit"] for R in ("grille", "A", "B", "C")}
        out.update({R: comp[e][R]["survit"] for R in ("E", "F") if R in comp.get(e, {})})
        return out
    s6 = {e: survit6(e) for e in estimateurs if e in VA["comptage"]}
    V["survie_six"] = s6
    eta_indep = {e: contenu(V["diff_F_moins_E"][e]["ic95"], (-0.25, 0.25)) for e in estimateurs}
    V["eta_independant"] = eta_indep
    partout = lambda e: len(s6[e]) == 6 and all(s6[e].values())
    horloge = [e for e in DECISIFS if partout(e) and eta_indep[e]]
    oracle_ref = [e for e in ("jetons:ref:oracle", "fenetres:ref:oracle") if partout(e)]
    oracle_train = [e for e in ("jetons:train:oracle", "exact:train:oracle") if partout(e)]
    partiel = {e: [R for R, v in s6[e].items() if v] for e in DECISIFS}
    if horloge:
        c2 = ("HORLOGE COMBINATOIRE", horloge)
    elif oracle_ref:
        c2 = ("HORLOGE COMBINATOIRE LIMITÉE PAR LA DÉTECTION", oracle_ref)
    elif oracle_train:
        c2 = ("HORLOGE COMBINATOIRE LIMITÉE AUX FRÉQUENCES D'ENTRAÎNEMENT", oracle_train)
    elif any(partiel.values()):
        c2 = ("DOMAINE PARTIEL", [e for e in DECISIFS if partiel[e]])
    else:
        c2 = ("PAS D'HORLOGE COMBINATOIRE", [])
    V["composante_comptage"], V["comptage_estimateurs_issue"] = c2[0], c2[1]
    V["comptage_partiel"] = partiel

    # ------------------------------------------------------------------ front (E et F)
    EF = [r for r in runs if r["recette"] in ("E", "F")]
    fr = {}
    for t in C.SEUILS_FORME:
        st = str(t)
        X = np.array([[1.0, -math.log10(r["D"]), -math.log10(r["eta"])] for r in EF])
        y = np.array([r["front"][st] for r in EF])
        n_indef = int(np.sum(~np.isfinite(y)))
        res_t = {"n_indefini": n_indef, "n": len(EF)}
        ok = np.isfinite(y)
        if ok.sum() >= 4 and len({r["eta"] for r in EF}) > 1:
            coef = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            gs = sorted({r["groupe"] for r in EF})
            rng = np.random.default_rng(C.GRAINE_BOOT)
            bs = []
            for _ in range(a.n_boot):
                tir = [gs[i] for i in rng.integers(0, len(gs), len(gs))]
                idx = [i for g in tir for i, r in enumerate(EF) if r["groupe"] == g and ok[i]]
                if len({EF[i]["eta"] for i in idx}) > 1 and len({EF[i]["D"] for i in idx}) > 1:
                    bs.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
            bs = np.array(bs)
            res_t.update({"c": float(coef[0]), "b": float(coef[1]), "a": float(coef[2]),
                          "ic_b": [float(np.quantile(bs[:, 1], 0.025)), float(np.quantile(bs[:, 1], 0.975))],
                          "ic_a": [float(np.quantile(bs[:, 2], 0.025)), float(np.quantile(bs[:, 2], 0.975))]})
            res_t["classe"] = next((k for k, bd in BANDES.items() if contenu(res_t["ic_a"], bd) and contenu(res_t["ic_b"], (0.5, 1.5))), "NON RÉSOLU")
            res_t["classe_ponctuelle"] = min(BANDES, key=lambda k: abs(res_t["a"] - sum(BANDES[k]) / 2))
        else:
            res_t["classe"] = "PAS DE FRONT"
        if n_indef > 2:
            res_t["classe"] = "PAS DE FRONT"
        fr[st] = res_t
    V["front"] = fr
    V["composante_front"] = fr[str(C.S_ETOILE)]["classe"]
    V["front_forme_coherente"] = len({fr[str(t)].get("classe_ponctuelle") for t in C.SEUILS_FORME}) == 1
    # front par recette, et sur G et les modèles avec weight decay (rapporté)
    V["front_par_modele"] = {r["nom"]: r["front"][str(C.S_ETOILE)] for r in runs}
    pentes = {}
    for R in RECETTES:
        rr = [r for r in runs if r["recette"] == R and math.isfinite(r["front"][str(C.S_ETOILE)])]
        if len({r["D"] for r in rr}) > 1:
            pentes[R] = float(-np.polyfit([math.log10(r["D"]) for r in rr], [r["front"][str(C.S_ETOILE)] for r in rr], 1)[0])
        pentes[R + "_n_indefini"] = sum(1 for r in runs if r["recette"] == R and not math.isfinite(r["front"][str(C.S_ETOILE)]))
    V["pente_front"] = pentes

    # estimateur de D par le front : étalonné sur E, appliqué à F sans réétalonnage
    st = str(C.S_ETOILE)
    rE = [r for r in runs if r["recette"] == "E" and math.isfinite(r["front"][st])]
    rF = [r for r in runs if r["recette"] == "F"]
    V["front_est"] = {}
    if len(rE) >= 3:
        uE = np.array([math.log2(r["D"] / C.D1) for r in rE])
        for nom_e, decal in (("front", lambda r: 0.0), ("front_eta", lambda r: math.log10(r["eta"] / 2e-3))):
            xE = np.array([r["front"][st] + decal(r) for r in rE])
            coef = np.polyfit(xE, uE, 1)
            for r in runs:
                x = r["front"][st] + decal(r)
                r["err"][nom_e] = (float(np.polyval(coef, x)) - math.log2(r["D"] / C.D1)) if math.isfinite(x) else math.inf
            V["front_est"][nom_e] = {"coef": [float(c) for c in coef],
                                     **{R: C.resume(np.array([r["err"][nom_e] for r in runs if r["recette"] == R]), [r["groupe"] for r in runs if r["recette"] == R], n_boot=a.n_boot)
                                        for R in RECETTES if any(r["recette"] == R for r in runs)}}
            V["front_est"][nom_e]["signee_F"] = {b: float(np.mean([r["err"][nom_e] for r in rF if r["b"] == b])) for b in BUDGETS if any(r["b"] == b for r in rF)}

    # ------------------------------------------------------------------ G : embeddings liés
    rG = [r for r in runs if r["recette"] == "G"]
    G = {}
    if rG:
        ecarts = []
        for r in rG:
            att = math.exp(r["res"]["log_produit"])
            rap = float(np.median(r["brut"][r["jamais"]] / r["normes_init"][r["jamais"]]))
            ecarts.append(abs(rap / att - 1))
        G["ecart_plancher"] = [float(min(ecarts)), float(max(ecarts))]
        G["G1_pas_de_plancher"] = bool(min(ecarts) > 1e-2)
        G["auc_norme_max"] = float(max(r["auc_norme"] for r in rG))
        G["auc_magikarp_max"] = float(max(r["auc_magikarp"] for r in rG))
        G["G2_non_detectables"] = bool(G["auc_norme_max"] <= 0.7 and G["auc_magikarp_max"] <= 0.7)
        G["G3_comptage_echoue"] = bool(all(not comp[e]["G"]["survit"] for e in DECISIFS))
        G["rien"] = G["G1_pas_de_plancher"] and G["G2_non_detectables"] and G["G3_comptage_echoue"]
        reste = [n for n, k in (("un plancher", "G1_pas_de_plancher"), ("des tokens jamais vus détectables", "G2_non_detectables"), ("un comptage qui survit", "G3_comptage_echoue")) if not G[k]]
        G["reste"] = ", ".join(reste) or "rien"
    V["G"] = G
    V["composante_lies"] = ("RIEN" if G.get("rien") else "SIGNAL RÉSIDUEL") if G else "—"
    # plancher sur E et F (ρ̂ des embeddings attendu nul)
    # ------------------------------------------------------------------ P3
    p3 = {}
    w = POIDS["poids"]
    ens = {"jetons:ref": ("E", "F", "G"), "fenetres:ref": ("E", "F", "G"), "front": ("F",)}
    for e, Rs in ens.items():
        rr = [r for r in runs if r["recette"] in Rs and e in r["err"]]
        if not rr:
            continue
        ee, ep = np.array([r["err"][e] for r in rr]), np.array([r["err"]["perte"] for r in rr])
        g = [r["groupe"] for r in rr]
        if e == "front":
            xe = np.array([r["err"]["front"] for r in runs if r["recette"] == "E"])
            we = 1.0 / float(np.mean(xe[np.isfinite(xe)] ** 2)) if np.isfinite(xe).any() else 0.0
        else:
            we = w[e]
        uc = C.combiner(ee, ep, we, w["perte"])
        fin = np.isfinite(ee)
        p3[e] = {"ensemble": "+".join(Rs), "poids": we, "bat": C.bat_la_perte(ee, ep, g, n_boot=a.n_boot), "complete": C.bat_la_perte(uc, ep, g, n_boot=a.n_boot),
                 "corr": float(np.corrcoef(ee[fin], ep[fin])[0, 1]) if fin.sum() > 2 else math.nan}
    # contrôle exploratoire, ajouté après les résultats (deviations.md, E36) : la combinaison avec un estimateur
    # sans information sur D (log₂ D̂ constant, égal à la médiane des log₂ D̂ du comptage sur l'ensemble), mêmes poids.
    for e in ("jetons:ref", "fenetres:ref"):
        if e not in p3:
            continue
        rr = [r for r in runs if r["recette"] in ens[e] and e in r["err"]]
        ee, ep = np.array([r["err"][e] for r in rr]), np.array([r["err"]["perte"] for r in rr])
        lD = np.log2([r["D"] for r in rr])
        fin = np.isfinite(ee)
        cst = float(np.median((ee + lD)[fin]))
        uc0 = C.combiner(cst - lD, ep, w[e], w["perte"])
        g = [r["groupe"] for r in rr]
        p3[e]["controle_constant"] = {"log2_D_constant": cst, "part_du_poids": w[e] / (w[e] + w["perte"]),
                                      "complete": C.bat_la_perte(uc0, ep, g, n_boot=a.n_boot),
                                      "reel_contre_constant": C.bat_la_perte(C.combiner(ee, ep, w[e], w["perte"]), uc0, g, n_boot=a.n_boot)}
    V["p3"] = p3
    gagnants = [e for e in p3 if p3[e]["bat"]["bat"] or p3[e]["complete"]["bat"]]
    V["P3_embeddings"] = ("non réfutée (" + ", ".join(gagnants) + ")") if gagnants else "réfutée"
    perte_par = {R: C.resume(np.array([r["err"]["perte"] for r in runs if r["recette"] == R]), [r["groupe"] for r in runs if r["recette"] == R], n_boot=a.n_boot) for R in RECETTES if any(r["recette"] == R for r in runs)}
    V["perte_par_recette"] = perte_par

    # ------------------------------------------------------------------ issue et P2
    rho_lu = VA["rho"]["se_lit_partout"]
    V["composante_rho"] = "ρ SE LIT (ρ ≥ 1, toutes les recettes)" if rho_lu else "ρ NE SE LIT PAS PARTOUT : " + ", ".join(
        f"{R} {'oui' if VA['rho']['par_recette'][R]['se_lit'] else 'non'}" for R in ("grille", "A", "B", "C"))
    branches = {"plancher → ρ": rho_lu, "superposition en f·D": V["composante_front"] == "f·D", "liés : rien": bool(G.get("rien"))}
    V["P2_branches"] = branches
    V["P2"] = "non réfutée" if all(branches.values()) else "réfutée (" + ", ".join(k for k, v in branches.items() if not v) + ")"
    V["issue_complete"] = f"ρ : {V['composante_rho']} · comptage : {V['composante_comptage']} · front : {V['composante_front']} · liés : {V['composante_lies']}"

    # ------------------------------------------------------------------ tableaux
    noms_e = C.NOMS | {"front": "front, étalonné sur E", "front_eta": "front corrigé par η (η connu)"}
    V["noms_estimateurs"] = noms_e
    L = ["| Estimateur | " + " | ".join(SIX) + " | G | survit sur les six | F − E [IC 95 %] |", "|---|" + "---|" * 9]
    for e in estimateurs:
        cel = []
        for R in SIX:
            x = VA["comptage"][e][R] if R in ("grille", "A", "B", "C") else comp[e].get(R)
            cel.append(f"{fmt(x['mediane'], '.2f')} / {fmt(x['max'], '.2f')}{' ✓' if x['survit'] else ''}" if x else "—")
        xg = comp[e].get("G")
        cel.append(f"{fmt(xg['mediane'], '.2f')} / {fmt(xg['max'], '.2f')}{' ✓' if xg['survit'] else ''}" if xg else "—")
        dfe = V["diff_F_moins_E"][e]
        L.append(f"| {noms_e[e]} | " + " | ".join(cel) + f" | {'oui' if partout(e) else 'non'} | {fmt(dfe['moyenne'], '+.2f')} [{fmt(dfe['ic95'][0], '+.2f')} ; {fmt(dfe['ic95'][1], '+.2f')}] |")
    V["tableau_comptage"] = "\n".join(L).replace("inf", "∞")
    L = ["| Estimateur | Recette | " + " | ".join(f"{b}×" for b in BUDGETS) + " |", "|---|---|" + "---|" * 5]
    for e in ("jetons:ref", "fenetres:ref", "jetons:ref:oracle", "fenetres:ref:oracle", "exact:train:oracle", "perte"):
        for R in RECETTES:
            if R in comp.get(e, {}):
                L.append(f"| {noms_e[e]} | {R} | " + " | ".join(fmt(comp[e][R]["signee_par_budget"][b], "+.2f") for b in BUDGETS) + " |")
    V["tableau_signees"] = "\n".join(L).replace("inf", "∞")
    L = ["| Recette | lignes jamais vues | détectées sur les poids | faux positifs | manquées | AUC −\\|s\\| min / médiane | AUC Magikarp min / médiane | ρ̂ des embeddings (min / max) |", "|---|---|---|---|---|---|---|---|"]
    for R, x in V["detection"].items():
        L.append(f"| {R} | {fmt(x['n_jamais_moyen'], '.0f')} | {fmt(x['n_det_moyen'], '.0f')} | {fmt(x['faux_positifs_moyen'], '.0f')} | {fmt(x['manques_moyen'], '.0f')} | "
                 f"{fmt(x['auc_norme'][0], '.3f')} / {fmt(x['auc_norme'][1], '.3f')} | {fmt(x['auc_magikarp'][0], '.3f')} / {fmt(x['auc_magikarp'][1], '.3f')} | {fmt(x['rho_poids_emb'][0], '.3f')} / {fmt(x['rho_poids_emb'][1], '.3f')} |")
    V["tableau_detection"] = "\n".join(L)
    L = ["| Seuil s* | â [IC 95 %] | b̂ [IC 95 %] | fronts indéfinis | classe |", "|---|---|---|---|---|"]
    for t in C.SEUILS_FORME:
        x = fr[str(t)]
        L.append(f"| {fmt(t, '.2f')} | {fmt(x.get('a', math.nan), '.2f')} [{fmt(x.get('ic_a', [math.nan] * 2)[0], '.2f')} ; {fmt(x.get('ic_a', [math.nan] * 2)[1], '.2f')}] | "
                 f"{fmt(x.get('b', math.nan), '.2f')} [{fmt(x.get('ic_b', [math.nan] * 2)[0], '.2f')} ; {fmt(x.get('ic_b', [math.nan] * 2)[1], '.2f')}] | {x['n_indefini']} / {x['n']} | {x['classe']} |")
    V["tableau_front"] = "\n".join(L)
    L = ["| Recette | " + " | ".join(f"{b}×" for b in BUDGETS) + " | pente en log₁₀ D |", "|---|" + "---|" * 6]
    for R in RECETTES:
        cel = []
        for b in BUDGETS:
            v = [r["front"][st] for r in runs if r["recette"] == R and r["b"] == b]
            cel.append(" ; ".join(fmt(x, ".2f") for x in v) or "—")
        L.append(f"| {R} | " + " | ".join(cel) + f" | {fmt(-pentes.get(R, math.nan), '.2f')} |")
    V["tableau_front_modeles"] = "\n".join(L)
    L = ["| Estimateur | E (étalonnage) | F | G |", "|---|---|---|---|"]
    for e, x in V["front_est"].items():
        L.append(f"| {noms_e[e]} | " + " | ".join(f"{fmt(x[R]['mediane'], '.2f')} / {fmt(x[R]['max'], '.2f')}{' ✓' if x[R]['survit'] else ''}" if R in x else "—" for R in RECETTES) + " |")
    V["tableau_front_est"] = "\n".join(L)
    L = ["| Estimateur | Ensemble | médiane est. / perte | écart moyen à la perte [IC 95 %] | bat | combinaison : médiane | complète | r |", "|---|---|---|---|---|---|---|---|"]
    for e, x in p3.items():
        L.append(f"| {noms_e[e]} | {x['ensemble']} | {fmt(x['bat']['mediane_est'], '.2f')} / {fmt(x['bat']['mediane_perte'], '.2f')} | {fmt(x['bat']['diff_moyenne'], '+.2f')} [{fmt(x['bat']['ic95'][0], '+.2f')} ; {fmt(x['bat']['ic95'][1], '+.2f')}] | "
                 f"{'oui' if x['bat']['bat'] else 'non'} | {fmt(x['complete']['mediane_est'], '.2f')} | {'oui' if x['complete']['bat'] else 'non'} | {fmt(x['corr'], '.2f')} |")
    V["tableau_p3"] = "\n".join(L).replace("inf", "∞")

    # ------------------------------------------------------------------ figures
    if EF:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        cmap = plt.get_cmap("viridis")
        for ax, (titre, xf) in zip(axes, (("f", lambda r: 0.0), ("f·D", lambda r: math.log10(r["D"])), ("f·D·η", lambda r: math.log10(r["D"] * r["eta"])))):
            for r in EF:
                cc, mm = r["courbe"]
                ax.plot(cc + xf(r), mm, color=cmap(math.log2(r["b"]) / 4), ls="-" if r["recette"] == "E" else "--", lw=1, alpha=0.8)
            ax.axhline(C.S_ETOILE, color="k", lw=0.5)
            ax.set_xlabel(f"log₁₀ {titre}  (f : fréquence de référence)")
        axes[0].set_ylabel("état médian ln(n / n̂₀)")
        axes[0].set_title("E trait plein, F tirets ; couleur : budget", fontsize=9)
        fig.tight_layout(); fig.savefig(sorties / "figures" / "etape-3-front.png", dpi=120); plt.close(fig)
    if runs:
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, R in enumerate(RECETTES):
            rr = [r for r in runs if r["recette"] == R]
            for e, mk in (("jetons:ref", "o"), ("jetons:ref:oracle", "x")):
                ax.scatter([r["D"] for r in rr], [r["err"][e] if math.isfinite(r["err"][e]) else 6 for r in rr], marker=mk, s=20, color=f"C{i}", label=f"{R}, {'oracle' if 'oracle' in e else 'poids'}")
        ax.set_xscale("log"); ax.axhspan(-0.5, 0.5, color="0.9"); ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("D (tokens)"); ax.set_ylabel("log₂(D̂/D), jetons, référence (∞ à 6)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(sorties / "figures" / "etape-3-comptage.png", dpi=120); plt.close(fig)

    # ------------------------------------------------------------------ carte
    def ligne(e, R):
        x = comp.get(e, {}).get(R)
        return fmt(x["mediane"], ".2f").replace("inf", "∞") if x else "—"
    lc = []
    if comp:
        lc.append(f"| D | comptage des tokens jamais vus, détection exacte (borne) | grille, A, B, C, E, F, G | médiane, exact sur l'entraînement : "
                  + " / ".join(f"{fmt(VA['comptage']['exact:train:oracle'][R]['mediane'], '.2f')}" for R in ("grille", "A", "B", "C")) + f" / {ligne('exact:train:oracle', 'E')} / {ligne('exact:train:oracle', 'F')} / {ligne('exact:train:oracle', 'G')} ; "
                  f"fenêtres de référence : " + " / ".join(f"{fmt(VA['comptage']['fenetres:ref:oracle'][R]['mediane'], '.2f')}" for R in ("grille", "A", "B", "C")) + f" / {ligne('fenetres:ref:oracle', 'E')} / {ligne('fenetres:ref:oracle', 'F')} / {ligne('fenetres:ref:oracle', 'G')} | 3 |")
        lc.append(f"| D | même comptage, détection sur les poids seuls (fenêtres, référence) | E / F / G | {ligne('fenetres:ref', 'E')} / {ligne('fenetres:ref', 'F')} / {ligne('fenetres:ref', 'G')} ; F − E : "
                  f"{fmt(V['diff_F_moins_E']['fenetres:ref']['moyenne'], '+.2f')} doublement | 3 |")
    if "a" in fr.get(st, {}):
        lc.append(f"| f·D·η^a | front de maturation, sans weight decay sur les embeddings | E, F | â = {fmt(fr[st]['a'], '.2f')} [{fmt(fr[st]['ic_a'][0], '.2f')} ; {fmt(fr[st]['ic_a'][1], '.2f')}], "
                  f"b̂ = {fmt(fr[st]['b'], '.2f')} : {fr[st]['classe']} | 3 |")
    if "front" in V["front_est"]:
        lc.append(f"| D | front étalonné sur E, appliqué à F (η différent) | F | {fmt(V['front_est']['front']['F']['mediane'], '.2f')} ; corrigé par η connu : {fmt(V['front_est']['front_eta']['F']['mediane'], '.2f')} | 3 |")
    if G:
        lc.append(f"| — | embeddings liés : plancher, détection, comptage | G | écart au plancher ≥ {fmt(100 * G['ecart_plancher'][0], '.0f')} % ; AUC de −\\|s\\| au plus {fmt(G['auc_norme_max'], '.3f')} (\\|s\\| classe les tokens jamais vus à l'envers de la règle préenregistrée), Magikarp {fmt(G['auc_magikarp_max'], '.4f')} ; comptage par la règle \\|s\\| < 0,15 : échoue | 3 |")
    V["lignes_carte"] = lc

    # ------------------------------------------------------------------ sorties
    for r in runs:
        for k in ("entree", "jamais", "normes_init", "brut", "cent", "magikarp", "E_final", "s", "courbe", "plan", "res", "cfg"):
            r.pop(k, None)
    V["runs"] = runs
    T = ["# Étape 3 : tableaux complets", "", f"Produit par `uv run python scripts/analyser_etape3.py` le {V['date_analyse']}.", "",
         "## Comptage", "", V["tableau_comptage"], "", V["tableau_signees"], "", "## Détection", "", V["tableau_detection"], "",
         "## Front", "", V["tableau_front"], "", V["tableau_front_modeles"], "", V["tableau_front_est"], "", "## P3", "", V["tableau_p3"], "",
         "## Chaîne et santé", "", V["tableau_criteres"], "", V["tableau_sante"], "", V["tableau_pertes"]]
    (sorties / "etape-3-tableaux.md").write_text("\n".join(T) + "\n")
    (sorties / "etape-3-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    gab = RACINE / "rapports" / "etape-3.gabarit.md"
    if gab.exists():
        def remplacer(m):
            chemin, _, f = m.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else (v[p] if p in v else v[int(p)])
            if isinstance(v, bool):
                return "oui" if v else "non"
            return fmt(v, f.strip() or ".3g").replace("inf", "∞") if isinstance(v, (int, float)) else str(v)
        (sorties / "etape-3.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    print(json.dumps({k: V[k] for k in ("issue_complete", "P2", "P3_embeddings", "chaine_cassee", "liste_malsaines", "n_runs")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
