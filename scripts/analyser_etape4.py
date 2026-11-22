"""Analyse de l'étape 4, partie B, et rapport (preenregistrement-etape-4.md, sections 6 à 10).

Usage : uv run python scripts/analyser_etape4.py [--racine runs] [--essai]
Lit : configs/plan_etape4.yaml ; configs/front_etape4.json (loi figée) ; rapports/etape-4-a-valeurs.json (prédictions) ;
      configs/estimateurs_etape2.json (perte et multi_replie figés) ; configs/estimateurs_etape3.json (poids de la perte) ;
      rapports/etape-3-a-valeurs.json (référence ρ = 1 sur le cosinus) ; par run : resultat.json, config.json, lancement.json,
      taux.npy, expositions.npz, normes_init.npy, lignes.npz, lignes_replie.npz, stats.json, stats_replie.json,
      poids_final.pt ; verifications/tests/ ; frequences/.
Écrit : rapports/etape-4-valeurs.json, rapports/etape-4-tableaux.md, rapports/figures/etape-4-*.png,
        rapports/etape-4.md (rapports/etape-4.gabarit.md avec les {{valeurs}} remplacées).
--essai : données factices (runs d'autres étapes renommés) ; les critères de chaîne liés à git, à la courbe et à
          l'initialisation ne sont pas appliqués.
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
import etape4_commun as C4
from analyser_etape0 import fmt
from enregistrer_tests import CHEMINS_ENTRAINEMENT_ETAPE4 as CHEMINS_ENTRAINEMENT, git  # chemins contrôlés à l'étape 4 (E49)
from odometre import courbe as courbe_taux
from odometre.modele import ConfigModele, Decodeur
from sante_etape1 import entropie_unigramme, sante

RACINE = C.RACINE
LOG2 = math.log10(2)
GRAINE_BOOT = 20261121
DECISIFS_COMPTAGE = ("jetons:ref", "fenetres:ref")
ST = str(C.S_ETOILE)


def init_reconstruite(cm: dict, graine: int) -> torch.Tensor:
    torch.manual_seed(graine)
    return Decodeur(ConfigModele(**cm)).emb.weight.detach().clone()


def resume_ecart(e: np.ndarray, groupes: list, n_boot: int) -> dict:
    """Écart absolu médian (décades), IC 95 % par rééchantillonnage des groupes de graine ; un front indéfini compte ∞."""
    a = np.abs(np.asarray(e, float))
    a[~np.isfinite(a)] = np.inf
    r = C.resume(a, groupes, rng_seed=GRAINE_BOOT, n_boot=n_boot)
    r["signe_moyen"] = float(np.mean(e)) if np.all(np.isfinite(e)) else math.nan
    return r


def appliquer_etape2(e: dict, r: dict) -> float:
    """û = log₂(D̂/D_1×) d'un estimateur figé de l'étape 2 (même code que scripts/analyser_etape2.py)."""
    if e["type"] == "lineaire":
        x = [r["valeurs"][e["jeu"]][k] for k in e["stats"]]
        return C2.predire_lineaire(np.array(e["coef"]), x) if all(math.isfinite(v) for v in x) else math.nan
    v = r["perte"] if e["jeu"] == "perte" else r["valeurs"][e["jeu"]][e["stats"][0]]
    return C2.lire_courbe((np.array(e["moyennes"]), np.array(e["cibles_u"])), v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=None)
    ap.add_argument("--dossier_sorties", default=None)
    ap.add_argument("--essai", action="store_true")
    ap.add_argument("--n_boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    plan = C4.lire_plan()
    racine = Path(a.racine) if a.racine else RACINE / plan["racine"]
    sorties = Path(a.dossier_sorties) if a.dossier_sorties else RACINE / "rapports"
    (sorties / "figures").mkdir(parents=True, exist_ok=True)
    FIG = json.loads((RACINE / "configs/front_etape4.json").read_text())
    VA = json.loads((RACINE / "rapports/etape-4-a-valeurs.json").read_text())
    PRED = {p["nom"]: p for p in VA["predictions"]}
    EST2 = json.loads((RACINE / "configs/estimateurs_etape2.json").read_text())["estimateurs"]
    V3A = json.loads((RACINE / "rapports/etape-3-a-valeurs.json").read_text())
    corpus = C.Corpus()
    M = C.estimateurs_comptage(corpus)
    fr2 = C2.Frequences()
    loi = FIG["lois"][ST]
    SEUIL = FIG["seuil_ecart_decade"]
    ent = entropie_unigramme(RACINE / "frequences")
    V: dict = {"date_analyse": time.strftime("%Y-%m-%d"), "essai": a.essai, "seuil": SEUIL, "facteurs_W": VA["facteurs_W"]}

    # ------------------------------------------------------------------ règle de repli de H (section 5)
    fH = racine / "H_b01_g8"
    pH = json.loads((fH / "resultat.json").read_text())["perte_eval"] if (fH / "resultat.json").exists() else math.nan
    repli = (fH / "ECHEC").exists() or (math.isfinite(pH) and pH > ent) or (not math.isfinite(pH) and (racine / "H3_b01_g8" / "resultat.json").exists())
    RH = "H3" if repli else "H"
    V["repli"], V["recette_H"] = bool(repli), RH
    V["perte_H_b01_g8"] = pH
    RECETTES = (RH, "W", "V")

    # ------------------------------------------------------------------ chargement
    runs = []
    for x in plan["runs"]:
        if x["niveau"] not in RECETTES:
            continue
        d = racine / x["nom"]
        if not (d / "resultat.json").exists() or not (d / "lignes_replie.npz").exists():
            continue
        res = json.loads((d / "resultat.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        etat = torch.load(d / "poids_final.pt", map_location="cpu", weights_only=True)
        r = {"nom": x["nom"], "recette": x["niveau"], "R": "H" if x["niveau"] in ("H", "H3") else x["niveau"], "b": x["facteur"],
             "k": x["graine"] // 1000, "groupe": f"{x['facteur']}_{x['graine'] // 1000}", "plan": x, "res": res, "cfg": cfg,
             "D": float(res["tokens_D"]), "eta": res["eta_pic"], "lam": res["lam"], "rho": res["rho"], "perte": res["perte_eval"]}
        expo = np.load(d / "expositions.npz")
        r["entree"], r["jamais"] = expo["entree"], expo["entree"] == 0
        r["normes_init"] = np.load(d / "normes_init.npy")
        r["taux"] = np.load(d / "taux.npy")
        r["brut"] = np.load(d / "lignes.npz")["normes_emb"]
        r["cent"] = np.load(d / "lignes_replie.npz")["normes_emb"]
        r["E_final"] = etat["emb.weight"]
        r["run2"] = C2.charger_run(d, fr2)
        runs.append(r)
    V["n_runs"] = len(runs)
    attendus = [x for x in plan["runs"] if x["niveau"] in RECETTES]
    V["n_runs_plan"] = len(attendus)
    V["runs_non_faits"] = sorted({x["nom"] for x in attendus} - {r["nom"] for r in runs})
    V["liste_runs_non_faits"] = ", ".join(V["runs_non_faits"]) or "aucun"
    V["duree_h"] = sum(r["res"]["duree_s"] for r in runs) / 3600
    V["min_par_unite"] = sum(r["res"]["duree_s"] for r in runs) / 60 / max(1, sum(r["b"] for r in runs))
    V["parametres"] = runs[0]["cfg"]["parametres"] if runs else None

    # ------------------------------------------------------------------ chaîne de mesure (section 6)
    pb = {i: [] for i in range(1, 7)}
    groupes = {}
    for r in runs:
        groupes.setdefault(r["groupe"], {})[r["R"]] = r
        cm, o = r["cfg"]["cfg"]["modele"], r["cfg"]["cfg"]["optim"]
        if not a.essai:
            init = init_reconstruite(cm, r["cfg"]["graine"])
            if not np.array_equal(init.norm(dim=1).double().numpy(), r["normes_init"]):
                pb[1].append(r["nom"])
            if r["R"] in ("H", "W") and not torch.equal(r["E_final"][torch.from_numpy(r["jamais"])], init[torch.from_numpy(r["jamais"])]):
                pb[1].append(r["nom"])
        if r["R"] == "V":
            rap = float(np.median(r["brut"][r["jamais"]] / r["normes_init"][r["jamais"]]))
            r["ecart_plancher"] = abs(rap / math.exp(r["res"]["log_produit"]) - 1)
            if r["ecart_plancher"] > 1e-3:
                pb[1].append(r["nom"])
        if int(r["entree"].sum()) != r["res"]["pas"] * r["res"]["lot"] * r["res"]["ctx"]:
            pb[2].append(r["nom"])
        if abs(r["rho"] / plan["rho_par_budget"][r["recette"]][r["b"]] - 1) > 1e-9:
            pb[3].append(r["nom"])
        if not a.essai:
            attendu = C4.taux_de_config(o, r["res"]["pas"], r["eta"])
            if r["taux"].tobytes() != attendu.tobytes():
                pb[3].append(r["nom"])
            forme_plan = "palier" if r["R"] in ("W", "V") else "cosinus"
            if (o["eta_pic"] != r["plan"]["eta"] or o["lam"] != r["plan"]["lam"] or o["wd_emb"] != (r["R"] == "V")
                    or cm["lie"] or o.get("forme", "cosinus") != forme_plan):
                pb[4].append(r["nom"])
        if not (racine / r["nom"] / "lancement.json").exists():
            pb[6].append(r["nom"])
    for g, rr in groupes.items():
        lst = list(rr.values())
        if any(not np.array_equal(lst[0]["entree"], x["entree"]) or not np.array_equal(lst[0]["normes_init"], x["normes_init"]) for x in lst[1:]):
            pb[4] += [x["nom"] for x in lst]
    tests = {str(f.relative_to(RACINE)): json.loads(f.read_text()) for f in (RACINE / "verifications/tests").glob("*.json")}
    commit_prereg = git("log", "--diff-filter=A", "--format=%H", "--", "preenregistrement-etape-4.md").splitlines() if not a.essai else []
    commit_prereg = commit_prereg[-1] if commit_prereg else ""
    V["commit_preenregistrement"] = commit_prereg[:7]
    commits, sales, reprises = set(), [], []
    if not a.essai:
        ref = {c: git("rev-parse", f"{commit_prereg}:{c}") for c in CHEMINS_ENTRAINEMENT} if commit_prereg else {}
        for r in runs:
            f_l = racine / r["nom"] / "lancement.json"
            if not f_l.exists():
                continue
            commit = r["cfg"]["commit"]
            commits.add(commit[:7])
            ok = bool(ref) and "+modifs" not in commit and "+modifs" not in r["res"]["commit"]
            ok = ok and all(git("rev-parse", f"{commit[:40]}:{c}") == ref[c] for c in CHEMINS_ENTRAINEMENT)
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
    lib = {1: "1. H, W : lignes jamais vues = initialisation au bit près ; V : plancher = Π(1 − ηₜλ) à 10⁻³ ; normes initiales reconstruites",
           2: "2. comptes d'entrée = pas × lot × contexte", 3: "3. ρ journalisé = λ·Σηₜ du plan ; taux journalisés = courbe exacte de la recette",
           4: "4. appariement dans les groupes de graine ; η, λ, wd_emb, forme du plan",
           5: "5. code et recettes à l'empreinte du préenregistrement de l'étape 4, tests enregistrés", 6: "6. trace de lancement"}
    V["tableau_criteres"] = "\n".join(["| Critère | Cassé | Runs en cause |", "|---|---|---|"]
                                      + [f"| {lib[i]} | {'oui' if V['criteres'][i] else 'non'} | {', '.join(V['criteres'][i]) or '—'} |" for i in lib])
    V["ecart_plancher_V_max"] = max((r["ecart_plancher"] for r in runs if r["R"] == "V"), default=math.nan)

    # ------------------------------------------------------------------ santé
    S = sante(plan, racine, ent, [8, 9]) if runs else {}
    V["sante"] = {R: S.get(R, {}) for R in RECETTES}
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
    L = ["| Recette | η_pic | forme | " + " | ".join(f"{b}×" for b in (1, 2, 4, 8, 16)) + " |", "|---|---|---|" + "---|" * 5]
    for R in RECETTES:
        cel = []
        for b in (1, 2, 4, 8, 16):
            p = [r["perte"] for r in runs if r["recette"] == R and r["b"] == b]
            cel.append(f"{fmt(np.mean(p), '.3f')} ± {fmt(np.std(p, ddof=1) if len(p) > 1 else math.nan, '.3f')} (n = {len(p)})" if p else "—")
        L.append(f"| {R} | {fmt(plan['niveaux'][R]['eta_pic'], '.0e')} | {plan['niveaux'][R]['forme']} | " + " | ".join(cel) + " |")
    V["tableau_pertes"] = "\n".join(L)

    # ------------------------------------------------------------------ fronts et écarts aux prédictions
    for r in runs:
        r["front"] = C4.fronts(r["cent"], corpus.f["ref"])
        p = PRED[r["nom"]]
        r["logQ"] = p["logQ"]
        if "x_f" in p:
            r["ecart"] = {h: {st: r["front"][st] - p["x_f"][h][st] for st in p["x_f"][h]} for h in C4.HYPOTHESES}
    rH = [r for r in runs if r["R"] == "H"]
    rH4 = [r for r in rH if r["b"] <= 4]
    rW = [r for r in runs if r["R"] == "W"]
    rV = [r for r in runs if r["R"] == "V"]
    nb = a.n_boot

    # H : loi D·η² (section 7.1)
    H = {}
    if rH:
        H["n_indefini"] = sum(1 for r in rH if not math.isfinite(r["front"][ST]))
        H["decision"] = resume_ecart(np.array([r["ecart"]["pic"][ST] for r in rH4]), [r["groupe"] for r in rH4], nb) if rH4 else None
        H["tous"] = resume_ecart(np.array([r["ecart"]["pic"][ST] for r in rH]), [r["groupe"] for r in rH], nb)
        H["extrapolation_8x"] = [float(r["ecart"]["pic"][ST]) for r in rH if r["b"] == 8]
        H["controles"] = {st: resume_ecart(np.array([r["ecart"]["pic"][st] for r in rH4]), [r["groupe"] for r in rH4], nb) for st in ("0.1", "0.5")} if rH4 else {}
        if H["decision"]:
            ic = H["decision"]["ic95"]
            H["ecart_sous_seuil"] = bool(ic[1] <= SEUIL)
            H["ecart_au_dessus"] = bool(ic[0] > SEUIL)
    V["H"] = H

    # estimateurs de D par le front (sections 7.1 et 7.2)
    for r in runs:
        r["err"] = {}
        if r["R"] in ("H", "W"):
            lq = C4.inverser(loi, r["front"][ST])
            for h in C4.HYPOTHESES:
                decal = r["logQ"][h] - r["logQ"]["pic"]          # log₁₀ du facteur de la courbe sous l'hypothèse h
                r["err"]["front_" + h] = ((lq - decal - r["logQ"]["pic"]) / LOG2) if math.isfinite(lq) else math.inf
        for e in DECISIFS_COMPTAGE:
            fM, dmax = M[e]
            s, _ = C.etat(r["cent"])
            r["err"][e] = C.erreur(C.inverser(fM, int(C.detectes(s).sum()), dmax), r["D"])
        u1 = math.log2(r["D"] / C.D1)
        r["err"]["perte"] = appliquer_etape2(EST2["perte"], r["run2"]) - u1
        r["err"]["multi_replie"] = appliquer_etape2(EST2["multi_replie"], r["run2"]) - u1
    est = {}
    for nom_e in ("front_pic", "front_somme", "front_carres", "perte", "multi_replie") + DECISIFS_COMPTAGE:
        est[nom_e] = {}
        for R, rr in (("H", rH), ("W", rW), ("V", rV)):
            if rr and nom_e in rr[0]["err"]:
                x = C.resume(np.array([r["err"][nom_e] for r in rr]), [r["groupe"] for r in rr], rng_seed=GRAINE_BOOT, n_boot=nb)
                x["signee_par_budget"] = {b: float(np.mean([r["err"][nom_e] for r in rr if r["b"] == b])) for b in sorted({r["b"] for r in rr})}
                est[nom_e][R] = x
    V["estimateurs"] = est

    # W : quelle grandeur de la courbe (section 7.2)
    Wd = {}
    if rW:
        Wd["n_indefini"] = sum(1 for r in rW if not math.isfinite(r["front"][ST]))
        Wd["par_hyp"] = {h: resume_ecart(np.array([r["ecart"][h][ST] for r in rW]), [r["groupe"] for r in rW], nb) for h in C4.HYPOTHESES}
        Wd["controles"] = {st: {h: resume_ecart(np.array([r["ecart"][h][st] for r in rW]), [r["groupe"] for r in rW], nb) for h in C4.HYPOTHESES} for st in ("0.1", "0.5")}
        cand = [h for h in C4.HYPOTHESES if Wd["par_hyp"][h]["ic95"][1] <= SEUIL]
        retenue = [h for h in cand if all(Wd["par_hyp"][g]["ic95"][0] > Wd["par_hyp"][h]["ic95"][1] for g in C4.HYPOTHESES if g != h)]
        Wd["candidates"] = cand
        Wd["retenue"] = retenue[0] if len(retenue) == 1 else None
        Wd["issue"] = (f"{C4.NOMS_HYP[retenue[0]]} RETENUE" if len(retenue) == 1 else
                       ("AUCUNE DES TROIS" if not cand else "NON DÉPARTAGÉE (" + ", ".join(C4.NOMS_HYP[h] for h in cand) + ")"))
        # exploratoire : facteur effectif de la courbe, décalage de log₁₀ Q qui minimise l'écart médian
        grille_c = np.linspace(-1.0, 1.0, 2001)
        med = [np.median([abs(r["front"][ST] - C4.predire(loi, r["logQ"]["pic"] + c)) for r in rW]) for c in grille_c]
        Wd["facteur_effectif_log10"] = float(grille_c[int(np.argmin(med))])
        Wd["facteur_effectif"] = float(10 ** Wd["facteur_effectif_log10"])
    V["W"] = Wd

    # issue « loi »
    sH = est.get("front_pic", {}).get("H")
    if not H or not H.get("decision"):
        V["issue_loi"] = "NON TESTÉE"
    elif H["n_indefini"] > 2 or not (sH and sH["survit"]):
        V["issue_loi"] = "LOI INFIRMÉE"
    elif H["ecart_sous_seuil"]:
        V["issue_loi"] = "LOI D·η² CONFIRMÉE"
    else:
        V["issue_loi"] = "LOI PARTIELLE"
    V["issue_courbe"] = Wd.get("issue", "NON TESTÉE")
    hW = Wd.get("retenue")
    V["lecture_W_courbe_connue"] = bool(hW and est["front_" + hW]["W"]["survit"]) if rW else False
    V["lecture_W_eta_pic_seul"] = bool(rW and est["front_pic"]["W"]["survit"])

    # ------------------------------------------------------------------ P3 : le front contre la perte (section 7.3)
    wf, wp = FIG["poids_p3"]["front_pic"], FIG["poids_p3"]["perte"]
    p3 = {}
    ens = {"front_pic:H": ("front_pic", rH)}
    if rW:
        ens["front_pic:W"] = ("front_pic", rW)
        if hW and hW != "pic":
            ens[f"front_{hW}:W"] = (f"front_{hW}", rW)
    for cle, (e, rr) in ens.items():
        if not rr:
            continue
        ee, ep = np.array([r["err"][e] for r in rr]), np.array([r["err"]["perte"] for r in rr])
        g = [r["groupe"] for r in rr]
        lD = np.log2([r["D"] for r in rr])
        uc = C.combiner(ee, ep, wf, wp)
        fin = np.isfinite(ee)
        cst = float(np.median((ee + lD)[fin])) if fin.any() else math.nan
        uc0 = C.combiner(cst - lD, ep, wf, wp)
        x = {"bat": C.bat_la_perte(ee, ep, g, rng_seed=GRAINE_BOOT, n_boot=nb), "combinaison": C.bat_la_perte(uc, ep, g, rng_seed=GRAINE_BOOT, n_boot=nb),
             "constant": C.bat_la_perte(uc0, ep, g, rng_seed=GRAINE_BOOT, n_boot=nb), "contre_constant": C.bat_la_perte(uc, uc0, g, rng_seed=GRAINE_BOOT, n_boot=nb),
             "corr": float(np.corrcoef(ee[fin], ep[fin])[0, 1]) if fin.sum() > 2 else math.nan, "part_du_poids": wf / (wf + wp)}
        x["complete"] = bool(x["combinaison"]["bat"] and x["contre_constant"]["bat"])
        p3[cle] = x
    V["p3"] = p3
    gagnants = [k for k, x in p3.items() if x["bat"]["bat"] or x["complete"]]
    V["P3_front"] = ("non réfutée (" + ", ".join(gagnants) + ")") if gagnants else "réfutée"

    # ------------------------------------------------------------------ V : la carte sous une autre forme de courbe (section 7.4)
    VV = {}
    ref_r1 = [m for m in V3A["runs"] if m["recette"] == "grille" and abs(m["rho"] - 1.0005) < 1e-3]
    VV["ref_r1_n"] = len(ref_r1)
    if rV:
        for r in rV:
            r["rho_poids"] = C.S.rho_estime(C.S.plancher_poids(r["brut"]), r["cfg"]["cfg"]["modele"]["sigma_init"], r["cfg"]["cfg"]["modele"]["d"])
            r["rho_exact"] = C.S.rho_estime(float(np.median(r["brut"][r["jamais"]])), r["cfg"]["cfg"]["modele"]["sigma_init"], r["cfg"]["cfg"]["modele"]["d"])
            r["rel_rho"] = abs(r["rho_poids"] / r["rho"] - 1)
            r["rel_rho_exact"] = abs(r["rho_exact"] / r["rho"] - 1)
        rel = [r["rel_rho"] for r in rV]
        rel_r1 = [abs(m["rho_poids"] / m["rho"] - 1) for m in ref_r1]
        borne = V3A["rho"]["erreur_relative_max_rho_ge_1"]
        VV["rho"] = {"mediane": float(np.median(rel)), "max": float(np.max(rel)), "max_exact": float(max(r["rel_rho_exact"] for r in rV)),
                     "borne_etape3": borne, "tient": bool(max(rel) <= borne),
                     "ref_r1_mediane": float(np.median(rel_r1)), "ref_r1_max": float(np.max(rel_r1))}
        VV["comptage"] = {}
        for e in DECISIFS_COMPTAGE:
            er1 = np.array([m["err"][e] for m in ref_r1])
            s_r1 = C.resume(er1, [m["groupe"] for m in ref_r1], rng_seed=GRAINE_BOOT, n_boot=nb)
            VV["comptage"][e] = {"V": est[e]["V"], "ref_r1": {"mediane": s_r1["mediane"], "max": s_r1["max"], "survit": s_r1["survit"]},
                                 "meme_verdict": bool(est[e]["V"]["survit"] == s_r1["survit"])}
        VV["perte_survit"] = est["perte"]["V"]["survit"]
        VV["replie_survit"] = est["multi_replie"]["V"]["survit"]
        tient = [n for n, ok in (("ρ̂", VV["rho"]["tient"]), ("comptage (jetons)", VV["comptage"]["jetons:ref"]["meme_verdict"]),
                                 ("comptage (fenêtres)", VV["comptage"]["fenetres:ref"]["meme_verdict"]),
                                 ("perte figée", VV["perte_survit"]), ("replié figé", VV["replie_survit"])) if ok]
        casse = [n for n in ("ρ̂", "comptage (jetons)", "comptage (fenêtres)", "perte figée", "replié figé") if n not in tient]
        VV["tient"], VV["casse"] = ", ".join(tient) or "rien", ", ".join(casse) or "rien"
        VV["issue"] = f"TIENT : {VV['tient']} · CASSE : {VV['casse']}"
    V["V"] = VV
    V["issue_V"] = VV.get("issue", "NON TESTÉE")
    V["issue_complete"] = f"loi : {V['issue_loi']} · courbe : {V['issue_courbe']} · V : {V['issue_V']}"

    # ------------------------------------------------------------------ exploratoire : k réestimé sur E, F et H
    VA3 = json.loads((RACINE / "rapports/etape-3-valeurs.json").read_text())
    ef = [(VA3["front_par_modele"][m["nom"]], m["D"], m["eta"], m["groupe"] + m["nom"][0]) for m in VA3["runs"] if m["recette"] in ("E", "F")]
    efh = ef + [(r["front"][ST], r["D"], r["eta"], r["groupe"] + "H") for r in rH]
    ok = [t for t in efh if math.isfinite(t[0])]
    if rH and len(ok) > 4:
        X = np.array([[1.0, -math.log10(D), -math.log10(e)] for _, D, e, _ in ok])
        y = np.array([t[0] for t in ok])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        V["k_efh"] = float(coef[2] / coef[1])
        V["b_efh"] = float(coef[1])

    # ------------------------------------------------------------------ tableaux
    def cel(x):
        return f"{fmt(x['mediane'], '.2f')} [{fmt(x['ic95'][0], '.2f')} ; {fmt(x['ic95'][1], '.2f')}] / {fmt(x['max'], '.2f')}".replace("inf", "∞")
    L = ["| Run | x_f(0,25) observé | prédit | écart (décades) |", "|---|---|---|---|"]
    for r in rH:
        p = PRED[r["nom"]]
        L.append(f"| {r['nom']} | {fmt(r['front'][ST], '.3f')} | {fmt(p['x_f']['pic'][ST], '.3f')}{' (extrapolation)' if p['extrapolation']['pic'] else ''} | {fmt(r['ecart']['pic'][ST], '+.3f')} |")
    V["tableau_H"] = "\n".join(L)
    L = ["| Run | x_f(0,25) observé | prédit : pic | somme | carres | écart : pic | somme | carres |", "|---|---|---|---|---|---|---|---|"]
    for r in rW:
        p = PRED[r["nom"]]
        L.append(f"| {r['nom']} | {fmt(r['front'][ST], '.3f')} | " + " | ".join(fmt(p["x_f"][h][ST], ".3f") for h in C4.HYPOTHESES) + " | "
                 + " | ".join(fmt(r["ecart"][h][ST], "+.3f") for h in C4.HYPOTHESES) + " |")
    V["tableau_W"] = "\n".join(L)
    L = ["| Hypothèse | écart absolu médian [IC 95 %] / max (décades) | s* = 0,1 | s* = 0,5 |", "|---|---|---|---|"]
    for h in C4.HYPOTHESES:
        if Wd:
            L.append(f"| {C4.NOMS_HYP[h]} | {cel(Wd['par_hyp'][h])} | {cel(Wd['controles']['0.1'][h])} | {cel(Wd['controles']['0.5'][h])} |")
    V["tableau_W_hyp"] = "\n".join(L)
    L = ["| Estimateur | H | W | V |", "|---|---|---|---|"]
    noms = {"front_pic": "front, η_pic connu (forme ignorée)", "front_somme": "front, courbe connue, hypothèse somme",
            "front_carres": "front, courbe connue, hypothèse carres", "perte": "inversion de la perte (figée, étape 2)",
            "multi_replie": "kurtosis + α de Hill repliés (figé, étape 2)", "jetons:ref": C.NOMS["jetons:ref"], "fenetres:ref": C.NOMS["fenetres:ref"]}
    V["noms_estimateurs"] = noms
    for e, x in est.items():
        L.append(f"| {noms[e]} | " + " | ".join((cel(x[R]) + (" ✓" if x[R]["survit"] else "")) if R in x else "—" for R in ("H", "W", "V")) + " |")
    V["tableau_estimateurs"] = "\n".join(L)
    L = ["| Estimateur | Ensemble | médiane est. / perte | écart moyen à la perte [IC 95 %] | bat | combinaison bat la perte | bat le contrôle constant | complète | r |", "|---|---|---|---|---|---|---|---|---|"]
    for k, x in p3.items():
        e, R = k.split(":")
        L.append(f"| {noms[e]} | {R} | {fmt(x['bat']['mediane_est'], '.2f')} / {fmt(x['bat']['mediane_perte'], '.2f')} | {fmt(x['bat']['diff_moyenne'], '+.2f')} [{fmt(x['bat']['ic95'][0], '+.2f')} ; {fmt(x['bat']['ic95'][1], '+.2f')}] | "
                 f"{'oui' if x['bat']['bat'] else 'non'} | {'oui' if x['combinaison']['bat'] else 'non'} | {'oui' if x['contre_constant']['bat'] else 'non'} | {'oui' if x['complete'] else 'non'} | {fmt(x['corr'], '.2f')} |")
    V["tableau_p3"] = "\n".join(L).replace("inf", "∞")
    if VV:
        L = ["| Mesure | V (palier, ρ = 1) | référence : grille, cosinus, ρ = 1 | tient |", "|---|---|---|---|",
             f"| ρ̂, erreur relative médiane / max | {fmt(100 * VV['rho']['mediane'], '.1f')} % / {fmt(100 * VV['rho']['max'], '.1f')} % | {fmt(100 * VV['rho']['ref_r1_mediane'], '.1f')} % / {fmt(100 * VV['rho']['ref_r1_max'], '.1f')} % | {'oui' if VV['rho']['tient'] else 'non'} (borne {fmt(100 * VV['rho']['borne_etape3'], '.1f')} %) |"]
        for e in DECISIFS_COMPTAGE:
            c = VV["comptage"][e]
            L.append(f"| {noms[e]} : médiane / max | {fmt(c['V']['mediane'], '.2f')} / {fmt(c['V']['max'], '.2f')}{' ✓' if c['V']['survit'] else ''} | {fmt(c['ref_r1']['mediane'], '.2f')} / {fmt(c['ref_r1']['max'], '.2f')}{' ✓' if c['ref_r1']['survit'] else ''} | {'oui' if c['meme_verdict'] else 'non'} |")
        for e in ("perte", "multi_replie"):
            x = est[e]["V"]
            L.append(f"| {noms[e]} : médiane / max | {fmt(x['mediane'], '.2f')} / {fmt(x['max'], '.2f')}{' ✓' if x['survit'] else ''} | (étape 2 : A, B, C) | {'oui' if x['survit'] else 'non'} |")
        V["tableau_V"] = "\n".join(L).replace("inf", "∞")
    else:
        V["tableau_V"] = "—"

    # ------------------------------------------------------------------ figures
    if rH or rW:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        Lq = np.linspace(0.4, 3.0, 200)
        for ax, (titre, h) in zip(axes, (("η_pic²·D", "pic"), ("hypothèse retenue sur W" if hW else "carres", hW or "carres"))):
            ax.plot(Lq, [C4.predire(loi, q) for q in Lq], color="0.5", lw=1, label="loi figée (E, F)")
            ax.scatter(loi["niveaux"], loi["moyennes"], color="0.3", s=12)
            for R, rr, m in (("H", rH, "o"), ("W", rW, "s")):
                ax.scatter([r["logQ"][h] for r in rr], [r["front"][ST] for r in rr], marker=m, s=22, label=R)
            ax.set_xlabel(f"log₁₀ Q ({titre})"); ax.set_ylabel("x_f(0,25)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(sorties / "figures" / "etape-4-front.png", dpi=120); plt.close(fig)

    # ------------------------------------------------------------------ carte
    lc = []
    if H.get("decision"):
        lc.append(f"| D·η² (hors échantillon) | position du front, loi figée sur E et F | H (η × 2) | écart médian au front prédit {fmt(H['decision']['mediane'], '.3f')} décade "
                  f"[{fmt(H['decision']['ic95'][0], '.3f')} ; {fmt(H['decision']['ic95'][1], '.3f')}] : {V['issue_loi']} | 4 |")
        lc.append(f"| D, η connu | front inversé par la loi figée (D̂ = Q̂/η²), sans weight decay sur les embeddings | H / W | {fmt(est['front_pic']['H']['mediane'], '.2f')} / "
                  + (fmt(est['front_pic']['W']['mediane'], '.2f') if rW else "—") + " (forme de la courbe ignorée)"
                  + (f" ; courbe connue ({C4.NOMS_HYP[hW]}) : {fmt(est['front_' + hW]['W']['mediane'], '.2f')}" if hW else "") + " | 4 |")
    if Wd:
        lc.append(f"| variable de la courbe | front sous palier puis chute | W | {V['issue_courbe']} ; facteur effectif {fmt(Wd['facteur_effectif'], '.2f')} (exploratoire) | 4 |")
    if VV:
        lc.append(f"| ρ, comptage, estimateurs figés | sous palier puis chute, sans réétalonnage | V | ρ̂ : {fmt(100 * VV['rho']['max'], '.1f')} % au pire ; "
                  f"comptage : jetons {fmt(VV['comptage']['jetons:ref']['V']['mediane'], '.2f')} (r1 {fmt(VV['comptage']['jetons:ref']['ref_r1']['mediane'], '.2f')}), fenêtres {fmt(VV['comptage']['fenetres:ref']['V']['mediane'], '.2f')} (r1 {fmt(VV['comptage']['fenetres:ref']['ref_r1']['mediane'], '.2f')}) ; perte {fmt(est['perte']['V']['mediane'], '.2f')} ; replié {fmt(est['multi_replie']['V']['mediane'], '.2f')} ; "
                  f"tient : {VV['tient']} ; casse : {VV['casse']} | 4 |")
    # ajout du 22 novembre 2026 (revue de l'étape 4, R5 ; deviations.md, E48) : ce que montre P3, affichage seulement
    if p3:
        V["part_front_combinaison"] = next(iter(p3.values()))["part_du_poids"]
        V["poids_p3_front"], V["poids_p3_perte"] = wf, wp
        battus = [k for k, x in p3.items() if x["bat"]["bat"]]
        lc.append(f"| D (P3) | front inversé contre l'inversion de la perte figée de l'étape 2 | " + " ; ".join(f"{k.split(':')[1]} ({'η connu' if k.startswith('front_pic') else 'courbe connue'})" for k in battus) + " | bat une perte étalonnée ailleurs "
                  f"(écart moyen d'erreur : " + " ; ".join(fmt(p3[k]['bat']['diff_moyenne'], '+.2f') for k in battus) + " doublement) ; "
                  f"dans la combinaison fixée d'avance, le front pèse {fmt(100 * V['part_front_combinaison'], '.0f')} % : « complète » y veut dire « remplace » (revue, R5) | 4 |")
    V["lignes_carte"] = lc

    # ------------------------------------------------------------------ sorties
    for r in runs:
        for k in ("entree", "jamais", "normes_init", "brut", "cent", "E_final", "taux", "plan", "res", "cfg", "run2"):
            r.pop(k, None)
    V["runs"] = runs
    T = ["# Étape 4 : tableaux complets", "", f"Produit par `uv run python scripts/analyser_etape4.py` le {V['date_analyse']}.", "",
         "## H", "", V["tableau_H"], "", "## W", "", V["tableau_W"], "", V["tableau_W_hyp"], "", "## Estimateurs", "", V["tableau_estimateurs"], "",
         "## P3", "", V["tableau_p3"], "", "## V", "", V["tableau_V"], "", "## Chaîne et santé", "", V["tableau_criteres"], "", V["tableau_sante"], "", V["tableau_pertes"]]
    (sorties / "etape-4-tableaux.md").write_text("\n".join(T) + "\n")
    (sorties / "etape-4-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    gab = RACINE / "rapports" / "etape-4.gabarit.md"
    if gab.exists():
        def remplacer(m):
            chemin, _, f = m.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else (v[p] if p in v else v[int(p)])
            if isinstance(v, bool):
                return "oui" if v else "non"
            if v is None:
                return "—"
            return fmt(v, f.strip() or ".3g").replace("inf", "∞") if isinstance(v, (int, float)) else str(v)
        (sorties / "etape-4.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    print(json.dumps({k: V[k] for k in ("issue_complete", "P3_front", "chaine_cassee", "liste_malsaines", "n_runs", "repli")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
