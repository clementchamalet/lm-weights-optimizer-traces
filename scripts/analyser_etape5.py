"""Analyse préenregistrée de l'étape 5 (preenregistrement-etape-5.md) : A contraste de lot, B Pythia, C OLMo 2 1B.

Usage : uv run python scripts/analyser_etape5.py [--racine runs] [--poids poids_publics] [--essai] [--n_boot 10000]
Lit : runs/L_* (resultat.json, config.json, expositions.npz, normes_init.npy, taux.npy, lignes_replie.npz, poids_final.pt,
      lancement.json), configs/etape5_fige.json, configs/front_etape4.json, configs/plan_etape5.yaml, frequences/,
      poids_publics/ (statistiques par ligne et manifeste, scripts/extraire_poids_publics.py), verifications/tests/.
Écrit : rapports/etape-5-valeurs.json, rapports/etape-5-tableaux.md, rapports/figures/etape-5-*.png et, si le gabarit
        existe, rapports/etape-5.md (rapports/etape-5.gabarit.md avec les {{valeurs}} remplacées).
Aucune règle, aucun seuil ni aucune prédiction n'est calculé ici : tout vient des fichiers figés.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import etape3_commun as C
import etape4_commun as C4
import etape5_commun as C5
from analyser_etape0 import fmt
from analyser_etape4 import init_reconstruite
from enregistrer_tests import CHEMINS_ENTRAINEMENT_ETAPE5 as CHEMINS_ENTRAINEMENT, git  # chemins contrôlés à l'étape 5 (E57)
from frequences_olmo import TOKENS_SOURCE
from odometre import stats as S
from sante_etape1 import entropie_unigramme, sante

RACINE = C.RACINE
GRAINE_BOOT = 20261122
ST = str(C.S_ETOILE)
HYP_A = ("tokens", "carres_seuls")
NOMS_A = {"tokens": "tokens par pas × Σηₜ²", "carres_seuls": "Σηₜ² seul"}


def resume_ecart(e, groupes, n_boot):
    a = np.abs(np.asarray(e, float))
    a[~np.isfinite(a)] = np.inf
    r = C.resume(a, groupes, rng_seed=GRAINE_BOOT, n_boot=n_boot)
    r["signe_moyen"] = float(np.mean(e)) if np.all(np.isfinite(e)) else math.nan
    return r


def partie_A(a, V, FIG, LOI, n_boot):
    plan = yaml.safe_load((RACINE / "configs/plan_etape5.yaml").read_text())
    racine = Path(a.racine) if a.racine else RACINE / plan["racine"]
    f_ref = C.Corpus().f["ref"]
    pred = {p["nom"]: p for p in FIG["A"]["runs"]}
    runs = []
    for x in plan["runs"]:
        d = racine / x["nom"]
        if not (d / "resultat.json").exists() or not (d / "lignes_replie.npz").exists():
            continue
        res, cfg = json.loads((d / "resultat.json").read_text()), json.loads((d / "config.json").read_text())
        r = {"nom": x["nom"], "b": x["facteur"], "k": x["graine"] // 1000, "groupe": f"{x['facteur']}_{x['graine'] // 1000}", "plan": x,
             "res": res, "cfg": cfg, "D": float(res["tokens_D"])}
        expo = np.load(d / "expositions.npz")
        r["entree"], r["jamais"] = expo["entree"], expo["entree"] == 0
        r["normes_init"], r["taux"] = np.load(d / "normes_init.npy"), np.load(d / "taux.npy")
        r["front"] = C4.fronts(np.load(d / "lignes_replie.npz")["normes_emb"], f_ref)
        if (d / "poids_final.pt").exists():
            r["E_final"] = torch.load(d / "poids_final.pt", map_location="cpu", weights_only=True)["emb.weight"]
        runs.append(r)
    A = {"n_runs": len(runs), "n_runs_plan": len(plan["runs"]), "runs_non_faits": sorted({x["nom"] for x in plan["runs"]} - {r["nom"] for r in runs})}
    if not runs:
        V["A"] = A
        return
    A["duree_h"] = sum(r["res"]["duree_s"] for r in runs) / 3600
    A["min_par_unite"] = sum(r["res"]["duree_s"] for r in runs) / 60 / sum(r["b"] for r in runs)
    A["tokens_par_s"] = sum(r["D"] for r in runs) / sum(r["res"]["duree_s"] for r in runs)

    # chaîne de mesure (section 6, partie A)
    pb = {i: [] for i in range(1, 7)}
    for r in runs:
        cm, o, b = r["cfg"]["cfg"]["modele"], r["cfg"]["cfg"]["optim"], r["cfg"]["cfg"]["budget"]
        if not a.essai:
            init = init_reconstruite(cm, r["cfg"]["graine"])
            if not np.array_equal(init.norm(dim=1).double().numpy(), r["normes_init"]):
                pb[1].append(r["nom"])
            if "E_final" not in r or not torch.equal(r["E_final"][torch.from_numpy(r["jamais"])], init[torch.from_numpy(r["jamais"])]):
                pb[1].append(r["nom"])
        if int(r["entree"].sum()) != r["res"]["pas"] * r["res"]["lot"] * r["res"]["ctx"] or r["res"]["lot"] != 8:
            pb[2].append(r["nom"])
        if abs(r["res"]["rho"] / plan["rho_par_budget"]["L"][r["b"]] - 1) > 1e-9:
            pb[3].append(r["nom"])
        if not a.essai:
            if r["taux"].tobytes() != C4.taux_de_config(o, 2000 * r["b"], r["plan"]["eta"]).tobytes():
                pb[3].append(r["nom"])
            if (o["eta_pic"] != r["plan"]["eta"] or o["lam"] != r["plan"]["lam"] or o["wd_emb"] or cm["lie"]
                    or b["lot"] != 8 or b["pas_unite"] != 2000 or o.get("forme", "cosinus") != "cosinus"):
                pb[4].append(r["nom"])
        if not (racine / r["nom"] / "lancement.json").exists():
            pb[6].append(r["nom"])
    commits, sales, reprises = set(), [], []
    commit_prereg = ""
    if not a.essai:
        lst = git("log", "--diff-filter=A", "--format=%H", "--", "preenregistrement-etape-5.md").splitlines()
        commit_prereg = lst[-1] if lst else ""
        tests = {str(f.relative_to(RACINE)): json.loads(f.read_text()) for f in (RACINE / "verifications/tests").glob("*.json")}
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
    A["criteres"] = {i: sorted(set(v)) for i, v in pb.items()}
    A["chaine_cassee"] = any(A["criteres"].values())
    A["commit_preenregistrement"] = commit_prereg[:7]
    A["commits"] = ", ".join(f"`{c}`" for c in sorted(commits)) or "—"
    A["lancements_sales"] = ", ".join(sorted(set(sales))) or "aucun"
    A["runs_repris"] = ", ".join(sorted(set(reprises))) or "aucun"

    # santé
    S_ = sante(plan, racine, entropie_unigramme(RACINE / "frequences"), [10, 11])["L"]
    A["sante"] = {k: S_.get(k) for k in ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain", "echelles_completes")}
    A["pertes"] = {r["nom"]: r["res"]["perte_eval"] for r in runs}

    # décision (section 3)
    g = [r["groupe"] for r in runs]
    for r in runs:
        p = pred[r["nom"]]
        r["ecart"] = {h: {s: r["front"][s] - p["x_f"][h][s] for s in p["x_f"][h]} for h in HYP_A}
    hyp = {}
    for h in HYP_A:
        hyp[h] = {s: resume_ecart(np.array([r["ecart"][h][s] for r in runs]), g, n_boot) for s in ("0.1", "0.25", "0.5")}
    sous = [h for h in HYP_A if hyp[h][ST]["ic95"][1] <= FIG["seuils"]["ecart_median_decade"]]
    retenue = None
    for h in sous:
        autre = [x for x in HYP_A if x != h][0]
        if hyp[autre][ST]["ic95"][0] > hyp[h][ST]["ic95"][1]:
            retenue = h
    A["hypotheses"] = hyp
    A["retenue"] = retenue
    A["issue"] = f"{NOMS_A[retenue]} RETENUE" if retenue else ("NON DÉPARTAGÉE" if sous else "AUCUNE DES DEUX")
    # estimateurs de D (hors décision) : D̂ = 10^{g⁻¹(x_f)} / (η²·c_h), c_h = Q_h / (D·η²)
    est = {}
    for h in HYP_A:
        err = []
        for r in runs:
            p = pred[r["nom"]]
            lq_hat = C4.inverser(LOI["lois"][ST], r["front"][ST])
            err.append(C.erreur(10 ** (lq_hat - (p["logQ"][h] - math.log10(r["D"]))), r["D"]) if math.isfinite(lq_hat) else math.inf)
        est[h] = C.resume(np.array(err), g, rng_seed=GRAINE_BOOT, n_boot=n_boot)
    A["estimateurs"] = est
    A["runs"] = [{"nom": r["nom"], "b": r["b"], "groupe": r["groupe"], "D": r["D"], "front": r["front"], "ecart": r["ecart"],
                  "perte": r["res"]["perte_eval"], "duree_min": r["res"]["duree_s"] / 60, "rho": r["res"]["rho"], "tokens_jamais_vus": r["res"]["tokens_jamais_vus"]} for r in runs]
    # contrôle sans loi : L au budget b contre les fronts de E au même budget (lignes_replie de E)
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    fe = {}
    for x in p3["runs"]:
        if x["niveau"] == "E" and x["facteur"] in (1, 2, 4):
            fe.setdefault(x["facteur"], []).append(C4.fronts(np.load(RACINE / "runs" / x["nom"] / "lignes_replie.npz")["normes_emb"], f_ref)[ST])
    A["contre_E_meme_budget"] = {r["nom"]: r["front"][ST] - float(np.mean(fe[r["b"]])) for r in runs if r["b"] in fe}
    V["A"] = A


def partie_B(a, V, FIG):
    poids = Path(a.poids)
    if not (poids / "manifeste.json").exists():
        V["B"] = {"fait": False}
        return
    man = json.loads((poids / "manifeste.json").read_text())
    delta, borne, lam = FIG["B"]["delta_detection"], FIG["seuils"]["borne_rho"], FIG["B"]["lambda"]
    rem = np.array(FIG["B"]["remplissage"])
    B = {"fait": True, "modeles": {}, "chaine": []}
    for m in [x for x in FIG["poids_publics"] if x["modele"].startswith("pythia")]:
        mm = {"checkpoints": []}
        z0 = np.load(poids / m["modele"] / f"{m['revisions'][0]}.npz")
        med0 = float(np.median(z0["brut"]))
        if abs(med0 / FIG["B"]["norme_init_attendue"] - 1) > 0.02:
            B["chaine"].append(f"{m['modele']} : norme médiane à step0 {med0:.4f}, attendu √0,4")
        mm["norme_mediane_step0"] = med0
        for rev in m["revisions"][1:]:
            z = np.load(poids / m["modele"] / f"{rev}.npz")
            t = int(rev.replace("step", ""))
            det = z["uncos0"] <= delta
            rho_pub = FIG["B"]["rho_pub"][m["modele"]][str(t)]
            rho_hat = -math.log(float(np.median(z["rapport0"][det]))) if det.any() else math.nan
            rho_rem = -math.log(float(np.median(z["rapport0"][rem]))) if len(rem) else math.nan
            n0 = S.plancher_poids(z["brut"].astype(np.float64))
            rho_ps = math.log(FIG["B"]["norme_init_attendue"] / n0)
            if not det[rem].all():
                B["chaine"].append(f"{m['modele']} {rev} : {int((~det[rem]).sum())} lignes de remplissage non détectées")
            mm["checkpoints"].append({"pas": t, "rho_pub": rho_pub, "rho_hat": rho_hat, "rho_remplissage": rho_rem,
                                      "rel": rho_hat / rho_pub - 1 if rho_pub > 0 else math.nan, "n_detectes": int(det.sum()),
                                      "rho_poids_seuls": rho_ps, "rel_poids_seuls": rho_ps / rho_pub - 1 if rho_pub > 0 else math.nan,
                                      "uncos_median_detectes": float(np.median(z["uncos0"][det])) if det.any() else math.nan,
                                      "dispersion_rapport_detectes": float(np.std(np.log(z["rapport0"][det]))) if det.sum() > 1 else math.nan})
        c = mm["checkpoints"]
        x, y = np.array([k["rho_pub"] for k in c]), np.array([k["rho_hat"] for k in c])
        mm["pente"] = float((x * y).sum() / (x * x).sum())
        fin = c[-1]
        mm["garde_rho"] = bool(abs(fin["rel"]) <= borne)
        mm["ne_decroit_pas"] = bool(abs(fin["rho_hat"]) <= 0.01)
        mm["poids_seuls_tient"] = bool(abs(fin["rel_poids_seuls"]) <= borne)
        B["modeles"][m["modele"]] = mm
    for x in man["checkpoints"]:
        if x["modele"].startswith("pythia") and not x.get("representable_f16", False):
            B["chaine"].append(f"{x['modele']} {x['revision']} : valeurs non représentables en float16")
    ms = list(B["modeles"].values())
    B["issue"] = ("LE PLANCHER DE PYTHIA GARDE ρ" if all(m["garde_rho"] for m in ms) else
                  "PYTHIA NE DÉCROÎT PAS SES LIGNES JAMAIS VUES" if all(m["ne_decroit_pas"] for m in ms) else "AUTRE FORME")
    B["chaine_cassee"] = bool(B["chaine"])
    V["B"] = B


def partie_C(a, V, FIG, LOI):
    poids = Path(a.poids)
    m = next(x for x in FIG["poids_publics"] if x["modele"] == "olmo2-1b-early")
    if not (poids / m["modele"]).exists():
        V["C"] = {"fait": False}
        return
    dom, ck = FIG["C"]["domaine"], FIG["C"]["checkpoints"]
    comptes = dict(np.load(RACINE / "frequences/olmo/comptes.npz"))
    f = C5.frequences(comptes, TOKENS_SOURCE)
    fh = {h: C5.frequences(comptes, TOKENS_SOURCE, h) for h in "AB"}
    rem = np.arange(FIG["C"]["remplissage"][0], FIG["C"]["remplissage"][1] + 1)
    retenue = V.get("A", {}).get("retenue") or "tokens"
    Cc = {"fait": True, "hypothese": retenue, "chaine": [], "checkpoints": []}
    z0 = np.load(poids / m["modele"] / f"{m['revisions'][0]}.npz")
    Cc["norme_mediane_step0"] = float(np.median(z0["brut"]))
    Cc["n0_population_step0"] = float(np.median(z0["cent"]))
    if abs(Cc["norme_mediane_step0"] / (0.02 * math.sqrt(2048) * math.sqrt(0.9733)) - 1) > 0.02:
        Cc["chaine"].append(f"norme médiane à step0 {Cc['norme_mediane_step0']:.4f}, attendu 0,8925")
    for d in ck[1:]:
        z = np.load(poids / m["modele"] / f"{d['revision']}.npz")
        idem = z["identique0"]
        if not idem[rem].all():
            Cc["chaine"].append(f"{d['revision']} : {int((~idem[rem]).sum())} lignes de remplissage modifiées")
        n0 = float(np.median(z["cent"][idem].astype(np.float64)))
        cent = z["cent"].astype(np.float64)
        fr = C5.front_domaine(cent, n0, f, dom)
        frh = {h: C5.front_domaine(cent, n0, fh[h], dom)[ST] for h in "AB"}
        Cc["checkpoints"].append({"pas": d["pas"], "revision": d["revision"], "logQ": d["logQ"][retenue], "log10D": d["log10D"],
                                  "n_jamais_vus": int(idem.sum()), "n0": n0, "front": {s: fr[s] for s in ("0.1", "0.25", "0.5")},
                                  "front_moities": frh, "centres": fr["centres"], "medianes": fr["medianes"]})
    Cc["condition_manquante"] = any("remplissage" in x for x in Cc["chaine"])
    loi = LOI["lois"][ST]
    c = Cc["checkpoints"]
    cal = next((k for k in c if math.isfinite(k["front"][ST])), None)
    if cal is None or Cc["condition_manquante"]:
        Cc["issue"] = "CONDITION MANQUANTE" if Cc["condition_manquante"] else "DOMAINE TROP ÉTROIT"
        V["C"] = Cc
        return
    cv = C4.inverser(loi, cal["front"][ST]) - cal["logQ"]
    Cc["c"], Cc["pas_etalonnage"] = cv, cal["pas"]
    lq_suite = None
    for k in c:
        k["etalonnage"] = k is cal
        k["predit"] = C4.predire(loi, k["logQ"] + cv)
        k["predit_fD"] = cal["front"][ST] - (k["log10D"] - cal["log10D"])
        k["dans_domaine"] = bool(dom["centre_min"] <= k["predit"] <= dom["centre_max"])
        obs = k["front"][ST]
        k["ecart"] = obs - k["predit"] if math.isfinite(obs) else math.inf
        k["ecart_fD"] = obs - k["predit_fD"] if math.isfinite(obs) else math.inf
    dec = [k for k in c if not k["etalonnage"] and k["dans_domaine"]]
    Cc["n_decision"] = len(dec)
    # inversion : t̂ tel que log₁₀ Q(t̂) = g⁻¹(x_f) − c ; Q prolongée à η constant au-delà de 36 000 pas
    tt = C5.taux_olmo(200000)
    lq_t = np.log10(C5.kappa() * (C5.B_OLMO if retenue == "tokens" else 4096.0) * np.cumsum(tt ** 2))
    for k in c:
        obs = k["front"][ST]
        if math.isfinite(obs):
            cible = C4.inverser(loi, obs) - cv
            t_hat = float(np.interp(cible, lq_t, np.arange(1, len(tt) + 1)))
            k["err_D"] = math.log2(t_hat / k["pas"])
        else:
            k["err_D"] = math.inf
    S_ = FIG["seuils"]
    if len(dec) < S_["n_min_checkpoints_C"]:
        Cc["issue"] = "DOMAINE TROP ÉTROIT"
    else:
        e, ef = np.abs([k["ecart"] for k in dec]), np.abs([k["ecart_fD"] for k in dec])
        ed = np.abs([k["err_D"] for k in dec])
        Cc["loi"] = {"mediane": float(np.median(e)), "max": float(np.max(e))}
        Cc["fD"] = {"mediane": float(np.median(ef)), "max": float(np.max(ef))}
        Cc["inversion"] = {"mediane": float(np.median(ed)), "max": float(np.max(ed))}
        Cc["loi"]["tient"] = bool(Cc["loi"]["mediane"] <= S_["ecart_median_decade"] and Cc["loi"]["max"] <= S_["ecart_max_C_decade"])
        Cc["fD"]["tient"] = bool(Cc["fD"]["mediane"] <= S_["ecart_median_decade"] and Cc["fD"]["max"] <= S_["ecart_max_C_decade"])
        Cc["inversion"]["survit"] = bool(Cc["inversion"]["mediane"] <= S_["survie_mediane"] and Cc["inversion"]["max"] < S_["survie_max"])
        Cc["issue"] = ("LA LOI TIENT ET LA CONCURRENTE EST REJETÉE" if Cc["loi"]["tient"] and not Cc["fD"]["tient"] else
                       "NON DÉPARTAGÉ" if Cc["loi"]["tient"] else "LA LOI NE TIENT PAS")
    Cc["chaine_cassee"] = bool(Cc["chaine"])
    V["C"] = Cc


def exploratoire_et_carte(V, FIG):
    """Ajouté après les résultats (deviations.md, E53) : valeurs d'affichage, lectures exploratoires et lignes de carte.
    Aucune règle, aucun seuil, aucune issue n'est calculé ici."""
    A, B, Cc = V.get("A", {}), V.get("B", {}), V.get("C", {})
    X = {}
    if A.get("runs"):
        # écart sans loi de L au front de E au même budget, moyenne par budget
        X["L_moins_E_par_budget"] = {str(b): float(np.mean([v for r in A["runs"] if r["b"] == b for v in [A["contre_E_meme_budget"][r["nom"]]]]))
                                     for b in sorted({r["b"] for r in A["runs"]})}
        X["ecart_tokens_par_budget"] = {str(b): float(np.mean([r["ecart"]["tokens"][ST] for r in A["runs"] if r["b"] == b]))
                                        for b in sorted({r["b"] for r in A["runs"]})}
        X["depassement_seuil_tokens"] = A["hypotheses"]["tokens"][ST]["ic95"][1] - FIG["seuils"]["ecart_median_decade"]
    if B.get("fait"):
        X["B_rel_max_tous"] = max(abs(k["rel"]) for m in B["modeles"].values() for k in m["checkpoints"])
        X["B_rel_fin"] = {n: m["checkpoints"][-1]["rel"] for n, m in B["modeles"].items()}
        X["B_detectes"] = [min(k["n_detectes"] for m in B["modeles"].values() for k in m["checkpoints"]),
                           max(k["n_detectes"] for m in B["modeles"].values() for k in m["checkpoints"])]
        X["B_rel_poids_seuls_fin"] = [min(m["checkpoints"][-1]["rel_poids_seuls"] for m in B["modeles"].values()),
                                      max(m["checkpoints"][-1]["rel_poids_seuls"] for m in B["modeles"].values())]
        X["B_pentes"] = [min(m["pente"] for m in B["modeles"].values()), max(m["pente"] for m in B["modeles"].values())]
        X["B_n_remplissage"] = len(FIG["B"]["remplissage"])
        X["B_delta"] = FIG["B"]["delta_detection"]
        X["B_n_checkpoints"] = sum(len(m["checkpoints"]) for m in B["modeles"].values())
        X["B_rho_pub"] = [min(k["rho_pub"] for m in B["modeles"].values() for k in m["checkpoints"]),
                          max(k["rho_pub"] for m in B["modeles"].values() for k in m["checkpoints"])]
    if Cc.get("fait") and Cc.get("checkpoints"):
        # niveau commun de s sur le domaine (médiane des médianes de classe) et rapport (e^{2s} − 1) / Σηₜ² :
        # une marche aléatoire de pas a·ηₜ par coordonnée donne n² = n₀² + d·a²·Σηₜ², donc un rapport constant d·a² / n₀².
        tt = C5.taux_olmo(max(k["pas"] for k in Cc["checkpoints"]))
        cs = np.cumsum(tt ** 2)
        pl = []
        for k in Cc["checkpoints"]:
            m = np.array(k["medianes"])
            niv = float(np.median(m))
            S2 = float(cs[k["pas"] - 1])
            r = (math.exp(2 * niv) - 1) / S2
            pl.append({"pas": k["pas"], "niveau": niv, "min": float(m.min()), "max": float(m.max()), "somme_carres": S2,
                       "rapport": r, "pas_adam_sur_eta": math.sqrt(r * k["n0"] ** 2 / 2048)})
        X["C_plateau"] = pl
        apres = [p["rapport"] for p in pl if p["pas"] >= 2000]
        X["C_plateau_resume"] = {"min": min(apres), "max": max(apres), "dispersion_rel": (max(apres) - min(apres)) / float(np.median(apres)),
                                 "rapport_1000": pl[0]["rapport"], "facteur_somme": pl[-1]["somme_carres"] / next(p["somme_carres"] for p in pl if p["pas"] >= 2000), "a_min": min(p["pas_adam_sur_eta"] for p in pl if p["pas"] >= 2000),
                                 "a_max": max(p["pas_adam_sur_eta"] for p in pl if p["pas"] >= 2000)}
        X["C_jamais_vus"] = [Cc["checkpoints"][0]["n_jamais_vus"], Cc["checkpoints"][-1]["n_jamais_vus"]]
        X["C_n_fronts_definis"] = sum(math.isfinite(k["front"][ST]) for k in Cc["checkpoints"])
        X["C_n_remplissage"] = FIG["C"]["remplissage"][1] - FIG["C"]["remplissage"][0] + 1
        X["C_domaine"] = FIG["C"]["domaine"]
        X["C_chaine_cassee"] = bool(Cc["chaine"])
        X["C_n_checkpoints"] = len(Cc["checkpoints"])
        X["C_tokens_par_pas"] = C5.B_OLMO
        X["C_tokens_echantillon"] = int(sum(v.sum() for v in np.load(RACINE / "frequences/olmo/comptes.npz").values()))
        X["C_pas_dernier"] = Cc["checkpoints"][-1]["pas"]
    V["X"] = X

    def f2(x, spec=".2f"):
        return format(x, spec).replace(".", ",").replace("-", "−")
    lc = []
    if A.get("runs"):
        h = A["hypotheses"]
        lc.append(f"| tokens par pas (lot) | front, lot divisé par deux à tokens égaux | L (8 × 256) | Σηₜ² seul : écart médian {f2(h['carres_seuls'][ST]['mediane'], '.3f')} décade, rejetée ; "
                  f"tokens par pas × Σηₜ² : {f2(h['tokens'][ST]['mediane'], '.3f')} [{f2(h['tokens'][ST]['ic95'][0], '.3f')} ; {f2(h['tokens'][ST]['ic95'][1], '.3f')}], "
                  f"au-dessus du seuil de 0,10 par la borne haute : {A['issue']} ; écart à 1× {f2(X['ecart_tokens_par_budget']['1'], '+.2f')}, à 4× {f2(X['ecart_tokens_par_budget']['4'], '+.2f')} ; "
                  f"D̂ : {f2(A['estimateurs']['tokens']['mediane'])} (max {f2(A['estimateurs']['tokens']['max'])}). Réserve du lot gardée | 5 |")
    if B.get("fait"):
        lc.append(f"| ρ sur un modèle public | plancher des lignes jamais vues, version exacte (lignes alignées sur step0) | Pythia 70M, 160M, 410M ; λ et courbe publiés | "
                  f"erreur relative au plus {f2(100 * X['B_rel_max_tous'], '.1f')} % sur {X['B_n_checkpoints']} checkpoints, ρ de {f2(X['B_rho_pub'][0])} à {f2(X['B_rho_pub'][1], '.1f')} : {B['issue']} ; "
                  f"poids seuls : {f2(100 * X['B_rel_poids_seuls_fin'][0], '.0f')} à {f2(100 * X['B_rel_poids_seuls_fin'][1], '.0f')} % au dernier checkpoint (trop peu de lignes jamais vues), ne tient pas | 5 |")
    if Cc.get("fait"):
        pr = X.get("C_plateau_resume", {})
        ck = Cc["checkpoints"]
        lc.append(f"| D·⟨η²⟩ sur un modèle public | position du front | OLMo 2 1B, {len(ck)} checkpoints (pas {ck[0]['pas']} à {ck[-1]['pas']}) | non testable : {Cc['issue']} (aucun front x_f(0,25) dans le domaine fiable, "
                  f"log₁₀ f de {f2(FIG['C']['domaine']['log10f_min'], '.2f')} à {f2(FIG['C']['domaine']['log10f_max'], '.2f')}) ; "
                  f"exploratoire : s quasi plat sur le domaine, (e^{{2s}} − 1) / Σηₜ² constant à {f2(100 * pr.get('dispersion_rel', math.nan), '.0f')} % près du pas 2000 au pas {ck[-1]['pas']} | 5 |")
    V["lignes_carte"] = lc


def tableaux_et_figures(V, FIG, LOI, sorties):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (sorties / "figures").mkdir(parents=True, exist_ok=True)
    A, B, Cc = V.get("A", {}), V.get("B", {}), V.get("C", {})
    T = {}
    if A.get("runs"):
        pred = {p["nom"]: p for p in FIG["A"]["runs"]}
        L = ["| Run | x_f(0,25) observé | prédit : tokens par pas × Σηₜ² | Σηₜ² seul | écart : tokens | Σηₜ² seul | front de E au même budget (écart) |", "|---|---|---|---|---|---|---|"]
        for r in A["runs"]:
            p = pred[r["nom"]]
            L.append(f"| {r['nom']} | {fmt(r['front'][ST], '.3f')} | {fmt(p['x_f']['tokens'][ST], '.3f')} | {fmt(p['x_f']['carres_seuls'][ST], '.3f')} | "
                     f"{fmt(r['ecart']['tokens'][ST], '+.3f')} | {fmt(r['ecart']['carres_seuls'][ST], '+.3f')} | {fmt(A['contre_E_meme_budget'].get(r['nom']), '+.3f')} |")
        T["A_runs"] = "\n".join(L)
        L = ["| Hypothèse | s* = 0,25 : écart absolu médian [IC 95 %] / max | s* = 0,1 | s* = 0,5 | D̂ : médiane [IC 95 %] / max (doublements) |", "|---|---|---|---|---|"]
        for h in HYP_A:
            x = A["hypotheses"][h]
            cel = [f"{fmt(x[s]['mediane'], '.3f')} [{fmt(x[s]['ic95'][0], '.3f')} ; {fmt(x[s]['ic95'][1], '.3f')}] / {fmt(x[s]['max'], '.3f')}" for s in (ST, "0.1", "0.5")]
            e = A["estimateurs"][h]
            T_est = f"{fmt(e['mediane'], '.2f')} [{fmt(e['ic95'][0], '.2f')} ; {fmt(e['ic95'][1], '.2f')}] / {fmt(e['max'], '.2f')}" + (" ✓" if e["survit"] else "")
            L.append(f"| {NOMS_A[h]} | " + " | ".join(cel) + f" | {T_est} |")
        T["A_hyp"] = "\n".join(L)
        L = ["| Critère | Cassé | Runs en cause |", "|---|---|---|"]
        lib = {1: "1. lignes jamais vues = initialisation au bit près ; normes initiales reconstruites", 2: "2. comptes d'entrée = pas × 8 × 256",
               3: "3. ρ journalisé = λ·Σηₜ du plan ; taux = courbe exacte", 4: "4. η, λ, wd_emb, lie, lot, pas par unité du plan",
               5: "5. code et recettes à l'empreinte du préenregistrement, tests enregistrés", 6: "6. trace de lancement"}
        for i, l in lib.items():
            v = A["criteres"][str(i)] if str(i) in A["criteres"] else A["criteres"][i]
            L.append(f"| {l} | {'oui' if v else 'non'} | {', '.join(v) or '—'} |")
        T["A_chaine"] = "\n".join(L)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        Lq = np.linspace(0.4, 2.6, 200)
        ax.plot(Lq, [C4.predire(LOI["lois"][ST], q) for q in Lq], color="0.5", lw=1, label="loi figée (E, F)")
        ax.scatter(LOI["lois"][ST]["niveaux"], LOI["lois"][ST]["moyennes"], color="0.3", s=12)
        for h, mk in (("tokens", "o"), ("carres_seuls", "s")):
            ax.scatter([pred[r["nom"]]["logQ"][h] for r in A["runs"]], [r["front"][ST] for r in A["runs"]], marker=mk, s=26, label=f"L, Q = {NOMS_A[h]}")
        ax.set_xlabel("log₁₀ Q"); ax.set_ylabel("x_f(0,25)"); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(sorties / "figures/etape-5-lot.png", dpi=130); plt.close(fig)
    if B.get("fait"):
        L = ["| Modèle | pas | ρ publié | ρ̂ (exact) | erreur relative | lignes détectées | ρ̂ des lignes de remplissage | ρ̂ poids seuls (erreur relative) |", "|---|---|---|---|---|---|---|---|"]
        for nom, mm in B["modeles"].items():
            for k in mm["checkpoints"]:
                L.append(f"| {nom} | {k['pas']} | {fmt(k['rho_pub'], '.4f')} | {fmt(k['rho_hat'], '.4f')} | {fmt(100 * k['rel'], '+.1f')} % | {k['n_detectes']} | "
                         f"{fmt(k['rho_remplissage'], '.4f')} | {fmt(k['rho_poids_seuls'], '.3f')} ({fmt(100 * k['rel_poids_seuls'], '+.1f')} %) |")
        T["B"] = "\n".join(L)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for nom, mm in B["modeles"].items():
            ax.plot([k["rho_pub"] for k in mm["checkpoints"]], [k["rho_hat"] for k in mm["checkpoints"]], "o-", ms=4, label=nom)
        mx = max(k["rho_pub"] for mm in B["modeles"].values() for k in mm["checkpoints"])
        ax.plot([0, mx], [0, mx], "k--", lw=0.8, label="ρ̂ = λ·Σηₜ")
        ax.set_xlabel("ρ publié = λ·Σηₜ"); ax.set_ylabel("ρ̂ = −ln médiane(‖w_t‖ / ‖w_0‖)"); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(sorties / "figures/etape-5-pythia.png", dpi=130); plt.close(fig)
    if Cc.get("fait") and Cc.get("checkpoints"):
        L = ["| Pas | log₁₀ Q | lignes jamais vues | n̂₀ | x_f(0,1) | x_f(0,25) | x_f(0,5) | prédit (loi) | écart | prédit (f·D) | écart | dans la décision | erreur sur D (doublements) | x_f(0,25), moitiés A / B |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in Cc["checkpoints"]:
            L.append(f"| {k['pas']} | {fmt(k['logQ'], '.3f')} | {k['n_jamais_vus']} | {fmt(k['n0'], '.4f')} | {fmt(k['front']['0.1'], '.3f')} | {fmt(k['front'][ST], '.3f')} | {fmt(k['front']['0.5'], '.3f')} | "
                     f"{fmt(k.get('predit'), '.3f')} | {fmt(k.get('ecart'), '+.3f')} | {fmt(k.get('predit_fD'), '.3f')} | {fmt(k.get('ecart_fD'), '+.3f')} | "
                     f"{'étalonnage' if k.get('etalonnage') else ('oui' if k.get('dans_domaine') else 'non')} | {fmt(k.get('err_D'), '+.2f')} | {fmt(k['front_moities']['A'], '.3f')} / {fmt(k['front_moities']['B'], '.3f')} |")
        T["C"] = "\n".join(L)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for k in Cc["checkpoints"]:
            ax[0].plot(k["centres"], k["medianes"], lw=1, label=str(k["pas"]))
        ax[0].axhline(C.S_ETOILE, color="k", lw=0.8, ls="--"); ax[0].set_xlabel("log₁₀ f (domaine fiable)"); ax[0].set_ylabel("médiane de s = ln(n/n̂₀)"); ax[0].legend(fontsize=6, ncol=2)
        ax[1].plot([k["logQ"] for k in Cc["checkpoints"]], [k["front"][ST] for k in Cc["checkpoints"]], "o", label="observé")
        if "c" in Cc:
            Lq = np.linspace(min(k["logQ"] for k in Cc["checkpoints"]) - 0.2, max(k["logQ"] for k in Cc["checkpoints"]) + 0.2, 200)
            ax[1].plot(Lq, [C4.predire(LOI["lois"][ST], q + Cc["c"]) for q in Lq], color="0.5", label="loi figée, décalée de c")
        ax[1].axhspan(FIG["C"]["domaine"]["centre_min"], FIG["C"]["domaine"]["centre_max"], color="0.9")
        if not any(math.isfinite(k["front"][ST]) for k in Cc["checkpoints"]):
            ax[1].set_xlim(min(k["logQ"] for k in Cc["checkpoints"]) - 0.2, max(k["logQ"] for k in Cc["checkpoints"]) + 0.2)
            ax[1].text(0.5, 0.5, "aucun front x_f(0,25) défini\ndans le domaine fiable (gris)", transform=ax[1].transAxes, ha="center", va="center")
        ax[1].set_xlabel("log₁₀ Q(t)"); ax[1].set_ylabel("x_f(0,25)"); ax[1].legend(fontsize=8); fig.tight_layout()
        fig.savefig(sorties / "figures/etape-5-olmo.png", dpi=130); plt.close(fig)
    if V.get("X", {}).get("C_plateau"):
        L = ["| Pas | niveau de s (médiane des classes) | min / max sur les classes | Σηₜ² | (e^{2s} − 1) / Σηₜ² | pas d'Adam implicite / η |", "|---|---|---|---|---|---|"]
        for p in V["X"]["C_plateau"]:
            L.append(f"| {p['pas']} | {fmt(p['niveau'], '.3f')} | {fmt(p['min'], '.3f')} / {fmt(p['max'], '.3f')} | {fmt(p['somme_carres'], '.3e')} | {fmt(p['rapport'], '.0f')} | {fmt(p['pas_adam_sur_eta'], '.3f')} |")
        T["C_exploratoire"] = "\n".join(L)
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=None)
    ap.add_argument("--poids", default=str(RACINE / "poids_publics"))
    ap.add_argument("--dossier_sorties", default=None)
    ap.add_argument("--essai", action="store_true")
    ap.add_argument("--n_boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    sorties = Path(a.dossier_sorties) if a.dossier_sorties else RACINE / "rapports"
    FIG = json.loads((RACINE / "configs/etape5_fige.json").read_text())
    LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())
    V: dict = {"date_analyse": time.strftime("%Y-%m-%d"), "essai": a.essai, "seuils": FIG["seuils"]}
    partie_A(a, V, FIG, LOI, a.n_boot)
    partie_B(a, V, FIG)
    partie_C(a, V, FIG, LOI)
    exploratoire_et_carte(V, FIG)
    T = tableaux_et_figures(V, FIG, LOI, sorties)
    V["tableaux"] = T
    (sorties / "etape-5-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    (sorties / "etape-5-tableaux.md").write_text("\n".join(["# Étape 5 : tableaux", "", f"Produit par `uv run python scripts/analyser_etape5.py` le {V['date_analyse']}.", ""]
                                                         + sum(([f"## {k}", "", v, ""] for k, v in T.items()), [])) + "\n")
    gab = RACINE / "rapports" / "etape-5.gabarit.md"
    if gab.exists():
        def remplacer(m):
            chemin, _, ff = m.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else (v[p] if p in v else v[int(p)])
            if isinstance(v, bool):
                return "oui" if v else "non"
            if v is None:
                return "—"
            return fmt(v, ff.strip() or ".3g").replace("inf", "∞") if isinstance(v, (int, float)) else str(v)
        (sorties / "etape-5.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    print(json.dumps({"A": V["A"].get("issue"), "B": V["B"].get("issue"), "C": V["C"].get("issue"),
                      "chaine_A": V["A"].get("chaine_cassee"), "chaine_B": V["B"].get("chaine"), "chaine_C": V["C"].get("chaine")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
