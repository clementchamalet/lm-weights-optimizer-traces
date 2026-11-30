"""Analyse préenregistrée de l'étape 6 (preenregistrement-etape-6.md) : A1 largeur (N), A2 σ_init (S), A3 lot (K, L à 8×,
exposant β), B plancher d'OLMo 7B April 2024.

Usage : uv run python scripts/analyser_etape6.py [--racine runs] [--poids poids_publics/olmo7b-0424] [--essai] [--n_boot 10000]
Lit : runs/{N,S,K,L,E}_* (resultat.json, config.json, expositions.npz, normes_init.npy, taux.npy, lignes_replie.npz,
      poids_final.pt, lancement.json), configs/etape6_fige.json, configs/front_etape4.json, configs/plan_etape6.yaml,
      frequences/, le corpus d'entraînement (data/prep/train.bin, critère 7), poids_publics/olmo7b-0424/ (statistiques par
      ligne et manifeste, scripts/extraire_poids_etape6.py), verifications/tests/.
Écrit : rapports/etape-6-valeurs.json, rapports/etape-6-tableaux.md, rapports/figures/etape-6-*.png et, si le gabarit
        existe, rapports/etape-6.md (rapports/etape-6.gabarit.md avec les {{valeurs}} remplacées).
Aucune règle, aucun seuil ni aucune prédiction n'est calculé ici : tout vient des fichiers figés. --essai saute les
critères qui demandent les poids et le corpus (essai sur de fausses données).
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
import etape6_commun as C6
from analyser_etape0 import fmt
from analyser_etape4 import init_reconstruite
from enregistrer_tests import CHEMINS_ENTRAINEMENT, git
from odometre import stats as S
from odometre.donnees import ordre_passage_unique
from sante_etape1 import entropie_unigramme, sante

RACINE = C.RACINE
ST = str(C.S_ETOILE)
SEUILS = ("0.1", "0.25", "0.5")
ISSUES_REGLE = {
    "N": {"coordonnee": "PAS PAR COORDONNÉE RETENU", "ligne": "PAS PAR LIGNE RETENU"},
    "S": {"marche": "MARCHE ALÉATOIRE (Q / σ_init²) RETENUE", "sans_sigma": "SANS DÉPENDANCE À σ_init RETENUE"},
    "K": {"tokens": "TOKENS PAR PAS × Σηₜ² RETENUE", "carres_seuls": "Σηₜ² SEUL RETENUE"},
    "L": {"tokens": "TOKENS PAR PAS × Σηₜ² RETENUE", "carres_seuls": "Σηₜ² SEUL RETENUE"},
}


def resume_ecart(e, groupes, graine, n_boot):
    a = np.abs(np.asarray(e, float))
    a[~np.isfinite(a)] = np.inf
    r = C.resume(a, groupes, rng_seed=graine, n_boot=n_boot)
    r["signe_moyen"] = float(np.mean(e)) if np.all(np.isfinite(e)) else math.nan
    return r


def regle(runs: list[dict], hyps: list[str], seuil: float, graine: int, n_boot: int) -> dict:
    """Règle de W (étape 4) : retenue si la borne haute de l'IC ≤ seuil et l'IC de l'autre entièrement au-dessus."""
    g = [r["groupe"] for r in runs]
    hyp = {h: {s: resume_ecart(np.array([r["ecart"][h][s] for r in runs]), g, graine, n_boot) for s in SEUILS} for h in hyps}
    sous = [h for h in hyps if hyp[h][ST]["ic95"][1] <= seuil]
    retenue = None
    for h in sous:
        autre = [x for x in hyps if x != h][0]
        if hyp[autre][ST]["ic95"][0] > hyp[h][ST]["ic95"][1]:
            retenue = h
    return {"hypotheses": hyp, "retenue": retenue, "sous_seuil": sous}


def charger_run(d: Path, f_ref, poids: bool) -> dict:
    r = {"res": json.loads((d / "resultat.json").read_text()), "cfg": json.loads((d / "config.json").read_text())}
    expo = np.load(d / "expositions.npz")
    r["expo"] = {k: expo[k] for k in expo.files}
    r["normes_init"], r["taux"] = np.load(d / "normes_init.npy"), np.load(d / "taux.npy")
    r["front"] = C4.fronts(np.load(d / "lignes_replie.npz")["normes_emb"], f_ref)
    if poids and (d / "poids_final.pt").exists():
        r["E_final"] = torch.load(d / "poids_final.pt", map_location="cpu", weights_only=True)["emb.weight"]
    return r


def comptes_depuis_ordre(fen_tokens: np.memmap, n_fen: int, pas: int, lot: int, graine: int, vocab: int, ctx: int) -> dict:
    """Comptes d'entrée, de cible et de pas présents recalculés depuis l'ordre des fenêtres (critère 7)."""
    ordre = ordre_passage_unique(n_fen, pas, lot, graine)
    L = ctx + 1
    entree = np.zeros(vocab, np.int64)
    cible = np.zeros(vocab, np.int64)
    pres = np.zeros(vocab, np.int64)
    for t in range(pas):
        bloc = np.stack([np.asarray(fen_tokens[i * L:(i + 1) * L]) for i in np.sort(ordre[t])]).astype(np.int64)
        cx = np.bincount(bloc[:, :-1].ravel(), minlength=vocab)
        entree += cx
        cible += np.bincount(bloc[:, 1:].ravel(), minlength=vocab)
        pres += cx > 0
    return {"entree": entree, "cible": cible, "pas_presents": pres}


def partie_A(a, V, FIG, LOI):
    plan = yaml.safe_load((RACINE / "configs/plan_etape6.yaml").read_text())
    racine = Path(a.racine) if a.racine else RACINE / plan["racine"]
    f_ref = C.Corpus().f["ref"]
    pred = {p["nom"]: p for p in FIG["A"]["runs"]}
    seuil, graine, nb = FIG["seuils"]["ecart_median_decade"], FIG["seuils"]["graine_boot"], a.n_boot
    runs = []
    for x in plan["runs"]:
        d = racine / x["nom"]
        if not (d / "resultat.json").exists() or not (d / "lignes_replie.npz").exists():
            continue
        r = charger_run(d, f_ref, not a.essai)
        r.update({"nom": x["nom"], "niveau": x["niveau"], "b": x["facteur"], "k": x["graine"] // 1000, "plan": x,
                  "groupe": f"{x['facteur']}_{x['graine'] // 1000}", "D": float(r["res"]["tokens_D"])})
        runs.append(r)
    A = {"n_runs": len(runs), "n_runs_plan": len(plan["runs"]), "runs_non_faits": sorted({x["nom"] for x in plan["runs"]} - {r["nom"] for r in runs})}
    if not runs:
        V["A"] = A
        return
    A["duree_h"] = sum(r["res"]["duree_s"] for r in runs) / 3600
    A["par_recette"] = {}
    for niv in ("N", "S", "K", "L"):
        rr = [r for r in runs if r["niveau"] == niv]
        if rr:
            A["par_recette"][niv] = {"n": len(rr), "duree_h": sum(r["res"]["duree_s"] for r in rr) / 3600,
                                     "min_par_unite": sum(r["res"]["duree_s"] for r in rr) / 60 / sum(r["b"] for r in rr),
                                     "tokens_par_s": sum(r["D"] for r in rr) / sum(r["res"]["duree_s"] for r in rr)}

    # ---- chaîne de mesure (section 5, partie A)
    pb = {i: [] for i in range(1, 9)}
    tok = None if a.essai else np.memmap(RACINE / "data/prep/train.bin", dtype=np.uint16, mode="r")
    for r in runs:
        cm, o, b = r["cfg"]["cfg"]["modele"], r["cfg"]["cfg"]["optim"], r["cfg"]["cfg"]["budget"]
        cfg_plan = yaml.safe_load((RACINE / r["plan"]["config"]).read_text())
        jam = torch.from_numpy(r["expo"]["entree"] == 0)
        if not a.essai:
            init = init_reconstruite(cm, r["cfg"]["graine"])
            if not np.array_equal(init.norm(dim=1).double().numpy(), r["normes_init"]):
                pb[1].append(r["nom"])
            if "E_final" not in r or not torch.equal(r["E_final"][jam], init[jam]):
                pb[1].append(r["nom"])
        lot_attendu = cfg_plan["budget"]["lot"]
        if int(r["expo"]["entree"].sum()) != r["res"]["pas"] * r["res"]["lot"] * r["res"]["ctx"] or r["res"]["lot"] != lot_attendu:
            pb[2].append(r["nom"])
        if abs(r["res"]["rho"] / plan["rho_par_budget"][r["niveau"]][r["b"]] - 1) > 1e-9:
            pb[3].append(r["nom"])
        pas = cfg_plan["budget"]["pas_unite"] * r["b"]
        if not a.essai and r["taux"].tobytes() != C4.taux_de_config(cfg_plan["optim"], pas, r["plan"]["eta"]).tobytes():
            pb[3].append(r["nom"])
        if not a.essai and (o["eta_pic"] != r["plan"]["eta"] or o["lam"] != r["plan"]["lam"] or o["wd_emb"] or cm["lie"]
                            or cm["d"] != cfg_plan["modele"]["d"] or cm["sigma_init"] != cfg_plan["modele"]["sigma_init"]
                            or b["lot"] != lot_attendu or b.get("micro_lots", 1) != cfg_plan["budget"].get("micro_lots", 1)
                            or b["pas_unite"] != cfg_plan["budget"]["pas_unite"] or o.get("forme", "cosinus") != "cosinus"):
            pb[4].append(r["nom"])
        if not (racine / r["nom"] / "lancement.json").exists():
            pb[6].append(r["nom"])
        if r["niveau"] == "K":
            if r["res"].get("micro_lots") != 2:
                pb[7].append(r["nom"])
            if not a.essai:
                cc = comptes_depuis_ordre(tok, len(tok) // (cm["ctx"] + 1), pas, lot_attendu, r["cfg"]["graine"], cm["vocab"], cm["ctx"])
                if not all(np.array_equal(cc[k], r["expo"][k]) for k in cc):
                    pb[7].append(r["nom"])
    commits, sales, reprises = set(), [], []
    commit_prereg = ""
    if not a.essai:
        lst = git("log", "--diff-filter=A", "--format=%H", "--", "preenregistrement-etape-6.md").splitlines()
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
            lancs = json.loads(f_l.read_text())
            for l in lancs:
                t = tests.get(l["enregistrement_tests"])
                ok = ok and t is not None and t["reussi"] and t["empreintes"] == l["empreintes"]
                if t is not None and r["niveau"] == "K":
                    try:   # le passage enregistré porte sur un arbre de tests qui contient tests/test_etape6.py
                        git("cat-file", "-e", f"{t['commit']}:tests/test_etape6.py")
                    except Exception:
                        pb[7].append(r["nom"])
                if not l["arbre_propre_hors_sorties_de_runs"]:
                    sales.append(r["nom"])
                if l["reprise"]:
                    reprises.append(r["nom"])
            if not ok:
                pb[5].append(r["nom"])
            if any(l["commit"] != commit[:40] for l in lancs) or r["res"]["commit"] != commit:
                pb[8].append(r["nom"])
    A["criteres"] = {i: sorted(set(v)) for i, v in pb.items()}
    A["chaine_cassee"] = any(A["criteres"].values())
    A["commit_preenregistrement"] = commit_prereg[:7]
    A["commits"] = ", ".join(f"`{c}`" for c in sorted(commits)) or "—"
    A["lancements_sales"] = ", ".join(sorted(set(sales))) or "aucun"
    A["runs_repris"] = ", ".join(sorted(set(reprises))) or "aucun"

    # ---- santé (section 3.5)
    ent = entropie_unigramme(RACINE / "frequences")
    p = dict(plan, niveaux={k: v for k, v in plan["niveaux"].items() if k != "L"})
    S_ = sante(p, racine, ent, [12, 13])
    A["sante"] = {niv: {k: S_[niv].get(k) for k in ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart",
                                                       "S4_aucune_perte_non_finie", "sain", "echelles_completes")} for niv in S_}
    p8 = [r["res"]["perte_eval"] for r in runs if r["niveau"] == "L"]
    p4 = [json.loads((RACINE / "runs" / f"L_b04_g{k}" / "resultat.json").read_text())["perte_eval"] for k in (10, 11)]
    if len(p8) == 2:
        ecart = float(np.mean(p4) - np.mean(p8))
        s8 = {"moyennes": [float(np.mean(p8))], "pertes_4x_etape5": p4, "S1_sous_entropie_unigramme": bool(max(p8) < ent), "S2_sous_L_4x": ecart > 0,
              "S3_bruit_sous_ecart": bool(np.std(p8, ddof=1) < ecart), "S4_aucune_perte_non_finie": bool(np.all(np.isfinite(p8)))}
        s8["sain"] = all(s8[k] for k in ("S1_sous_entropie_unigramme", "S2_sous_L_4x", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie"))
        A["sante"]["L"] = s8
    A["recettes_saines"] = {niv: bool(v.get("sain")) for niv, v in A["sante"].items()}
    A["pertes"] = {r["nom"]: r["res"]["perte_eval"] for r in runs}

    # ---- écarts aux prédictions, règles de N, S, K et L à 8× (sections 3.3, 3.4)
    for r in runs:
        pp = pred[r["nom"]]
        r["ecart"] = {h: {s: r["front"][s] - pp["x_f"][h][s] for s in SEUILS} for h in pp["x_f"]}
    A["regles"] = {}
    for niv in ("N", "S", "K", "L"):
        rr = [r for r in runs if r["niveau"] == niv]
        if len(rr) < 2:
            continue
        hyps = list(C6.HYPOTHESES[niv])
        rg = regle(rr, hyps, seuil, graine, nb)
        rg["issue"] = ISSUES_REGLE[niv][rg["retenue"]] if rg["retenue"] else ("NON DÉPARTAGÉE" if rg["sous_seuil"] else "AUCUNE DES DEUX")
        rg["predite"] = C6.PREDITE[niv]
        rg["n"] = len(rr)
        A["regles"][niv] = rg
    # ---- β (section 3.4)
    f_E = {}
    rb = []
    for x in FIG["beta"]["runs"]:
        d = RACINE / "runs" / x["nom"] if x["recette"] in ("E",) or x["nom"].endswith(("_g10", "_g11")) else racine / x["nom"]
        if not (d / "lignes_replie.npz").exists():
            continue
        fr = C4.fronts(np.load(d / "lignes_replie.npz")["normes_emb"], f_ref)[ST]
        t = np.load(d / "taux.npy")
        lq_hat = C4.inverser(LOI[ST], fr)
        rb.append({**x, "front": fr, "logQ_hat": lq_hat, "somme_carres": float((t ** 2).sum()),
                   "y": lq_hat - math.log10(float((t ** 2).sum())) if math.isfinite(lq_hat) else math.nan,
                   "cellule": f"{x['recette']}_{x['b']}"})
        if x["recette"] == "E":
            f_E.setdefault(x["b"], []).append(fr)
    B = {"n": len(rb), "n_prevu": len(FIG["beta"]["runs"]), "runs": rb}
    if len(rb) == len(FIG["beta"]["runs"]) and all(math.isfinite(r["y"]) for r in rb):
        y = np.array([r["y"] for r in rb]); lb = np.log10([r["lot_tokens"] for r in rb]); bb = np.array([r["b"] for r in rb])
        B.update(C6.beta_ic(y, lb, bb, [r["cellule"] for r in rb], graine, nb))
        lo, hi = B["ic95"]
        tk, cs = FIG["seuils"]["beta_tokens"], FIG["seuils"]["beta_carres"]
        B["issue"] = ("TOKENS PAR PAS × Σηₜ² RETENUE" if tk[0] <= lo and hi <= tk[1] and lo > 0 else
                      "Σηₜ² SEUL RETENUE" if cs[0] <= lo and hi <= cs[1] else "NON DÉPARTAGÉ")
        B["par_budget"] = {}
        for b in FIG["beta"]["budgets"]:
            m = bb == b
            xc = lb[m] - lb[m].mean()
            B["par_budget"][str(b)] = float((xc * (y[m] - y[m].mean())).sum() / (xc * xc).sum())
    else:
        B["issue"] = "NON DÉPARTAGÉ" if rb else None
        B["incomplet"] = True
    A["beta"] = B
    # ---- contrôles sans loi et facteur sur Q par budget (hors décision)
    A["contre_E_meme_budget"] = {r["nom"]: r["front"][ST] - float(np.mean(f_E[r["b"]])) for r in runs if r["b"] in f_E}
    A["facteur_Q"] = {}
    V["facteur_Q_L5"] = {}
    for x in rb:
        if x["recette"] == "L" and x["nom"].endswith(("_g10", "_g11")):
            t5 = np.load(RACINE / "runs" / x["nom"] / "taux.npy")
            tE = C4.taux_de_config({"frac_chauffe": 0.05}, 1000 * x["b"], 2e-3)
            # Q de l'hypothèse « tokens » normalisé sur E au même budget : D_E·η_pic² × (B_L Σηₜ²(L)) / (B_E Σηₜ²(E))
            lq = math.log10(1000 * x["b"] * 4096 * 4e-6) + math.log10(x["lot_tokens"] * float((t5 ** 2).sum()) / (4096 * float((tE ** 2).sum())))
            V["facteur_Q_L5"].setdefault(str(x["b"]), []).append(10 ** (x["logQ_hat"] - lq))
    for r in runs:
        lq_hat = C4.inverser(LOI[ST], r["front"][ST])
        A["facteur_Q"][r["nom"]] = {h: 10 ** (lq_hat - pred[r["nom"]]["logQ"][h]) for h in pred[r["nom"]]["logQ"]}
    # ---- estimateurs de D (hors décision)
    est = {}
    for niv in ("N", "S", "K", "L"):
        rr = [r for r in runs if r["niveau"] == niv]
        if not rr:
            continue
        est[niv] = {}
        for h in C6.HYPOTHESES[niv]:
            err = []
            for r in rr:
                lq_hat = C4.inverser(LOI[ST], r["front"][ST])
                err.append(C.erreur(10 ** (lq_hat - (pred[r["nom"]]["logQ"][h] - math.log10(r["D"]))), r["D"]) if math.isfinite(lq_hat) else math.inf)
            est[niv][h] = C.resume(np.array(err), [r["groupe"] for r in rr], rng_seed=graine, n_boot=nb)
    A["estimateurs"] = est
    A["runs"] = [{"nom": r["nom"], "niveau": r["niveau"], "b": r["b"], "groupe": r["groupe"], "D": r["D"], "front": r["front"],
                  "ecart": r["ecart"], "perte": r["res"]["perte_eval"], "duree_min": r["res"]["duree_s"] / 60, "rho": r["res"]["rho"],
                  "tokens_jamais_vus": r["res"]["tokens_jamais_vus"], "tokens_par_s": r["res"]["tokens_par_s"]} for r in runs]
    V["A"] = A


def partie_B(a, V, FIG):
    poids = Path(a.poids)
    if not (poids / "manifeste.json").exists():
        V["B"] = {"fait": False}
        return
    F = FIG["B"]
    man = json.loads((poids / "manifeste.json").read_text())
    lus = {x["revision"]: x for x in man["checkpoints"]}
    delta, borne, lam = F["delta_detection"], FIG["seuils"]["borne_rho"], F["lambda"]
    rem = np.array(F["remplissage"])
    ck = F["checkpoints"]
    B = {"fait": True, "chaine": [], "checkpoints": [], "n_lus": len(lus), "n_prevus": len(ck),
         "octets_transferes": sum(x["octets_transferes"] for x in man["checkpoints"]) + man.get("octets_transferes_relectures", 0)}
    for c in ck:
        x = lus.get(c["revision"])
        if x is None:
            B["chaine"].append(f"{c['revision']} : non lu")
            continue
        if x["commit"] != c["commit"] or x["forme"] != F["forme"] or x["dtype"] != "F32" or not x.get("sha256_octets_lus"):
            B["chaine"].append(f"{c['revision']} : commit, forme, type ou empreinte non conformes")
    z0 = np.load(poids / f"{ck[0]['revision']}.npz")
    B["norme_mediane_step0"] = float(np.median(z0["brut"]))
    if abs(B["norme_mediane_step0"] / F["norme_init_attendue"] - 1) > 0.02:
        B["chaine"].append(f"norme médiane à step0 {B['norme_mediane_step0']:.4f}, attendu {F['norme_init_attendue']:.4f}")
    x0 = lus.get(ck[0]["revision"], {})
    B["valeur_max_abs_step0"], B["trois_sigma"] = x0.get("valeur_max_abs"), x0.get("trois_sigma")
    if x0 and x0["valeur_max_abs"] > x0["trois_sigma"] * (1 + 1e-6):
        B["chaine"].append("step0 : valeurs au-delà de ±3σ, initialisation non tronquée")
    for c in ck[1:]:
        f = poids / f"{c['revision']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        det = z["uncos0"] <= delta
        rp = c["rho_pub"]
        rho_hat = -math.log(float(np.median(z["rapport0"][det]))) if det.any() else math.nan
        rho_rem = -math.log(float(np.median(z["rapport0"][rem])))
        n0 = S.plancher_poids(z["brut"].astype(np.float64))
        rho_ps = math.log(F["norme_init_attendue"] / n0)
        if not det[rem].all():
            B["chaine"].append(f"{c['revision']} : {int((~det[rem]).sum())} lignes de remplissage non détectées")
        B["checkpoints"].append({"pas": c["pas"], "revision": c["revision"], "rho_pub": rp["code"], "rho_pub_a": rp["usuelle_a"], "rho_pub_b": rp["usuelle_b"],
                                 "moins_log_produit": c["moins_log_produit"], "rho_hat": rho_hat, "rho_remplissage": rho_rem,
                                 "rel": rho_hat / rp["code"] - 1, "rel_a": rho_hat / rp["usuelle_a"] - 1, "rel_b": rho_hat / rp["usuelle_b"] - 1,
                                 "rel_produit": rho_hat / c["moins_log_produit"] - 1, "n_detectes": int(det.sum()),
                                 "rho_poids_seuls": rho_ps, "rel_poids_seuls": rho_ps / rp["code"] - 1,
                                 "uncos_median_detectes": float(np.median(z["uncos0"][det])) if det.any() else math.nan,
                                 "uncos_max_remplissage": float(z["uncos0"][rem].max()),
                                 "dispersion_rapport_detectes": float(np.std(np.log(z["rapport0"][det]))) if det.sum() > 1 else math.nan,
                                 "n_identiques_step0": int(z["identique0"].sum())})
    c = B["checkpoints"]
    if c:
        xx, yy = np.array([k["rho_pub"] for k in c]), np.array([k["rho_hat"] for k in c])
        B["pente"] = float((xx * yy).sum() / (xx * xx).sum())
        B["rel_max"] = float(max(abs(k["rel"]) for k in c))
        B["rel_max_a"] = float(max(abs(k["rel_a"]) for k in c))
        B["rel_max_b"] = float(max(abs(k["rel_b"]) for k in c))
        B["rel_max_poids_seuls"] = float(max(abs(k["rel_poids_seuls"]) for k in c))
        fin = c[-1]
        B["garde_rho"] = bool(B["rel_max"] <= borne and len(c) == len(ck) - 1)
        B["ne_decroit_pas"] = bool(abs(fin["rho_hat"]) <= 0.01)
        B["poids_seuls_tient"] = bool(B["rel_max_poids_seuls"] <= borne)
        B["issue"] = ("LE PLANCHER D'OLMo 0424 GARDE ρ" if B["garde_rho"] else
                      "OLMo 0424 NE DÉCROÎT PAS SES LIGNES JAMAIS VUES" if B["ne_decroit_pas"] else "AUTRE FORME")
    B["chaine_cassee"] = bool(B["chaine"])
    V["B"] = B


def exploratoire(V, FIG):
    """Valeurs d'affichage et lecture exploratoire, écrites après les résultats (deviations.md, E59) : aucune n'entre dans
    une issue. Présence au front : f·B, le nombre moyen d'occurrences par pas d'un token de la fréquence du front."""
    A, B = V.get("A", {}), V.get("B", {})
    X = {}
    if A.get("beta", {}).get("runs"):
        cel = {}
        for r in A["beta"]["runs"]:
            c = cel.setdefault((r["recette"], r["b"]), {"B": r["lot_tokens"], "p": [], "f": []})
            c["p"].append(10 ** r["front"] * r["lot_tokens"])
            if r["recette"] == "E":
                c["f"].append(10 ** (r["logQ_hat"] - math.log10(1000 * r["b"] * 4096 * 4e-6)))
            elif r["recette"] == "K" or (r["recette"] == "L" and r["b"] == 8):
                c["f"].append(A["facteur_Q"][r["nom"]]["tokens"])
        for b, ff in V.get("facteur_Q_L5", {}).items():
            cel[("L", int(b))]["f"] = list(ff)
        X["presence_front"] = {f"{k[0]}_{k[1]}": float(np.mean(v["p"])) for k, v in cel.items()}
        X["facteur_Q_tokens"] = {f"{k[0]}_{k[1]}": float(np.mean(v["f"])) for k, v in cel.items()}
        T = ["| Recette | B (tokens par pas) | budget | pas | f·B au front (occurrences par pas) | facteur sur Q (tokens par pas × Σηₜ²) |", "|---|---|---|---|---|---|"]
        for (rec, b), v in sorted(cel.items(), key=lambda kv: (kv[0][1], kv[1]["B"])):
            T.append(f"| {rec} | {v['B']} | {b}× | {int(4096 * 1000 * b / v['B'])} | {fmt(float(np.mean(v['p'])), '.4f')} | {fmt(float(np.mean(v['f'])), '.3f')} |")
        V["tableau_exploratoire"] = "\n".join(T)
        bt = A["beta"]
        X["beta_exclut_1"] = bool(bt["ic95"][1] < 1)
        X["beta_8x"] = bt["par_budget"]["8"]
        X["beta_1x"] = bt["par_budget"]["1"]
    if A.get("runs"):
        X["ecart_par_budget"] = {}
        for niv in ("N", "S", "K", "L"):
            h = C6.PREDITE[niv]
            for b in sorted({r["b"] for r in A["runs"] if r["niveau"] == niv}):
                X["ecart_par_budget"][f"{niv}_{b}"] = float(np.mean([r["ecart"][h][ST] for r in A["runs"] if r["niveau"] == niv and r["b"] == b]))
        X["facteur_Q_N"] = {str(b): float(np.mean([A["facteur_Q"][r["nom"]]["coordonnee"] for r in A["runs"] if r["niveau"] == "N" and r["b"] == b])) for b in (1, 2, 4)}
        X["facteur_Q_S"] = [float(min(A["facteur_Q"][r["nom"]]["marche"] for r in A["runs"] if r["niveau"] == "S")),
                            float(max(A["facteur_Q"][r["nom"]]["marche"] for r in A["runs"] if r["niveau"] == "S"))]
    if B.get("checkpoints"):
        c = B["checkpoints"]
        X["B_detectes"] = [c[0]["n_detectes"], c[-1]["n_detectes"]]
        X["B_uncos_max_remplissage"] = float(max(k["uncos_max_remplissage"] for k in c))
        X["B_rho"] = [c[0]["rho_pub"], c[-1]["rho_pub"]]
        X["B_rel_a_1000"] = c[0]["rel_a"]
        X["B_poids_seuls_fin"] = c[-1]["rel_poids_seuls"]
        X["B_go"] = B["octets_transferes"] / 1e9
    V["X"] = X
    # lignes de carte (conséquences de la section 7 du préenregistrement)
    if A.get("regles") and B.get("checkpoints"):
        g = lambda x, ff=".3f": fmt(x, ff).replace("-", "−")
        rg, bt, e = A["regles"], A["beta"], A["estimateurs"]
        ic = lambda niv, h: f"{g(rg[niv]['hypotheses'][h][ST]['mediane'])} [{g(rg[niv]['hypotheses'][h][ST]['ic95'][0])} ; {g(rg[niv]['hypotheses'][h][ST]['ic95'][1])}]"
        V["lignes_carte"] = [
            f"| loi du front : Q / σ_init², indépendant de d | front, prédiction sans paramètre de la marche aléatoire, e^{{2s}} − 1 ≈ a²·f·B·Σηₜ² / σ_init² | "
            f"N (d = 512), S (σ_init × 2, tout le réseau) | N : écart médian {ic('N', 'coordonnee')} décade, {rg['N']['issue']} (pas par ligne : {g(rg['N']['hypotheses']['ligne'][ST]['mediane'])}) ; "
            f"S : {ic('S', 'marche')}, {rg['S']['issue']} (sans σ_init : {g(rg['S']['hypotheses']['sans_sigma'][ST]['mediane'])}) ; D̂ : N {g(e['N']['coordonnee']['mediane'], '.2f')}, "
            f"S {g(e['S']['marche']['mediane'], '.2f')} | 6 |",
            f"| tokens par pas (lot) | front, exposant β de Q = B^β·Σηₜ², lots de 2 048, 4 096 et 8 192 tokens par pas | L, E, K (32 × 256 par accumulation) | "
            f"β̂ = {g(bt['beta'])} [{g(bt['ic95'][0])} ; {g(bt['ic95'][1])}] : {bt['issue']} (tolérance [0,75 ; 1,25] ; 1 exclu) ; par budget "
            f"{g(bt['par_budget']['1'], '.2f')} à 1×, {g(bt['par_budget']['8'], '.2f')} à 8× ; K seul : {rg['K']['issue']} ({g(rg['K']['hypotheses']['tokens'][ST]['mediane'])}) ; "
            f"L à 8× : {g(rg['L']['hypotheses']['tokens'][ST]['mediane'])} ; D̂ sur K {g(e['K']['tokens']['mediane'], '.2f')} (max {g(e['K']['tokens']['max'], '.2f')}). "
            f"Réserve du lot levée de 2 048 à 8 192 tokens par pas, à proportionnalité approchée | 6 |",
            f"| ρ sur un modèle public, second code | plancher des lignes jamais vues, version exacte (lignes alignées sur step0) | OLMo 7B April 2024 ; λ et courbe codée | "
            f"erreur relative au plus {g(100 * B['rel_max'], '.3f')} % sur 10 checkpoints, ρ de {g(X['B_rho'][0], '.3f')} à {g(X['B_rho'][1], '.1f')} : {B['issue']} ; "
            f"échauffement de la fiche (depuis 0) : {g(100 * B['rel_max_a'], '.0f')} % au pas 1000 ; poids seuls : {g(100 * X['B_poids_seuls_fin'], '.0f')} % au pas 400000, ne tient pas | 6 |"]


def tableaux_rapport(V, FIG):
    """Tableaux injectés dans rapports/etape-6.md (aucun calcul : mise en forme des valeurs)."""
    A, B = V.get("A", {}), V.get("B", {})
    pred = {p["nom"]: p for p in FIG["A"]["runs"]}
    if A.get("criteres"):
        noms = {1: "lignes jamais vues = initialisation reconstruite au bit près ; normes initiales",
                2: "comptes d'entrée = pas × lot × contexte (16, 32 pour K, 8 pour L)", 3: "ρ journalisé = λ·Σηₜ du plan ; taux = courbe exacte",
                4: "η, λ, wd_emb, lie, d, σ_init, lot, micro_lots, pas par unité du plan", 5: "code et recettes à l'empreinte du préenregistrement, tests enregistrés",
                6: "trace de lancement", 7: "accumulation : micro_lots = 2, comptes recalculés depuis l'ordre des fenêtres, tests de l'étape 6 enregistrés",
                8: "code importé : commit du run = commit du lancement"}
        T = ["| Critère | Cassé | Runs en cause |", "|---|---|---|"]
        for i in range(1, 9):
            v = A["criteres"].get(i) or A["criteres"].get(str(i)) or []
            T.append(f"| {i}. {noms[i]} | {'oui' if v else 'non'} | {', '.join(v) or '—'} |")
        V["tableau_chaine"] = "\n".join(T)
    if A.get("sante"):
        T = ["| Recette | pertes moyennes par budget | S1 | S2 | S3 | S4 | Saine |", "|---|---|---|---|---|---|---|"]
        for niv, s in A["sante"].items():
            s2 = s.get("S2_decroissance_stricte", s.get("S2_sous_L_4x"))
            T.append(f"| {niv} | {' ; '.join(fmt(x, '.3f') for x in (s.get('moyennes') or []))} | {'oui' if s.get('S1_sous_entropie_unigramme') else 'non'} | "
                     f"{'oui' if s2 else 'non'} | {'oui' if s.get('S3_bruit_sous_ecart') else 'non'} | {'oui' if s.get('S4_aucune_perte_non_finie') else 'non'} | {'oui' if s.get('sain') else 'non'} |")
        V["tableau_sante"] = "\n".join(T)
    if A.get("runs"):
        T = ["| Run | x_f(0,25) observé | prédit : marche aléatoire / concurrente | écart : marche aléatoire / concurrente | front de E au même budget (écart) |", "|---|---|---|---|---|"]
        for r in A["runs"]:
            hs = list(pred[r["nom"]]["x_f"])
            T.append(f"| {r['nom']} | {fmt(r['front'][ST], '.3f')} | " + " / ".join(fmt(pred[r['nom']]['x_f'][h][ST], '.3f') for h in hs) + " | "
                     + " / ".join(fmt(r["ecart"][h][ST], "+.3f") for h in hs) + f" | {fmt(A['contre_E_meme_budget'].get(r['nom'], math.nan), '+.3f')} |")
        V["tableau_runs"] = "\n".join(T)
        T = ["| Recette | Hypothèse | s* = 0,25 : écart absolu médian [IC 95 %] / max | s* = 0,1 | s* = 0,5 | D̂ : médiane [IC 95 %] / max (doublements) | Issue |", "|---|---|---|---|---|---|---|"]
        for niv, rg in A.get("regles", {}).items():
            for h, hh in rg["hypotheses"].items():
                e = A["estimateurs"][niv][h]
                cel = lambda x: f"{fmt(x['mediane'], '.3f')} [{fmt(x['ic95'][0], '.3f')} ; {fmt(x['ic95'][1], '.3f')}] / {fmt(x['max'], '.3f')}"
                T.append(f"| {niv} | {C6.NOMS[h]}{' (prédiction)' if h == rg['predite'] else ''} | {cel(hh[ST])} | {cel(hh['0.1'])} | {cel(hh['0.5'])} | "
                         f"{fmt(e['mediane'], '.2f')} [{fmt(e['ic95'][0], '.2f')} ; {fmt(e['ic95'][1], '.2f')}] / {fmt(e['max'], '.2f')} | {rg['issue'] if h == rg['predite'] else ''} |")
        V["tableau_hypotheses"] = "\n".join(T)
    bt = A.get("beta", {})
    if bt.get("par_budget"):
        T = ["| Budget | β̂ du budget (6 runs) | facteur sur Q, L (B = 2 048) | facteur sur Q, K (B = 8 192) |", "|---|---|---|---|"]
        for b in FIG["beta"]["budgets"]:
            fl = [A["facteur_Q"][r["nom"]]["tokens"] for r in A["runs"] if r["niveau"] == "L" and r["b"] == b]
            fk = [A["facteur_Q"][r["nom"]]["tokens"] for r in A["runs"] if r["niveau"] == "K" and r["b"] == b]
            fl5 = [x for x in V.get("facteur_Q_L5", {}).get(str(b), [])]
            fls = fl or fl5
            T.append(f"| {b}× | {fmt(bt['par_budget'][str(b)], '.3f')} | {fmt(float(np.mean(fls)), '.3f') if fls else '—'} | {fmt(float(np.mean(fk)), '.3f') if fk else '—'} |")
        V["tableau_beta"] = "\n".join(T)
    if B.get("checkpoints"):
        T = ["| Pas | ρ publié (code) | ρ̂ | erreur relative | contre usuelle a | contre usuelle b | lignes détectées | 1 − cos max des lignes de remplissage | poids seuls (erreur) |",
             "|---|---|---|---|---|---|---|---|---|"]
        for k in B["checkpoints"]:
            T.append(f"| {k['pas']} | {fmt(k['rho_pub'], '.4f')} | {fmt(k['rho_hat'], '.4f')} | {fmt(100 * k['rel'], '+.2f')} % | {fmt(100 * k['rel_a'], '+.2f')} % | "
                     f"{fmt(100 * k['rel_b'], '+.2f')} % | {k['n_detectes']} | {k['uncos_max_remplissage']:.1e} | {fmt(k['rho_poids_seuls'], '.3f')} ({fmt(100 * k['rel_poids_seuls'], '+.1f')} %) |")
        V["tableau_B"] = "\n".join(T)


def tableaux_et_figures(V, FIG, LOI):
    A, B = V.get("A", {}), V.get("B", {})
    tableaux_rapport(V, FIG)
    T = ["# Étape 6 : tableaux", "", f"Produit par `uv run python scripts/analyser_etape6.py` le {V['date_analyse']}.", ""]
    if A.get("runs"):
        T += ["## Partie A : fronts et écarts par run", "",
              "| Run | recette | x_f(0,1) | x_f(0,25) | x_f(0,5) | écarts à s* = 0,25 (hypothèses) | front de E au même budget (écart) | perte | min |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in A["runs"]:
            T.append(f"| {r['nom']} | {r['niveau']} | {fmt(r['front']['0.1'], '.3f')} | {fmt(r['front']['0.25'], '.3f')} | {fmt(r['front']['0.5'], '.3f')} | "
                     + " ; ".join(f"{C6.NOMS[h]} {fmt(e[ST], '+.3f')}" for h, e in r["ecart"].items())
                     + f" | {fmt(A['contre_E_meme_budget'].get(r['nom'], math.nan), '+.3f')} | {fmt(r['perte'], '.3f')} | {fmt(r['duree_min'], '.1f')} |")
        if A.get("beta", {}).get("runs"):
            T += ["", "## β : runs", "", "| Run | recette | B | budget | x_f(0,25) | log₁₀ Q̂ | log₁₀ Σηₜ² | y |", "|---|---|---|---|---|---|---|---|"]
            for r in A["beta"]["runs"]:
                T.append(f"| {r['nom']} | {r['recette']} | {r['lot_tokens']} | {r['b']}× | {fmt(r['front'], '.3f')} | {fmt(r['logQ_hat'], '.3f')} | "
                         f"{fmt(math.log10(r['somme_carres']), '.4f')} | {fmt(r['y'], '.4f')} |")
    if B.get("checkpoints"):
        T += ["", "## Partie B : OLMo 7B April 2024", "",
              "| Pas | ρ publié (code) | ρ̂ | erreur relative | usuelle a | usuelle b | lignes détectées | ρ̂ des lignes de remplissage | poids seuls (erreur) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k in B["checkpoints"]:
            T.append(f"| {k['pas']} | {fmt(k['rho_pub'], '.4f')} | {fmt(k['rho_hat'], '.4f')} | {fmt(100 * k['rel'], '+.2f')} % | {fmt(100 * k['rel_a'], '+.2f')} % | "
                     f"{fmt(100 * k['rel_b'], '+.2f')} % | {k['n_detectes']} | {fmt(k['rho_remplissage'], '.4f')} | {fmt(k['rho_poids_seuls'], '.3f')} ({fmt(100 * k['rel_poids_seuls'], '+.1f')} %) |")
    (RACINE / "rapports/etape-6-tableaux.md").write_text("\n".join(T) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (RACINE / "rapports/figures").mkdir(exist_ok=True)
    if A.get("runs"):
        pred = {p["nom"]: p for p in FIG["A"]["runs"]}
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        L = LOI[ST]
        for i, (niv, titre) in enumerate((("N", "A1 : d = 512"), ("S", "A2 : σ_init = 0,04"), ("K", "A3 : lot de 32 × 256 (K) et L à 8×"))):
            a_ = ax[i]
            a_.plot(L["niveaux"], L["moyennes"], "k-", lw=1, label="loi F (E, F)")
            for r in A["runs"]:
                if r["niveau"] == niv or (niv == "K" and r["niveau"] == "L"):
                    p = pred[r["nom"]]
                    hs = list(p["logQ"])
                    m = "o" if r["niveau"] != "L" else "s"
                    a_.plot(p["logQ"][hs[0]], r["front"][ST], m, color="C0", ms=5)
                    a_.plot(p["logQ"][hs[1]], r["front"][ST], m, color="C3", ms=5, mfc="none")
            hs = list(C6.HYPOTHESES[niv])
            a_.plot([], [], "o", color="C0", label=C6.NOMS[hs[0]])
            a_.plot([], [], "o", color="C3", mfc="none", label=C6.NOMS[hs[1]])
            a_.set_title(titre, fontsize=9); a_.set_xlabel("log₁₀ Q (hypothèse)"); a_.set_ylabel("x_f(0,25)"); a_.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(RACINE / "rapports/figures/etape-6-front.png", dpi=130)
        plt.close(fig)
        if A.get("beta", {}).get("beta") is not None:
            fig, a_ = plt.subplots(figsize=(5, 3.6))
            for b in FIG["beta"]["budgets"]:
                rr = [r for r in A["beta"]["runs"] if r["b"] == b]
                xs = [math.log10(r["lot_tokens"]) for r in rr]
                ys = [r["y"] - np.mean([q["y"] for q in rr if q["recette"] == "E"]) for r in rr]
                a_.plot(xs, ys, "o", label=f"{b}×", ms=4)
            xx = np.log10([2048, 8192])
            for beta, st in ((1, "k--"), (0, "k:")):
                a_.plot(xx, beta * (xx - math.log10(4096)), st, lw=0.8)
            a_.set_xlabel("log₁₀ B (tokens par pas)"); a_.set_ylabel("y − y(E), même budget"); a_.legend(fontsize=7)
            a_.set_title(f"β̂ = {A['beta']['beta']:.3f} [{A['beta']['ic95'][0]:.3f} ; {A['beta']['ic95'][1]:.3f}]", fontsize=9)
            fig.tight_layout(); fig.savefig(RACINE / "rapports/figures/etape-6-beta.png", dpi=130); plt.close(fig)
    if B.get("checkpoints"):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        c = B["checkpoints"]
        x = [k["rho_pub"] for k in c]
        ax[0].loglog(x, [k["rho_hat"] for k in c], "o", label="ρ̂ (lignes alignées sur step0)")
        ax[0].loglog(x, [max(k["rho_poids_seuls"], 1e-3) for k in c], "s", mfc="none", label="poids seuls")
        ax[0].loglog([min(x), max(x)], [min(x), max(x)], "k-", lw=0.8)
        ax[0].set_xlabel("ρ publié (courbe codée)"); ax[0].set_ylabel("ρ̂"); ax[0].legend(fontsize=7)
        p = [k["pas"] for k in c]
        for cle, lab in (("rel", "courbe codée"), ("rel_a", "usuelle a"), ("rel_b", "usuelle b")):
            ax[1].semilogx(p, [100 * k[cle] for k in c], "o-", label=lab, ms=4)
        ax[1].set_xlabel("pas"); ax[1].set_ylabel("erreur relative de ρ̂ (%)"); ax[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(RACINE / "rapports/figures/etape-6-olmo.png", dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=None)
    ap.add_argument("--poids", default=str(RACINE / "poids_publics/olmo7b-0424"))
    ap.add_argument("--essai", action="store_true")
    ap.add_argument("--n_boot", type=int, default=10_000)
    a = ap.parse_args()
    FIG = json.loads((RACINE / "configs/etape6_fige.json").read_text())
    LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())["lois"]
    V = {"date_analyse": time.strftime("%Y-%m-%d"), "essai": a.essai}
    partie_A(a, V, FIG, LOI)
    partie_B(a, V, FIG)
    exploratoire(V, FIG)
    tableaux_et_figures(V, FIG, LOI)
    (RACINE / "rapports/etape-6-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    gab = RACINE / "rapports/etape-6.gabarit.md"
    if gab.exists() and not a.essai:
        def remplacer(mm):
            chemin, _, ff = mm.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else (v[p] if p in v else v[int(p)])
            if v is None:
                return "—"
            if isinstance(v, bool):
                return "oui" if v else "non"
            return fmt(v, ff.strip() or ".3g") if isinstance(v, (int, float)) else str(v)
        (RACINE / "rapports/etape-6.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    A, B = V.get("A", {}), V.get("B", {})
    print(json.dumps({"A_n": A.get("n_runs"), "chaine_A": A.get("criteres"), "regles": {k: v["issue"] for k, v in A.get("regles", {}).items()},
                      "beta": {k: A.get("beta", {}).get(k) for k in ("beta", "ic95", "issue", "par_budget", "n")},
                      "B": {k: B.get(k) for k in ("issue", "rel_max", "rel_max_a", "rel_max_b", "pente", "chaine")}}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
