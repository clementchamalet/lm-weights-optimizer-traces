"""Analyses exploratoires demandées par les relectures de l'article (étape 6, partie C ; deviations.md, E60).

Usage : uv run python scripts/analyser_complements.py [--n_boot 10000]
Lit : poids_publics/{pythia-*,olmo7b-0424}/ (statistiques par ligne), configs/etape5_fige.json, configs/etape6_fige.json,
      runs/{E,F,H,W,L,K,N,S}_*/ (lignes_replie.npz, taux.npy, config.json), frequences/, configs/front_etape4.json,
      rapports/etape-{4,5,6}-valeurs.json.
Écrit : rapports/complements-valeurs.json et rapports/complements.md.

Rien ici n'était préenregistré, et rien ne fixe une issue : ce sont des réponses chiffrées à des objections, écrites
après tous les résultats.
1. Plancher par les seules lignes de remplissage, sans step0 : ρ̂ = ln(n₀ / médiane des normes brutes des lignes de
   remplissage), n₀ la norme attendue de l'initialisation publiée (fichiers figés des étapes 5 et 6).
2. Amplitude implicite au front : si e^{2s} − 1 = a²·f·B·Σηₜ² / σ_init², alors au front (s = s*)
   a = √((e^{2s*} − 1)·σ_init² / (f_front·B·Σηₜ²)) ; f_front·B est le nombre moyen d'occurrences par pas d'un token du front.
3. β : pentes par budget, β sur 1× à 4× seulement, intervalle au niveau des budgets (rééchantillonnage des 4 budgets).
4. S contre Q/2 (dépendance linéaire en σ_init qu'aurait une dérive cohérente) : écart des fronts de S à F(log Q − log 2).
5. Écarts par budget et écart entre les deux graines, pour les hypothèses décisives de H, W, L, N, S, K.
6. Le lot par les occurrences par pas : si le front, exprimé en occurrences par pas u = f·B, ne dépend que de
   Σηₜ² / σ_init², la loi figée F (étalonnée à B = 4 096) donne sans paramètre le front d'un run de lot B :
   x_f = F(log₁₀ Q + log₁₀(4 096 / B)) + log₁₀(4 096 / B), Q = B·Σηₜ² dans les unités de F. Comparé à tokens par pas × Σηₜ²
   (x_f = F(log₁₀ Q)) sur K et L ; les deux prédictions coïncident à B = 4 096.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import etape3_commun as C
import etape4_commun as C4
from analyser_etape0 import fmt

RACINE = C.RACINE
ST = "0.25"


def lire(rel):
    return json.loads((RACINE / rel).read_text())


def remplissage() -> dict:
    out = {}
    F5, F6 = lire("configs/etape5_fige.json")["B"], lire("configs/etape6_fige.json")["B"]
    e5, e6 = lire("rapports/etape-5-valeurs.json"), lire("rapports/etape-6-valeurs.json")
    cas = [(m, F5["remplissage"], F5["norme_init_attendue"], [(c["pas"], c["rho_pub"]) for c in e5["B"]["modeles"][m]["checkpoints"]],
            lambda m, p: RACINE / "poids_publics" / m / f"step{p}.npz") for m in ("pythia-70m", "pythia-160m", "pythia-410m")]
    revs = {c["pas"]: c["revision"] for c in F6["checkpoints"]}
    cas.append(("olmo7b-0424", F6["remplissage"], F6["norme_init_attendue"], [(c["pas"], c["rho_pub"]) for c in e6["B"]["checkpoints"]],
                lambda m, p: RACINE / "poids_publics" / m / f"{revs[p]}.npz"))
    for m, rem, n0, ck, chemin in cas:
        rem = np.array(rem)
        z0 = np.load(chemin(m, 0))
        lignes = []
        for p, rp in ck:
            z = np.load(chemin(m, p))
            rh = math.log(n0 / float(np.median(z["brut"][rem])))
            lignes.append({"pas": p, "rho_pub": rp, "rho_hat": rh, "rel": rh / rp - 1, "abs": rh - rp})
        out[m] = {"n_remplissage": len(rem), "n0_attendue": n0, "mediane_step0": float(np.median(z0["brut"][rem])),
                  "ecart_step0": float(np.median(z0["brut"][rem]) / n0 - 1), "checkpoints": lignes,
                  "rel_max_rho_ge_1": max((abs(l["rel"]) for l in lignes if l["rho_pub"] >= 1), default=math.nan),
                  "abs_max": max(abs(l["abs"]) for l in lignes), "rel_fin": lignes[-1]["rel"]}
    tous = [l for v in out.values() for l in v["checkpoints"]]
    resume = {"rel_max_rho_ge_1": max(abs(l["rel"]) for l in tous if l["rho_pub"] >= 1),
              "abs_max": max(abs(l["abs"]) for l in tous), "n_checkpoints": len(tous),
              "rel_max_fin": max(abs(v["rel_fin"]) for v in out.values()),
              "ecart_step0_max": max(abs(v["ecart_step0"]) for v in out.values())}
    return {"modeles": out, "resume": resume}


def amplitude(f_ref, loi) -> dict:
    s2 = math.exp(2 * float(ST)) - 1
    lignes = []
    for d in sorted((RACINE / "runs").iterdir()):
        rec = d.name.split("_")[0]
        if rec not in ("E", "F", "H", "W", "L", "K", "N", "S") or not (d / "lignes_replie.npz").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())["cfg"]
        xf = C4.fronts(np.load(d / "lignes_replie.npz")["normes_emb"], f_ref)[ST]
        if not math.isfinite(xf):
            continue
        t = np.load(d / "taux.npy")
        B = cfg["budget"]["lot"] * cfg["modele"]["ctx"]
        sig = cfg["modele"]["sigma_init"]
        fB = 10 ** xf * B
        a = math.sqrt(s2 * sig ** 2 / (fB * float((t ** 2).sum())))
        lignes.append({"nom": d.name, "recette": rec, "b": int(d.name.split("_b")[1][:2]), "x_f": xf, "fB": fB, "a": a})
    x, y = np.log10([l["fB"] for l in lignes]), np.log10([l["a"] for l in lignes])
    ef = np.array([l["recette"] in ("E", "F") for l in lignes])
    pente, cst = np.polyfit(x[ef], y[ef], 1)
    res = y - (cst + pente * x)
    par = {}
    for rec in ("E", "F", "H", "W", "L", "K", "N", "S"):
        m = np.array([l["recette"] == rec for l in lignes])
        if m.any():
            par[rec] = {"n": int(m.sum()), "a_min": float(10 ** y[m].min()), "a_max": float(10 ** y[m].max()),
                        "fB_min": float(10 ** x[m].min()), "fB_max": float(10 ** x[m].max()),
                        "residu_median": float(np.median(res[m])), "residu_abs_max": float(np.abs(res[m]).max())}
    rho = float(np.corrcoef(x, y)[0, 1])
    cles = {f"{l['recette']}_{l['b']}": [] for l in lignes}
    for l in lignes:
        cles[f"{l['recette']}_{l['b']}"].append(l["a"])
    return {"runs": lignes, "pente_EF": float(pente), "constante_EF": float(cst), "correlation_log": rho, "par_recette": par,
            "residu_abs_median_hors_EF": float(np.median(np.abs(res[~ef]))), "residu_abs_max_hors_EF": float(np.abs(res[~ef]).max()),
            "a_moyen": {k: float(np.mean(v)) for k, v in cles.items()},
            "fB_moyen": {k: float(np.mean([l["fB"] for l in lignes if f"{l['recette']}_{l['b']}" == k])) for k in cles},
            "a_min": float(10 ** y.min()), "a_max": float(10 ** y.max()), "fB_min": float(10 ** x.min()), "fB_max": float(10 ** x.max())}


def beta(n_boot: int) -> dict:
    e6 = lire("rapports/etape-6-valeurs.json")
    pb = {int(k): v for k, v in e6["A"]["beta"]["par_budget"].items()}
    v = np.array([pb[b] for b in sorted(pb)])
    rng = np.random.default_rng(20261201)
    tirages = np.array([rng.choice(v, len(v)).mean() for _ in range(n_boot)])
    m, s = float(v.mean()), float(v.std(ddof=1))
    t975_3 = 3.182446305284263   # quantile 0,975 de Student à 3 degrés de liberté
    return {"par_budget": pb, "moyenne": m, "moyenne_1_4": float(np.mean([pb[1], pb[2], pb[4]])),
            "ic_budgets_boot": [float(np.quantile(tirages, 0.025)), float(np.quantile(tirages, 0.975))],
            "ic_budgets_t": [m - t975_3 * s / 2, m + t975_3 * s / 2], "beta_groupe": e6["A"]["beta"]["beta"],
            "n_runs_connus_avant_preenregistrement": 14, "n_runs": e6["A"]["beta"]["n"],
            "runs_connus": "L à 1×, 2× et 4× (étape 5, 6 runs) et E à 1× à 8× (étape 3, 8 runs)"}


def s_contre_q2(loi) -> dict:
    fige = {p["nom"]: p for p in lire("configs/etape6_fige.json")["A"]["runs"]}
    e6 = lire("rapports/etape-6-valeurs.json")
    ecarts = []
    for r in e6["A"]["runs"]:
        if r["niveau"] == "S":
            lq = fige[r["nom"]]["logQ"]["sans_sigma"] - math.log10(2)
            ecarts.append(r["front"][ST] - C4.predire(loi, lq))
    a = np.abs(ecarts)
    return {"ecarts": ecarts, "mediane": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}


def par_budget() -> dict:
    e4, e5, e6 = lire("rapports/etape-4-valeurs.json"), lire("rapports/etape-5-valeurs.json"), lire("rapports/etape-6-valeurs.json")
    sources = [("H", "carres", [r for r in e4["runs"] if r["recette"] == "H"]), ("W", "carres", [r for r in e4["runs"] if r["recette"] == "W"]),
               ("L5", "tokens", e5["A"]["runs"])]
    for niv, h in (("N", "coordonnee"), ("S", "marche"), ("K", "tokens"), ("L8", "tokens")):
        sources.append((niv, h, [r for r in e6["A"]["runs"] if r["niveau"] == niv[0] and (niv != "L8" or r["b"] == 8)]))
    out = {}
    for rec, h, rr in sources:
        for b in sorted({r["b"] for r in rr}):
            e = [r["ecart"][h][ST] for r in rr if r["b"] == b]
            out[f"{rec}_{b}"] = {"recette": rec, "b": b, "hypothese": h, "moyenne": float(np.mean(e)),
                                 "ecart_graines": float(max(e) - min(e)) if len(e) > 1 else math.nan, "n": len(e)}
    return out


def lot_par_occurrences(f_ref, loi) -> dict:
    """Écarts de K et L (étapes 5 et 6) à deux prédictions sans paramètre : tokens par pas × Σηₜ², et front en occurrences par pas."""
    sigE = {}
    for b in (1, 2, 4, 8):
        sigE[b] = float((np.load(RACINE / "runs" / f"E_b{b:02d}_g6" / "taux.npy") ** 2).sum())
    lignes = []
    for d in sorted((RACINE / "runs").iterdir()):
        rec = d.name.split("_")[0]
        if rec not in ("K", "L"):
            continue
        cfg = json.loads((d / "config.json").read_text())["cfg"]
        b = int(d.name.split("_b")[1][:2])
        B = cfg["budget"]["lot"] * cfg["modele"]["ctx"]
        s2 = float((np.load(d / "taux.npy") ** 2).sum())
        lq = math.log10(1000 * b * 2e-3 ** 2 * B * s2 / sigE[b])   # D_E·η_pic² × (B·Σηₜ²) / (4 096·Σηₜ²(E)), D_E = 4 096 × 1 000·b
        xf = C4.fronts(np.load(d / "lignes_replie.npz")["normes_emb"], f_ref)[ST]
        dl = math.log10(4096 / B)
        lignes.append({"nom": d.name, "recette": rec, "b": b, "B": B, "x_f": xf, "ecart_tokens": xf - C4.predire(loi, lq),
                       "ecart_occurrences": xf - (C4.predire(loi, lq + dl) + dl)})
    out = {"runs": lignes}
    for h in ("tokens", "occurrences"):
        e = np.abs([l[f"ecart_{h}"] for l in lignes])
        out[h] = {"mediane": float(np.median(e)), "max": float(e.max()), "rmse": float(np.sqrt(np.mean(e ** 2)))}
        out[h]["par_recette_budget"] = {f"{r}_{b}": float(np.mean([l[f"ecart_{h}"] for l in lignes if l["recette"] == r and l["b"] == b]))
                                         for r in ("K", "L") for b in sorted({l["b"] for l in lignes if l["recette"] == r})}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=10_000)
    a = ap.parse_args()
    loi = lire("configs/front_etape4.json")["lois"][ST]
    f_ref = C.Corpus().f["ref"]
    V = {"date": time.strftime("%Y-%m-%d"), "remplissage": remplissage(), "amplitude": amplitude(f_ref, loi), "beta": beta(a.n_boot),
         "S_contre_Q2": s_contre_q2(loi), "par_budget": par_budget(),
         "lot_occurrences": lot_par_occurrences(f_ref, loi)}
    (RACINE / "rapports/complements-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))
    R, A, Bt, S2, PB, LO = V["remplissage"], V["amplitude"], V["beta"], V["S_contre_Q2"], V["par_budget"], V["lot_occurrences"]
    L = ["# Analyses exploratoires demandées par les relectures", "",
         f"Produit par `uv run python scripts/analyser_complements.py` le {V['date']}. Rien de ce document n'était préenregistré "
         "et rien n'y fixe une issue (`deviations.md`, E60) ; valeurs complètes dans `rapports/complements-valeurs.json`.", "",
         "## 1. Le plancher par les seules lignes de remplissage, sans `step0`", "",
         "ρ̂ = ln(n₀ / médiane des normes brutes des lignes de remplissage), n₀ la norme attendue de l'initialisation publiée. "
         "Les lignes de remplissage (au-delà du vocabulaire du tokenizer) ne peuvent pas être vues ; leur indice se lit dans le tokenizer et la configuration.", "",
         "| Modèle | lignes | médiane à step0 / n₀ attendue − 1 | erreur relative max à ρ ≥ 1 | erreur absolue max | erreur au dernier checkpoint |", "|---|---|---|---|---|---|"]
    for m, v in R["modeles"].items():
        L.append(f"| {m} | {v['n_remplissage']} | {fmt(100 * v['ecart_step0'], '+.2f')} % | {fmt(100 * v['rel_max_rho_ge_1'], '.2f')} % | "
                 f"{fmt(v['abs_max'], '.4f')} | {fmt(100 * v['rel_fin'], '+.2f')} % |")
    L += ["", f"Sur {R['resume']['n_checkpoints']} checkpoints : erreur relative au plus {fmt(100 * R['resume']['rel_max_rho_ge_1'], '.2f')} % à ρ ≥ 1, "
          f"erreur absolue au plus {fmt(R['resume']['abs_max'], '.4f')} (aux petits ρ, l'erreur relative grandit : la médiane de 24 à 27 normes initiales "
          f"s'écarte de n₀ de {fmt(100 * R['resume']['ecart_step0_max'], '.2f')} % au plus).", "",
          "## 2. Amplitude implicite au front", "",
          f"a = √((e^{{2s*}} − 1)·σ_init² / (f_front·B·Σηₜ²)) sur {len(A['runs'])} runs (E, F, H, W, L, K, N, S) ; a vaut de {fmt(A['a_min'], '.2f')} à "
          f"{fmt(A['a_max'], '.2f')} pour f·B de {fmt(A['fB_min'], '.1e')} à {fmt(A['fB_max'], '.1e')}. Corrélation de log a et log f·B : "
          f"{fmt(A['correlation_log'], '.2f')}. Droite ajustée sur E et F seuls : pente {fmt(A['pente_EF'], '.3f')} ; résidu absolu médian des autres recettes "
          f"{fmt(A['residu_abs_median_hors_EF'], '.3f')} décade de a (max {fmt(A['residu_abs_max_hors_EF'], '.3f')}).", "",
          "| Recette | runs | a | f·B au front | résidu médian (décade de a) | résidu max |", "|---|---|---|---|---|---|"]
    for rec, v in A["par_recette"].items():
        L.append(f"| {rec} | {v['n']} | {fmt(v['a_min'], '.2f')} – {fmt(v['a_max'], '.2f')} | {fmt(v['fB_min'], '.1e')} – {fmt(v['fB_max'], '.1e')} | "
                 f"{fmt(v['residu_median'], '+.3f')} | {fmt(v['residu_abs_max'], '.3f')} |")
    L += ["", f"L à 1× et E à 2× (f·B {fmt(A['fB_moyen']['L_1'], '.4f')} et {fmt(A['fB_moyen']['E_2'], '.4f')}) : a = {fmt(A['a_moyen']['L_1'], '.2f')} "
          f"et {fmt(A['a_moyen']['E_2'], '.2f')}.", "",
          "## 3. L'exposant du lot, au niveau des budgets", "",
          f"β̂ par budget : " + ", ".join(f"{b}× {fmt(v, '.3f')}" for b, v in Bt["par_budget"].items()) + f". Le plan étant équilibré, β̂ ({fmt(Bt['beta_groupe'], '.3f')}) "
          f"est la moyenne des pentes par budget ({fmt(Bt['moyenne'], '.3f')}). Sur 1× à 4× seulement : {fmt(Bt['moyenne_1_4'], '.3f')}. "
          f"Intervalle à 95 % en prenant le budget pour unité : [{fmt(Bt['ic_budgets_boot'][0], '.2f')} ; {fmt(Bt['ic_budgets_boot'][1], '.2f')}] "
          f"(rééchantillonnage des 4 budgets), [{fmt(Bt['ic_budgets_t'][0], '.2f')} ; {fmt(Bt['ic_budgets_t'][1], '.2f')}] (Student, 3 degrés de liberté). "
          f"Runs connus avant le préenregistrement de l'étape 6 : {Bt['n_runs_connus_avant_preenregistrement']} sur {Bt['n_runs']} ({Bt['runs_connus']}).", "",
          "## 4. S contre Q / 2", "",
          f"Écart des fronts de S à F(log₁₀ Q − log₁₀ 2) : médiane {fmt(S2['mediane'], '.3f')} décade, de {fmt(S2['min'], '.3f')} à {fmt(S2['max'], '.3f')}.", "",
          "## 5. Écarts par budget (hypothèse décisive), et écart entre les deux graines", "",
          "| Recette | hypothèse | budget | écart moyen (décade) | écart entre graines |", "|---|---|---|---|---|"]
    for k, v in PB.items():
        L.append(f"| {v['recette']} | {v['hypothese']} | {v['b']}× | {fmt(v['moyenne'], '+.3f')} | {fmt(v['ecart_graines'], '.3f')} |")
    L += ["", "## 6. Le lot par les occurrences par pas", "",
          "Prédictions sans paramètre, par la loi figée F : tokens par pas × Σηₜ², x_f = F(log₁₀ Q) ; occurrences par pas, "
          "x_f = F(log₁₀ Q + log₁₀(4 096/B)) + log₁₀(4 096/B). Écarts moyens par recette et budget (décade) :", "",
          "| Recette | budget | tokens par pas × Σηₜ² | occurrences par pas |", "|---|---|---|---|"]
    for k in LO["tokens"]["par_recette_budget"]:
        r, b = k.split("_")
        L.append(f"| {r} | {b}× | {fmt(LO['tokens']['par_recette_budget'][k], '+.3f')} | {fmt(LO['occurrences']['par_recette_budget'][k], '+.3f')} |")
    L += ["", f"Sur les {len(LO['runs'])} runs de K et L : écart absolu médian {fmt(LO['tokens']['mediane'], '.3f')} (max {fmt(LO['tokens']['max'], '.3f')}, "
          f"moyenne quadratique {fmt(LO['tokens']['rmse'], '.3f')}) pour tokens par pas × Σηₜ², {fmt(LO['occurrences']['mediane'], '.3f')} "
          f"(max {fmt(LO['occurrences']['max'], '.3f')}, moyenne quadratique {fmt(LO['occurrences']['rmse'], '.3f')}) pour les occurrences par pas."]
    (RACINE / "rapports/complements.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"remplissage": R["resume"], "amplitude": {k: A[k] for k in ("pente_EF", "correlation_log", "residu_abs_median_hors_EF", "residu_abs_max_hors_EF", "a_min", "a_max")},
                      "a_L1_E2": [A["a_moyen"]["L_1"], A["a_moyen"]["E_2"]], "beta": {k: Bt[k] for k in ("moyenne_1_4", "ic_budgets_boot", "ic_budgets_t")},
                      "S_Q2": {k: S2[k] for k in ("mediane", "min", "max")}}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
