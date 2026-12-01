"""Le mécanisme du front : une impulsion d'Adam par pas de présence (analyse exploratoire, après tous les résultats ;
deviations.md, E61).

Usage : uv run python scripts/analyser_adam.py [--graines 5] [--coordonnees 20000] [--impulsions 600]
Lit : runs/{E,F,H,W,L,K,N,S}_*/ (lignes_replie.npz, normes_init.npy, expositions.npz, taux.npy, config.json),
      frequences/, configs/front_etape4.json, configs/etape6_fige.json, rapports/etape-6-valeurs.json.
Écrit : rapports/adam-valeurs.json, rapports/adam.md.

Rien ici n'était préenregistré, et rien ne fixe une issue. Le modèle n'a aucun paramètre ajusté : β₁, β₂, σ_init, la
courbe de taux et la largeur viennent de la recette de chaque run, les pas de présence de chaque ligne du journal
d'expositions de l'entraînement (`expositions.npz`, `pas_presents`).

Modèle. Une ligne d'embedding d'entrée non liée ne reçoit un gradient qu'aux pas où son token est dans le lot ; les
occurrences d'un même pas s'additionnent en un seul gradient. Après un gradient isolé (moments nuls avant, ε négligeable),
la direction d'Adam vaut (1 − β₁)/√(1 − β₂) par coordonnée, en unités de η, quelle que soit la taille du gradient, puis
décroît d'un facteur r = β₁/√β₂ à chaque pas sans gradient : une impulsion totale A = (1 − β₁)/(√(1 − β₂)·(1 − r)).
Des impulsions de directions indépendantes s'ajoutent en carré ; quand deux pas de présence sont plus proches que la
mémoire d'Adam, la seconde est réduite : le déplacement carré moyen par pas de présence vaut A²·g(p)·η², g simulé pour des
pas de présence de Bernoulli(p) et des gradients gaussiens indépendants (simulation exacte événement par événement,
ε = 0, sans correction de biais). Prédiction : e^{2s} − 1 = A²·g(p)·Σ_{t présent} ηₜ² / σ_init², s mesuré contre la
norme initiale enregistrée de la ligne (et non contre n̂₀, estimé sur les seuls poids).

1. Impulsion par pas de présence : pour les lignes présentes à 1 ≤ h ≤ max(3, 0,002·T) pas (recouvrement négligeable),
   pente par l'origine de e^{2s} − 1 contre h, rapportée à A²·⟨η²⟩/σ_init².
2. Fronts prédits : pour chaque ligne, norme simulée à partir de sa norme initiale et de h (instants de présence tirés
   uniformément pour h ≤ 200, bruit de marche aléatoire en dimension d), multipliée par le rapport moyen final/initial des
   lignes jamais vues ; front calculé comme le front mesuré (lignes centrées et repliées, n̂₀, classes de la référence,
   s* = 0,25). Médiane sur `--graines` tirages.
3. β : estimateur de l'étape 6 (loi figée, une constante par budget) appliqué aux fronts prédits ; pentes par budget.
4. Pente du front contre log₁₀ D sur E, F, H et W, mesurée et prédite.
5. Ablations : sans recouvrement (g = 1) ; occurrences au lieu de pas de présence.
6. Contrôle de la référence : β mesuré avec une référence de fréquences quatre fois plus petite (étape 3, `ref_q4`).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import yaml

import etape3_commun as C
import etape4_commun as C4
import etape6_commun as C6

RACINE = C.RACINE
ST = "0.25"
RECETTES = ("E", "F", "H", "W", "L", "K", "N", "S")
GRAINE = 20261201


def lire(rel):
    return json.loads((RACINE / rel).read_text())


def constante_A(b1: float, b2: float) -> float:
    return (1 - b1) / math.sqrt(1 - b2) / (1 - b1 / math.sqrt(b2))


def facteur_g(p: float, b1: float, b2: float, n_coord: int, n_imp: int, graine: int) -> float:
    """Déplacement carré moyen par pas de présence, en unités de A²η² : présence Bernoulli(p), gradients N(0, 1)."""
    rng = np.random.default_rng([graine, int(round(-1000 * math.log10(p)))])
    r = b1 / math.sqrt(b2)
    m, v, x, u = (np.zeros(n_coord) for _ in range(4))
    for k in range(n_imp):
        G = rng.geometric(p, n_coord) if p < 1 else np.ones(n_coord, int)
        if k:
            x += u * (1 - r ** G) / (1 - r)
            m *= b1 ** (G - 1)       # G − 1 pas sans gradient ; le pas touché applique le dernier facteur β
            v *= b2 ** (G - 1)
        gr = rng.standard_normal(n_coord)
        m = b1 * m + (1 - b1) * gr
        v = b2 * v + (1 - b2) * gr * gr
        u = m / np.sqrt(v)
    x += u / (1 - r)
    return float((x ** 2).mean() / n_imp / constante_A(b1, b2) ** 2)


def charger_runs() -> dict:
    runs = {}
    for d in sorted((RACINE / "runs").iterdir()):
        rec = d.name.split("_")[0]
        if rec not in RECETTES or not (d / "lignes_replie.npz").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())["cfg"]
        ex = np.load(d / "expositions.npz")
        runs[d.name] = {"recette": rec, "b": int(d.name.split("_b")[1][:2]), "cfg": cfg,
                        "ne": np.load(d / "lignes_replie.npz")["normes_emb"], "ni": np.load(d / "normes_init.npy"),
                        "h": ex["pas_presents"].astype(np.int64), "occ": ex["entree"].astype(np.int64),
                        "t": np.load(d / "taux.npy")}
    return runs


def base_jamais_vues(R) -> float:
    jv = R["h"] == 0
    return float(np.mean((R["ne"] / R["ni"])[jv])) if jv.sum() > 20 else 1.0


def impulsion(R, A: float) -> dict:
    T = len(R["t"])
    y = (R["ne"] / R["ni"] / base_jamais_vues(R)) ** 2 - 1
    hmax = max(3, int(0.002 * T))
    h = R["h"].astype(float)
    sel = (h >= 1) & (h <= hmax)
    c = float((y[sel] * h[sel]).sum() / (h[sel] ** 2).sum())
    c_pred = A ** 2 * float((R["t"] ** 2).mean()) / R["cfg"]["modele"]["sigma_init"] ** 2
    o = R["occ"].astype(float)
    c_occ = float((y[sel] * o[sel]).sum() / (o[sel] ** 2).sum())
    jv = R["h"] == 0
    biais = C.etat(R["ne"])[1] / float(np.median(R["ne"][jv])) - 1 if jv.sum() > 20 else None
    return {"hmax": hmax, "n_lignes": int(sel.sum()), "pente": c, "pente_predite": c_pred, "rapport": c / c_pred,
            "rapport_par_occurrence": c_occ / c_pred, "biais_n0_jamais_vues": biais,
            "occurrences_par_pas_present": float(R["occ"][sel].sum() / R["h"][sel].sum())}


def normes_predites(R, A: float, gtab, graine: int, variante: str = "complet") -> np.ndarray:
    rng = np.random.default_rng([graine, int.from_bytes(R["nom"].encode()[:8], "little") % 2 ** 31])
    h = R["occ"] if variante == "occurrences" else R["h"]
    t2 = R["t"] ** 2
    T = len(t2)
    S2 = np.where(h > 0, h * t2.mean(), 0.0)
    for i in np.where((h > 0) & (h <= 200))[0]:
        S2[i] = t2[rng.integers(0, T, h[i])].sum()
    lp, lg = gtab
    g = 1.0 if variante == "sans_recouvrement" else 10 ** np.interp(np.log10(np.clip(h / T, 1e-5, 1)), lp, lg)
    y = A ** 2 * S2 * g / R["cfg"]["modele"]["sigma_init"] ** 2
    d = R["cfg"]["modele"]["d"]
    z = rng.standard_normal(len(y)) / math.sqrt(d)
    chi = rng.chisquare(d, len(y)) / d
    return R["ni"] * np.sqrt(np.maximum(1 + 2 * np.sqrt(y) * z + y * chi, 1e-12)) * base_jamais_vues(R)


def beta(fronts: dict, runs: dict, loi, plan) -> dict:
    y, lb, bb = [], [], []
    for x in plan["runs"]:
        if not math.isfinite(fronts.get(x["nom"], math.nan)):
            return {"beta": None, "par_budget": None}
        y.append(C4.inverser(loi, fronts[x["nom"]]) - math.log10(float((runs[x["nom"]]["t"] ** 2).sum())))
        lb.append(math.log10(x["lot_tokens"]))
        bb.append(x["b"])
    y, lb, bb = map(np.array, (y, lb, bb))
    pb = {}
    for b in plan["budgets"]:
        m = bb == b
        xc = lb[m] - lb[m].mean()
        pb[str(b)] = float((xc * (y[m] - y[m].mean())).sum() / (xc * xc).sum())
    return {"beta": float(C6.beta_effets_fixes(y, lb, bb)), "par_budget": pb}


def ecarts(pred: dict, mes: dict, runs: dict) -> dict:
    ok = [n for n in runs if math.isfinite(pred[n]) and math.isfinite(mes[n])]
    e = np.array([pred[n] - mes[n] for n in ok])
    par = {}
    for rec in RECETTES:
        v = [pred[n] - mes[n] for n in ok if runs[n]["recette"] == rec]
        if v:
            par[rec] = {"n": len(v), "mediane": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}
    return {"n": len(ok), "n_runs": len(runs), "mediane": float(np.median(e)), "abs_mediane": float(np.median(np.abs(e))),
            "abs_max": float(np.abs(e).max()), "sans_front_predit": sorted(n for n in runs if not math.isfinite(pred[n])),
            "par_recette": par}


def courbe_g_mesuree(runs: dict, A: float) -> list:
    """Par run et par classe de p (0,25 décade, 30 lignes au moins) : (e^{2s} − 1) moyen / (A²·h moyen·⟨η²⟩/σ²)."""
    out = []
    for nom, R in runs.items():
        T = len(R["t"])
        y = (R["ne"] / R["ni"] / base_jamais_vues(R)) ** 2 - 1
        h = R["h"].astype(float)
        p = h / T
        k = A ** 2 * float((R["t"] ** 2).mean()) / R["cfg"]["modele"]["sigma_init"] ** 2
        with np.errstate(divide="ignore"):
            lp = np.log10(p)
        for lo in np.arange(-4.0, 0.0, 0.25):
            sel = (lp >= lo) & (lp < lo + 0.25) & (h >= 3)
            if sel.sum() >= 30:
                out.append({"nom": nom, "recette": R["recette"], "p": float(p[sel].mean()),
                            "g": float(y[sel].mean() / (k * h[sel].mean()))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graines", type=int, default=5)
    ap.add_argument("--coordonnees", type=int, default=20000)
    ap.add_argument("--impulsions", type=int, default=600)
    a = ap.parse_args()
    t0 = time.time()
    runs = charger_runs()
    for nom, R in runs.items():
        R["nom"] = nom
    opt = {(R["cfg"]["optim"]["beta1"], R["cfg"]["optim"]["beta2"], R["cfg"]["optim"]["eps"]) for R in runs.values()}
    assert len(opt) == 1, opt
    b1, b2, eps = opt.pop()
    A = constante_A(b1, b2)
    P = np.logspace(-5, 0, 26)
    G = [facteur_g(float(p), b1, b2, a.coordonnees, a.impulsions, GRAINE) for p in P]
    gtab = (np.log10(P), np.log10(G))
    cor = C.Corpus()
    f_ref, f_q4 = cor.f["ref"], cor.f["ref_q4"]
    loi = lire("configs/front_etape4.json")["lois"][ST]
    plan = lire("configs/etape6_fige.json")["beta"]
    mes = {n: C4.fronts(R["ne"], f_ref)[ST] for n, R in runs.items()}
    mes_q4 = {n: C4.fronts(R["ne"], f_q4)[ST] for n, R in runs.items()}

    imp = {n: impulsion(R, A) for n, R in runs.items()}
    rap = np.array([v["rapport"] for v in imp.values()])

    def fronts_predits(variante, graines):
        tir = {n: [C4.fronts(normes_predites(R, A, gtab, g, variante), f_ref)[ST] for g in graines] for n, R in runs.items()}
        med = {n: (float(np.median([x for x in v if math.isfinite(x)])) if sum(map(math.isfinite, v)) > len(v) / 2 else math.nan)
               for n, v in tir.items()}
        return med, tir

    graines = list(range(1, a.graines + 1))
    pred, tir = fronts_predits("complet", graines)
    betas_tirages = [beta({n: tir[n][i] for n in runs}, runs, loi, plan) for i in range(len(graines))]
    pentes = {}
    for rec in ("E", "F", "H", "W"):
        nn = [n for n in runs if runs[n]["recette"] == rec and math.isfinite(mes[n]) and math.isfinite(pred[n])]
        lD = np.log10([runs[n]["b"] for n in nn])
        pentes[rec] = {"n": len(nn), "mesuree": float(np.polyfit(lD, [mes[n] for n in nn], 1)[0]),
                       "predite": float(np.polyfit(lD, [pred[n] for n in nn], 1)[0])}
    abl, pv_all = {}, {}
    for variante in ("sans_recouvrement", "occurrences"):
        pv, _ = fronts_predits(variante, graines)
        pv_all[variante] = pv
        abl[variante] = {"ecarts": ecarts(pv, mes, runs), "beta": beta(pv, runs, loi, plan)}
    communs = [n for n in runs if all(math.isfinite(x) for x in (mes[n], pred[n], pv_all["occurrences"][n]))]

    def resume_ecarts(pv):
        e = np.array([pv[n] - mes[n] for n in communs])
        return {"mediane": float(np.median(e)), "abs_mediane": float(np.median(np.abs(e))), "abs_max": float(np.abs(e).max())}
    abl["comparaison_memes_runs"] = {"n": len(communs), "presence": resume_ecarts(pred), "occurrences": resume_ecarts(pv_all["occurrences"])}

    V = {"date": time.strftime("%Y-%m-%d"), "beta1": b1, "beta2": b2, "eps": eps, "A": A,
         "g": {"p": P.tolist(), "g": G, "coordonnees": a.coordonnees, "impulsions": a.impulsions},
         "g_1": G[-1], "pas_par_coordonnee_presence_continue": math.sqrt(A ** 2 * G[-1]),
         "impulsion": {"runs": imp, "n_runs": len(imp), "mediane": float(np.median(rap)), "q10": float(np.quantile(rap, 0.1)),
                       "q90": float(np.quantile(rap, 0.9)), "min": float(rap.min()), "max": float(rap.max()),
                       "par_recette": {rec: float(np.median([v["rapport"] for n, v in imp.items() if runs[n]["recette"] == rec]))
                                       for rec in RECETTES},
                       "rapport_par_occurrence_mediane": float(np.median([v["rapport_par_occurrence"] for v in imp.values()])),
                       "par_budget": {str(b): float(np.median([v["rapport"] for n, v in imp.items() if runs[n]["b"] == b]))
                                      for b in sorted({R["b"] for R in runs.values()})},
                       "occurrences_par_pas_present_mediane": float(np.median([v["occurrences_par_pas_present"] for v in imp.values()])),
                       "biais_n0_min": min(v["biais_n0_jamais_vues"] for v in imp.values() if v["biais_n0_jamais_vues"] is not None),
                       "biais_n0_max": max(v["biais_n0_jamais_vues"] for v in imp.values() if v["biais_n0_jamais_vues"] is not None)},
         "fronts": {"mesures": mes, "predits": pred, "graines": graines, "ecarts": ecarts(pred, mes, runs)},
         "beta_mesure": beta(mes, runs, loi, plan), "beta_predit": beta(pred, runs, loi, plan),
         "beta_predit_tirages": betas_tirages,
         "beta_predit_min": min(b["beta"] for b in betas_tirages), "beta_predit_max": max(b["beta"] for b in betas_tirages),
         "pentes_front_D": pentes, "pentes_ecart_max_EHW": max(abs(pentes[k]["predite"] - pentes[k]["mesuree"]) for k in ("E", "H", "W")), "ablations": abl,
         "reference_quart": {"beta": beta(mes_q4, runs, loi, plan)},
         "courbe_g_mesuree": courbe_g_mesuree(runs, A), "duree_s": time.time() - t0}
    cg = V["courbe_g_mesuree"]
    for c in cg:
        c["rapport_sim"] = c["g"] / 10 ** float(np.interp(math.log10(c["p"]), gtab[0], gtab[1]))
    V["courbe_g_rapport"] = {
        "p_sous_1_pc": float(np.median([c["rapport_sim"] for c in cg if c["p"] < 0.01])),
        "p_des_30_pc": float(np.median([c["rapport_sim"] for c in cg if c["p"] >= 0.3])),
        "p_des_30_pc_max": float(max(c["rapport_sim"] for c in cg if c["p"] >= 0.3))}
    bq, bm = V["reference_quart"]["beta"], V["beta_mesure"]
    V["reference_quart"]["ecart_par_budget_max"] = max(abs(bq["par_budget"][k] - bm["par_budget"][k]) for k in bm["par_budget"])
    (RACINE / "rapports/adam-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    rapport(V)
    print(f"A = {A:.3f} ; impulsion : rapport médian {V['impulsion']['mediane']:.3f} ; fronts : écart médian "
          f"{V['fronts']['ecarts']['mediane']:+.3f}, max {V['fronts']['ecarts']['abs_max']:.3f} ; β prédit "
          f"{V['beta_predit']['beta']:.3f} contre {bm['beta']:.3f} ({V['duree_s']:.0f} s)")


def rapport(V):
    f = lambda x, n=3: f"{x:.{n}f}".replace(".", ",")
    e, bm, bp = V["fronts"]["ecarts"], V["beta_mesure"], V["beta_predit"]
    L = ["# Le mécanisme du front : une impulsion d'Adam par pas de présence (exploratoire)", "",
         f"Généré par `scripts/analyser_adam.py` le {V['date']}. Analyse écrite après tous les résultats, sans paramètre "
         "ajusté (deviations.md, E61). Aucune issue n'en dépend.", "",
         "## Modèle", "",
         f"Une ligne d'embedding d'entrée reçoit un gradient aux seuls pas où son token est dans le lot. Après un gradient "
         f"isolé, Adam déplace chaque coordonnée de A·η, A = (1 − β₁)/(√(1 − β₂)·(1 − β₁/√β₂)) = {f(V['A'])} pour "
         f"β = ({V['beta1']}, {V['beta2']}), quelle que soit la taille du gradient. Les impulsions se somment en carré ; "
         f"des pas de présence rapprochés se recouvrent, d'un facteur g(p) simulé (g = {f(V['g']['g'][0])} à p = 10⁻⁵, "
         f"{f(np.interp(-2, np.log10(V['g']['p']), V['g']['g']))} à p = 10⁻², {f(V['g_1'])} à p = 1, soit "
         f"{f(V['pas_par_coordonnee_presence_continue'], 2)} η par coordonnée et par pas pour une présence à chaque pas).", "",
         "## Résultats", "",
         f"1. **Impulsion par pas de présence** ({V['impulsion']['n_runs']} runs, lignes présentes à peu de pas) : "
         f"rapport mesuré / prédit {f(V['impulsion']['mediane'])} en médiane (déciles {f(V['impulsion']['q10'])} à "
         f"{f(V['impulsion']['q90'])} ; extrêmes {f(V['impulsion']['min'])} à {f(V['impulsion']['max'])}). Par recette : "
         + ", ".join(f"{k} {f(v)}" for k, v in V["impulsion"]["par_recette"].items()) +
         ". Par budget : " + ", ".join(f"{k}× {f(v)}" for k, v in V["impulsion"]["par_budget"].items()) +
         f" (les lignes retenues vont jusqu'à 0,002·T pas de présence, donc à plus de pas aux grands budgets). Compté par "
         f"occurrence, le même rapport vaut {f(V['impulsion']['rapport_par_occurrence_mediane'])} en médiane. Occurrences par pas de présence : {f(V['impulsion']['occurrences_par_pas_present_mediane'], 2)} en médiane. "
         f"n̂₀ (estimé sur les poids) dépasse la norme médiane des lignes jamais vues de {f(100 * V['impulsion']['biais_n0_min'], 1)} "
         f"à {f(100 * V['impulsion']['biais_n0_max'], 1)} % selon les runs : la croissance est donc mesurée contre la norme "
         "initiale enregistrée de chaque ligne.",
         f"2. **Fronts prédits** ({e['n']} runs sur {e['n_runs']}) : écart prédit − mesuré {f(e['mediane'])} décade en "
         f"médiane, {f(e['abs_max'])} au plus. Sans front prédit (la médiane prédite n'atteint pas s*) : "
         f"{', '.join(e['sans_front_predit']) or 'aucun'}. Par recette (médiane) : "
         + ", ".join(f"{k} {f(v['mediane'])}" for k, v in e["par_recette"].items()) + ".",
         f"3. **β** : prédit {f(bp['beta'])} (tirages {f(V['beta_predit_min'])} à {f(V['beta_predit_max'])}), mesuré "
         f"{f(bm['beta'])}. Par budget, prédit / mesuré : "
         + ", ".join(f"{k}× {f(bp['par_budget'][k])} / {f(bm['par_budget'][k])}" for k in bm["par_budget"]) + ".",
         "4. **Pente du front contre log₁₀ D**, mesurée / prédite : "
         + ", ".join(f"{k} {f(v['mesuree'])} / {f(v['predite'])}" for k, v in V["pentes_front_D"].items()) + ".",
         "5. **Ablations** : sans recouvrement, β = " + f(V["ablations"]["sans_recouvrement"]["beta"]["beta"]) + " (par budget "
         + ", ".join(f"{k}× {f(v)}" for k, v in V["ablations"]["sans_recouvrement"]["beta"]["par_budget"].items())
         + f"), écart de front au plus {f(V['ablations']['sans_recouvrement']['ecarts']['abs_max'])} ; en occurrences au lieu "
         f"de pas de présence, β = {f(V['ablations']['occurrences']['beta']['beta'])}, écart médian "
         f"{f(V['ablations']['occurrences']['ecarts']['mediane'])}, au plus {f(V['ablations']['occurrences']['ecarts']['abs_max'])}. "
         f"Sur les {V['ablations']['comparaison_memes_runs']['n']} mêmes runs, écart médian (valeur absolue médiane, maximum) : "
         f"pas de présence {f(V['ablations']['comparaison_memes_runs']['presence']['mediane'])} "
         f"({f(V['ablations']['comparaison_memes_runs']['presence']['abs_mediane'])}, {f(V['ablations']['comparaison_memes_runs']['presence']['abs_max'])}), "
         f"occurrences {f(V['ablations']['comparaison_memes_runs']['occurrences']['mediane'])} "
         f"({f(V['ablations']['comparaison_memes_runs']['occurrences']['abs_mediane'])}, {f(V['ablations']['comparaison_memes_runs']['occurrences']['abs_max'])}).",
         f"   Courbe g mesurée / simulée (classes de p de tous les runs) : {f(V['courbe_g_rapport']['p_sous_1_pc'], 2)} en médiane "
         f"pour p < 0,01, {f(V['courbe_g_rapport']['p_des_30_pc'], 2)} pour p ≥ 0,3 (au plus {f(V['courbe_g_rapport']['p_des_30_pc_max'], 2)}).",
         f"6. **Référence au quart** : β mesuré {f(V['reference_quart']['beta']['beta'])} ; par budget, écart à la référence "
         f"entière d'au plus {f(V['reference_quart']['ecart_par_budget_max'])}.", "",
         "## Lecture", "",
         "Ligne par ligne, la croissance d'une ligne rare est celle d'une marche aléatoire dont le pas est l'impulsion "
         "d'Adam, comptée par pas de présence (rapport proche de 1) plutôt que par occurrence (rapport nettement sous 1). "
         "Le recouvrement des impulsions, sensible pour les tokens présents tous les quelques dizaines de pas, réduit la "
         "croissance là où se trouvent les fronts des petits budgets : c'est lui qui fait β < 1 aux petits budgets, puisque "
         "sans lui la prédiction donne β ≈ 1 partout ; l'unité de comptage ne change pas β. Le rapport ligne par ligne monte "
         "avec le budget, à mesure que les lignes retenues comptent plus de pas de présence, et le modèle place les fronts "
         "derrière les fronts mesurés : une petite composante cohérente du gradient, absente d'une marche aléatoire, ferait "
         "les deux. Compter les occurrences gonfle la prédiction d'un facteur proche du groupement des occurrences, ce qui "
         "compense en partie ce retard : sur les fronts, les occurrences font mieux en médiane, alors que la croissance "
         "ligne par ligne désigne les pas de présence.", ""]
    (RACINE / "rapports/adam.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
