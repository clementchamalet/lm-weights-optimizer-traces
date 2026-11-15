"""Analyse de l'étape 0, selon preenregistrement.md (sections 5 à 7).

Usage : uv run python scripts/analyser_etape0.py [--plan configs/plan_etape0.yaml]
Entrées : runs/<nom>/{resultat.json, stats.json, lignes.npz, expositions.npz, normes_init.npy, taux.npy},
          frequences/comptes_{ref,eval}.npy
Sorties : rapports/etape-0-valeurs.json   toutes les valeurs nommées
          rapports/etape-0-tableaux.md    tableaux complets
          rapports/figures/*.png
          rapports/etape-0.md             rapports/etape-0.gabarit.md avec les {{valeurs}} remplacées
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from odometre import stats

RACINE = Path(__file__).resolve().parent.parent
RAPPORTS, FIG = RACINE / "rapports", RACINE / "rapports" / "figures"

SEUIL_DPRIME = 3.0
SEUIL_ERREUR = 0.5
SEUIL_CHAINE = 1e-3
ENCRE, ENCRE2, DISCRET, FOND = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
RAMPE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]          # budgets, clair -> foncé
CATEG = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NOMS_TYPES = {"q": "Q", "k": "K", "v": "V", "attn_proj": "proj. attention", "mlp_fc": "MLP 1", "mlp_proj": "MLP 2",
              "emb": "embeddings d'entrée", "pos": "positions", "sortie": "matrice de sortie"}
NOMS_STATS = {"frobenius": "norme de Frobenius", "spectrale": "norme spectrale", "rang_stable": "rang stable",
              "rang_effectif": "rang effectif", "alpha_hill": "α de Hill", "alpha_ks": "α par KS",
              "kurtosis": "kurtosis en excès"}

plt.rcParams.update({
    "figure.facecolor": FOND, "axes.facecolor": FOND, "savefig.facecolor": FOND, "font.size": 9,
    "axes.edgecolor": DISCRET, "axes.labelcolor": ENCRE2, "xtick.color": DISCRET, "ytick.color": DISCRET,
    "xtick.labelcolor": ENCRE2, "ytick.labelcolor": ENCRE2, "text.color": ENCRE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False, "figure.dpi": 150,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


# --- chargement --------------------------------------------------------------

def charger(racine: Path, nom: str) -> dict | None:
    d = racine / nom
    if not (d / "resultat.json").exists() or not (d / "stats.json").exists():
        return None
    return {
        "nom": nom, "res": json.loads((d / "resultat.json").read_text()),
        "stats": json.loads((d / "stats.json").read_text()),
        "normes": np.load(d / "lignes.npz")["normes_emb"], "normes_sortie": np.load(d / "lignes.npz")["normes_sortie"],
        "expo": dict(np.load(d / "expositions.npz")), "init": np.load(d / "normes_init.npy"),
        "taux": np.load(d / "taux.npy"), "eval": np.load(d / "eval.npy"),
    }


def mesures_embeddings(r: dict, c_ref: np.ndarray, f_ref: np.ndarray, sigma: float, d: int) -> dict:
    n, entree, D = r["normes"], r["expo"]["entree"], r["res"]["tokens_D"]
    jamais = entree == 0
    attendu = math.exp(r["res"]["log_produit"])
    rapport = n[jamais] / r["init"][jamais]
    p_exact, p_ref, p_poids = stats.plancher_population(n, entree), stats.plancher_population(n, c_ref), stats.plancher_poids(n)
    au = stats.au_plancher(n, p_poids)
    front_exact = stats.front_maturation(n, entree, p_exact)
    front_ref = stats.front_maturation(n, f_ref, p_ref)
    d_compt = stats.D_par_comptage(int(au.sum()), f_ref)
    return {
        "chaine_ecart_median": float(np.median(rapport) / attendu - 1),
        "chaine_ecart_max": float(np.max(np.abs(rapport / attendu - 1))),
        "jamais_vus": int(jamais.sum()), "jamais_vus_absents_ref": int((jamais & (c_ref == 0)).sum()),
        "absents_ref": int((c_ref == 0).sum()), "absents_ref_mais_vus": int(((c_ref == 0) & ~jamais).sum()),
        "plancher_exact": p_exact, "plancher_ref": p_ref, "plancher_poids": p_poids,
        "rho_exact": stats.rho_estime(p_exact, sigma, d), "rho_ref": stats.rho_estime(p_ref, sigma, d),
        "rho_poids": stats.rho_estime(p_poids, sigma, d),
        "n_plancher": int(au.sum()), "fraction_plancher": float(au.mean()),
        "plancher_faux_positifs": int((au & ~jamais).sum()), "plancher_manques": int((~au & jamais).sum()),
        "front_exact": front_exact, "front_ref": front_ref, "front_ref_fois_D": front_ref * D,
        "D_comptage": d_compt, "log2_erreur_D_comptage": math.log2(d_compt / D) if math.isfinite(d_compt) else math.nan,
        "attendus_jamais_vus_ref": stats.tokens_jamais_vus_attendus(f_ref, D),
    }


# --- analyse -----------------------------------------------------------------

def tableau_stat(runs: list[dict], cle, budgets: list[int]) -> dict:
    """Moyenne, écart-type par budget, écart-type groupé, d′ adjacents, verdicts (préenregistrement §5–6)."""
    vals = {b: np.array([cle(r) for r in runs if r["res"]["facteur"] == b], dtype=float) for b in budgets}
    moy = np.array([vals[b].mean() for b in budgets])
    ddl = sum(len(vals[b]) - 1 for b in budgets)
    s = math.sqrt(sum(((vals[b] - vals[b].mean()) ** 2).sum() for b in budgets) / ddl) if ddl > 0 else math.nan
    delta = np.diff(moy)
    dprime = np.abs(delta) / s if s and s > 0 else np.full(len(delta), math.inf)
    monotone = bool(np.all(delta > 0) or np.all(delta < 0))
    separe_paires = [bool(x >= SEUIL_DPRIME) for x in dprime]
    sature = bool(separe_paires[0] and (not separe_paires[-1] or abs(delta[-1]) < 0.25 * abs(delta[0])))
    return {
        "moyennes": moy.tolist(), "ecarts_types": [float(vals[b].std(ddof=1)) if len(vals[b]) > 1 else math.nan for b in budgets],
        "n": [len(vals[b]) for b in budgets], "s_groupe": s, "ddl": ddl, "dprime": dprime.tolist(),
        "monotone": monotone, "separe_paires": separe_paires, "separe": bool(monotone and all(separe_paires)),
        "sature": sature, "rapport_variation_fin_debut": float(abs(delta[-1]) / abs(delta[0])) if delta[0] != 0 else math.nan,
        "bruit_doublements": [float(s / abs(x)) if x != 0 else math.inf for x in delta],
        "valeurs": {b: vals[b].tolist() for b in budgets},
    }


def erreurs_etalonnage(runs: list[dict], cle, budgets: list[int]) -> list[float]:
    """|log2(D̂/D)| de chaque modèle, courbe d'étalonnage (stat -> log2 D) construite sans lui (§5, A5)."""
    out = []
    for r in runs:
        autres = [x for x in runs if x is not r]
        moy = []
        for b in budgets:
            v = [cle(x) for x in autres if x["res"]["facteur"] == b]
            if not v:
                moy = None
                break
            moy.append(np.mean(v))
        if moy is None:
            out.append(math.nan)
            continue
        moy = np.array(moy)
        y = np.log2([budgets_D[b] for b in budgets])
        d = np.diff(moy)
        if not (np.all(d > 0) or np.all(d < 0)):
            out.append(math.nan)
            continue
        if d[0] < 0:
            moy, y = moy[::-1], y[::-1]
        v = cle(r)
        if v <= moy[0]:
            est = y[0] + (v - moy[0]) * (y[1] - y[0]) / (moy[1] - moy[0])
        elif v >= moy[-1]:
            est = y[-1] + (v - moy[-1]) * (y[-1] - y[-2]) / (moy[-1] - moy[-2])
        else:
            est = float(np.interp(v, moy, y))
        out.append(abs(est - math.log2(r["res"]["tokens_D"])))
    return out


budgets_D: dict[int, int] = {}


def maj(s: str) -> str:
    return s if s[0] == "α" else s[0].upper() + s[1:]


NOMS_EMB = {"emb.plancher_poids": "plancher des lignes d'embedding (poids seuls)", "emb.rho_poids": "ρ̂ lu sur le plancher (poids seuls)",
            "emb.fraction_plancher": "fraction des lignes au plancher", "emb.log10_front_ref": "front de maturation (log₁₀ de la fréquence de référence)",
            "emb.log2_D_comptage": "log₂ de D̂ par comptage du plancher"}


def nom_lisible(k: str) -> str:
    if k in NOMS_EMB:
        return NOMS_EMB[k]
    t, s = k.rsplit(".", 1)
    return f"{NOMS_STATS[s]}, {NOMS_TYPES[t]}"


def fmt(x, f=".3g"):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—" if x is None or math.isnan(x) else "∞"
    return format(x, f).replace(".", ",").replace("%", " %")


# --- figures -----------------------------------------------------------------

def axe_rho(ax, rho_par_D):
    """Second axe des abscisses : ρ, proportionnel à D dans cette étape (même variable, autre unité)."""
    sec = ax.secondary_xaxis("top", functions=(lambda D: D * rho_par_D, lambda r: r / rho_par_D))
    sec.set_xscale("log", base=2)
    sec.set_xlabel("ρ = λ·Σηₜ", fontsize=8)
    sec.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, ".2g")))
    sec.tick_params(labelsize=7, colors=DISCRET)
    return sec


def axe_D(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([budgets_D[b] for b in sorted(budgets_D)])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v / 1e6, ".3g") + " M"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("D (tokens d'entraînement)")


def figure_stat(tabs: dict, stat: str, types: tuple, budgets, rho_par_D, chemin: Path, titre: str):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    x = [budgets_D[b] for b in budgets]
    for i, t in enumerate(types):
        tb = tabs[f"{t}.{stat}"]
        ref = tb["moyennes"][0]
        for b_i, b in enumerate(budgets):
            ax.scatter([x[b_i]] * len(tb["valeurs"][b]), np.array(tb["valeurs"][b]) / ref, s=9, color=CATEG[i], alpha=0.45, linewidths=0)
        ax.plot(x, np.array(tb["moyennes"]) / ref, color=CATEG[i], marker="o", label=NOMS_TYPES[t])
    axe_D(ax)
    axe_rho(ax, rho_par_D)
    ax.set_ylabel(f"{NOMS_STATS[stat]}, rapportée au budget 1×")
    ax.set_title(titre, pad=28)
    ax.legend(fontsize=7.5, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


# --- programme ---------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="configs/plan_etape0.yaml")
    ap.add_argument("--sorties", default="etape-0")
    ap.add_argument("--frequences", default="frequences")
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / a.plan).read_text())
    cfg = yaml.safe_load((RACINE / plan["config"]).read_text())
    racine = RACINE / plan["racine"]
    sigma, d = cfg["modele"]["sigma_init"], cfg["modele"]["d"]
    FIG.mkdir(parents=True, exist_ok=True)

    c_ref = np.load(RACINE / a.frequences / "comptes_ref.npy")
    c_eval = np.load(RACINE / a.frequences / "comptes_eval.npy")
    f_ref = c_ref / c_ref.sum()

    tous, manquants = {}, []
    for run in plan["runs"]:
        r = charger(racine, run["nom"])
        if r is None:
            manquants.append(run["nom"])
            continue
        r["role"] = run["role"]
        r["emb"] = mesures_embeddings(r, c_ref, f_ref, sigma, d)
        tous[run["nom"]] = r
    echelle = [r for r in tous.values() if r["role"] == "echelle"]
    budgets = sorted({r["res"]["facteur"] for r in echelle})
    budgets_D.update({b: next(r["res"]["tokens_D"] for r in echelle if r["res"]["facteur"] == b) for b in budgets})
    rho_b = {b: float(np.mean([r["res"]["rho"] for r in echelle if r["res"]["facteur"] == b])) for b in budgets}
    rho_par_D = rho_b[budgets[-1]] / budgets_D[budgets[-1]]
    V: dict = {"date_analyse": None, "runs_analyses": sorted(tous), "runs_manquants": manquants}

    # --- configuration et runs
    V["n_runs_echelle"] = len(echelle)
    V["graines_par_budget"] = {b: sum(1 for r in echelle if r["res"]["facteur"] == b) for b in budgets}
    V["parametres"] = json.loads((racine / echelle[0]["nom"] / "config.json").read_text())["parametres"]
    V["eta_pic"], V["lam"] = echelle[0]["res"]["eta_pic"], echelle[0]["res"]["lam"]
    V["duree_totale_h"] = sum(r["res"]["duree_s"] for r in tous.values()) / 3600
    V["debit_moyen"] = sum(r["res"]["tokens_D"] for r in tous.values()) / sum(r["res"]["duree_s"] for r in tous.values())
    for b in budgets:
        V[f"D_{b}"], V[f"rho_{b}"], V[f"pas_{b}"] = budgets_D[b], rho_b[b], next(r["res"]["pas"] for r in echelle if r["res"]["facteur"] == b)

    # --- statistiques
    cles = {}
    for t in stats.TYPES_COUCHE + stats.UNIQUES:
        for s in stats.STATS:
            cles[f"{t}.{s}"] = (lambda k: (lambda r: r["stats"][k]))(f"{t}.{s}")
    cles_emb = {
        "emb.plancher_poids": lambda r: r["emb"]["plancher_poids"],
        "emb.rho_poids": lambda r: r["emb"]["rho_poids"],
        "emb.fraction_plancher": lambda r: r["emb"]["fraction_plancher"],
        "emb.log10_front_ref": lambda r: math.log10(r["emb"]["front_ref"]) if r["emb"]["front_ref"] > 0 else math.nan,
        "emb.log2_D_comptage": lambda r: math.log2(r["emb"]["D_comptage"]) if math.isfinite(r["emb"]["D_comptage"]) else math.nan,
    }
    cles.update(cles_emb)
    tabs = {k: tableau_stat(echelle, f, budgets) for k, f in cles.items()}
    tab_perte = tableau_stat(echelle, lambda r: r["res"]["perte_eval"], budgets)
    for k, tb in tabs.items():
        tb["erreurs"] = erreurs_etalonnage(echelle, cles[k], budgets) if tb["monotone"] else []
        e = [x for x in tb["erreurs"] if math.isfinite(x)]
        tb["erreur_mediane"] = float(np.median(e)) if e else math.nan
        tb["erreur_max"] = float(np.max(e)) if e else math.nan
    e_perte = erreurs_etalonnage(echelle, lambda r: r["res"]["perte_eval"], budgets)
    V["perte"] = {"moyennes": tab_perte["moyennes"], "ecarts_types": tab_perte["ecarts_types"], "s_groupe": tab_perte["s_groupe"],
                  "dprime": tab_perte["dprime"], "erreur_mediane": float(np.nanmedian(e_perte)), "erreur_max": float(np.nanmax(e_perte)),
                  "gains_par_doublement": (-np.diff(tab_perte["moyennes"])).tolist()}
    for i, b in enumerate(budgets):
        V[f"perte_{b}"], V[f"perte_sd_{b}"] = tab_perte["moyennes"][i], tab_perte["ecarts_types"][i]

    primaires = [k for k in tabs if not k.startswith("emb.") or k.split(".")[1] in stats.STATS]
    separent = sorted([k for k in tabs if tabs[k]["separe"]], key=lambda k: tabs[k]["erreur_mediane"])
    V["n_stats"] = len(tabs)
    V["n_separent"] = len(separent)
    V["n_separent_invariantes"] = sum(1 for k in separent if k.split(".")[-1] in stats.INVARIANTES_ECHELLE)
    V["n_separent_bas_rho"] = sum(1 for k in tabs if tabs[k]["separe_paires"][0] and tabs[k]["separe_paires"][1])
    V["n_aucune_paire"] = sum(1 for k in tabs if not any(tabs[k]["separe_paires"]))
    V["n_saturent"] = sum(1 for k in tabs if tabs[k]["sature"])
    V["saturent"] = sorted(k for k in tabs if tabs[k]["sature"])
    V["separent"] = separent
    bons = [k for k in separent if tabs[k]["erreur_mediane"] <= SEUIL_ERREUR]
    V["n_separent_et_precises"] = len(bons)
    if separent:
        m = separent[0]
        V["meilleure"] = {"cle": m, "erreur_mediane": tabs[m]["erreur_mediane"], "erreur_max": tabs[m]["erreur_max"],
                          "dprime_min": min(tabs[m]["dprime"])}
    inv = [k for k in separent if k.split(".")[-1] in stats.INVARIANTES_ECHELLE]
    if inv:
        V["meilleure_invariante"] = {"cle": inv[0], "erreur_mediane": tabs[inv[0]]["erreur_mediane"],
                                     "erreur_max": tabs[inv[0]]["erreur_max"], "dprime_min": min(tabs[inv[0]]["dprime"])}
    V["dprime_par_paire_mediane"] = [float(np.median([tabs[k]["dprime"][i] for k in primaires])) for i in range(len(budgets) - 1)]
    V["part_separee_par_paire"] = [float(np.mean([tabs[k]["separe_paires"][i] for k in tabs])) for i in range(len(budgets) - 1)]

    # --- embeddings
    E = {}
    for b in budgets:
        rs = [r for r in echelle if r["res"]["facteur"] == b]
        E[b] = {k: float(np.mean([r["emb"][k] for r in rs])) for k in rs[0]["emb"]}
        E[b].update({k + "_sd": float(np.std([r["emb"][k] for r in rs], ddof=1)) if len(rs) > 1 else math.nan
                     for k in ("rho_exact", "rho_ref", "rho_poids", "front_exact", "front_ref_fois_D", "log2_erreur_D_comptage", "n_plancher", "jamais_vus")})
        E[b]["rho"] = rho_b[b]
    V["emb"] = {str(b): E[b] for b in budgets}
    V["chaine_ecart_median_max"] = max(abs(r["emb"]["chaine_ecart_median"]) for r in tous.values())
    V["chaine_ecart_max"] = max(r["emb"]["chaine_ecart_max"] for r in tous.values())
    for nom_e in ("exact", "ref", "poids"):
        V[f"rho_{nom_e}_erreur_max"] = max(abs(r["emb"][f"rho_{nom_e}"] - r["res"]["rho"]) for r in echelle)
    e_c = [abs(r["emb"]["log2_erreur_D_comptage"]) for r in echelle]
    V["D_comptage_erreur_mediane"], V["D_comptage_erreur_max"] = float(np.nanmedian(e_c)), float(np.nanmax(e_c))
    V["D_comptage_biais_moyen"] = float(np.nanmean([r["emb"]["log2_erreur_D_comptage"] for r in echelle]))

    # --- non-déterminisme (A6)
    doublons = [r for r in tous.values() if r["role"] == "doublon"]
    if doublons:
        dup = doublons[0]
        orig = next(r for r in echelle if r["res"]["graine"] == dup["res"]["graine"] and r["res"]["facteur"] == dup["res"]["facteur"])
        rapports = {k: abs(cles[k](dup) - cles[k](orig)) / tabs[k]["s_groupe"] for k in primaires if tabs[k]["s_groupe"] > 0}
        V["doublon"] = {"nom": dup["nom"], "original": orig["nom"], "ecart_perte": abs(dup["res"]["perte_eval"] - orig["res"]["perte_eval"]),
                        "ecart_sur_s_mediane": float(np.median(list(rapports.values()))), "ecart_sur_s_max": float(np.max(list(rapports.values()))),
                        "stat_max": max(rapports, key=rapports.get), "stat_max_nom": nom_lisible(max(rapports, key=rapports.get)),
                        "n_stats": len(rapports), "n_sup_demi_s": sum(1 for x in rapports.values() if x > 0.5),
                        "expositions_identiques": bool(all(np.array_equal(dup["expo"][k], orig["expo"][k]) for k in dup["expo"]))}
    # --- contrôle à λ faible
    controles = [r for r in tous.values() if r["role"] == "controle"]
    if controles:
        c = controles[0]
        memes = [r for r in echelle if r["res"]["facteur"] == c["res"]["facteur"]]
        V["controle"] = {"nom": c["nom"], "lam": c["res"]["lam"], "rho": c["res"]["rho"], "perte": c["res"]["perte_eval"],
                         "perte_recette": float(np.mean([r["res"]["perte_eval"] for r in memes])),
                         "ecart": float(np.mean([r["res"]["perte_eval"] for r in memes]) - c["res"]["perte_eval"]),
                         "frobenius_emb": c["stats"]["emb.frobenius"], "plancher_poids": c["emb"]["plancher_poids"],
                         "rho_exact": c["emb"]["rho_exact"], "rho_poids": c["emb"]["rho_poids"]}
        jumeau = next((r for r in memes if r["res"]["graine"] == c["res"]["graine"]), None)
        if jumeau is not None:
            diff = jumeau["eval"] - c["eval"]
            V["controle"].update({"jumeau": jumeau["nom"], "perte_jumeau": jumeau["res"]["perte_eval"], "ecart_apparie": float(diff.mean()),
                                  "ecart_apparie_erreur_type": float(diff.std(ddof=1) / math.sqrt(len(diff))),
                                  "ecart_en_doublements": float(diff.mean() / (tab_perte["moyennes"][-2] - tab_perte["moyennes"][-1])),
                                  "frobenius_emb_jumeau": jumeau["stats"]["emb.frobenius"]})

    # --- critères de chaîne cassée (§7)
    p_eval = c_eval / c_eval.sum()
    entropie = float(-(p_eval[p_eval > 0] * np.log(p_eval[p_eval > 0])).sum())
    V["entropie_unigramme_eval"] = entropie
    rho_formule = {r["nom"]: r["res"]["lam"] * r["res"]["eta_pic"] * (r["res"]["pas"] + 2) / 2 for r in tous.values()}
    ecart_perte_min = float(np.min(np.abs(np.diff(tab_perte["moyennes"]))))
    criteres = [
        ("1. lignes jamais vues contre Π(1 − ηλ)", V["chaine_ecart_median_max"] > SEUIL_CHAINE, f"écart médian relatif max {V['chaine_ecart_median_max']:.1e}"),
        ("2. comptes d'entrée = pas × lot × contexte", any(int(r["expo"]["entree"].sum()) != r["res"]["tokens_D"] for r in tous.values()), "vérifié sur tous les runs"),
        ("3. ρ journalisé contre formule", any(abs(r["res"]["rho"] / rho_formule[r["nom"]] - 1) > 1e-9 for r in tous.values()),
         f"écart relatif max {max(abs(r['res']['rho'] / rho_formule[r['nom']] - 1) for r in tous.values()):.1e}"),
        ("4. perte non finie", any((racine / n / "ECHEC").exists() for n in [x["nom"] for x in plan["runs"]]), "aucun fichier ECHEC"),
        ("5. perte à 1× sous l'entropie unigramme", not tab_perte["moyennes"][0] < entropie, f"{tab_perte['moyennes'][0]:.3f} contre {entropie:.3f} nats"),
        ("6. perte strictement décroissante avec le budget", not bool(np.all(np.diff(tab_perte["moyennes"]) < 0)), "moyennes : " + ", ".join(f"{x:.3f}" for x in tab_perte["moyennes"])),
        ("7. bruit de graine de la perte sous le plus petit écart entre budgets", not max(x for x in tab_perte["ecarts_types"] if math.isfinite(x)) < ecart_perte_min,
         f"écart-type max {max(x for x in tab_perte['ecarts_types'] if math.isfinite(x)):.4f}, plus petit écart {ecart_perte_min:.4f} nats"),
    ]
    V["chaine_cassee"] = any(c[1] for c in criteres)
    V["criteres"] = [{"critere": c[0], "casse": bool(c[1]), "detail": c[2]} for c in criteres]

    # --- décision (§6)
    if V["chaine_cassee"]:
        V["decision"] = "CHAÎNE CASSÉE : aucun résultat interprété"
    elif bons:
        V["decision"] = "CONTINUER vers l'étape 1"
    elif V["n_separent_bas_rho"] > 0:
        V["decision"] = "CONTINUER AVEC RÉSERVE vers l'étape 1"
    elif V["n_aucune_paire"] == len(tabs):
        V["decision"] = "BASCULER vers la version « pourquoi c'est impossible »"
    else:
        V["decision"] = "CAS NON PRÉVU par le préenregistrement : voir le rapport"

    # --- figures
    x = [budgets_D[b] for b in budgets]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i, b in enumerate(budgets):
        v = tab_perte["valeurs"][b]
        ax.scatter([x[i]] * len(v), v, s=14, color=CATEG[0], alpha=0.55, linewidths=0)
    ax.plot(x, tab_perte["moyennes"], color=CATEG[0], marker="o")
    if controles:
        ax.scatter([controles[0]["res"]["tokens_D"]], [controles[0]["res"]["perte_eval"]], marker="D", s=30, color=CATEG[1], zorder=3)
        ax.annotate(f"contrôle λ = {fmt(controles[0]['res']['lam'])}", (controles[0]["res"]["tokens_D"], controles[0]["res"]["perte_eval"]),
                    textcoords="offset points", xytext=(-8, -12), ha="right", fontsize=7.5, color=ENCRE2)
    axe_D(ax); axe_rho(ax, rho_par_D)
    ax.set_ylabel("perte d'évaluation (nats/token)")
    ax.set_title("Perte sur le jeu tenu à l'écart", pad=28)
    fig.tight_layout(); fig.savefig(FIG / f"{a.sorties}-perte.png"); plt.close(fig)

    for s in stats.STATS:
        figure_stat(tabs, s, stats.TYPES_COUCHE, budgets, rho_par_D, FIG / f"{a.sorties}-{s}-couches.png", f"{maj(NOMS_STATS[s])}, moyenne sur les couches")
        figure_stat(tabs, s, stats.UNIQUES, budgets, rho_par_D, FIG / f"{a.sorties}-{s}-uniques.png", f"{maj(NOMS_STATS[s])}, matrices uniques")

    # carte des d′
    lignes = [k for k in tabs]
    M = np.array([tabs[k]["dprime"] for k in lignes])
    fig, ax = plt.subplots(figsize=(5.2, 0.17 * len(lignes) + 1.2))
    im = ax.imshow(np.log10(np.clip(M, 0.3, 3000)), aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#cde2fb", "#3987e5", "#0d366b"]),
                   vmin=math.log10(0.3), vmax=math.log10(3000))
    ax.set_yticks(range(len(lignes))); ax.set_yticklabels(lignes, fontsize=5.5)
    ax.set_xticks(range(len(budgets) - 1)); ax.set_xticklabels([f"{budgets[i]}×→{budgets[i + 1]}×" for i in range(len(budgets) - 1)], fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt(M[i, j], ".2g") if M[i, j] < 100 else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=4.8,
                    color="#fcfcfb" if M[i, j] > 30 else ENCRE, fontweight="bold" if M[i, j] >= SEUIL_DPRIME else "normal")
    ax.grid(False); ax.set_title(f"d′ entre budgets adjacents (seuil {SEUIL_DPRIME:g}, en gras)", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_ticks([0, 1, 2, 3]); cb.set_ticklabels(["1", "10", "100", "1000"]); cb.ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(FIG / f"{a.sorties}-dprime.png", dpi=200); plt.close(fig)

    # norme de ligne contre exposition : version exacte et version référence (une graine par budget)
    graine0 = {b: sorted([r for r in echelle if r["res"]["facteur"] == b], key=lambda r: r["res"]["graine"])[0] for b in budgets}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for i, b in enumerate(budgets):
        r = graine0[b]
        cx, med, _ = stats.courbe_mediane(r["normes"], r["expo"]["entree"])
        axes[0].plot(10 ** cx, med, color=RAMPE[i], marker="o", markersize=3)
        axes[0].axhline(r["emb"]["plancher_exact"], color=RAMPE[i], linewidth=0.8, linestyle=(0, (2, 2)))
        cx, med, _ = stats.courbe_mediane(r["normes"], f_ref * r["res"]["tokens_D"])
        axes[1].plot(10 ** cx, med, color=RAMPE[i], marker="o", markersize=3, label=f"{b}×  (ρ = {fmt(rho_b[b], '.2f')})")
        axes[1].axhline(r["emb"]["plancher_ref"], color=RAMPE[i], linewidth=0.8, linestyle=(0, (2, 2)))
    for ax, t, xl in ((axes[0], "Comptes exacts journalisés", "expositions du token en entrée"),
                      (axes[1], "Fréquences du texte de référence", "expositions attendues f_réf · D")):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(t); ax.set_xlabel(xl)
    axes[0].set_ylabel("norme de la ligne d'embedding (médiane par classe)")
    fig.legend(*axes[1].get_legend_handles_labels(), fontsize=7.5, ncol=len(budgets), loc="lower center",
               title="budget (pointillé : plancher des lignes jamais vues)", title_fontsize=7.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(FIG / f"{a.sorties}-lignes.png"); plt.close(fig)

    # plancher contre exp(−ρ)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    rr = np.array([r["res"]["rho"] for r in echelle])
    for j, (k, nom_e, mk) in enumerate((("rho_exact", "exact", "o"), ("rho_ref", "référence", "s"), ("rho_poids", "poids seuls", "^"))):
        ax.scatter(rr, [r["emb"][k] for r in echelle], s=22, marker=mk, color=CATEG[j], alpha=0.75, linewidths=0, label=nom_e)
    lim = [rr.min() * 0.8, rr.max() * 1.2]
    ax.plot(lim, lim, color=DISCRET, linewidth=0.9, linestyle=(0, (4, 3)), label="ρ̂ = ρ", zorder=0)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, ".3g")))
    ax.set_xlabel("ρ journalisé"); ax.set_ylabel("ρ̂ lu sur le plancher des embeddings")
    ax.set_title("ρ estimé par la norme des lignes jamais vues"); ax.legend(fontsize=7.5, title="estimateur du plancher", title_fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / f"{a.sorties}-rho.png"); plt.close(fig)

    # comptage du plancher
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    DD = np.array([r["res"]["tokens_D"] for r in echelle])
    ax.scatter(DD, [r["emb"]["D_comptage"] for r in echelle], s=22, color=CATEG[0], alpha=0.75, linewidths=0)
    ax.plot([DD.min() * 0.8, DD.max() * 1.25], [DD.min() * 0.8, DD.max() * 1.25], color=DISCRET, linewidth=0.9, linestyle=(0, (4, 3)), label="D̂ = D", zorder=0)
    axe_D(ax); ax.set_yscale("log", base=2); ax.set_yticks(x)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v / 1e6, ".3g") + " M")); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("D réel"); ax.set_ylabel("D̂ par comptage des lignes au plancher")
    ax.set_title("Estimation directe de D, sans étalonnage"); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / f"{a.sorties}-comptage.png"); plt.close(fig)

    # --- tableaux
    T = [f"# Étape 0 — tableaux complets\n\nProduit par `uv run python scripts/analyser_etape0.py`. Ne pas modifier à la main.\n"]
    T.append("## Runs\n\n| Run | Rôle | Budget | Graine | Pas | D (tokens) | λ | ρ | Perte d'éval. | ± err. type | Jamais vus | Durée (min) | tok/s |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in tous.values():
        s = r["res"]
        T.append(f"| {s['nom']} | {r['role']} | {s['facteur']}× | {s['graine']} | {s['pas']} | {s['tokens_D']} | {fmt(s['lam'])} | {fmt(s['rho'], '.4f')} | {fmt(s['perte_eval'], '.4f')} | {fmt(s['perte_eval_erreur_type'], '.4f')} | {s['tokens_jamais_vus']} | {fmt(s['duree_s'] / 60, '.1f')} | {fmt(s['tokens_par_s'], '.0f')} |")
    T.append("\n## Contrôle de la chaîne et plancher, par run\n\n| Run | ρ | Écart médian au produit | Écart max | ρ̂ exact | ρ̂ référence | ρ̂ poids | Lignes au plancher | Jamais vus | Faux positifs | Manqués | log₂(D̂/D) comptage |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in tous.values():
        e = r["emb"]
        T.append(f"| {r['nom']} | {fmt(r['res']['rho'], '.4f')} | {e['chaine_ecart_median']:.1e} | {e['chaine_ecart_max']:.1e} | {fmt(e['rho_exact'], '.4f')} | {fmt(e['rho_ref'], '.4f')} | {fmt(e['rho_poids'], '.4f')} | {e['n_plancher']} | {e['jamais_vus']} | {e['plancher_faux_positifs']} | {e['plancher_manques']} | {fmt(e['log2_erreur_D_comptage'], '+.3f')} |")
    T.append("\n## Front de maturation, par run\n\n| Run | Front exact (expositions) | Front référence (fréquence) | Front référence × D |\n|---|---|---|---|")
    for r in tous.values():
        e = r["emb"]
        T.append(f"| {r['nom']} | {fmt(e['front_exact'], '.3g')} | {fmt(e['front_ref'], '.3g')} | {fmt(e['front_ref_fois_D'], '.3g')} |")
    ent = " | ".join(f"{b}×" for b in budgets)
    paires = " | ".join(f"d′ {budgets[i]}→{budgets[i + 1]}" for i in range(len(budgets) - 1))
    T.append(f"\n## Statistiques : moyennes par budget, bruit, séparation\n\ns : écart-type groupé entre graines. Erreur : médiane de |log₂(D̂/D)|, étalonnage sans le modèle testé.\n\n| Statistique | {ent} | s | {paires} | Monotone | Sépare | Sature | Erreur méd. | Erreur max |\n|---|" + "---|" * (len(budgets) + len(budgets) - 1 + 6))
    for k, tb in list(tabs.items()) + [("perte_eval (repère, pas une statistique des poids)", dict(tab_perte, erreur_mediane=V["perte"]["erreur_mediane"], erreur_max=V["perte"]["erreur_max"]))]:
        T.append(f"| {k} | " + " | ".join(fmt(v, ".4g") for v in tb["moyennes"]) + f" | {fmt(tb['s_groupe'], '.2g')} | " + " | ".join(fmt(v, ".3g") for v in tb["dprime"])
                 + f" | {'oui' if tb['monotone'] else 'non'} | {'oui' if tb['separe'] else 'non'} | {'oui' if tb['sature'] else 'non'} | {fmt(tb['erreur_mediane'], '.3f')} | {fmt(tb['erreur_max'], '.3f')} |")
    T.append("\n## Critères de chaîne cassée\n\n| Critère | Cassé | Détail |\n|---|---|---|")
    for c in V["criteres"]:
        T.append(f"| {c['critere']} | {'OUI' if c['casse'] else 'non'} | {c['detail']} |")
    T.append("| 8. tests du dépôt | voir rapport | `uv run pytest` au commit des runs |")
    (RAPPORTS / f"{a.sorties}-tableaux.md").write_text("\n".join(T) + "\n")

    import time as _time
    V["date_analyse"] = _time.strftime("%Y-%m-%d")
    V["commits_des_runs"] = sorted({r["res"]["commit"] for r in tous.values()})
    V["commit_court"] = ", ".join(c[:7] + c[40:] for c in V["commits_des_runs"])
    V["n_runs"] = len(tous)
    for cle_m in ("meilleure", "meilleure_invariante"):
        if cle_m in V:
            V[cle_m]["nom"] = nom_lisible(V[cle_m]["cle"])
    V["graines_min"] = min(V["graines_par_budget"].values())
    V["ddl"] = tabs["emb.frobenius"]["ddl"]
    V["parametres_vocabulaire"] = 2 * cfg["modele"]["vocab"] * d
    V["parametres_corps_M"] = (V["parametres"] - V["parametres_vocabulaire"]) / 1e6
    V["parametres_M"] = V["parametres"] / 1e6
    V["tokens_par_parametre_min"] = budgets_D[budgets[0]] / V["parametres"]
    V["tokens_par_parametre_max"] = budgets_D[budgets[-1]] / V["parametres"]
    V["fenetre_oubli_pas"] = 1.0 / (V["eta_pic"] * V["lam"])
    V["rho_poids_erreur_relative_max_rho_ge_2"] = max(abs(r["emb"]["rho_poids"] / r["res"]["rho"] - 1) for r in echelle if r["res"]["rho"] >= 2)
    V["rho_poids_erreur_relative_max_rho_lt_1"] = max(abs(r["emb"]["rho_poids"] / r["res"]["rho"] - 1) for r in echelle if r["res"]["rho"] < 1)
    V["front_desaccord_max"] = max(abs(E[b]["front_ref_fois_D"] / E[b]["front_exact"] - 1) for b in budgets)
    V["sigma_init"] = sigma
    V["n_primaires"] = len(primaires)
    V["n_plus_precises_que_perte"] = sum(1 for k in separent if tabs[k]["erreur_mediane"] < V["perte"]["erreur_mediane"])
    V["n_paires_toutes_sans_monotonie"] = sum(1 for k in tabs if all(tabs[k]["separe_paires"]) and not tabs[k]["monotone"])
    V["liste_paires_toutes_sans_monotonie"] = " ; ".join(nom_lisible(k) for k in tabs if all(tabs[k]["separe_paires"]) and not tabs[k]["monotone"])
    normes = [k for k in tabs if k.split(".")[-1] in ("frobenius", "spectrale")]
    V["n_normes"] = len(normes)
    V["n_normes_monotones"] = sum(1 for k in normes if tabs[k]["monotone"])
    V["n_normes_separent"] = sum(1 for k in normes if tabs[k]["separe"])
    V["liste_normes_separent"] = " ; ".join(nom_lisible(k) for k in normes if tabs[k]["separe"])
    V["liste_normes_maximum"] = " ; ".join(f"{nom_lisible(k)} (maximum à {budgets[int(np.argmax(tabs[k]['moyennes']))]}×)" for k in normes
                                           if not tabs[k]["monotone"] and 0 < int(np.argmax(tabs[k]["moyennes"])) < len(budgets) - 1)
    V["n_normes_maximum_interieur"] = sum(1 for k in normes if not tabs[k]["monotone"] and 0 < int(np.argmax(tabs[k]["moyennes"])) < len(budgets) - 1)
    V["liste_saturent"] = " ; ".join(nom_lisible(k) for k in V["saturent"])
    V["n_separent_dont_embeddings"] = sum(1 for k in separent if k in NOMS_EMB)
    V["bruit_perte_doublements_max"] = float(max(tab_perte["bruit_doublements"]))
    V["tableau_budgets"] = "\n".join(
        ["| Budget | Pas | D (tokens) | ρ | Modèles | Perte d'évaluation (nats/token) | Écart-type entre graines |", "|---|---|---|---|---|---|---|"]
        + [f"| {b}× | {V[f'pas_{b}']} | {budgets_D[b]} | {fmt(rho_b[b], '.4f')} | {V['graines_par_budget'][b]} | {fmt(tab_perte['moyennes'][i], '.3f')} | {fmt(tab_perte['ecarts_types'][i], '.3f')} |"
           for i, b in enumerate(budgets)])
    V["tableau_separent"] = "\n".join(
        ["| Statistique | Invariante à l'échelle | d′ minimal sur les 4 paires | Bruit maximal (doublements) | Sature à grand ρ | Erreur médiane (doublements) | Erreur maximale |", "|---|---|---|---|---|---|---|"]
        + [f"| {nom_lisible(k)} | {'oui' if k.split('.')[-1] in stats.INVARIANTES_ECHELLE else ('—' if k in NOMS_EMB else 'non')} | {fmt(min(tabs[k]['dprime']), '.3g')} | "
           f"{fmt(max(tabs[k]['bruit_doublements']), '.2g')} | {'oui' if tabs[k]['sature'] else 'non'} | {fmt(tabs[k]['erreur_mediane'], '.3f')} | {fmt(tabs[k]['erreur_max'], '.3f')} |" for k in separent]
        + [f"| *perte d'évaluation (repère, demande des données)* | — | {fmt(min(tab_perte['dprime']), '.3g')} | {fmt(max(tab_perte['bruit_doublements']), '.2g')} | non | "
           f"{fmt(V['perte']['erreur_mediane'], '.3f')} | {fmt(V['perte']['erreur_max'], '.3f')} |"])
    V["tableau_plancher"] = "\n".join(
        ["| Budget | ρ journalisé | ρ̂ exact | ρ̂ référence | ρ̂ poids seuls | Lignes jamais vues | Lignes comptées au plancher | dont vues en réalité | log₂(D̂/D) par comptage |", "|---|---|---|---|---|---|---|---|---|"]
        + [f"| {b}× | {fmt(rho_b[b], '.4f')} | {fmt(E[b]['rho_exact'], '.4f')} | {fmt(E[b]['rho_ref'], '.4f')} | {fmt(E[b]['rho_poids'], '.4f')} | {fmt(E[b]['jamais_vus'], '.0f')} | "
           f"{fmt(E[b]['n_plancher'], '.0f')} | {fmt(E[b]['plancher_faux_positifs'], '.0f')} | {fmt(E[b]['log2_erreur_D_comptage'], '+.2f')} |" for b in budgets])
    V["tableau_front"] = "\n".join(
        ["| Budget | Front, comptes exacts (expositions) | Front, fréquences de référence × D (expositions attendues) |", "|---|---|---|"]
        + [f"| {b}× | {fmt(E[b]['front_exact'], '.3g')} ± {fmt(E[b]['front_exact_sd'], '.2g')} | {fmt(E[b]['front_ref_fois_D'], '.3g')} ± {fmt(E[b]['front_ref_fois_D_sd'], '.2g')} |" for b in budgets])
    V["tableau_criteres"] = "\n".join(["| Critère | Cassé | Mesure |", "|---|---|---|"] + [f"| {c['critere']} | {'OUI' if c['casse'] else 'non'} | {c['detail'].replace('.', ',')} |" for c in V["criteres"]])
    V["tabs"] = {k: {kk: vv for kk, vv in tb.items() if kk != "valeurs"} for k, tb in tabs.items()}
    (RAPPORTS / f"{a.sorties}-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))

    # --- rapport : gabarit + valeurs
    gabarit = RAPPORTS / f"{a.sorties}.gabarit.md"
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
        texte = re.sub(r"\{\{(.+?)\}\}", remplacer, gabarit.read_text())
        (RAPPORTS / f"{a.sorties}.md").write_text(texte)
    print(json.dumps({k: V[k] for k in ("decision", "n_stats", "n_separent", "n_separent_et_precises", "n_saturent", "chaine_cassee", "runs_manquants")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
