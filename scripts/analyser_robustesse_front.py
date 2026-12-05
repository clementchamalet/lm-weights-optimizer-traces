"""Robustesse du front à sa référence n̂₀ et au seuil s* (analyse post hoc, après tous les résultats).

Usage : uv run python scripts/analyser_robustesse_front.py
Lit : runs/{E,F,H,W,L,K,N,S}_*/ (lignes_replie.npz, normes_init.npy, expositions.npz, taux.npy, config.json),
      frequences/ (référence), configs/front_etape4.json.
Écrit : rapports/robustesse-front-valeurs.json, rapports/robustesse-front.md.

Rien ici n'était préenregistré, et rien ne fixe une issue.

Le front de l'article mesure l'état d'une ligne contre n̂₀, le niveau des lignes encore à l'initialisation estimé sur les
seuls poids (scripts/etape3_commun.py, `etat`). Sans weight decay sur l'embedding, n̂₀ dépasse la norme des lignes
jamais vues de quelques pour cent à 18,5 % (E61). Deux références sont comparées :
- « estimée » : la définition de l'article (n̂₀ sur les poids) ;
- « exacte » : chaque ligne contre sa norme initiale enregistrée (`normes_init.npy`), rapportée au rapport moyen
  final / initial des lignes jamais vues (journal d'expositions), qui vaut 1 aux arrondis et au centrage près.
Pour chaque référence et chaque seuil s* ∈ {0,1 ; 0,25 ; 0,5}, la loi est réétalonnée sur base (E) et lr/2 (F) par la
même polyligne que la loi figée (scripts/etape4_commun.py, `polyligne`), puis les autres recettes sont placées à la
variable retenue, Q/σ_init² avec Q = B·Σηₜ² (B en tokens par pas, Σηₜ² sur la courbe exacte du run). Q est exprimé en
unités de D·η_pic² sur le cosinus de base : log₁₀ Q = log₁₀(B·Σηₜ²·σ_E²/σ²) − log₁₀ κ, κ = B·Σηₜ²/(D·η_pic²) moyen sur
les runs de base. Écart : |x_f − F(log₁₀ Q)|, médiane par recette et IC 95 % (rééchantillonnage des groupes budget × graine, comme
les intervalles de l'article), sur les runs des décisions de l'article (lr×2 et
batch/2 aux budgets 1× à 4×, les autres à tous leurs budgets). La ligne « estimée, s* = 0,25, loi figée » reproduit les
écarts publiés et sert de contrôle.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

import etape3_commun as C
import etape4_commun as C4

RACINE = C.RACINE
RECETTES = ("E", "F", "H", "W", "L", "K", "N", "S")
TESTS = ("H", "W", "N", "S", "L", "K")
NOMS = {"E": "base", "F": "lr/2", "H": "lr×2", "W": "WSD", "L": "batch/2", "K": "batch×2", "N": "width×2", "S": "init×2"}
BUDGET_MAX = {"H": 4, "L": 4}


def charger() -> dict:
    runs = {}
    for d in sorted((RACINE / "runs").iterdir()):
        rec = d.name.split("_")[0]
        if rec not in RECETTES or not (d / "lignes_replie.npz").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())["cfg"]
        t = np.load(d / "taux.npy")
        B = cfg["budget"]["lot"] * cfg["modele"]["ctx"]
        runs[d.name] = {"recette": rec, "b": int(d.name.split("_b")[1][:2]), "groupe": f"{int(d.name.split('_b')[1][:2])}_{d.name.split('_g')[1]}", "ne": np.load(d / "lignes_replie.npz")["normes_emb"],
                        "ni": np.load(d / "normes_init.npy"), "jv": np.load(d / "expositions.npz")["entree"] == 0,
                        "BS2": B * float((t ** 2).sum()), "D": B * len(t), "eta": cfg["optim"]["eta_pic"],
                        "sigma": cfg["modele"]["sigma_init"]}
    return runs


def etats(R) -> dict:
    s_est, n0 = C.etat(R["ne"])
    r = R["ne"] / R["ni"]
    base = float(np.mean(r[R["jv"]]))
    return {"estimee": s_est, "exacte": np.log(r / base), "biais_n0": float(n0 / np.median(R["ne"][R["jv"]]) - 1), "base_jv": base}


def main() -> None:
    runs = charger()
    f_ref = C.Corpus().f["ref"]
    sigma_E = runs[next(n for n in runs if runs[n]["recette"] == "E")]["sigma"]
    kappa = float(np.mean([R["BS2"] / (R["D"] * R["eta"] ** 2) for R in runs.values() if R["recette"] == "E"]))
    for R in runs.values():
        R["logQ"] = math.log10(R["BS2"] * (sigma_E / R["sigma"]) ** 2 / kappa)
    fronts, biais = {}, {}
    for n, R in runs.items():
        e = etats(R)
        biais[n] = {"biais_n0": e["biais_n0"], "base_jamais_vues": e["base_jv"]}
        fronts[n] = {}
        for ref in ("estimee", "exacte"):
            cc, mm, _ = C.courbe(e[ref], f_ref)
            fronts[n][ref] = {str(t): C.front(cc, mm, t) for t in C.SEUILS_FORME}
    figee = json.loads((RACINE / "configs/front_etape4.json").read_text())["lois"]
    etal = [n for n in runs if runs[n]["recette"] in ("E", "F")]
    res = {}
    for ref in ("estimee", "exacte"):
        for t in map(str, C.SEUILS_FORME):
            loi = C4.polyligne(np.array([runs[n]["logQ"] for n in etal]), np.array([fronts[n][ref][t] for n in etal]), arrondi=2)
            lois = {"reetalonnee": loi}
            if ref == "estimee" and t in figee:
                lois["figee"] = figee[t]
            for nom_loi, L in lois.items():
                par = {}
                for rec in TESTS:
                    nn = [n for n in runs if runs[n]["recette"] == rec and runs[n]["b"] <= BUDGET_MAX.get(rec, 99)]
                    e = np.array([abs(fronts[n][ref][t] - C4.predire(L, runs[n]["logQ"])) for n in nn], float)
                    e[~np.isfinite(e)] = np.inf
                    ok = [x for x in e if math.isfinite(x)]
                    # même rééchantillonnage que les intervalles de l'article : groupes (budget, graine), graine et tirages des étapes
                    b = C.resume(e, [runs[n]["groupe"] for n in nn], rng_seed=C.GRAINE_BOOT, n_boot=C.N_BOOT)
                    # un front indéfini (courbe qui n'atteint pas s*) compte ∞, comme dans les étapes ; une borne qui tombe
                    # entre deux médianes infinies sort de np.quantile en nan : elle vaut ∞
                    ic = [x if math.isfinite(x) or x == math.inf else math.inf for x in b["ic95"]]
                    par[rec] = {"n": len(nn), "n_defini": len(ok), "mediane": b["mediane"], "ic95": ic}
                res[f"{ref}|{t}|{nom_loi}"] = {"loi": L, "par_recette": par}
    # exposant du taux : régression x_f = c − b·log₁₀ D − a·log₁₀ η sur base et lr/2 (comme l'étape 3), rapport a/b
    expo = {}
    for ref in ("estimee", "exacte"):
        X = np.array([[1.0, math.log10(runs[n]["D"]), math.log10(runs[n]["eta"])] for n in etal])
        y = np.array([fronts[n][ref]["0.25"] for n in etal])
        c, mb, ma = np.linalg.lstsq(X, y, rcond=None)[0]
        # dispersion : rééchantillonnage des groupes (budget, graine), comme verifications/revue_etape3.py (k_ic95)
        grp = np.array([runs[n]["groupe"] for n in etal])
        ug = np.unique(grp)
        rng = np.random.default_rng(C.GRAINE_BOOT)
        kb = []
        for _ in range(C.N_BOOT):
            t = rng.integers(0, len(ug), len(ug))
            idx = np.concatenate([np.where(grp == ug[j])[0] for j in t])
            bb = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
            kb.append(bb[2] / bb[1])
        expo[ref] = {"a": float(-ma), "b": float(-mb), "a_sur_b": float(ma / mb),
                     "a_sur_b_ic95": np.quantile(kb, [0.025, 0.975]).tolist(), "part_boot_sous_2": float(np.mean(np.array(kb) < 2))}
    # WSD sous chaque référence : écart médian au front prédit sous les trois variables de l'étape 4 (pic, somme, carres),
    # chacune ramenée au cosinus comme dans l'étape 4 (rapports/etape-4-valeurs.json, runs.*.logQ), loi réétalonnée sur E, F
    lq4 = {r["nom"]: r["logQ"] for r in json.loads((RACINE / "rapports/etape-4-valeurs.json").read_text())["runs"] if r["recette"] == "W"}
    wsd = {}
    for ref in ("estimee", "exacte"):
        L = res[f"{ref}|0.25|reetalonnee"]["loi"]
        wsd[ref] = {}
        for h in ("pic", "somme", "carres"):
            nn = [n for n in runs if runs[n]["recette"] == "W"]
            e = [abs(fronts[n][ref]["0.25"] - C4.predire(L, lq4[n][h])) for n in nn]
            wsd[ref][h] = float(np.median(e))
    bj = [v["biais_n0"] for n, v in biais.items()]
    dec = {n: fronts[n]["exacte"]["0.25"] - fronts[n]["estimee"]["0.25"] for n in runs}
    V = {"date": time.strftime("%Y-%m-%d"), "kappa": kappa, "n_runs": len(runs), "resultats": res, "exposant_taux": expo,
         "biais_n0": {"min": float(min(bj)), "max": float(max(bj)), "mediane": float(np.median(bj))},
         "decalage_front_exacte_moins_estimee": {"mediane": float(np.nanmedian(list(dec.values()))),
                                                 "min": float(np.nanmin(list(dec.values()))), "max": float(np.nanmax(list(dec.values())))},
         "max_ecart_exacte_025": max(v["mediane"] for v in res["exacte|0.25|reetalonnee"]["par_recette"].values() if v["mediane"] is not None),
         "max_ecart_seuils_figee": max(v["mediane"] for k in ("estimee|0.1|figee", "estimee|0.5|figee") if k in res
                                       for r, v in res[k]["par_recette"].items() if r != "K" and v["mediane"] is not None),
         "wsd_variables_loi_reetalonnee": wsd,
         "runs": {n: {"recette": R["recette"], "b": R["b"], "logQ": R["logQ"], "fronts": fronts[n], **biais[n]} for n, R in runs.items()}}
    (RACINE / "rapports/robustesse-front-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    f = lambda x: "—" if x is None else f"{x:.3f}".replace(".", ",")
    L = ["# Robustesse du front à sa référence n̂₀ et au seuil s* (post hoc)", "",
         f"Produit par `uv run python scripts/analyser_robustesse_front.py` le {V['date']}. Rien de ce document n'était "
         "préenregistré et rien n'y fixe une issue ; valeurs complètes dans `rapports/robustesse-front-valeurs.json`.", "",
         f"Sur les {V['n_runs']} runs sans weight decay sur l'embedding, n̂₀ dépasse la norme médiane des lignes jamais vues de "
         f"{f(100 * V['biais_n0']['min'])} à {f(100 * V['biais_n0']['max'])} % (médiane {f(100 * V['biais_n0']['mediane'])} %). "
         f"Avec la référence exacte, le front se déplace de {f(V['decalage_front_exacte_moins_estimee']['mediane'])} décade en médiane "
         f"({f(V['decalage_front_exacte_moins_estimee']['min'])} à {f(V['decalage_front_exacte_moins_estimee']['max'])}).", "",
         f"Exposant du taux sur base et lr/2 (â / b̂, s* = 0,25) : {f(expo['estimee']['a_sur_b'])} avec n̂₀ estimé, "
         f"{f(expo['exacte']['a_sur_b'])} avec la référence exacte.", "",
         "Écart absolu médian au front prédit (décades), par recette :", "",
         "| Référence | s* | Loi | " + " | ".join(NOMS[r] for r in TESTS) + " |", "|---|---|---|" + "---|" * len(TESTS)]
    g = lambda v: f(v["mediane"]) + " [" + f(v["ic95"][1]) + "]"
    for k, v in res.items():
        ref, t, nl = k.split("|")
        L.append(f"| {ref} | {t.replace('.', ',')} | {'figée' if nl == 'figee' else 'réétalonnée'} | "
                 + " | ".join(g(v["par_recette"][r]) for r in TESTS) + " |")
    L += ["", "Entre crochets : borne haute de l'IC 95 % de la médiane, sur laquelle porte la règle de décision (seuil 0,10).",
          "La ligne « estimée, 0,25, figée » est le contrôle : elle doit reproduire les écarts de l'article."]
    (RACINE / "rapports/robustesse-front.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
