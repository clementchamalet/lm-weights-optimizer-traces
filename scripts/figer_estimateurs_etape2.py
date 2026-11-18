"""Fige les estimateurs de l'étape 2 sur les 45 modèles de la grille de l'étape 1, avant tout entraînement de l'étape 2.

Usage : uv run python scripts/figer_estimateurs_etape2.py
Sorties : configs/estimateurs_etape2.json            estimateurs figés (statistiques, coefficients, courbes)
          preenregistrement-etape-2.md               preenregistrement-etape-2.gabarit.md avec les {{valeurs}} injectées
Règles : preenregistrement-etape-2.gabarit.md, section 6.

    multi_<jeu>   procédure à plusieurs statistiques de l'étape 1 (au plus deux, sélection ascendante, seconde gardée si
                  elle réduit le critère d'au moins 20 %), rejouée sur les trois niveaux réunis ; critère : erreur
                  médiane de transfert réunie sur les six paires ordonnées de niveaux ; coefficients : moindres carrés
                  de log₂(D/D_1×) sur les 45 modèles. Jeux : brut, replié, invariant total.
    seule:<jeu>:<stat>  courbe d'étalonnage de l'étape 1 (moyenne par budget sur les 45 modèles, linéaire par
                  morceaux, prolongement linéaire) ; non étalonnable si les cinq moyennes ne sont pas monotones.
    perte         même courbe, sur la perte d'évaluation.
    ne_sait_rien  budget médian de l'étalonnage (4×).
"""
from __future__ import annotations

import json
import math
import re
import subprocess

import numpy as np

import etape2_commun as C
import grille as G
import jauge
from analyser_etape0 import fmt
from analyser_etape2_a import charger

RACINE = C.RACINE
NIVEAUX = ["r025", "r1", "r4"]
SEULES = [("brut", "q.frobenius"), ("brut", "k.frobenius"), ("replie", "q.frobenius"), ("replie", "k.frobenius")]
SEULES_SECONDAIRES = [("brut", "sortie.kurtosis"), ("replie", "sortie.kurtosis")]


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=RACINE, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    plan, cfg, g, runs, _ = charger()
    perte = np.array([r["perte"] for r in runs])
    E: dict = {"etalonnage": {"modeles": [r["nom"] for r in runs], "n": len(runs), "u": g.u.tolist(), "D_1x": 4096000},
               "bornes_u": list(G.BORNES_U), "estimateurs": {},
               "empreinte_recette_C": git("hash-object", "configs/etape2_sans_wd_gains.yaml")}
    for jeu in ("brut", "replie", "invariant"):
        Y = {k: np.array([r["valeurs"][jeu][k] for r in runs]) for k in C.CLES[jeu]}
        Y = {k: v for k, v in Y.items() if np.all(np.isfinite(v))}
        sel, crit = C.choisir_six_paires(g.niveau, g.u, Y, NIVEAUX)
        X = np.column_stack([Y[k] for k in sel])
        coef = C.regression(X, g.u)
        ajust = np.array([C.predire_lineaire(coef, X[i]) for i in range(len(g))])
        E["estimateurs"][f"multi_{jeu}"] = {"type": "lineaire", "jeu": jeu, "stats": sel, "noms": [C.nom(k, jeu) for k in sel],
                                            "critere_selection": crit, "coef": coef.tolist(), "n_candidates": len(Y),
                                            "erreur_mediane_ajustement": float(np.median(np.abs(ajust - g.u)))}
    for jeu, k in SEULES + SEULES_SECONDAIRES:
        y = np.array([r["valeurs"][jeu][k] for r in runs])
        c = C.courbe(y, g.u)
        E["estimateurs"][f"seule:{jeu}:{k}"] = {"type": "courbe", "jeu": jeu, "stats": [k], "noms": [C.nom(k, jeu)],
                                               "etalonnable": c is not None, "secondaire": (jeu, k) in SEULES_SECONDAIRES,
                                               "moyennes": None if c is None else c[0].tolist(), "cibles_u": None if c is None else c[1].tolist(),
                                               "moyennes_par_budget": [float(y[g.b == b].mean()) for b in C.BUDGETS]}
    c = C.courbe(perte, g.u)
    E["estimateurs"]["perte"] = {"type": "courbe", "jeu": "perte", "stats": ["perte"], "noms": ["perte d'évaluation"], "etalonnable": c is not None,
                                 "moyennes": c[0].tolist(), "cibles_u": c[1].tolist(), "moyennes_par_budget": [float(perte[g.b == b].mean()) for b in C.BUDGETS]}
    E["estimateurs"]["ne_sait_rien"] = {"type": "constante", "u": 2.0}
    (RACINE / "configs/estimateurs_etape2.json").write_text(json.dumps(E, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: (v.get("stats"), v.get("critere_selection"), v.get("etalonnable")) for k, v in E["estimateurs"].items()}, ensure_ascii=False, indent=1))
    gabarit(E, plan)


def gabarit(E: dict, plan_e1: dict) -> None:
    import yaml
    V: dict = {"E": E["estimateurs"]}
    V["A"] = json.loads((RACINE / "rapports/etape-2-a-valeurs.json").read_text())   # partie A (scripts/analyser_etape2_a.py)
    p2 = yaml.safe_load((RACINE / "configs/plan_etape2.yaml").read_text())
    lam = {r: {x["facteur"]: x["lam"] for x in p2["runs"] if x["niveau"] == r and x["groupe"] == "e3"} for r in "ABC"}
    V["tableau_recettes"] = "\n".join(
        ["| Recette | η_pic | Gains | ρ | λ à 1× | 2× | 4× | 8× | 16× | Recette (fichier) |", "|---|---|---|---|---|---|---|---|---|---|"]
        + [f"| {r} | {fmt(p2['niveaux'][r]['eta_pic'], 'g')} | {'sans weight decay' if r == 'C' else 'weight decay'} | {fmt(p2['niveaux'][r]['rho'], '.5g')} | "
           + " | ".join(fmt(lam[r][b], ".4g") for b in C.BUDGETS) + f" | `{p2['niveaux'][r]['config']}` |" for r in "ABC"])
    V["n_runs"] = {k: sum(1 for x in p2["runs"] if x["groupe"] == f"e{k}") for k in (3, 4, 5)}
    V["unites"] = {k: sum(x["facteur"] for x in p2["runs"] if x["groupe"] == f"e{k}") for k in (3, 4, 5)}
    debit = json.loads((RACINE / "rapports/etape-1-valeurs.json").read_text())
    V["min_par_unite"] = debit["duree_etape1_h"] * 60 / 216
    V["heures"] = {k: V["unites"][k] * V["min_par_unite"] / 60 for k in (3, 4, 5)}
    V["heures_principal"] = V["heures"][3] + V["heures"][4]
    V["heures_total"] = V["heures_principal"] + V["heures"][5]
    for c in ("n_runs", "unites", "heures"):
        V[c] = {str(k): v for k, v in V[c].items()}
    V["empreinte_recette_C"] = git("hash-object", "configs/etape2_sans_wd_gains.yaml")
    V["empreinte_etape0"] = git("hash-object", "configs/etape0.yaml")
    V["n_cles"] = {j: len(C.CLES[j]) for j in C.CLES}

    def ligne_lin(cle):
        e = E["estimateurs"][cle]
        termes = " ".join(f"{fmt(c, '+.6g')} × [{n}]" for c, n in zip(e["coef"][1:], e["noms"]))
        return (f"| `{cle}` | jeu {C.NOMS_JEUX[e['jeu']]} ({e['n_candidates']} candidates) | {' ; '.join(e['noms'])} | log₂(D̂/D_1×) = {fmt(e['coef'][0], '.6g')} {termes} | "
                f"{fmt(e['critere_selection'][-1], '.3f')} |")

    V["tableau_multi"] = "\n".join(["| Estimateur | Candidates | Statistiques retenues | Formule | Critère de sélection (doublements) |", "|---|---|---|---|---|"]
                                   + [ligne_lin(f"multi_{j}") for j in ("brut", "replie", "invariant")])

    def ligne_courbe(cle):
        e = E["estimateurs"][cle]
        mb = " ; ".join(fmt(v, ".6g") for v in e["moyennes_par_budget"])
        return f"| `{cle}` | {e['noms'][0]} | {mb} | {'oui' if e['etalonnable'] else 'non (moyennes non monotones)'} | {'secondaire' if e.get('secondaire') else 'décision'} |"

    V["tableau_courbes"] = "\n".join(["| Estimateur | Statistique (échelle d'analyse) | Moyennes par budget, 1× à 16× | Étalonnable | Rôle |", "|---|---|---|---|---|"]
                                     + [ligne_courbe(k) for k in E["estimateurs"] if k.startswith("seule:")] + [ligne_courbe("perte")])
    sym = ["S1 permutations", "S2 gain ↔ projection", "S3 Q ↔ K par tête", "S4 V ↔ O par tête", "S5 direction 1 du flux", "S6 décalage des logits", "S7 échelle du flux (à ε près)"]
    oui = lambda x: "oui" if x is True else ("non" if x is False else "invariants d'échelle seulement")
    V["tableau_invariances"] = "\n".join(
        ["| Type | Version | " + " | ".join(sym) + " |", "|---|---|" + "---|" * 7]
        + [f"| {C.NOMS_TYPES2[t]} | brute | " + " | ".join(oui(x) for x in v) + " |" for t, v in jauge.INVARIANCES_BRUTES.items()]
        + [f"| {C.NOMS_TYPES2[t]} | repliée | " + " | ".join(oui(x) for x in v) + " |" for t, v in jauge.INVARIANCES.items()]
        + ["| gains de LayerNorm | — | " + " | ".join(oui(x) for x in jauge.INVARIANCES_GAINS) + " |"])
    V["liste_invariant"] = " ; ".join(C.nom(k, "replie") for k in C.CLES["invariant"])

    def remplacer(m):
        chemin, _, f = m.group(1).partition("|")
        v = V
        for p in re.split(r"(?<!\\)\.", chemin.strip()):
            p = p.replace("\\.", ".")
            v = v[int(p)] if isinstance(v, list) else v[p]
        if isinstance(v, bool):
            return "oui" if v else "non"
        return fmt(v, f.strip() or ".3g") if isinstance(v, (int, float)) else str(v)

    src = RACINE / "preenregistrement-etape-2.gabarit.md"
    if src.exists():
        (RACINE / "preenregistrement-etape-2.md").write_text(re.sub(r"\{\{(.+?)\}\}", remplacer, src.read_text()))


if __name__ == "__main__":
    main()
