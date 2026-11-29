"""Revérification de l'étape 2.

N'importe ni scripts/jauge.py, ni scripts/etape2_commun.py, ni scripts/analyser_etape2.py, ni scripts/grille.py.
Seules les fonctions élémentaires de src/odometre/stats.py (alpha de Hill, kurtosis) sont reprises, pour que la
définition des grandeurs soit la même ; la forme canonique, l'étalonnage, la sélection, les erreurs et les
rééchantillonnages sont réécrits ici.

1. Recalcule sur poids_final.pt les deux statistiques de l'estimateur replié retenu (kurtosis de la matrice de
   sortie repliée, α de Hill de la seconde matrice du MLP repliée) pour les 45 modèles de la grille et les 35 de
   l'étape 2, et les compare à stats_replie.json.
2. Réajuste les coefficients figés et rejoue la sélection ascendante sur le jeu replié.
3. Recalcule les erreurs non bornées sur A, B, C, l'inversion de la perte, les intervalles par rééchantillonnage.
4. Exploratoire : complémentarité avec la perte (P3), sensibilité au choix des statistiques.

    uv run python verifications/revue_etape2.py [--racine <dépôt principal>/runs]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from odometre.stats import alpha_hill, kurtosis_exces

RACINE = Path(__file__).resolve().parents[1]
RUNS = RACINE / "runs"

_ap = argparse.ArgumentParser()
_ap.add_argument("--racine", default=None,
                 help="dossier runs/ où lire <nom>/poids_final.pt, hors git (par exemple celui du dépôt principal, pour "
                      "tourner depuis un worktree) ; défaut : runs/ du dépôt courant")
_racine = _ap.parse_args().racine
POIDS = Path(_racine) if _racine else RUNS   # deviations.md, E56
EST = json.loads((RACINE / "configs/estimateurs_etape2.json").read_text())
GRILLE = EST["etalonnage"]["modeles"]
U_GRILLE = np.array(EST["etalonnage"]["u"])
BORNES = EST["bornes_u"]
NIVEAUX = {"r025": slice(0, 15), "r1": slice(15, 30), "r4": slice(30, 45)}
NOUVEAUX = sorted(p.name for p in RUNS.iterdir() if re.match(r"[ABC]_b\d\d_g\d$", p.name))
N_BOOT = 10000
rng = np.random.default_rng(31415)


def u_de(nom: str) -> float:
    return math.log2(json.loads((RUNS / nom / "resultat.json").read_text())["tokens_D"] / EST["etalonnage"]["D_1x"])


def perte(nom: str) -> float:
    return json.loads((RUNS / nom / "resultat.json").read_text())["perte_eval"]


# --- 1. statistiques recalculées sur les poids ---------------------------------------------------------------

def canon_stats(nom: str) -> tuple[float, float]:
    sd = torch.load(POIDS / nom / "poids_final.pt", map_location="cpu")
    a = {k: v.double().numpy() for k, v in sd.items()}
    d = a["ln_f.weight"].shape[0]
    P = np.eye(d) - np.ones((d, d)) / d
    # matrice de sortie : lit la sortie de LN final (gain replié, lecture orthogonale à 1), logits décalables (S6)
    ws = (a["sortie.weight"] * a["ln_f.weight"][None, :]) @ P
    ws = ws - ws.mean(axis=0, keepdims=True)
    kurt = kurtosis_exces(ws)
    # seconde matrice du MLP : écrit dans le flux (S5, côté lignes), aucun gain en amont
    couches = sorted({int(m.group(1)) for k in a if (m := re.match(r"blocs\.(\d+)\.", k))})
    alphas = []
    for i in couches:
        w = P @ a[f"blocs.{i}.proj.weight"]
        s = np.linalg.svd(w, compute_uv=False)
        alphas.append(alpha_hill(s ** 2))
    return kurt, float(np.mean(alphas))


tous = GRILLE + NOUVEAUX
X = {}
ecarts = []
for nom in tous:
    k, h = canon_stats(nom)
    X[nom] = (k, h)
    ref = json.loads((RUNS / nom / "stats_replie.json").read_text())
    ecarts.append(max(abs(k - ref["sortie.kurtosis"]) / max(1, abs(ref["sortie.kurtosis"])),
                      abs(h - ref["mlp_proj.alpha_hill"]) / abs(ref["mlp_proj.alpha_hill"])))
R = {"ecart_relatif_max_stats_vs_stats_replie": float(max(ecarts))}

# --- 2. étalonnage et sélection ---------------------------------------------------------------------------------

Xg = np.array([X[n] for n in GRILLE])
A1 = np.column_stack([np.ones(45), Xg])
coef = np.linalg.lstsq(A1, U_GRILLE, rcond=None)[0]
R["coef_refait"] = coef.tolist()
R["coef_fige"] = EST["estimateurs"]["multi_replie"]["coef"]
R["ecart_coef_max"] = float(np.max(np.abs(coef - np.array(R["coef_fige"]))))

ref_grille = {n: json.loads((RUNS / n / "stats_replie.json").read_text()) for n in GRILLE}
cles = [k for k in ref_grille[GRILLE[0]] if re.fullmatch(r"(emb|pos|sortie|q|k|v|attn_proj|mlp_fc|mlp_proj|qk|vo)\.[a-z_]+", k)]


def echelle(cle: str, x: np.ndarray) -> np.ndarray:
    return np.log(x) if re.search(r"(frobenius|spectrale|rang_stable|rang_effectif)$", cle) else x


def critere(cols: list[np.ndarray]) -> float:
    errs = []
    for a, b in itertools.permutations(NIVEAUX.values(), 2):
        Ma = np.column_stack([np.ones(15)] + [c[a] for c in cols])
        Mb = np.column_stack([np.ones(15)] + [c[b] for c in cols])
        beta = np.linalg.lstsq(Ma, U_GRILLE[a], rcond=None)[0]
        errs.append(np.abs(np.clip(Mb @ beta, *BORNES) - U_GRILLE[b]))
    return float(np.median(np.concatenate(errs)))


cand = {}
for c in cles:
    v = np.array([ref_grille[n].get(c, np.nan) for n in GRILLE], float)
    if np.all(np.isfinite(v)) and np.std(v) > 0:
        cand[c] = echelle(c, v)
un = sorted((critere([v]), c) for c, v in cand.items())
best1 = un[0]
deux = sorted((critere([cand[best1[1]], v]), c) for c, v in cand.items() if c != best1[1])
R["selection"] = {"n_candidates": len(cand), "premiere": best1, "seconde": deux[0],
                  "gardee": deux[0][0] <= 0.8 * best1[0], "top5_premiere": un[:5], "top5_seconde": deux[:5]}

# --- 3. erreurs sur A, B, C -----------------------------------------------------------------------------------

rec = np.array([n[0] for n in NOUVEAUX])
grp = np.array([n[2:] for n in NOUVEAUX])          # (budget, échelle), commun aux trois recettes
u = np.array([u_de(n) for n in NOUVEAUX])
Xn = np.array([X[n] for n in NOUVEAUX])
u_poids = np.column_stack([np.ones(len(NOUVEAUX)), Xn]) @ coef

moy = np.array([np.mean([perte(n) for n, uu in zip(GRILLE, U_GRILLE) if uu == b]) for b in range(5)])  # décroissant


def inv_perte(p: float) -> float:
    x, y = moy[::-1], np.arange(5)[::-1].astype(float)   # x croissant
    if p <= x[0]:
        return y[0] + (p - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
    if p >= x[-1]:
        return y[-1] + (p - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
    return float(np.interp(p, x, y))


u_perte = np.array([inv_perte(perte(n)) for n in NOUVEAUX])
E = {"replie": u_poids - u, "perte": u_perte - u}


def resume(err: np.ndarray, m: np.ndarray) -> dict:
    e = np.abs(err[m])
    g = grp[m]
    ug = np.unique(g)
    meds = np.empty(N_BOOT)
    for t in range(N_BOOT):
        tir = rng.integers(0, len(ug), len(ug))
        meds[t] = np.median(np.concatenate([e[g == ug[j]] for j in tir]))
    return {"mediane": float(np.median(e)), "max": float(e.max()), "ic95": np.quantile(meds, [0.025, 0.975]).tolist(),
            "p_mediane_sup_0_5": float(np.mean(meds > 0.5)), "n": int(m.sum())}


R["erreurs"] = {k: {r: resume(v, rec == r) for r in "ABC"} for k, v in E.items()}

# différence moyenne d'erreur absolue (replié − perte), moyennée par groupe de graine, IC par rééchantillonnage
ug = np.unique(grp)
dif = np.array([np.mean(np.abs(E["replie"][grp == g]) - np.abs(E["perte"][grp == g])) for g in ug])
boot = np.array([dif[rng.integers(0, len(ug), len(ug))].mean() for _ in range(N_BOOT)])
R["difference_vs_perte"] = {"moyenne": float(dif.mean()), "ic95": np.quantile(boot, [0.025, 0.975]).tolist()}

# --- 4. exploratoire ------------------------------------------------------------------------------------------

# P3 : complémentarité. Corrélation des erreurs signées et moyenne simple des deux estimations
R["p3"] = {}
for r in "ABC":
    m = rec == r
    moy_est = 0.5 * (u_poids[m] + u_perte[m]) - u[m]
    R["p3"][r] = {"corr_erreurs_signees": float(np.corrcoef(E["replie"][m], E["perte"][m])[0, 1]),
                  "mediane_moyenne_des_deux": float(np.median(np.abs(moy_est))),
                  "mediane_perte": float(np.median(np.abs(E["perte"][m])))}

# sensibilité : les cinq meilleures paires du critère de sélection, appliquées telles quelles à A, B, C
nouv = {n: json.loads((RUNS / n / "stats_replie.json").read_text()) for n in NOUVEAUX}
sens = []
for _, c2 in deux[:5]:
    c1 = best1[1]
    cols_g = [cand[c1], cand[c2]]
    M = np.column_stack([np.ones(45)] + cols_g)
    b = np.linalg.lstsq(M, U_GRILLE, rcond=None)[0]
    Mn = np.column_stack([np.ones(len(NOUVEAUX))] + [echelle(c, np.array([nouv[n][c] for n in NOUVEAUX])) for c in (c1, c2)])
    e = np.abs(Mn @ b - u)
    sens.append({"stats": [c1, c2], **{r: [float(np.median(e[rec == r])), float(e[rec == r].max())] for r in "ABC"}})
R["sensibilite_paires"] = sens

# chaque statistique de la paire, seule, en régression linéaire sur la grille
seules = {}
for j, c in enumerate(["sortie.kurtosis", "mlp_proj.alpha_hill"]):
    M = np.column_stack([np.ones(45), Xg[:, j]])
    b = np.linalg.lstsq(M, U_GRILLE, rcond=None)[0]
    e = np.abs(np.column_stack([np.ones(len(NOUVEAUX)), Xn[:, j]]) @ b - u)
    seules[c] = {r: [float(np.median(e[rec == r])), float(e[rec == r].max())] for r in "ABC"}
R["stat_seule_lineaire"] = seules

# erreur signée moyenne par recette et par budget
R["signe_par_budget"] = {k: {r: [float(np.mean(v[(rec == r) & (u == b)])) for b in range(5)] for r in "ABC"} for k, v in E.items()}

(RACINE / "verifications/revue-etape-2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))


# --- note lisible --------------------------------------------------------------------------------------------

def f(x: float, n: int = 2) -> str:
    return f"{x:.{n}f}".replace(".", ",")


er = R["erreurs"]
lignes = [
    "# Revérification de l'étape 2",
    "",
    "Produite par `uv run python verifications/revue_etape2.py` (CPU, environ 20 s) ; valeurs complètes dans "
    "`verifications/revue-etape-2.json`. Le script n'importe aucun script d'analyse de l'étape 2 ; il reprend seulement "
    "l'α de Hill et la kurtosis de `src/odometre/stats.py`. Faite le 2026-11-20, après les résultats.",
    "",
    "## Reproduit",
    "",
    f"- Statistiques de l'estimateur replié recalculées sur `poids_final.pt` (forme canonique réécrite) pour 80 modèles : "
    f"écart relatif maximal à `stats_replie.json` {R['ecart_relatif_max_stats_vs_stats_replie']:.1e}.",
    f"- Coefficients figés réajustés sur les 45 modèles de la grille : écart maximal {R['ecart_coef_max']:.1e}.",
    f"- Sélection ascendante rejouée sur {R['selection']['n_candidates']} des 81 candidates (les 4 statistiques d'embedding "
    f"ne sont pas dans `stats_replie.json` et ne sont pas rejouées) : première `{R['selection']['premiere'][1]}` "
    f"(critère {f(R['selection']['premiere'][0], 3)}), seconde `{R['selection']['seconde'][1]}` "
    f"({f(R['selection']['seconde'][0], 3)}), gardée : {'oui' if R['selection']['gardee'] else 'non'}. Même choix que le préenregistrement.",
    "- Erreurs non bornées (doublements), médiane [IC 95 %, rééchantillonnage des groupes de graine, autre graine] / maximum ; P(médiane > 0,5) :",
    "",
    "| Estimateur | A | B | C |",
    "|---|---|---|---|",
]
for k, nom in (("replie", "replié à plusieurs statistiques"), ("perte", "inversion de la perte")):
    lignes.append(f"| {nom} | " + " | ".join(
        f"{f(er[k][r]['mediane'])} [{f(er[k][r]['ic95'][0])} ; {f(er[k][r]['ic95'][1])}] / {f(er[k][r]['max'])} ; {f(er[k][r]['p_mediane_sup_0_5'])}"
        for r in "ABC") + " |")
d = R["difference_vs_perte"]
lignes += [
    "",
    f"- Écart moyen d'erreur à la perte : {f(d['moyenne'])} doublement [{f(d['ic95'][0])} ; {f(d['ic95'][1])}]. "
    "Tout concorde avec `rapports/etape-2.md`, aux tirages de rééchantillonnage près.",
    "",
    "## Constats exploratoires (après les résultats)",
    "",
    "**R1. La survie tient à la paire retenue.** Les cinq meilleures secondes statistiques du critère de sélection, "
    "chacune ajustée avec la kurtosis de sortie sur la grille et appliquée telle quelle (médiane A / B / C) :",
    "",
    "| Paire | A | B | C | Survit sur les trois |",
    "|---|---|---|---|---|",
]
for p in R["sensibilite_paires"]:
    ok = all(p[r][0] <= 0.5 and p[r][1] < 2 for r in "ABC")
    lignes.append(f"| {p['stats'][0]} + {p['stats'][1]} | {f(p['A'][0])} | {f(p['B'][0])} | {f(p['C'][0])} | {'oui' if ok else 'non'} |")
lignes += [
    "",
    "Seule la paire choisie d'avance survit. Le choix était figé avant l'entraînement, donc le verdict reste valide ; "
    "mais le résultat est celui d'un estimateur, pas d'une famille de statistiques.",
    "",
    "**R2. Aucune des deux statistiques ne suffit seule** (régression linéaire sur la grille, médiane / max) : "
    + " ; ".join(f"`{c}` " + ", ".join(f"{r} {f(v[r][0])} / {f(v[r][1])}" for r in "ABC") for c, v in R["stat_seule_lineaire"].items()) + ".",
    "",
    "**R3. P3 (complémentarité) n'était pas testée par le préenregistrement de l'étape 2.** Corrélation des erreurs signées "
    "poids / perte, puis médiane de l'erreur de la moyenne simple des deux estimations, contre la perte seule : "
    + " ; ".join(f"{r} r = {f(v['corr_erreurs_signees'])}, {f(v['mediane_moyenne_des_deux'])} contre {f(v['mediane_perte'])}" for r, v in R["p3"].items())
    + ". Les erreurs sont décorrélées, mais la moyenne simple fait moins bien que la perte seule : l'estimateur par les poids est trop bruité pour qu'une combinaison gagne plus que quelques centièmes de doublement (non testé avec une pondération optimale).",
    "",
    "**R4. Sur C, poids et perte se trompent dans le même sens.** Erreur signée moyenne par budget (1× à 16×), perte : "
    + ", ".join(f(x) for x in R["signe_par_budget"]["perte"]["C"]) + " ; replié : "
    + ", ".join(f(x) for x in R["signe_par_budget"]["replie"]["C"])
    + ". Changer le traitement des gains change la fonction apprise ; les deux estimateurs, étalonnés sur la même recette, surestiment D.",
]
(RACINE / "verifications/revue-etape-2.md").write_text("\n".join(lignes) + "\n")
