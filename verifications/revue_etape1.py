"""Revérification de l'étape 1 (18 novembre 2026).

N'importe ni scripts/grille.py ni scripts/analyser_etape1.py : les règles sont réimplémentées à partir du texte de
preenregistrement-etape-1.md (sections 5.2 et 5.3). Les mesures sur les poids utilisent src/odometre/stats.py.

Usage : uv run python verifications/revue_etape1.py [--racine <dépôt principal>/runs]
Sorties : verifications/revue-etape-1.json (valeurs) et verifications/revue-etape-1.md (constats, chiffres injectés).
Durée : quelques minutes sur CPU (lecture des 45 fichiers de poids de la grille).

Toutes les analyses de la partie B sont postérieures aux résultats de l'étape 1 : exploratoires.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from odometre import stats as S

RACINE = Path(__file__).resolve().parent.parent
RUNS = RACINE / "runs"

_ap = argparse.ArgumentParser()
_ap.add_argument("--racine", default=None,
                 help="dossier runs/ où lire <nom>/poids_final.pt, hors git (par exemple celui du dépôt principal, pour "
                      "tourner depuis un worktree) ; défaut : runs/ du dépôt courant")
_racine = _ap.parse_args().racine
POIDS = Path(_racine) if _racine else RUNS   # deviations.md, E56
NIVEAUX = {"r025": 0.2505, "r1": 1.0005, "r4": 4.0005}
BUDGETS = (1, 2, 4, 8, 16)
EN_LOG = ("frobenius", "spectrale", "rang_stable", "rang_effectif")
D_MODELE, TETES, COUCHES = 256, 4, 6
GRAINE = 20261118


def nom_cellule(niv: str, b: int, k: int) -> str:
    if (niv, b) in (("r025", 1), ("r1", 4), ("r4", 16)):
        return f"b{b:02d}_g{k}"
    return f"{niv}_b{b:02d}_g{k}"


# --- la grille ---------------------------------------------------------------------------------------------

G = []
for niv in NIVEAUX:
    for b in BUDGETS:
        for k in (0, 1, 2):
            nom = nom_cellule(niv, b, k)
            r = json.loads((RUNS / nom / "resultat.json").read_text())
            G.append({"nom": nom, "niv": niv, "b": b, "k": k, "lam": r["lam"], "rho": r["rho"], "perte": r["perte_eval"]})
n = len(G)
niv = np.array([g["niv"] for g in G])
b = np.array([g["b"] for g in G])
k = np.array([g["k"] for g in G])
u = np.log2(b.astype(float))
l = np.log2([g["lam"] for g in G])
r = np.log2([g["rho"] for g in G])
groupe = b * 10 + k
cellule = np.array([f"{a}|{c}" for a, c in zip(niv, b)])
perte = np.array([g["perte"] for g in G])


# --- règles réimplémentées --------------------------------------------------------------------------------

def s_groupe(y):
    ss = ddl = 0
    for e in np.unique(cellule):
        v = y[cellule == e]
        ss += float(((v - v.mean()) ** 2).sum())
        ddl += len(v) - 1
    return math.sqrt(ss / ddl)


def predire_niveau(x_aj, y_aj, x):
    m = {float(a): float(y_aj[x_aj == a].mean()) for a in np.unique(x_aj)}
    if x in m:
        return m[x]
    bas, haut = sorted(a for a in m if a < x), sorted(a for a in m if a > x)
    a, c = (bas[-1], haut[0]) if bas and haut else (bas[-2], bas[-1]) if bas else (haut[0], haut[1])
    return m[a] + (x - a) * (m[c] - m[a]) / (c - a)


def classement(y) -> dict:
    """Section 5.2 sans le modèle à deux variables : E et R² des modèles à une variable, et la classe."""
    s = s_groupe(y)
    z = {m: [] for m in ("M0", "MD", "Mrho", "Mlam")}
    for i in range(n):
        msk = (cellule != cellule[i]) & (groupe != groupe[i])
        z["M0"].append((y[i] - y[msk].mean()) / s)
        for m, x in (("MD", np.round(u, 2)), ("Mrho", np.round(r, 2)), ("Mlam", np.round(l, 2))):
            z[m].append((y[i] - predire_niveau(x[msk], y[msk], float(x[i]))) / s)
    E = {m: math.sqrt(float(np.mean(np.square(v)))) for m, v in z.items()}
    R2 = {m: 1 - (E[m] ** 2 - 1) / (E["M0"] ** 2 - 1) for m in ("MD", "Mrho", "Mlam")}
    if E["M0"] <= 2:
        classe = "insensible"
    else:
        best = min(R2, key=lambda m: E[m])
        nom = {"MD": "horloge de durée", "Mrho": "mesure de ρ", "Mlam": "mesure de la recette"}[best]
        classe = (nom + (" (pure)" if E[best] <= 2 else " (dominante)")) if R2[best] >= 0.9 else "mixte"
    return {"E": E, "R2": R2, "classe": classe}


def borne(x):
    return min(max(x, -1.0), 5.0)


def courbe(y, cible):
    lv = np.unique(cible)
    m = np.array([y[cible == x].mean() for x in lv])
    d = np.diff(m)
    if not (np.all(d > 0) or np.all(d < 0)):
        return None
    return (m[::-1], lv[::-1]) if d[0] < 0 else (m, lv)


def lire(c, v):
    m, t = c
    if v <= m[0]:
        return t[0] + (v - m[0]) * (t[1] - t[0]) / (m[1] - m[0])
    if v >= m[-1]:
        return t[-1] + (v - m[-1]) * (t[-1] - t[-2]) / (m[-1] - m[-2])
    return float(np.interp(v, m, t))


def regression(X, t):
    A = np.column_stack([np.ones(len(X)), X])
    c = np.linalg.lstsq(A, t, rcond=None)[0]
    return lambda x: float(np.r_[1.0, np.atleast_1d(x)] @ c), c


def seule(y, borner=True) -> np.ndarray:
    """Section 5.3, point 1 : courbe d'étalonnage sur deux niveaux, test sur le troisième, groupe de graine exclu."""
    out = np.full(n, np.nan)
    for test in NIVEAUX:
        for i in np.where(niv == test)[0]:
            m = (niv != test) & (groupe != groupe[i])
            c = courbe(y[m], u[m])
            if c is not None:
                v = lire(c, y[i])
                out[i] = borne(v) if borner else v
    return out


def transfert(cols, na, nb, masque):
    err = []
    X = np.column_stack(cols)
    for src, dst in ((na, nb), (nb, na)):
        ms, md = masque & (niv == src), masque & (niv == dst)
        f, _ = regression(X[ms], u[ms])
        err += [abs(borne(f(X[i])) - u[i]) for i in np.where(md)[0]]
    return float(np.median(err))


def multi(Y: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Section 5.3, point 2 : sélection ascendante sur les niveaux d'étalonnage, coefficients sans le groupe de graine."""
    est, brut, choix = np.full(n, np.nan), np.full(n, np.nan), {}
    for test in NIVEAUX:
        na, nb = [x for x in NIVEAUX if x != test]
        etal = niv != test
        e1 = {c: transfert([Y[c]], na, nb, etal) for c in Y}
        j1 = min(e1, key=e1.get)
        e2 = {c: transfert([Y[j1], Y[c]], na, nb, etal) for c in Y if c != j1}
        j2 = min(e2, key=e2.get)
        sel = [j1, j2] if e2[j2] <= 0.8 * e1[j1] else [j1]
        choix[test] = sel
        X = np.column_stack([Y[c] for c in sel])
        for i in np.where(niv == test)[0]:
            m = etal & (groupe != groupe[i])
            f, _ = regression(X[m], u[m])
            brut[i] = f(X[i])
            est[i] = borne(brut[i])
    return est, brut, choix


def resume(est) -> dict:
    e = np.abs(est - u)
    par = {t: (float(np.median(e[niv == t])) if np.all(np.isfinite(e[niv == t])) else math.nan) for t in NIVEAUX}
    etal = all(math.isfinite(v) for v in par.values())
    return {"mediane_par_test": par, "mediane": float(np.median(e)) if etal else math.nan,
            "max": float(np.max(e)) if etal else math.nan,
            "survit": bool(etal and all(v <= 0.5 for v in par.values()) and np.max(e) < 2)}


# --- A. reproduction des chiffres de l'étape 1 -------------------------------------------------------------

Y = {}
for i, g in enumerate(G):
    st = json.loads((RUNS / g["nom"] / "stats.json").read_text())
    for t in S.TYPES_COUCHE + S.UNIQUES:
        for s in S.STATS:
            v = st[f"{t}.{s}"]
            Y.setdefault(f"{t}.{s}", np.empty(n))[i] = math.log(v) if s in EN_LOG else v
c_ref = np.load(RACINE / "frequences" / "comptes_ref.npy")
f_ref = c_ref / c_ref.sum()
for i, g in enumerate(G):
    nr = np.load(RUNS / g["nom"] / "lignes.npz")["normes_emb"]
    p = S.plancher_poids(nr)
    au = S.au_plancher(nr, p)
    fr = S.front_maturation(nr, f_ref, S.plancher_population(nr, c_ref))
    dc = S.D_par_comptage(int(au.sum()), f_ref)
    for cle, v in (("emb.rho_poids", S.rho_estime(p, 0.02, D_MODELE)), ("emb.fraction_plancher", float(au.mean())),
                   ("emb.log10_front_ref", math.log10(fr) if fr > 0 else math.nan),
                   ("emb.log2_D_comptage", math.log2(dc) if math.isfinite(dc) else math.nan)):
        Y.setdefault(cle, np.empty(n))[i] = v
Y = {c: v for c, v in Y.items() if np.all(np.isfinite(v))}

V: dict = {"n_modeles": n, "n_statistiques": len(Y)}
est_multi, brut_multi, choix = multi(Y)
V["multi"] = resume(est_multi) | {"choix": choix}
V["perte"] = resume(seule(perte))
V["q_frobenius_seule"] = resume(seule(Y["q.frobenius"]))
V["classement_q_frobenius"] = classement(Y["q.frobenius"])
V["multi_brut_aux_bornes"] = {G[i]["nom"]: round(float(brut_multi[i]), 3) for i in range(n) if est_multi[i] in (-1.0, 5.0)}

# incertitude de la médiane par niveau de test : rééchantillonnage des 15 groupes de graine
rng = np.random.default_rng(GRAINE)
err = np.abs(est_multi - u)
grs = np.unique(groupe)
V["multi_bootstrap"] = {}
for t in NIVEAUX:
    meds = np.array([np.median(np.concatenate([err[(groupe == x) & (niv == t)] for x in rng.choice(grs, len(grs))]))
                     for _ in range(10_000)])
    V["multi_bootstrap"][t] = {"ic95": [float(np.quantile(meds, .025)), float(np.quantile(meds, .975))],
                               "p_mediane_sup_05": float(np.mean(meds > 0.5))}

# recouvrement des λ entre niveau de test et étalonnage
lam_niv = {t: sorted({round(math.log2(g["lam"])) for g in G if g["niv"] == t}) for t in NIVEAUX}
V["lambda_de_test_presents_a_l_etalonnage"] = {
    t: f"{sum(1 for x in lam_niv[t] if any(x in lam_niv[o] for o in NIVEAUX if o != t))} sur {len(lam_niv[t])}" for t in NIVEAUX}

# --- B. symétrie gain de LayerNorm ↔ projection (exploratoire) ---------------------------------------------
#
# LN1(x) = γ ⊙ x̂ alimente Q, K et V. (γ, W_Q, W_K, W_V) → (cγ, W_Q/c, W_K/c, W_V/c) ne change pas la fonction du
# réseau. ‖W_Q‖ seule dépend de ce choix ; ‖W_Q diag(γ)‖ et la forme bilinéaire diag(γ) W_Qᵀ W_K diag(γ) n'en dépendent pas.

dh = D_MODELE // TETES
B = {c: np.empty(n) for c in ("log_gain_ln1", "log_q_brute", "log_q_effective", "log_qk_bilineaire",
                              "kurtosis_sortie_brute", "kurtosis_sortie_effective")}
for i, g in enumerate(G):
    w = {c: v.double().numpy() for c, v in torch.load(POIDS / g["nom"] / "poids_final.pt", map_location="cpu", weights_only=True).items()}
    acc = {c: [] for c in ("log_gain_ln1", "log_q_brute", "log_q_effective", "log_qk_bilineaire")}
    for c in range(COUCHES):
        gam, W = w[f"blocs.{c}.ln1.weight"], w[f"blocs.{c}.attn.qkv.weight"]
        Wq, Wk = W[:D_MODELE], W[D_MODELE:2 * D_MODELE]
        acc["log_gain_ln1"].append(np.linalg.norm(gam))
        acc["log_q_brute"].append(np.linalg.norm(Wq))
        acc["log_q_effective"].append(np.linalg.norm(Wq * gam[None, :]))
        for h in range(TETES):
            sl = slice(h * dh, (h + 1) * dh)
            acc["log_qk_bilineaire"].append(np.linalg.norm((gam[:, None] * Wq[sl].T) @ (Wk[sl] * gam[None, :])))
    for c, v in acc.items():      # même agrégation que stats.json : moyenne des normes sur les couches (et les têtes), puis log
        B[c][i] = math.log(float(np.mean(v)))
    B["kurtosis_sortie_brute"][i] = S.kurtosis_exces(w["sortie.weight"])
    B["kurtosis_sortie_effective"][i] = S.kurtosis_exces(w["sortie.weight"] * w["ln_f.weight"][None, :])
V["jauge"] = {c: {"classement": classement(y), "recette_non_vue": resume(seule(y))} for c, y in B.items()}
V["ecart_log_q_brute_stats_json"] = float(np.max(np.abs(np.exp(B["log_q_brute"]) - np.exp(Y["q.frobenius"])) / np.exp(Y["q.frobenius"])))
V["gain_ln1_moyen"] = {t: [float(np.exp(B["log_gain_ln1"][(niv == t) & (b == x)]).mean() / math.sqrt(D_MODELE))
                           for x in BUDGETS] for t in NIVEAUX}

# reparamétrisation exacte : déplacement de l'estimateur retenu au test r1 (norme de Frobenius de Q seule)
m = niv != "r1"
_, coef = regression(Y["q.frobenius"][m][:, None], u[m])
V["pente_q_frobenius_test_r1"] = float(coef[1])
V["deplacement_reparametrisation_c2"] = float(coef[1] * math.log(2))

(RACINE / "verifications" / "revue-etape-1.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))


# --- rapport ------------------------------------------------------------------------------------------------

def f(x, spec=".3f"):
    return format(x, spec).replace(".", ",") if isinstance(x, float) and math.isfinite(x) else "non étalonnable" if isinstance(x, float) else str(x)


J = V["jauge"]
lignes = [
    "# Revue de l'étape 1",
    "",
    "Revue du 18 novembre 2026. Chiffres produits par `uv run python verifications/revue_etape1.py` (valeurs : "
    "`verifications/revue-etape-1.json`). Les règles des sections 5.2 et 5.3 du préenregistrement y sont réimplémentées "
    "sans le code d'analyse de l'étape 1. **La partie B est postérieure aux résultats : exploratoire.**",
    "",
    "## A. Reproduction",
    "",
    f"- Statistiques : {V['n_statistiques']}, modèles de la grille : {V['n_modeles']}.",
    f"- Estimateur à plusieurs statistiques : choix {', '.join(f'{t} → ' + ' + '.join(c) for t, c in V['multi']['choix'].items())} ; "
    f"médianes {', '.join(f'{t} {f(v)}' for t, v in V['multi']['mediane_par_test'].items())} ; ensemble {f(V['multi']['mediane'])}, "
    f"maximum {f(V['multi']['max'])} ; survit : {'oui' if V['multi']['survit'] else 'non'}.",
    f"- Inversion de la perte : médianes {', '.join(f'{t} {f(v)}' for t, v in V['perte']['mediane_par_test'].items())} ; ensemble {f(V['perte']['mediane'])}.",
    f"- Norme de Frobenius de Q seule : médianes {', '.join(f'{t} {f(v)}' for t, v in V['q_frobenius_seule']['mediane_par_test'].items())} ; "
    f"classée « {V['classement_q_frobenius']['classe']} », R²_D = {f(V['classement_q_frobenius']['R2']['MD'])}.",
    f"- Estimations ramenées à une borne, valeur avant bornage (log₂ D̂/D₁ₓ) : "
    + ", ".join(f"{nm} {f(v, '.2f')}" for nm, v in V["multi_brut_aux_bornes"].items()) + ".",
    "",
    "## B. Constats",
    "",
    "**B1. La survie dépend du tirage des graines.** Rééchantillonnage des 15 groupes de graine, 10 000 tirages : "
    + " ; ".join(f"test {t} : IC 95 % de la médiane [{f(v['ic95'][0])} ; {f(v['ic95'][1])}], P(médiane > 0,5) = {f(v['p_mediane_sup_05'], '.2f')}"
                 for t, v in V["multi_bootstrap"].items()) + ".",
    "",
    "**B2. « Recette non vue » ne veut pas dire « λ non vu ».** Valeurs de λ (arrondies en log₂) du niveau de test présentes "
    "à l'étalonnage, à d'autres budgets : " + ", ".join(f"test {t} : {v}" for t, v in V["lambda_de_test_presents_a_l_etalonnage"].items())
    + ". Ce qui est nouveau au test, c'est la combinaison (D, λ).",
    "",
    "**B3. L'information sur D que lit la norme de W_Q est dans la répartition d'échelle entre le gain de LayerNorm et la projection.** "
    "Cette répartition ne change pas la fonction du réseau. "
    + " ; ".join(f"{c} : « {J[c]['classement']['classe']} » (R²_D {f(J[c]['classement']['R2']['MD'])}, R²_λ {f(J[c]['classement']['R2']['Mlam'])}), "
                 f"recette non vue, médiane d'ensemble {f(J[c]['recette_non_vue']['mediane'])}"
                 for c in ("log_q_brute", "log_q_effective", "log_qk_bilineaire", "log_gain_ln1")) + ".",
    "Norme du gain de LN1 divisée par √d (moyenne quadratique par entrée, 1 à l'initialisation), budgets 1× à 16× : "
    + " ; ".join(f"{t} " + ", ".join(f(x) for x in v) for t, v in V["gain_ln1_moyen"].items()) + ".",
    f"Une reparamétrisation exacte (γ × 2, W_Q, W_K, W_V ÷ 2) déplace l'estimation de la norme de Frobenius de Q seule, "
    f"étalonnée au test r1, de {f(-V['deplacement_reparametrisation_c2'], '+.2f')} doublement, sans changer la fonction du réseau. "
    f"Contrôle : écart relatif maximal entre ‖W_Q‖ recalculée sur les poids et `stats.json` = {V['ecart_log_q_brute_stats_json']:.1e}.",
    "",
    "**B4. Une horloge de durée faible résiste au repli du gain.** "
    + " ; ".join(f"{c} : « {J[c]['classement']['classe']} » (E constante {f(J[c]['classement']['E']['M0'], '.2f')}, R²_D {f(J[c]['classement']['R2']['MD'])}), "
                 f"recette non vue : {f(J[c]['recette_non_vue']['mediane'])}"
                 for c in ("kurtosis_sortie_brute", "kurtosis_sortie_effective")) + ".",
    "",
]
(RACINE / "verifications" / "revue-etape-1.md").write_text("\n".join(lignes) + "\n")
print("\n".join(lignes))
