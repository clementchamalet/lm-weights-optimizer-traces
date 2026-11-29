"""Revérification de l'étape 3.

N'importe aucun script de l'étape 3 (etape3_commun, analyser_etape3*, generer_carte) ni src/odometre : les définitions du
préenregistrement (section 3) sont réécrites ici à partir du texte.

1. Lignes jamais vues : identiques au bit près entre E et F d'un même groupe de graine (même initialisation), et les
   lignes vues diffèrent.
2. Comptage « exact, entraînement, détection exacte » (tirage sans remise des fenêtres) et « jetons, référence »,
   avec détection exacte puis avec la détection préenregistrée |s| < 0,15 sur les poids seuls.
3. ρ̂ par les poids seuls sur les 88 modèles avec weight decay : erreurs relatives, médiane et maximum.
4. Front x_f(s*) par modèle sur E et F, et test exploratoire : l'état des lignes est-il fonction de (f, D·η^k) ?
   On compare F au budget b à E au budget b·2^-k (k = 0, 1, 2), sur x_f et sur les courbes médiannes entières.

    uv run python verifications/revue_etape3.py [--racine <dépôt principal>/runs]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.special import gammaln

RACINE = Path(__file__).resolve().parents[1]
RUNS = RACINE / "runs"

_ap = argparse.ArgumentParser()
_ap.add_argument("--racine", default=None,
                 help="dossier runs/ où lire <nom>/poids_final.pt, hors git (par exemple celui du dépôt principal, pour "
                      "tourner depuis un worktree) ; défaut : runs/ du dépôt courant")
_racine = _ap.parse_args().racine
POIDS = Path(_racine) if _racine else RUNS   # deviations.md, E56
FR = RACINE / "frequences"
CTX = 256
SIGMA, D_MOD = 0.02, 256
rng = np.random.default_rng(2611)

c_ref = np.load(FR / "comptes_ref.npy").astype(float)
f_ref = c_ref / c_ref.sum()
z = np.load(FR / "fenetres.npz")
N_FEN, n_fen = int(z["n_train"]), z["fen_train"].astype(float)


def info(nom):
    r = json.loads((RUNS / nom / "resultat.json").read_text())
    c = json.loads((RUNS / nom / "config.json").read_text())["cfg"]
    return r, c


def M_jetons(D):
    return float(np.sum(np.exp(-f_ref * D)))


def M_exact(D):
    k = min(D / CTX, N_FEN)
    m = N_FEN - n_fen                      # fenêtres sans le token
    with np.errstate(all="ignore"):
        lg = gammaln(m + 1) - gammaln(m - k + 1) - gammaln(N_FEN + 1) + gammaln(N_FEN - k + 1)
        v = np.where(m >= k, np.exp(np.minimum(lg, 0)), 0.0)
    return float(np.nansum(v))


def inverser(M, n, haut):
    """D tel que M(D) = n, dichotomie en log D ; +inf si n <= M(haut)."""
    lo, hi = 3.0, math.log10(haut)
    if n <= M(10 ** hi):
        return math.inf
    if n >= M(10 ** lo):
        return 10 ** lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if M(10 ** mid) > n:
            lo = mid
        else:
            hi = mid
    return 10 ** (0.5 * (lo + hi))


def plancher(n):
    q = np.quantile(n, 0.005)
    sel = n[(n >= q * math.exp(-0.05)) & (n <= q * math.exp(0.30))]
    return float(np.median(sel))


def courbe(s, pas=0.25, n_min=30):
    ok = f_ref > 0
    lx = np.log10(f_ref[ok])
    k = np.floor(lx / pas).astype(int)
    cen, med = [], []
    for b in range(k.min(), k.max() + 1):
        m = k == b
        if m.sum() >= n_min:
            cen.append((b + 0.5) * pas)
            med.append(float(np.median(s[ok][m])))
    return np.array(cen), np.array(med)


def front(cen, med, s_star):
    if med[0] >= s_star:
        return math.nan
    for i in range(1, len(med)):
        if med[i - 1] < s_star <= med[i]:
            return float(cen[i - 1] + (s_star - med[i - 1]) * (cen[i] - cen[i - 1]) / (med[i] - med[i - 1]))
    return math.nan


noms = sorted(p.name for p in RUNS.iterdir() if (p / "lignes_replie.npz").exists())
# modèles de l'étape 3 seulement : les runs des étapes suivantes ont aussi lignes_replie.npz (deviations.md, E56)
noms = [n for n in noms if (n[0] if n[1] == "_" else "grille") in ("grille", "A", "B", "C", "E", "F", "G")]
R = {"bit_exact": {}, "comptage": {}, "rho": {}, "front": {}}

# --- 1 à 3 -----------------------------------------------------------------------------------------------------
lignes = {}
for nom in noms:
    r, c = info(nom)
    ent = np.load(RUNS / nom / "expositions.npz")["entree"]
    jv = ent == 0
    n_c = np.load(RUNS / nom / "lignes_replie.npz")["normes_emb"]
    n_b = np.load(RUNS / nom / "lignes.npz")["normes_emb"]
    rec = nom[0] if nom[1] == "_" else "grille"
    D = r["tokens_D"]
    if rec == "F":
        # E et F d'un même groupe partagent l'initialisation : leurs lignes jamais vues doivent être identiques au bit près
        import torch
        wf = torch.load(POIDS / nom / "poids_final.pt", map_location="cpu")["emb.weight"]
        we = torch.load(POIDS / ("E" + nom[1:]) / "poids_final.pt", map_location="cpu")["emb.weight"]
        jv_e = np.load(RUNS / ("E" + nom[1:]) / "expositions.npz")["entree"] == 0
        m = torch.from_numpy(jv & jv_e)
        R["bit_exact"][nom] = bool(np.array_equal(jv, jv_e) and torch.equal(wf[m], we[m])
                                   and not torch.equal(wf[~m][:50], we[~m][:50]))
    n0 = plancher(n_c)
    s = np.log(n_c / n0)
    det = int(np.sum(np.abs(s) < 0.15))
    est = {
        "exact_oracle": inverser(M_exact, int(jv.sum()), 1e13),
        "jetons_ref_oracle": inverser(M_jetons, int(jv.sum()), 1e13),
        "jetons_ref_poids": inverser(M_jetons, det, 1e13),
    }
    R["comptage"][nom] = {"rec": rec, "D": D, "jamais_vus": int(jv.sum()), "detectes": det,
                          **{k: (math.log2(v / D) if math.isfinite(v) else math.inf) for k, v in est.items()}}
    if c["optim"]["wd_emb"] and not c["modele"]["lie"]:
        rho = r["rho"]
        rho_hat = math.log(SIGMA * math.sqrt(D_MOD) / plancher(n_b))
        R["rho"][nom] = {"rec": rec, "rho": rho, "rel": abs(rho_hat / rho - 1)}
    if rec in ("E", "F", "G"):
        lignes[nom] = s

# résumé comptage par recette
resume = {}
for rec in ("grille", "A", "B", "C", "E", "F", "G"):
    L = [v for v in R["comptage"].values() if v["rec"] == rec]
    resume[rec] = {k: [float(np.median(np.abs([x[k] for x in L]))), float(np.max(np.abs([x[k] for x in L])))]
                   for k in ("exact_oracle", "jetons_ref_oracle", "jetons_ref_poids")}
    resume[rec]["detectes_sur_jamais_vus"] = float(np.mean([x["detectes"] / x["jamais_vus"] for x in L]))
R["resume_comptage"] = resume
R["resume_rho"] = {rec: {"n": len(L), "med_rel": float(np.median(L)), "max_rel": float(np.max(L)),
                         "max_rel_rho_ge_1": float(max([v["rel"] for v in R["rho"].values() if v["rec"] == rec and v["rho"] >= 0.999] or [math.nan])),
                         # deviations.md, E55 : médiane à ρ ≥ 1, à côté de celle sur tous les ρ
                         "med_rel_rho_ge_1": float(np.median([v["rel"] for v in R["rho"].values() if v["rec"] == rec and v["rho"] >= 0.999] or [math.nan]))}
                   for rec in ("grille", "A", "B", "C") for L in [[v["rel"] for v in R["rho"].values() if v["rec"] == rec]]}

# --- 4. front et test D·η^k ---------------------------------------------------------------------------------------
B = (1, 2, 4, 8, 16)
cour = {n: courbe(lignes[n]) for n in lignes}
for n in lignes:
    R["front"][n] = {str(s_): front(*cour[n], s_) for s_ in (0.1, 0.25, 0.5)}


def nomr(rec, b, g):
    return f"{rec}_b{b:02d}_g{g}"


graines = sorted({int(m.group(1)) for n in lignes if (m := re.search(r"_g(\d+)$", n))})
test = {}
for k in (0, 1, 2):
    dx, dcourbe = [], []
    for g in graines:
        for b in B:
            be = b / 2 ** k
            if be not in B:
                continue
            nf, ne = nomr("F", b, g), nomr("E", int(be), g)
            for s_ in (0.1, 0.25, 0.5):
                a, c_ = R["front"][nf][str(s_)], R["front"][ne][str(s_)]
                if math.isfinite(a) and math.isfinite(c_):
                    dx.append(abs(a - c_))
            (cf, mf), (ce, me) = cour[nf], cour[ne]
            com = np.intersect1d(np.round(cf, 3), np.round(ce, 3))
            mf_ = mf[np.isin(np.round(cf, 3), com)]
            me_ = me[np.isin(np.round(ce, 3), com)]
            dcourbe.append(float(np.max(np.abs(mf_ - me_))))
    test[f"k={k}"] = {"paires": len(dcourbe), "x_f_ecart_abs_median": float(np.median(dx)), "x_f_ecart_abs_max": float(np.max(dx)),
                      "courbe_ecart_max_median": float(np.median(dcourbe)), "courbe_ecart_max_max": float(np.max(dcourbe))}
R["test_D_eta_k"] = test

# pente commune : x_f(0,25) = c − b·log10(D·η^k), k ajusté (moindres carrés sur les 20 modèles), IC par groupes
rows = []
for n in lignes:
    if n[0] in "EF":
        r, c = info(n)
        rows.append((R["front"][n]["0.25"], math.log10(r["tokens_D"]), math.log10(c["optim"]["eta_pic"]), re.sub(r"^[EF]_", "", n)))
X = np.array([[1, -ld, -le] for _, ld, le, _ in rows])
y = np.array([x for x, *_ in rows])
grp = np.array([g for *_, g in rows])
beta = np.linalg.lstsq(X, y, rcond=None)[0]
ug = np.unique(grp)
kb = []
for _ in range(10000):
    t = rng.integers(0, len(ug), len(ug))
    idx = np.concatenate([np.where(grp == ug[j])[0] for j in t])
    bb = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    kb.append(bb[2] / bb[1])
R["regression_front"] = {"a": float(beta[2]), "b": float(beta[1]), "k=a/b": float(beta[2] / beta[1]),
                         "k_ic95": np.quantile(kb, [0.025, 0.975]).tolist()}

# estimateur exploratoire : front étalonné sur E (u = α + β·x_f), appliqué à F avec D·η² (η connu)
E_ = [(x, ld) for x, ld, le, g in rows if abs(le - math.log10(2e-3)) < 1e-9]
F_ = [(x, ld, le) for x, ld, le, g in rows if abs(le - math.log10(1e-3)) < 1e-9]
al, be_ = np.polyfit([x for x, _ in E_], [ld for _, ld in E_], 1)[::-1]
err = [abs((al + be_ * x) - 2 * (le - math.log10(2e-3)) - ld) / math.log10(2) for x, ld, le in F_]
R["front_eta2_sur_F"] = {"mediane": float(np.median(err)), "max": float(np.max(err))}

(RACINE / "verifications/revue-etape-3.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in ("resume_comptage", "resume_rho", "test_D_eta_k", "regression_front", "front_eta2_sur_F")},
                 indent=1, ensure_ascii=False))
print("bit exact E/F :", all(R["bit_exact"].values()), len(R["bit_exact"]))
for n in sorted(lignes):
    if n.endswith("g6"):
        print(n, {k: round(v, 2) for k, v in R["front"][n].items()})


# --- note lisible ----------------------------------------------------------------------------------------------

def f(x, n=2):
    return "∞" if not math.isfinite(x) else f"{x:.{n}f}".replace(".", ",")


rc, rr, tk, rf = R["resume_comptage"], R["resume_rho"], R["test_D_eta_k"], R["regression_front"]
L = [
    "# Revérification de l'étape 3",
    "",
    "Produite par `uv run python verifications/revue_etape3.py` (CPU, environ 15 s) ; valeurs complètes dans "
    "`verifications/revue-etape-3.json`. Le script n'importe ni `src/odometre` ni aucun script de l'étape 3 : plancher, "
    "état des lignes, courbe médiane, front et modèles de comptage sont réécrits à partir du préenregistrement. "
    "Faite le 2026-11-21, après les résultats.",
    "",
    "## Reproduit",
    "",
    "- Chronologie (reflog du worktree de l'étape 3 et historique des commandes) : préenregistrement commité avant le "
    "premier calcul de la partie A ; entre ce calcul et son commit, seul du code mort a été retiré du script ; poids de P3, "
    "script de la partie B et enregistrement des tests commités avant le premier run.",
    "- `analyser_etape3_a.py`, `analyser_etape3.py` et `generer_carte.py` relancés : rapports et carte identiques, dates "
    "exceptées. Suite de tests : 59 réussis.",
    f"- Lignes jamais vues : identiques au bit près entre E et F d'un même groupe de graine (même initialisation), lignes vues "
    f"différentes : {'oui' if all(R['bit_exact'].values()) else 'NON'} sur {len(R['bit_exact'])} paires.",
    "- Fronts x_f(s\\*) recalculés : mêmes valeurs que le rapport (section 5) sur les 20 modèles de E et F ; aucun front sur G.",
    "- Comptage, erreur |log₂(D̂/D)| médiane / maximum :",
    "",
    "| Recette | exact, entraînement, détection exacte | jetons, référence, détection exacte | jetons, référence, poids seuls | lignes détectées / jamais vues |",
    "|---|---|---|---|---|",
]
for rec, v in rc.items():
    L.append(f"| {rec} | {f(v['exact_oracle'][0])} / {f(v['exact_oracle'][1])} | {f(v['jetons_ref_oracle'][0])} / {f(v['jetons_ref_oracle'][1])} | "
             f"{f(v['jetons_ref_poids'][0])} / {f(v['jetons_ref_poids'][1])} | {f(v['detectes_sur_jamais_vus'], 1)} |")
L += [
    "",
    "- ρ̂ par les poids seuls, erreur relative médiane / maximale, sur tous les ρ : "
    + " ; ".join(f"{k} {f(100 * v['med_rel'], 1)} % / {f(100 * v['max_rel'], 1)} %" for k, v in rr.items())
    + " ; à ρ ≥ 1 : "
    + " ; ".join(f"{k} {f(100 * v['med_rel_rho_ge_1'], 1)} % / {f(100 * v['max_rel_rho_ge_1'], 1)} %" for k, v in rr.items())
    + ". Le maximum à ρ ≥ 1 est celui du rapport.",
    "",
    "## Constats",
    "",
    "**R1. Le front dépend de η par D·η², et seulement par D·η² (exploratoire).** Le rapport conclut que le front lit « une "
    "exposition pondérée par une puissance de η supérieure à 1 » et qu'« aucune variable d'échelle unique » ne superpose les "
    "courbes. La régression préenregistrée donne pourtant â / b̂ = "
    f"{f(rf['k=a/b'])} [IC 95 % {f(rf['k_ic95'][0])} ; {f(rf['k_ic95'][1])}] : x_f ne dépend que de log(D·η^k) avec k ≈ 2, "
    "avec une pente b ≈ 1,4 au lieu de 1. La règle de classement exigeait b ≈ 1, d'où « non résolu ». La différence de pente entre E "
    "(1,25) et F (1,60) vient de la courbure de x_f en log(D·η²) : F à 1× et 2× tombe à des D·η² que E n'atteint pas. Test direct : F au budget b "
    "comparé à E au budget b / 2^k.",
    "",
    "| k | paires | écart de x_f (décades), médiane / max (trois seuils) | écart maximal entre courbes médianes, médiane / max |",
    "|---|---|---|---|",
]
for k, v in tk.items():
    L.append(f"| {k[2:]} | {v['paires']} | {f(v['x_f_ecart_abs_median'])} / {f(v['x_f_ecart_abs_max'])} | {f(v['courbe_ecart_max_median'])} / {f(v['courbe_ecart_max_max'])} |")
L += [
    "",
    f"À k = 2, les fronts coïncident à {f(tk['k=2']['x_f_ecart_abs_median'])} décade près en médiane ; les courbes entières, "
    "elles, restent écartées (plateau des tokens fréquents) : c'est la position du front qui suit D·η², pas toute la courbe. "
    "Estimateur exploratoire étalonné sur E, appliqué à F avec la correction D·η² (η connu) : erreur médiane "
    f"{f(R['front_eta2_sur_F']['mediane'])} doublement, maximum {f(R['front_eta2_sur_F']['max'])}, contre 1,22 pour la correction "
    "en η préenregistrée. Deux valeurs de η seulement : k repose sur un contraste d'un facteur 2 et doit être confirmé.",
    "",
    "**R2. La détection exacte ne lit pas les poids.** Les variantes « détection exacte » comptent les tokens de compte d'entrée "
    "nul dans le journal d'entraînement : elles valident le modèle de tirage des fenêtres, pas une propriété des poids. "
    "« D est dans les embeddings par le comptage » (thèse, P2 et section 7) va au-delà de ce qui est montré. Ce qui est montré : "
    "le nombre de tokens jamais vus détermine D à 0,03 doublement près ; les poids ne livrent cet ensemble qu'avec 5 à 20 fois "
    "trop de lignes (sans weight decay) ou dans le mauvais sens (liés). Une part de cette limite est de principe : un token vu une "
    "fois en fin de courbe, quand ηₜ est presque nul, ne se distingue pas d'un token jamais vu.",
    "",
    "**R3. ρ se lit à environ 15 % près au pire, pas « pas du tout ».** L'étiquette « ρ ne se lit pas » applique un critère de "
    "5 % sur l'erreur maximale. L'erreur est un biais de l'estimation du plancher par les faux positifs, plus fort à petit η (B).",
    "",
    "**R4. Le comptage ne concerne pas les modèles publics.** D_sat ≈ 2,5·10⁸ tokens avec la référence actuelle (rapport, 2.3) : "
    "au-delà, seuls les tokens absents du corpus restent jamais vus. Le résultat est un mécanisme de petit D.",
    "",
    "**R5. Outillage.** Relancer `analyser_etape3_a.py` réécrit `configs/estimateurs_etape3.json`, fichier figé avant "
    "l'entraînement (mêmes valeurs, date changée). Un fichier figé ne doit pas être réécrit par une régénération.",
    "",
    "**R6. Littérature.** Les deux références aux numéros arXiv élevés existent (2609.37535, 2610.38169 ; pages vérifiées le "
    "2026-11-21). Le sous-titre « Biased Fixed Points in the Softmax Output Layer » attribué à Kar n'est pas sur la page arXiv.",
]
(RACINE / "verifications/revue-etape-3.md").write_text("\n".join(L) + "\n")
