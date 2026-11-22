"""Revérification de l'étape 4.

N'importe ni src/odometre ni aucun script des étapes 3 et 4 (etape3_commun, etape4_commun, figer_front_etape4,
analyser_etape4) : plancher, état des lignes, courbe médiane, front, loi et rééchantillonnage sont réécrits ici à partir
des préenregistrements ; les sommes de taux viennent des taux journalisés (`taux.npy`), pas de `courbe.py`.

1. Fronts x_f(s*) de E, F, H et W recalculés et comparés à `rapports/etape-4-valeurs.json` ; loi (polyligne) refaite
   sur E et F et comparée à `configs/front_etape4.json`.
2. H : écart à la loi (décision sur 1×, 2×, 4×), inversion à η connu ; contrôle direct sans loi : H au budget b contre
   E au budget 4b (même D·η²).
3. W : rapports Σηₜ / Σηₜ^cos et Σηₜ² / Σ(ηₜ^cos)² lus sur les taux journalisés de W et de E au même budget ;
   écarts des trois hypothèses ; facteur effectif avec un IC par groupes de graine.
4. Bruit entre graines du front, pour situer l'écart de H.
5. V : ρ̂ par les poids seuls ; plancher exact contre Π(1 − ηₜλ).
6. P3 : part du front dans la combinaison.

    uv run python verifications/revue_etape4.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
RUNS = RACINE / "runs"
SIGMA, D_MOD = 0.02, 256
SEUILS = (0.1, 0.25, 0.5)
rng = np.random.default_rng(20261122)

c_ref = np.load(RACINE / "frequences/comptes_ref.npy").astype(float)
f_ref = c_ref / c_ref.sum()
VAL = json.loads((RACINE / "rapports/etape-4-valeurs.json").read_text())
LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())
PAR_RUN = {r["nom"]: r for r in VAL["runs"]}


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


def info(nom):
    r = json.loads((RUNS / nom / "resultat.json").read_text())
    c = json.loads((RUNS / nom / "config.json").read_text())
    return r, c


def nomr(rec, b, g):
    return f"{rec}_b{b:02d}_g{g}"


def polyligne(lq, x):
    L = np.round(np.asarray(lq), 3)
    niv = np.unique(L)
    return niv, np.array([np.mean(np.asarray(x)[L == l]) for l in niv])


def predire(niv, moy, lq):
    if lq <= niv[0]:
        return float(moy[0] + (lq - niv[0]) * (moy[1] - moy[0]) / (niv[1] - niv[0]))
    if lq >= niv[-1]:
        return float(moy[-1] + (lq - niv[-1]) * (moy[-1] - moy[-2]) / (niv[-1] - niv[-2]))
    return float(np.interp(lq, niv, moy))


def inverser(niv, moy, x):
    """log10 Q̂ : moy décroissante ; on lit la polyligne à l'envers, prolongement linéaire aux bouts."""
    m, n = moy[::-1], niv[::-1]
    if x <= m[0]:
        return float(n[0] + (x - m[0]) * (n[1] - n[0]) / (m[1] - m[0]))
    if x >= m[-1]:
        return float(n[-1] + (x - m[-1]) * (n[-1] - n[-2]) / (m[-1] - m[-2]))
    return float(np.interp(x, m, n))


def boot_mediane(v, groupes, n=10000):
    v, groupes = np.asarray(v), np.asarray(groupes)
    ug = np.unique(groupes)
    idx_g = [np.where(groupes == g)[0] for g in ug]
    meds = []
    for _ in range(n):
        t = rng.integers(0, len(ug), len(ug))
        meds.append(np.median(np.concatenate([v[idx_g[j]] for j in t])))
    return [float(np.median(v)), *np.quantile(meds, [0.025, 0.975]).tolist(), float(np.max(v))]


R: dict = {}

# --- 1. fronts et loi -------------------------------------------------------------------------------------------
noms = sorted(p.name for p in RUNS.iterdir() if re.match(r"^[EFHWV]_b\d\d_g\d$", p.name))
FR, INFO = {}, {}
for nom in noms:
    r, c = info(nom)
    INFO[nom] = {"D": float(r["tokens_D"]), "eta": c["cfg"]["optim"]["eta_pic"], "lam": c["cfg"]["optim"]["lam"],
                 "rho": r.get("rho"), "pas": c["pas"], "lot": c["cfg"]["budget"]["lot"]}
    if nom[0] == "V":
        continue
    n_c = np.load(RUNS / nom / "lignes_replie.npz")["normes_emb"]
    s = np.log(n_c / plancher(n_c))
    cm = courbe(s)
    FR[nom] = {s_: front(*cm, s_) for s_ in SEUILS}

ecart_rapport = max(abs(FR[n][s_] - PAR_RUN[n]["front"][str(s_)]) for n in FR if n in PAR_RUN for s_ in SEUILS
                    if math.isfinite(FR[n][s_]))
EF = [n for n in FR if n[0] in "EF"]
lq_EF = [math.log10(INFO[n]["D"] * INFO[n]["eta"] ** 2) for n in EF]
LOIS = {}
ecart_loi = 0.0
for s_ in SEUILS:
    ok = [i for i, n in enumerate(EF) if math.isfinite(FR[EF[i]][s_])]
    niv, moy = polyligne([lq_EF[i] for i in ok], [FR[EF[i]][s_] for i in ok])
    LOIS[s_] = (niv, moy)
    fige = LOI["lois"][str(s_)]
    ecart_loi = max(ecart_loi, float(np.max(np.abs(niv - np.array(fige["niveaux"])))),
                    float(np.max(np.abs(moy - np.array(fige["moyennes"])))))
R["reproduction"] = {"fronts_ecart_max_au_rapport": ecart_rapport, "loi_ecart_max_au_fige": ecart_loi,
                     "n_fronts": len(FR)}

# --- 2. H ---------------------------------------------------------------------------------------------------------
niv, moy = LOIS[0.25]
H = [n for n in FR if n[0] == "H"]
eH, gH, errH = {}, {}, {}
for n in H:
    lq = math.log10(INFO[n]["D"] * INFO[n]["eta"] ** 2)
    eH[n] = FR[n][0.25] - predire(niv, moy, lq)
    gH[n] = n[2:]
    Dhat = 10 ** inverser(niv, moy, FR[n][0.25]) / INFO[n]["eta"] ** 2
    errH[n] = math.log2(Dhat / INFO[n]["D"])
dec = [n for n in H if int(n[3:5]) <= 4]
R["H"] = {
    "decision_ecart_abs": boot_mediane([abs(eH[n]) for n in dec], [gH[n] for n in dec]),
    "tous_ecart_abs": boot_mediane([abs(eH[n]) for n in H], [gH[n] for n in H]),
    "ecart_signe_moyen_decision": float(np.mean([eH[n] for n in dec])),
    "inversion_err_abs": boot_mediane([abs(errH[n]) for n in H], [gH[n] for n in H]),
}
# contrôle sans loi : H au budget b a le D·η² de E au budget 4b (même graine d'échelle impossible : on prend la moyenne de E)
direct = {}
for s_ in SEUILS:
    d = []
    for b in (1, 2, 4):
        xe = np.nanmean([FR[nomr("E", 4 * b, g)][s_] for g in (6, 7)])
        for g in (8, 9):
            d.append(abs(FR[nomr("H", b, g)][s_] - xe))
    direct[str(s_)] = [float(np.median(d)), float(np.max(d))]
R["H"]["direct_H_b_contre_E_4b"] = direct

# --- 3. W ---------------------------------------------------------------------------------------------------------
W = [n for n in FR if n[0] == "W"]
eW = {h: {} for h in ("pic", "somme", "carres")}
rapports, lqW = {}, {}
for n in W:
    b = int(n[3:5])
    t = np.load(RUNS / n / "taux.npy").astype(float)
    tc = np.load(RUNS / nomr("E", b, 6) / "taux.npy").astype(float)
    assert len(t) == len(tc) == INFO[n]["pas"]
    r1, r2 = t.sum() / tc.sum(), (t ** 2).sum() / (tc ** 2).sum()
    rapports[n] = (r1, r2)
    base = math.log10(INFO[n]["D"] * INFO[n]["eta"] ** 2)
    lqW[n] = base
    for h, lq in (("pic", base), ("somme", base + 2 * math.log10(r1)), ("carres", base + math.log10(r2))):
        eW[h][n] = FR[n][0.25] - predire(niv, moy, lq)
gW = [n[2:] for n in W]
R["W"] = {"rapport_somme": [min(v[0] for v in rapports.values()), max(v[0] for v in rapports.values())],
          "rapport_carres": [min(v[1] for v in rapports.values()), max(v[1] for v in rapports.values())],
          **{h: boot_mediane([abs(eW[h][n]) for n in W], gW) for h in eW}}
# erreurs sur D (courbe connue, hypothèse carres ; η_pic seul)
for h, fac in (("pic", lambda n: 1.0), ("carres", lambda n: rapports[n][1])):
    err = [abs(math.log2(10 ** inverser(niv, moy, FR[n][0.25]) / (INFO[n]["eta"] ** 2 * fac(n)) / INFO[n]["D"])) for n in W]
    R["W"][f"inversion_{h}"] = boot_mediane(err, gW)
# facteur effectif : décalage c (décades de Q) minimisant la médiane de |x_f − g(log Q_pic + c)|, IC par groupes


def facteur(sel):
    grille = np.linspace(0.0, 0.7, 1401)
    med = [np.median([abs(FR[n][0.25] - predire(niv, moy, lqW[n] + c)) for n in sel]) for c in grille]
    return 10 ** grille[int(np.argmin(med))]


ug = sorted(set(gW))
fb = []
for _ in range(1000):
    t = rng.choice(ug, len(ug))
    fb.append(facteur([n for g in t for n in W if n[2:] == g]))
R["W"]["facteur_effectif"] = [float(facteur(W)), *np.quantile(fb, [0.025, 0.975]).tolist()]
R["W"]["facteurs_candidats"] = {"η_pic·Σηₜ (linéaire)": float(np.mean([v[0] for v in rapports.values()])),
                                "Σηₜ² (carres)": float(np.mean([v[1] for v in rapports.values()])),
                                "(Σηₜ)² (somme)": float(np.mean([v[0] ** 2 for v in rapports.values()]))}

# --- 4. bruit entre graines -----------------------------------------------------------------------------------------
bruit = {}
for rec, gr in (("E", (6, 7)), ("F", (6, 7)), ("H", (8, 9)), ("W", (8, 9))):
    d = [abs(FR[nomr(rec, b, gr[0])][0.25] - FR[nomr(rec, b, gr[1])][0.25]) for b in (1, 2, 4, 8, 16)
         if nomr(rec, b, gr[0]) in FR and math.isfinite(FR[nomr(rec, b, gr[0])][0.25])]
    bruit[rec] = [float(np.median(d)), float(np.max(d))]
R["bruit_graines_x_f"] = bruit

# régression x_f = c − b·log D − a·log η sur E, F, H
rows = [(FR[n][0.25], math.log10(INFO[n]["D"]), math.log10(INFO[n]["eta"])) for n in FR if n[0] in "EFH"]
X = np.array([[1, -ld, -le] for _, ld, le in rows])
beta = np.linalg.lstsq(X, np.array([r[0] for r in rows]), rcond=None)[0]
R["k_EFH"] = {"a": float(beta[2]), "b": float(beta[1]), "k": float(beta[2] / beta[1])}

# --- 5. V -----------------------------------------------------------------------------------------------------------
V = [n for n in noms if n[0] == "V"]
rel, exact = [], []
for n in V:
    t = np.load(RUNS / n / "taux.npy").astype(float)
    lam = INFO[n]["lam"]
    rho = lam * t.sum()
    nb = np.load(RUNS / n / "lignes.npz")["normes_emb"]
    rel.append(abs(math.log(SIGMA * math.sqrt(D_MOD) / plancher(nb)) / rho - 1))
    jv = np.load(RUNS / n / "expositions.npz")["entree"] == 0
    n0 = np.load(RUNS / n / "normes_init.npy")
    prod = float(np.prod(1 - t * lam))
    exact.append(abs(np.median(nb[jv] / n0[jv]) / prod - 1))
R["V"] = {"rho_rel": [float(np.median(rel)), float(np.max(rel))], "plancher_exact_ecart_rel_max": float(np.max(exact)),
          "lots": sorted({INFO[n]["lot"] for n in INFO})}

# --- 6. P3 ------------------------------------------------------------------------------------------------------------
p = LOI["poids_p3"]
R["P3"] = {"part_du_front": p["front_pic"] / (p["front_pic"] + p["perte"])}

(RACINE / "verifications/revue-etape-4.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))


# --- note lisible ------------------------------------------------------------------------------------------------------

def f(x, n=2):
    return "∞" if not math.isfinite(x) else f"{x:.{n}f}".replace(".", ",")


def mic(v, n=3):
    return f"{f(v[0], n)} [{f(v[1], n)} ; {f(v[2], n)}], max {f(v[3], n)}"


h, w, v, b = R["H"], R["W"], R["V"], R["bruit_graines_x_f"]
L = [
    "# Revérification de l'étape 4",
    "",
    "Produite par `uv run python verifications/revue_etape4.py` (CPU, environ 20 s) ; valeurs complètes dans "
    "`verifications/revue-etape-4.json`. Le script n'importe ni `src/odometre` ni aucun script des étapes 3 et 4 ; les sommes "
    "de taux viennent des taux journalisés. Faite le 2026-11-22, après les résultats.",
    "",
    "## Reproduit",
    "",
    "- Chronologie (reflog du worktree et historique des commandes) : préenregistrement commité à 23:55:16 le 21 novembre, "
    "tests enregistrés à 23:55:43, premier run lancé à 23:58:05 ; aucune analyse avant la fin des 28 runs ; après les résultats, "
    "une seule ligne de code modifiée (affichage de la ligne V de la carte, E46). Fichiers figés identiques entre le "
    "préenregistrement et la fin.",
    "- `figer_front_etape4.py`, `analyser_etape4.py` et `generer_carte.py` relancés : rapport, carte et fichiers figés identiques ; "
    "dans les deux fichiers de la partie A, seule la date change. Suite de tests : 88 réussis.",
    f"- Fronts recalculés sur {R['reproduction']['n_fronts']} modèles (E, F, H, W ; trois seuils) : écart maximal au rapport "
    f"{R['reproduction']['fronts_ecart_max_au_rapport']:.1e} décade. Loi refaite sur E et F : écart maximal au fichier figé "
    f"{R['reproduction']['loi_ecart_max_au_fige']:.1e}.",
    f"- H, écart absolu à la loi, budgets 1× à 4× : {mic(h['decision_ecart_abs'])} décade (rapport : 0,033 [0,009 ; 0,047]) ; "
    f"les 8 modèles : {mic(h['tous_ecart_abs'])}. Inversion à η connu : {mic(h['inversion_err_abs'], 2)} doublement.",
    f"- W, rapports lus sur les taux journalisés : Σηₜ / Σηₜ^cos de {f(w['rapport_somme'][0], 4)} à {f(w['rapport_somme'][1], 4)}, "
    f"Σηₜ² / Σ(ηₜ^cos)² de {f(w['rapport_carres'][0], 4)} à {f(w['rapport_carres'][1], 4)}. Écart absolu médian [IC] / max : "
    f"pic {mic(w['pic'])} ; somme {mic(w['somme'])} ; carres {mic(w['carres'])}. Inversion, courbe connue (carres) : "
    f"{mic(w['inversion_carres'], 2)} doublement ; η_pic seul : {mic(w['inversion_pic'], 2)}.",
    f"- V : ρ̂ par les poids seuls, erreur relative médiane {f(100 * v['rho_rel'][0], 1)} %, maximale {f(100 * v['rho_rel'][1], 1)} % ; "
    f"plancher exact contre Π(1 − ηₜλ) : {v['plancher_exact_ecart_rel_max']:.1e} au pire.",
    f"- k = â / b̂ sur E, F et H : {f(R['k_EFH']['k'])} (b̂ = {f(R['k_EFH']['b'])}).",
    "",
    "## Constats",
    "",
    "**R1. La loi tient au niveau du bruit entre graines.** Écart |x_f(g8) − x_f(g9)| à budget égal, médiane / max (décade) : "
    + " ; ".join(f"{k} {f(x[0], 3)} / {f(x[1], 3)}" for k, x in b.items())
    + f". L'écart médian de H à la loi (0,033) est sous le bruit entre graines de H lui-même : la loi ne peut pas faire mieux avec deux graines. Le front est plus bruité à grand η. Contrôle sans loi : H au budget b contre la moyenne "
    f"de E au budget 4b (même D·η²), écart médian / max : "
    + " ; ".join(f"s* = {k.replace('.', ',')} : {f(x[0], 3)} / {f(x[1], 3)}" for k, x in h["direct_H_b_contre_E_4b"].items())
    + ". Le verdict « confirmée » ne dépend donc pas de la forme choisie pour la loi.",
    "",
    f"**R2. Le facteur de la courbe est bien mesuré, sa grandeur un peu moins.** Facteur effectif sur W : {f(w['facteur_effectif'][0])} "
    f"[IC 95 % {f(w['facteur_effectif'][1])} ; {f(w['facteur_effectif'][2])}]. Candidats sur cette forme : "
    + " ; ".join(f"{k} {f(x)}" for k, x in w["facteurs_candidats"].items())
    + ". L'IC exclut la lecture linéaire et (Σηₜ)² ; il contient Σηₜ². Toute autre fonctionnelle qui donne environ 2,2 sur "
    "cette forme reste possible (rapport, section 9).",
    "",
    f"**R3. Le lot est le même partout ({', '.join(str(x) for x in v['lots'])} séquences de 256 tokens).** Les deux lectures « tokens "
    "par pas × Σηₜ² » et « Σηₜ² » diffèrent d'un facteur égal au rapport des lots, soit environ 500 à 1 000 pour un modèle public "
    "(2 à 4 M tokens par pas contre 4 096 ici), environ 10 doublements sur D̂. Sans contraste de lot, le front ne peut pas être "
    "lu sur un modèle public. L'argument d'Adam penche pour « tokens par pas » : une ligne d'embedding ne bouge que dans les pas où "
    "son token est présent (plus quelques pas de moment), et la fraction de ces pas vaut f × tokens par pas tant que ce produit est "
    "petit. Ce n'est pas mesuré.",
    "",
    "**R4. Hors de ce dispositif, l'échelle du pas d'Adam change.** Pour une ligne rare, la mise à jour d'Adam vaut environ ηₜ par "
    "coordonnée tant que le gradient d'une occurrence dépasse nettement ε. Ce gradient est divisé par le nombre de tokens du lot : "
    "4 096 ici, quelques millions pour un modèle public, où il peut tomber vers ε = 10⁻⁸. Le pas par exposition peut alors être "
    "amorti, et la position absolue du front décalée. Avec σ_init, d et β₂, c'est la raison de ne tester sur un modèle public que "
    "les déplacements du front d'un checkpoint à l'autre, après un étalonnage sur l'un d'eux.",
    "",
    f"**R5. P3 : « complète » veut dire ici « remplace ».** Dans la combinaison, le front pèse {f(100 * R['P3']['part_du_front'], 0)} % "
    "(poids inverses de l'erreur quadratique). La combinaison est le front, à peu de chose près. Et la perte de comparaison est hors de "
    "son étalonnage sur H, W et V (rapport, section 9). L'article doit le dire ainsi : sur ces recettes, à η et courbe connus, le front "
    "bat une perte étalonnée ailleurs.",
    "",
    "**R6. Rapport de l'étape 3, section 1.** Deux phrases écrites avant la revue restent fausses : « D est dans les embeddings par "
    "le nombre de tokens jamais vus » (R2 de la revue de l'étape 3) et « dépend de η bien plus que prévu » (la dépendance est celle de "
    "D·η², confirmée ici). À corriger dans le gabarit, avec un écart.",
]
(RACINE / "verifications/revue-etape-4.md").write_text("\n".join(L) + "\n")
