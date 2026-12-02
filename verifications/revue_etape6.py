"""Revérification de l'étape 6.

N'importe ni src/odometre ni aucun script des étapes 3 à 6 (etape3_commun à etape6_commun, figer_etape6,
analyser_etape6, extraire_poids_etape6, enchainer_etape6) : état des lignes, front, loi, courbes de taux, prédictions,
règles, β, ordre des fenêtres et courbe d'OLMo 7B April 2024 sont réécrits ici. Données lues : runs/{N,S,K,L,E}_*,
poids_publics/olmo7b-0424/, data/prep/train.bin (comptes de K), frequences/, et comme données les fichiers figés
(configs/front_etape4.json, configs/etape6_fige.json) et les valeurs du rapport (rapports/etape-6-valeurs.json).

1. Chronologie : préenregistrement, tests, lancements, lectures des poids publics, commits pendant les runs.
2. A1, A2 : fronts recalculés ; prédictions recalculées depuis la courbe de chaque recette ; règles et IC.
3. A3 : β recalculé (pente à effets fixes par budget, IC par cellules) ; règle de l'étape 5 sur K ; L à 8×.
   Accumulation : comptes d'exposition de K recalculés depuis l'ordre des fenêtres, permutation réécrite ici.
4. B : ρ̂ d'OLMo 0424 recalculé ; ρ publié recalculé sur une transcription indépendante de la courbe.
5. Sans loi : fronts de N, S, K et L moins celui de E au même budget, par budget.
Écrit verifications/revue-etape-6.json et verifications/revue-etape-6.md (reproductions, puis constats, écrits après les
résultats).

    uv run python verifications/revue_etape6.py
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[1]
RUNS = RACINE / "runs"
PP = RACINE / "poids_publics" / "olmo7b-0424"
VAL = json.loads((RACINE / "rapports/etape-6-valeurs.json").read_text())
FIG = json.loads((RACINE / "configs/etape6_fige.json").read_text())
LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())["lois"]
PLAN = yaml.safe_load((RACINE / "configs/plan_etape6.yaml").read_text())
c_ref = np.load(RACINE / "frequences/comptes_ref.npy").astype(float)
f_ref = c_ref / c_ref.sum()
GRAINE, NB = 20261130, 10000


def git(*a):
    return subprocess.run(["git", *a], cwd=RACINE, capture_output=True, text=True).stdout.strip()


# --- définitions (préenregistrement de l'étape 3, section 3 ; étape 4, section 2) ------------------------------------

def plancher(n):
    q = np.quantile(n, 0.005)
    sel = n[(n >= q * math.exp(-0.05)) & (n <= q * math.exp(0.30))]
    return float(np.median(sel))


def courbe(s, f, pas=0.25, n_min=30):
    ok = f > 0
    lx = np.log10(f[ok])
    k = np.floor(lx / pas).astype(int)
    cen, med = [], []
    for b in range(k.min(), k.max() + 1):
        m = k == b
        if m.sum() >= n_min:
            cen.append((b + 0.5) * pas)
            med.append(float(np.median(s[ok][m])))
    return np.array(cen), np.array(med)


def front(cen, med, s_star=0.25):
    if len(med) == 0 or med[0] >= s_star:
        return math.nan
    for i in range(1, len(med)):
        if med[i - 1] < s_star <= med[i]:
            return float(cen[i - 1] + (s_star - med[i - 1]) * (cen[i] - cen[i - 1]) / (med[i] - med[i - 1]))
    return math.nan


def predire(loi, lq):
    L, M = np.array(loi["niveaux"]), np.array(loi["moyennes"])
    if lq <= L[0]:
        return float(M[0] + (lq - L[0]) * (M[1] - M[0]) / (L[1] - L[0]))
    if lq >= L[-1]:
        return float(M[-1] + (lq - L[-1]) * (M[-1] - M[-2]) / (L[-1] - L[-2]))
    return float(np.interp(lq, L, M))


def inverser(loi, x):
    L, M = np.array(loi["niveaux"])[::-1], np.array(loi["moyennes"])[::-1]
    if x <= M[0]:
        return float(L[0] + (x - M[0]) * (L[1] - L[0]) / (M[1] - M[0]))
    if x >= M[-1]:
        return float(L[-1] + (x - M[-1]) * (L[-1] - L[-2]) / (M[-1] - M[-2]))
    return float(np.interp(x, M, L))


def taux_cosinus(pas, eta, frac=0.05):
    """Échauffement linéaire puis cosinus jusqu'à zéro (src/odometre/courbe.py, réécrit)."""
    c = max(1, round(frac * pas))
    t = np.arange(pas)
    return np.where(t < c, eta * (t + 1) / c, eta * 0.5 * (1 + np.cos(np.pi * (t - c) / (pas - c))))


def fronts_run(chemin):
    n = np.load(chemin / "lignes_replie.npz")["normes_emb"].astype(float)
    s = np.log(n / plancher(n))
    cen, med = courbe(s, f_ref)
    return {str(x): front(cen, med, x) for x in (0.1, 0.25, 0.5)}, s, cen, med


def mediane_ic(v, groupes, rng):
    """Médiane de |v| et IC à 95 % : rééchantillonnage des groupes (même procédure que le préenregistrement)."""
    a = np.abs(np.asarray(v, float))
    a[~np.isfinite(a)] = np.inf
    g = np.asarray([str(x) for x in groupes])
    uniq = sorted(set(g))
    idx = [np.where(g == u)[0] for u in uniq]
    meds = np.array([np.median(np.concatenate([a[idx[i]] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(NB)])
    return float(np.median(a)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975)), float(np.max(a))


def beta_fe(y, lb, bb):
    yc, xc = y.copy(), lb.copy()
    for b in np.unique(bb):
        m = bb == b
        yc[m] -= yc[m].mean()
        xc[m] -= xc[m].mean()
    return float((xc * yc).sum() / (xc * xc).sum())


R: dict = {}

# --- 1. chronologie -------------------------------------------------------------------------------------------------
c_pre = git("log", "--diff-filter=A", "--format=%H %cI", "--", "preenregistrement-etape-6.md").splitlines()[-1].split()
lanc = []
for r in PLAN["runs"]:
    f = RUNS / r["nom"] / "lancement.json"
    if f.exists():
        lanc += [(l["date"], r["nom"], l["commit"]) for l in json.loads(f.read_text())]
man_B = json.loads((PP / "manifeste.json").read_text()) if (PP / "manifeste.json").exists() else {"checkpoints": []}
R["chronologie"] = {
    "preenregistrement": c_pre, "premier_lancement": min(lanc)[0] if lanc else None, "dernier_lancement": max(lanc)[0] if lanc else None,
    "commits_des_lancements": sorted({c[:7] for _, _, c in lanc}),
    "premiere_lecture_poids_publics": min((x["date"] for x in man_B["checkpoints"]), default=None),
    "fige_inchange": git("diff", c_pre[0], "HEAD", "--stat", "--", "configs/etape6_fige.json", "preenregistrement-etape-6.md") == "",
}
fins = []
for r in PLAN["runs"]:
    f = RUNS / r["nom"] / "resultat.json"
    if f.exists():
        res = json.loads(f.read_text())
        dern = max(l["date"] for l in json.loads((RUNS / r["nom"] / "lancement.json").read_text()))
        fins.append(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.mktime(time.strptime(dern, "%Y-%m-%d %H:%M:%S")) + res["duree_s"])))
R["chronologie"]["fin_du_dernier_run_au_plus_tot"] = max(fins) if fins else None
if lanc:
    commits = [l.split(" ", 1) for l in git("log", "--all", "--format=%h %cd", "--date=format-local:%Y-%m-%d %H:%M:%S").splitlines()]
    R["chronologie"]["commits_pendant_les_runs"] = sorted(h for h, d in commits if min(lanc)[0] <= d <= max(fins))
tests = json.loads((RACINE / "verifications/tests/2026-11-30_001058_a3c22b4.json").read_text())
R["chronologie"]["tests"] = {"reussi": tests["reussi"], "resume": tests["resume"], "commit": tests["commit"][:7],
                            "contient_test_etape6": subprocess.run(["git", "cat-file", "-e", f"{tests['commit']}:tests/test_etape6.py"], cwd=RACINE).returncode == 0}

# --- 2 et 3. partie A -----------------------------------------------------------------------------------------------
rng = np.random.default_rng(GRAINE)
cfgE = {"pas_unite": 1000, "lot": 16}
A = {"runs": {}}
for r in PLAN["runs"]:
    d = RUNS / r["nom"]
    if not (d / "lignes_replie.npz").exists():
        continue
    cfg = yaml.safe_load((RACINE / r["config"]).read_text())
    b, eta, niv = r["facteur"], r["eta"], r["niveau"]
    pas, lot = cfg["budget"]["pas_unite"] * b, cfg["budget"]["lot"]
    t, tE = taux_cosinus(pas, eta), taux_cosinus(1000 * b, eta)
    t_log = np.load(d / "taux.npy")
    D = pas * lot * 256
    base = math.log10(D * eta ** 2)
    s2, s2E = float((t ** 2).sum()), float((tE ** 2).sum())
    if niv in ("K", "L"):
        lq = {"tokens": base + math.log10(lot * s2 / (16 * s2E)), "carres_seuls": base + math.log10(s2 / s2E)}
    elif niv == "N":
        lq = {"coordonnee": base, "ligne": base - math.log10(2)}
    else:
        lq = {"marche": base - 2 * math.log10(2), "sans_sigma": base}
    fr, s, cen, med = fronts_run(d)
    A["runs"][r["nom"]] = {"niveau": niv, "b": b, "groupe": f"{b}_{r['graine'] // 1000}", "front": fr, "logQ": lq,
                           "x_pred": {h: predire(LOI["0.25"], q) for h, q in lq.items()},
                           "taux_ecart_max": float(np.max(np.abs(t_log - t))), "D": D}
fige = {x["nom"]: x for x in FIG["A"]["runs"]}
A["ecart_predictions_au_fige"] = max((abs(v["x_pred"][h] - fige[n]["x_f"][h]["0.25"]) for n, v in A["runs"].items() for h in v["x_pred"]), default=math.nan)
val_runs = {x["nom"]: x for x in VAL.get("A", {}).get("runs", [])}
A["ecart_fronts_au_rapport"] = max((abs(v["front"][s_] - val_runs[n]["front"][s_]) for n, v in A["runs"].items() for s_ in v["front"]
                                    if n in val_runs and math.isfinite(v["front"][s_])), default=math.nan)
A["taux_ecart_max"] = max((v["taux_ecart_max"] for v in A["runs"].values()), default=math.nan)
A["regles"] = {}
for niv in ("N", "S", "K", "L"):
    rr = {n: v for n, v in A["runs"].items() if v["niveau"] == niv}
    if len(rr) < 2:
        continue
    A["regles"][niv] = {h: mediane_ic([v["front"]["0.25"] - v["x_pred"][h] for v in rr.values()], [v["groupe"] for v in rr.values()], np.random.default_rng(GRAINE))
                        for h in next(iter(rr.values()))["x_pred"]}
# β
rb = []
for x in FIG["beta"]["runs"]:
    d = RUNS / x["nom"]
    if not (d / "lignes_replie.npz").exists():
        continue
    fr, *_ = fronts_run(d)
    t = np.load(d / "taux.npy")
    rb.append((x, inverser(LOI["0.25"], fr["0.25"]) - math.log10(float((t ** 2).sum()))))
if len(rb) == len(FIG["beta"]["runs"]):
    y = np.array([v for _, v in rb]); lb = np.log10([x["lot_tokens"] for x, _ in rb]); bb = np.array([x["b"] for x, _ in rb])
    cel = np.array([f"{x['recette']}_{x['b']}" for x, _ in rb])
    idx = [np.where(cel == u)[0] for u in sorted(set(cel))]
    rg = np.random.default_rng(GRAINE)
    bs = np.array([beta_fe(y[(tir := np.concatenate([i[rg.integers(0, len(i), len(i))] for i in idx]))], lb[tir], bb[tir]) for _ in range(NB)])
    A["beta"] = {"beta": beta_fe(y, lb, bb), "ic95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                 "par_budget": {str(b): beta_fe(y[bb == b], lb[bb == b], bb[bb == b]) for b in FIG["beta"]["budgets"]}}
# accumulation : comptes de K depuis l'ordre des fenêtres (permutation réécrite : default_rng([graine, 7919]))
tok = np.memmap(RACINE / "data/prep/train.bin", dtype=np.uint16, mode="r")
n_fen = len(tok) // 257
A["comptes_K"] = {}
for r in PLAN["runs"]:
    if r["niveau"] != "K" or not (RUNS / r["nom"] / "expositions.npz").exists():
        continue
    pas, lot = 500 * r["facteur"], 32
    perm = np.random.default_rng([r["graine"], 7919]).permutation(n_fen)[:pas * lot]
    win = np.sort(perm)
    ent = np.zeros(50257, np.int64)
    for i0 in range(0, len(win), 4096):
        w = win[i0:i0 + 4096]
        X = np.stack([np.asarray(tok[i * 257:i * 257 + 256]) for i in w]).astype(np.int64)
        ent += np.bincount(X.ravel(), minlength=50257)
    ex = np.load(RUNS / r["nom"] / "expositions.npz")["entree"]
    A["comptes_K"][r["nom"]] = bool(np.array_equal(ent, ex))
fE = {}
for b in (1, 2, 4, 8):
    fE[b] = float(np.mean([fronts_run(RUNS / f"E_b{b:02d}_g{k}")[0]["0.25"] for k in (6, 7)]))
A["moins_E"] = {}
for n, v in A["runs"].items():
    A["moins_E"].setdefault(f"{v['niveau']}_{v['b']}", []).append(v["front"]["0.25"] - fE[v["b"]])
for b in (1, 2, 4):
    A["moins_E"].setdefault(f"L_{b}", [fronts_run(RUNS / f"L_b{b:02d}_g{k}")[0]["0.25"] - fE[b] for k in (10, 11)])
A["moins_E"] = {k: float(np.mean(v)) for k, v in A["moins_E"].items()}
R["A"] = A

# --- 4. partie B : courbe d'OLMo 7B April 2024, réécrite ---------------------------------------------------------------

def lr_olmo0424(tokens, eta=3e-4, tw=10_485_760_000, tm=3e12, af=0.1):
    if tokens < tw:
        return eta * (0.1 + 0.9 * tokens / tw)
    if tokens >= tm:
        return af * eta
    return af * eta + (1 - af) * eta * (1 + math.cos(math.pi * (tokens - tw) / (tm - tw))) / 2


Bv = {"checkpoints": []}
if (PP / "manifeste.json").exists():
    Bk = 1024 * 4096
    tmax = max(c["pas"] for c in FIG["B"]["checkpoints"])
    cs = np.concatenate([[0.0], np.cumsum([lr_olmo0424(k * Bk) for k in range(1, tmax + 1)])])
    delta = FIG["B"]["delta_detection"]
    rem = np.array(FIG["B"]["remplissage"])
    for c in FIG["B"]["checkpoints"][1:]:
        f = PP / f"{c['revision']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        det = z["uncos0"] <= delta
        rho = 0.1 * cs[c["pas"]]
        rho_hat = -math.log(float(np.median(z["rapport0"][det])))
        rho_rem = -math.log(float(np.median(z["rapport0"][rem])))
        Bv["checkpoints"].append({"pas": c["pas"], "rho_pub_revue": rho, "ecart_au_fige": abs(rho / c["rho_pub"]["code"] - 1), "rho_hat": rho_hat,
                                  "rho_remplissage": rho_rem, "rel_remplissage": rho_rem / rho - 1,
                                  "rel": rho_hat / rho - 1, "remplissage_detecte": bool(det[rem].all()), "n_detectes": int(det.sum())})
    if Bv["checkpoints"]:
        Bv["rel_max"] = max(abs(k["rel"]) for k in Bv["checkpoints"])
        Bv["ecart_rho_pub_max"] = max(k["ecart_au_fige"] for k in Bv["checkpoints"])
        Bv["rel_max_remplissage"] = max(abs(k["rel_remplissage"]) for k in Bv["checkpoints"])
        Bv["remplissage_toujours_detecte"] = all(k["remplissage_detecte"] for k in Bv["checkpoints"])
R["B"] = Bv

# --- comparaison au rapport -------------------------------------------------------------------------------------------
VA = VAL.get("A", {})
cle = {"mediane": 0, "ic_bas": 1, "ic_haut": 2, "max": 3}
R["ecart_regles_au_rapport"] = max((abs(v[i] - (VA["regles"][niv]["hypotheses"][h]["0.25"][k] if k in ("mediane", "max") else VA["regles"][niv]["hypotheses"][h]["0.25"]["ic95"][i - 1]))
                                    for niv, hh in A.get("regles", {}).items() for h, v in hh.items() for k, i in cle.items()), default=math.nan)
R["ecart_beta_au_rapport"] = (max(abs(A["beta"]["beta"] - VA["beta"]["beta"]), *(abs(a - b) for a, b in zip(A["beta"]["ic95"], VA["beta"]["ic95"])))
                              if "beta" in A and "beta" in VA.get("beta", {}) else math.nan)
R["ecart_B_au_rapport"] = abs(Bv.get("rel_max", math.nan) - VAL.get("B", {}).get("rel_max", math.nan))

(RACINE / "verifications/revue-etape-6.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))


def f(x, ff=".3f"):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, ff).replace(".", ",")


ch, me, bt, rg = R["chronologie"], A.get("moins_E", {}), A.get("beta", {}), A.get("regles", {})
fQ = VAL.get("X", {}).get("facteur_Q_tokens", {})
L = ["# Revérification de l'étape 6", "",
     f"Produite par `uv run python verifications/revue_etape6.py` (CPU, une dizaine de secondes) ; valeurs complètes dans `verifications/revue-etape-6.json`. "
     "Le script n'importe ni `src/odometre` ni aucun script des étapes 3 à 6 : définitions du front, loi, courbes de taux, prédictions, règles, β, "
     f"ordre des fenêtres de K et courbe d'OLMo 7B April 2024 sont réécrits ici. Faite le {time.strftime('%Y-%m-%d')}, après les résultats.", "",
     "## Reproduit", "",
     f"- **Chronologie.** Préenregistrement commité le {ch['preenregistrement'][1][:19].replace('T', ' ')} (`{ch['preenregistrement'][0][:7]}`) ; "
     f"passage de tests enregistré au commit `{ch['tests']['commit']}` ({ch['tests']['resume']}, tests de l'étape 6 inclus : {'oui' if ch['tests']['contient_test_etape6'] else 'non'}) ; "
     f"premier lancement {ch['premier_lancement']}, dernier {ch['dernier_lancement']}, tous au commit {', '.join('`' + c + '`' for c in ch['commits_des_lancements'])} ; "
     f"fin du dernier run vers {ch['fin_du_dernier_run_au_plus_tot']}. Commits pendant les runs : {', '.join(ch.get('commits_pendant_les_runs') or []) or 'aucun'}. "
     f"Première lecture d'un poids public enregistrée : {ch['premiere_lecture_poids_publics']} (une première tentative, interrompue au premier tenseur, a eu lieu entre le préenregistrement et 00:30 ; "
     f"journal `journaux/etape6_extraction.log`), après le préenregistrement. Fichiers figés inchangés depuis : {'oui' if ch['fige_inchange'] else 'non'}.",
     f"- **A : mesures.** Fronts recalculés sur les {len(A['runs'])} runs : écart maximal au rapport {f(A['ecart_fronts_au_rapport'], '.1e')} décade. "
     f"Prédictions recalculées depuis la courbe de chaque recette : écart maximal au fichier figé {f(A['ecart_predictions_au_fige'], '.1e')}. "
     f"Courbes de taux journalisées contre la courbe réécrite : {f(A['taux_ecart_max'], '.1e')} au plus. "
     f"Comptes d'exposition de K recalculés depuis l'ordre des fenêtres (permutation réécrite) : identiques au bit près sur {sum(A['comptes_K'].values())} runs sur {len(A['comptes_K'])}.",
     f"- **A : règles.** Écart maximal au rapport sur les médianes, IC et maximums : {f(R['ecart_regles_au_rapport'], '.1e')}. "
     + " ; ".join(f"{niv} : " + ", ".join(f"{h} {f(v[0])} [{f(v[1])} ; {f(v[2])}]" for h, v in hh.items()) for niv, hh in rg.items()) + ".",
     f"- **A3 : β.** β̂ = {f(bt.get('beta'))} [{f(bt.get('ic95', [math.nan] * 2)[0])} ; {f(bt.get('ic95', [math.nan] * 2)[1])}] ; écart au rapport {f(R['ecart_beta_au_rapport'], '.1e')}. "
     f"Par budget : " + ", ".join(f"{b}× {f(v, '.3f')}" for b, v in bt.get("par_budget", {}).items()) + ".",
     f"- **B.** ρ̂ recalculé sur {len(Bv['checkpoints'])} checkpoints ; ρ publié recalculé sur une transcription indépendante du code d'OLMo (échauffement depuis 0,1·η, "
     f"pas k au taux lr(k·B)) : écart au ρ figé {f(Bv.get('ecart_rho_pub_max', math.nan), '.1e')} au plus ; erreur relative maximale de ρ̂ {f(100 * Bv.get('rel_max', math.nan), '.3f')} %, "
     f"écart au rapport {f(R['ecart_B_au_rapport'], '.1e')}. Lignes de remplissage détectées à chaque checkpoint : {'oui' if Bv.get('remplissage_toujours_detecte') else 'non'} ; "
     f"ρ̂ des 24 seules lignes de remplissage : erreur au plus {f(100 * Bv.get('rel_max_remplissage', math.nan), '.3f')} %.",
     "", "## Constats", "",
     "Écrits après les résultats.", "",
     f"**R1. A3 : la règle retient tokens par pas × Σηₜ², l'exposant exact 1 est rejeté, et l'écart dépend du budget.** β̂ = {f(bt.get('beta'))} est dans la tolérance "
     f"[0,75 ; 1,25] et loin de 0 ; la borne haute de son IC, {f(bt.get('ic95', [math.nan] * 2)[1])}, est sous 1. L'IC ne rééchantillonne que les graines dans chaque cellule : "
     "il mesure le bruit entre graines, pas l'erreur de la loi F (que les constantes par budget absorbent). Le fait principal est la tendance par budget, "
     f"de {f(bt.get('par_budget', {}).get('1'), '.2f')} à 1× à {f(bt.get('par_budget', {}).get('8'), '.2f')} à 8×. Elle se voit sans loi : front de K moins celui de E au même budget, "
     + ", ".join(f"{b}× {f(me.get(f'K_{b}'), '+.3f')}" for b in (1, 2, 4, 8)) + " décade ; L moins E, "
     + ", ".join(f"{b}× {f(me.get(f'L_{b}'), '+.3f')}" for b in (1, 2, 4, 8)) + ". "
     "Tokens par pas × Σηₜ² prédit 0 pour les deux ; Σηₜ² seul prédit de l'ordre de +0,4 décade pour K et −0,4 pour L. "
     "À 8×, les trois lots coïncident à moins de 0,04 décade. Pour l'article : « à tokens égaux, le front dépend du lot comme tokens par pas × Σηₜ² au plus grand budget "
     f"(β̂ = {f(bt.get('par_budget', {}).get('8'), '.2f')}) ; aux petits budgets, moins que proportionnellement ; le critère préenregistré est rempli, la proportionnalité exacte ne l'est pas ».",
     f"**R2. A1 tient, de peu, à cause du budget 1×.** La borne haute de l'IC de pas par coordonnée vaut {f(rg.get('N', {}).get('coordonnee', [math.nan] * 4)[2])}, à "
     f"{f(0.10 - rg.get('N', {}).get('coordonnee', [math.nan] * 4)[2])} du seuil. Sans loi, N moins E vaut " + ", ".join(f"{b}× {f(me.get(f'N_{b}'), '+.3f')}" for b in (1, 2, 4))
     + " décade : un écart de 0,1 décade au plus petit budget, qui se referme ensuite. Pas par ligne prédisait +0,36 à +0,47 décade : la largeur ne compte pas comme le déplacement d'une ligne entière. "
     "L'issue est robuste contre la concurrente ; elle l'est moins contre le seuil.",
     f"**R3. A2 est le test le plus net de l'étape.** Sur six runs, écart absolu au plus {f(rg.get('S', {}).get('marche', [math.nan] * 4)[3])} décade, pour une séparation de 0,77 à 1,16 décade "
     f"entre les deux hypothèses ; sans loi, S moins E vaut " + ", ".join(f"{b}× {f(me.get(f'S_{b}'), '+.3f')}" for b in (1, 2, 4)) + " décade, et la loi F lue à Q / 4 donne ces "
     "décalages sans paramètre. Réserve : σ_init multiplie toutes les matrices ; le test ne dit pas si c'est la norme initiale des lignes seule qui compte.",
     f"**R4. B ne dépend pas de la détection des lignes ordinaires.** Les 24 lignes de remplissage, qui ne peuvent pas être vues, donnent à elles seules ρ̂ à "
     f"{f(100 * Bv.get('rel_max_remplissage', math.nan), '.3f')} % près. Le 1 − cos des lignes de remplissage reste de l'ordre de l'arrondi float32 simulé. "
     f"La transcription usuelle (échauffement depuis 0) s'écarte de {f(100 * VAL['B']['checkpoints'][0]['rel_a'], '.0f')} % au pas 1 000 et de "
     f"{f(100 * VAL['B']['checkpoints'][-1]['rel_a'], '.2f')} % au pas 400 000 : chez OLMo, c'est l'échauffement que les poids départagent, "
     "chez Pythia c'était la fin de la courbe.",
     "**R5. Écarts de procédure, sans effet sur les issues.** (a) Les scripts d'analyse et de revue ont été écrits pendant l'entraînement, dans un dossier non suivi (pour ne pas "
     "salir les lancements), et ne sont commités qu'après les résultats : leur antériorité n'est attestée que par les dates des fichiers et la transcription, pas par git. "
     "(b) La partie B a été lue et analysée pendant l'entraînement de A ; aucune valeur de A n'en dépend. (c) Hibernation de la machine pendant N_b04_g12 : le processus a repris en "
     "mémoire ; les critères de chaîne au bit près sont remplis pour ce run. (d) Extraction d'OLMo achevée par une enveloppe non suivie (requêtes de 8 Mo, 30 essais), réglages reportés "
     "ensuite dans le script ; les empreintes SHA-256 des octets lus sont dans le manifeste."]
i0 = L.index("Écrits après les résultats.") + 2
L = L[:i0] + [x for c in L[i0:] for x in (c, "")][:-1]
(RACINE / "verifications/revue-etape-6.md").write_text("\n".join(L) + "\n")
print(json.dumps({"chronologie": R["chronologie"], "A_ecarts": {k: A.get(k) for k in ("ecart_predictions_au_fige", "ecart_fronts_au_rapport", "taux_ecart_max")},
                  "regles": A.get("regles"), "beta": A.get("beta"), "comptes_K": A.get("comptes_K"),
                  "B": {k: Bv.get(k) for k in ("rel_max", "ecart_rho_pub_max")}}, ensure_ascii=False, indent=1, default=float))
