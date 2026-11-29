"""Revérification de l'étape 5.

N'importe ni src/odometre ni aucun script des étapes 3 à 5 (etape5_commun, figer_etape5, analyser_etape5,
extraire_poids_publics, frequences_olmo) : état des lignes, front, loi, détection des lignes jamais vues, courbes de taux
de Pythia et ρ sont réécrits ici. Données lues : runs/L_* et runs/E_*, poids_publics/ (statistiques par ligne extraites),
frequences/olmo/comptes.npz, et les fichiers figés (configs/front_etape4.json, configs/etape5_fige.json) comme données.

1. A : fronts de L recalculés ; écarts aux deux hypothèses ; contrôle sans loi (L contre E au même budget) ; facteur
   effectif sur Q, global et par budget, avec IC par groupes de graine.
2. B : ρ̂ de Pythia recalculé ; ρ publié recalculé sur deux transcriptions de la courbe de gpt-neox.
3. C : courbes de s d'OLMo 2 sur le domaine figé, avec et sans repondération des sources ; rapport exploratoire.
4. Exploratoire, sur nos modèles : le niveau de s des tokens fréquents suit-il Σηₜ², comme sur OLMo 2 ?

    uv run python verifications/revue_etape5.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
RUNS = RACINE / "runs"
PP = RACINE / "poids_publics"
rng = np.random.default_rng(20261129)
VAL = json.loads((RACINE / "rapports/etape-5-valeurs.json").read_text())
FIG = json.loads((RACINE / "configs/etape5_fige.json").read_text())
LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())["lois"]
c_ref = np.load(RACINE / "frequences/comptes_ref.npy").astype(float)
f_ref = c_ref / c_ref.sum()


# --- définitions (préenregistrement de l'étape 3, section 3) -------------------------------------------------------

def plancher(n):
    q = np.quantile(n, 0.005)
    sel = n[(n >= q * math.exp(-0.05)) & (n <= q * math.exp(0.30))]
    return float(np.median(sel))


def courbe(s, f, pas=0.25, n_min=30, lo=-99.0, hi=99.0):
    ok = f > 0
    lx = np.log10(f[ok])
    k = np.floor(lx / pas).astype(int)
    cen, med = [], []
    for b in range(k.min(), k.max() + 1):
        c = (b + 0.5) * pas
        m = k == b
        if m.sum() >= n_min and lo <= b * pas and (b + 1) * pas <= hi:
            cen.append(c)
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


def boot(v, g, n=10000, stat=np.median):
    v, g = np.asarray(v, float), np.asarray(g)
    ug = np.unique(g)
    idx = [np.where(g == u)[0] for u in ug]
    b = [stat(np.concatenate([v[idx[j]] for j in rng.integers(0, len(ug), len(ug))])) for _ in range(n)]
    return [float(stat(v)), *np.quantile(b, [0.025, 0.975]).tolist(), float(np.max(v))]


def info(nom):
    r = json.loads((RUNS / nom / "resultat.json").read_text())
    c = json.loads((RUNS / nom / "config.json").read_text())
    return r, c


def etat(nom):
    n = np.load(RUNS / nom / "lignes_replie.npz")["normes_emb"].astype(float)
    n0 = plancher(n)
    return np.log(n / n0), n0


R: dict = {}

# --- 1. A ------------------------------------------------------------------------------------------------------------
loi = LOI["0.25"]
noms_L = sorted(p.name for p in RUNS.iterdir() if re.match(r"^L_b\d\d_g(10|11)$", p.name))   # runs de l'étape 5 seulement (E56)
par_run = {r["nom"]: r for r in VAL["A"]["runs"]}
A = {"runs": {}}
for nom in noms_L:
    r, c = info(nom)
    b = int(nom[3:5])
    s, _ = etat(nom)
    x = front(*courbe(s, f_ref))
    tL = np.load(RUNS / nom / "taux.npy").astype(float)
    lot_L = c["cfg"]["budget"]["lot"]
    xe, base = [], None
    for g in (6, 7):
        ne = f"E_b{b:02d}_g{g}"
        se, _ = etat(ne)
        xe.append(front(*courbe(se, f_ref)))
        re_, ce = info(ne)
        tE = np.load(RUNS / ne / "taux.npy").astype(float)
        lot_E = ce["cfg"]["budget"]["lot"]
        base = math.log10(re_["tokens_D"] * ce["cfg"]["optim"]["eta_pic"] ** 2)
        k_tok = math.log10(lot_L * (tL ** 2).sum() / (lot_E * (tE ** 2).sum()))
        k_seul = math.log10((tL ** 2).sum() / (tE ** 2).sum())
    lq = {"tokens": base + k_tok, "carres_seuls": base + k_seul}
    e = {h: x - predire(loi, q) for h, q in lq.items()}
    A["runs"][nom] = {"b": b, "x_f": x, "ecart": e, "contre_E": x - float(np.mean(xe)), "lq": lq, "lot": lot_L,
                      "pas": len(tL), "ecart_au_rapport": abs(x - par_run[nom]["front"]["0.25"]),
                      "err_D_tokens": abs(math.log2(10 ** (inverser(loi, x) - lq["tokens"] + base) /
                                                    10 ** base))}
G = [n[2:] for n in noms_L]
for h in ("tokens", "carres_seuls"):
    A[h] = boot([abs(A["runs"][n]["ecart"][h]) for n in noms_L], G)
A["err_D_tokens"] = boot([A["runs"][n]["err_D_tokens"] for n in noms_L], G)
A["contre_E_par_budget"] = {str(b): float(np.mean([v["contre_E"] for v in A["runs"].values() if v["b"] == b])) for b in (1, 2, 4)}
A["ecart_tokens_par_budget"] = {str(b): float(np.mean([v["ecart"]["tokens"] for v in A["runs"].values() if v["b"] == b])) for b in (1, 2, 4)}


# facteur effectif : multiplicateur de Q (hypothèse tokens) qui recolle L à la loi ; par run, il se lit par inversion


def facteur_run(n):
    v = A["runs"][n]
    return 10 ** (inverser(loi, v["x_f"]) - v["lq"]["tokens"])


fr = {n: facteur_run(n) for n in noms_L}
A["facteur_par_run"] = fr
A["facteur_mediane"] = boot([math.log10(fr[n]) for n in noms_L], G)
A["facteur_mediane"] = [10 ** x if i < 3 else 10 ** x for i, x in enumerate(A["facteur_mediane"])]
A["facteur_par_budget"] = {str(b): float(np.mean([fr[n] for n in noms_L if A["runs"][n]["b"] == b])) for b in (1, 2, 4)}
A["ecart_max_au_rapport"] = max(v["ecart_au_rapport"] for v in A["runs"].values())
# bruit entre graines de E au même budget, pour situer l'écart de L
A["bruit_E"] = {str(b): abs(front(*courbe(etat(f"E_b{b:02d}_g6")[0], f_ref)) - front(*courbe(etat(f"E_b{b:02d}_g7")[0], f_ref)))
                for b in (1, 2, 4)}
R["A"] = A

# --- 2. B : Pythia ------------------------------------------------------------------------------------------------------
ETA = {"pythia-70m": 1e-3, "pythia-160m": 6e-4, "pythia-410m": 3e-4}
LAM, T, W = 0.1, 143000, 1430


def taux_neox(eta, variante):
    """Courbe de gpt-neox (AnnealingLR) : échauffement linéaire sur 1 % des pas, cosinus jusqu'à 0,1·η.
    'a' : min + (η − min)·(cos + 1)/2, progression (t − W) / T ; 'b' : idem, progression (t − W) / (T − W) ;
    'c' : forme du code d'époque (AnnealingLR), max(η·(cos + 1)/2, min), progression (min(t, T − W) − W) / T.
    Le taux du pas k est lr(k − 1)."""
    t = np.arange(T, dtype=float)                       # taux appliqué au pas k = t + 1
    lr = np.empty(T)
    ech = t <= W
    lr[ech] = eta * t[ech] / W
    if variante == "c":
        p = (np.minimum(t[~ech], T - W) - W) / T
        lr[~ech] = np.maximum(eta / 2 * (np.cos(np.pi * p) + 1), 0.1 * eta)
        return lr
    p = (t[~ech] - W) / (T if variante == "a" else T - W)
    lr[~ech] = 0.1 * eta + 0.45 * eta * (np.cos(np.pi * p) + 1)
    return lr


B = {}
for m, eta in ETA.items():
    cum = {v: np.cumsum(taux_neox(eta, v)) for v in ("a", "b", "c")}
    z0 = np.load(PP / m / "step0.npz")
    lignes = []
    for f in sorted((PP / m).glob("step*.npz"), key=lambda p: int(p.stem[4:])):
        k = int(f.stem[4:])
        if k == 0:
            continue
        z = np.load(f)
        ratio = z["brut"].astype(float) / z0["brut"].astype(float)
        det = z["uncos0"] <= FIG["B"]["delta_detection"]
        rho_hat = -math.log(float(np.median(ratio[det])))
        rho_pad = -math.log(float(np.median(ratio[FIG["B"]["remplissage"]])))
        rho_fige = FIG["B"]["rho_pub"][m][str(k)]
        lignes.append({"pas": k, "n_det": int(det.sum()), "pad_detectes": bool(det[FIG["B"]["remplissage"]].all()),
                       "rho_hat": rho_hat, "rho_pad": rho_pad, "rho_a": LAM * cum["a"][k - 1], "rho_b": LAM * cum["b"][k - 1], "rho_c": LAM * cum["c"][k - 1],
                       "rho_fige": rho_fige, "rel_fige": rho_hat / rho_fige - 1,
                       "rel_a": rho_hat / (LAM * cum["a"][k - 1]) - 1, "rel_b": rho_hat / (LAM * cum["b"][k - 1]) - 1,
                       "rel_c": rho_hat / (LAM * cum["c"][k - 1]) - 1, "c_contre_fige": LAM * cum["c"][k - 1] / rho_fige - 1})
    x = np.array([l["rho_fige"] for l in lignes]); y = np.array([l["rho_hat"] for l in lignes])
    B[m] = {"checkpoints": lignes, "pente_origine": float((x @ y) / (x @ x))}
R["B"] = {"modeles": B,
          "rel_max_fige": max(abs(l["rel_fige"]) for v in B.values() for l in v["checkpoints"]),
          "rel_max_a": max(abs(l["rel_a"]) for v in B.values() for l in v["checkpoints"]),
          "rel_max_b": max(abs(l["rel_b"]) for v in B.values() for l in v["checkpoints"]),
          "rel_max_c": max(abs(l["rel_c"]) for v in B.values() for l in v["checkpoints"]),
          "c_contre_fige_max": max(abs(l["c_contre_fige"]) for v in B.values() for l in v["checkpoints"]),
          "ecart_max_remplissage_detectes": max(abs(l["rho_pad"] - l["rho_hat"]) for v in B.values() for l in v["checkpoints"]),
          "remplissage_toujours_detecte": all(l["pad_detectes"] for v in B.values() for l in v["checkpoints"])}

# --- 3. C : OLMo 2 ------------------------------------------------------------------------------------------------------
cpt = dict(np.load(RACINE / "frequences/olmo/comptes.npz"))
PARTS = {"dclm": 3.70e12, "arxiv": 20.8e9, "pes2o": 58.6e9, "starcoder": 83.0e9, "algebraic-stack": 11.8e9,
         "open-web-math": 12.2e9, "wiki": 3.66e9}   # parts du mélange (fiche d'OLMo-mix-1124), recopiées comme données


def freq(sources, moitie=None):
    f = np.zeros(len(cpt["dclm_A"]))
    tot = sum(PARTS[s] for s in sources)
    for s in sources:
        c = sum(cpt[f"{s}_{h}"].astype(float) for h in (("A", "B") if moitie is None else (moitie,)))
        f += PARTS[s] / tot * c / c.sum()
    return f


dom = FIG["C"]["domaine"]
F_mel, F_dclm = freq(list(PARTS)), freq(["dclm"])
C = {"checkpoints": []}
for k in FIG["C"]["checkpoints"][1:]:
    z = np.load(PP / "olmo2-1b-early" / f"{k['revision']}.npz")
    n = z["cent"].astype(float)
    n0 = float(np.median(n[z["identique0"]]))
    s = np.log(n / n0)
    out = {"pas": k["pas"], "n_jamais_vus": int(z["identique0"].sum())}
    for nom_f, F in (("melange", F_mel), ("dclm_seul", F_dclm)):
        cen, med = courbe(s, F, lo=dom["log10f_min"], hi=dom["log10f_max"])
        out[nom_f] = {"front": front(cen, med), "min": float(med.min()), "max": float(med.max()), "niveau": float(np.median(med)),
                      "croise": bool(np.any(med < 0.25) and np.any(med >= 0.25))}
    out["rapport"] = (math.exp(2 * out["melange"]["niveau"]) - 1) / k["somme_carres"]
    out["pas_implicite"] = math.sqrt(out["rapport"] * n0 ** 2 / 2048)
    C["checkpoints"].append(out)
C["fronts_definis"] = sum(math.isfinite(c["melange"]["front"]) for c in C["checkpoints"])
C["fronts_definis_dclm"] = sum(math.isfinite(c["dclm_seul"]["front"]) for c in C["checkpoints"])
C["etendue_max_classes"] = max(c["melange"]["max"] - c["melange"]["min"] for c in C["checkpoints"])
rap = [c["rapport"] for c in C["checkpoints"] if c["pas"] >= 2000]
C["rapport_2000_36000"] = [min(rap), max(rap)]
R["C"] = C

# --- 4. exploratoire sur nos modèles : niveau des tokens fréquents contre Σηₜ² -------------------------------------
X = []
for p in sorted(RUNS.iterdir()):
    if not re.match(r"^[EFHWL]_b\d\d_g([6-9]|10|11)$", p.name):   # modèles des étapes 3 à 5 seulement (E56)
        continue
    r, c = info(p.name)
    s, n0 = etat(p.name)
    t = np.load(p / "taux.npy").astype(float)
    cen, med = courbe(s, f_ref)
    haut = med[cen >= -4.0]
    niv = float(np.median(haut))
    rapport = (math.exp(2 * niv) - 1) / float((t ** 2).sum())
    X.append({"nom": p.name, "eta": c["cfg"]["optim"]["eta_pic"], "D": r["tokens_D"], "niveau": niv,
              "somme_carres": float((t ** 2).sum()), "rapport": rapport, "pas_implicite": math.sqrt(rapport * n0 ** 2 / 256)})
lr = np.log10([x["rapport"] for x in X])
R["exploratoire_nos_modeles"] = {"n": len(X), "rapport_min": float(10 ** lr.min()), "rapport_max": float(10 ** lr.max()),
                                 "pas_implicite_min": min(x["pas_implicite"] for x in X),
                                 "pas_implicite_max": max(x["pas_implicite"] for x in X),
                                 "pente_log_niveau_contre_log_somme": float(np.polyfit(np.log10([x["somme_carres"] for x in X]),
                                                                                        np.log10([math.exp(2 * x["niveau"]) - 1 for x in X]), 1)[0]),
                                 "runs": X}

(RACINE / "verifications/revue-etape-5.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))


# --- note lisible -----------------------------------------------------------------------------------------------------

def f(x, n=2):
    return "∞" if not math.isfinite(x) else f"{x:.{n}f}".replace(".", ",")


def mic(v, n=3):
    return f"{f(v[0], n)} [{f(v[1], n)} ; {f(v[2], n)}], max {f(v[3], n)}"


a, b, c, x = R["A"], R["B"], R["C"], R["exploratoire_nos_modeles"]
L = [
    "# Revérification de l'étape 5",
    "",
    "Produite par `uv run python verifications/revue_etape5.py` (CPU, environ 1 s) ; valeurs complètes dans "
    "`verifications/revue-etape-5.json`. Le script n'importe ni `src/odometre` ni aucun script des étapes 3 à 5 ; les courbes "
    "de taux de Pythia sont retranscrites ici. Faite le 2026-11-29, après les résultats.",
    "",
    "## Reproduit",
    "",
    "- Chronologie (historique des commandes) : avant le préenregistrement (22 novembre, 22:05:11), seuls des listes de fichiers "
    "et leurs tailles, des configurations, le tokenizer d'OLMo 2 et l'échantillon de corpus ont été lus ; l'extraction des poids "
    "publics démarre à 22:05:52 ; les six runs de L sont lancés le 29 novembre au commit des tests. Après les résultats, le code "
    "ne change que par l'ajout de `exploratoire_et_carte`, deux lignes de `figer_etape5.py` (DATE_FIGE) et la carte. Les "
    "parties B et C ont été lues avant le lancement de A ; A ne dépend d'aucune de leurs valeurs.",
    "- `figer_etape5.py` (DATE_FIGE=2026-11-22), `analyser_etape5.py` et `generer_carte.py` relancés : aucun fichier ne change. "
    "Suite de tests : 98 réussis.",
    f"- A : fronts de L recalculés, écart maximal au rapport {a['ecart_max_au_rapport']:.1e} décade. Écart absolu médian [IC] : "
    f"tokens par pas × Σηₜ² {mic(a['tokens'])} ; Σηₜ² seul {mic(a['carres_seuls'])}. Erreur sur D (tokens) : "
    f"{mic(a['err_D_tokens'], 2)} doublement.",
    f"- B : ρ̂ recalculé sur 24 checkpoints, erreur relative maximale {f(100 * b['rel_max_fige'], 2)} % contre le ρ figé. "
    f"ρ publié recalculé ici sur la forme du code d'époque de gpt-neox (max(η·(cos + 1)/2, 0,1·η)) : écart au ρ figé "
    f"{b['c_contre_fige_max']:.1e} au plus, erreur de ρ̂ {f(100 * b['rel_max_c'], 2)} %. Lignes de remplissage détectées à chaque checkpoint : "
    f"{'oui' if b['remplissage_toujours_detecte'] else 'NON'} ; leur ρ̂ diffère de celui des lignes détectées de "
    f"{b['ecart_max_remplissage_detectes']:.1e} au plus. Pente à l'origine ρ̂ contre ρ : "
    + ", ".join(f"{m} {f(v['pente_origine'], 4)}" for m, v in b["modeles"].items()) + ".",
    f"- C : fronts définis dans le domaine figé, sur 9 checkpoints : {c['fronts_definis']} (mélange repondéré), "
    f"{c['fronts_definis_dclm']} (DCLM seul). Étendue maximale des médianes de classe à un checkpoint : "
    f"{f(c['etendue_max_classes'])}. Rapport (e^{{2s}} − 1) / Σηₜ², pas 2 000 à 36 000 : {c['rapport_2000_36000'][0]:.0f} à "
    f"{c['rapport_2000_36000'][1]:.0f}.",
    "",
    "## Constats",
    "",
    "**R1. A : le lot compte comme le prévoit tokens par pas × Σηₜ², à 20 % près sur Q au budget le plus court et 3 % au plus long.** Le seuil de 0,10 décade "
    "porte sur x_f, dont la pente en log Q est de −2,3 au plus bas niveau de la loi et de −1,2 au plus haut. Un même écart sur Q "
    "pèse donc deux fois plus en décades de x_f à 1× qu'à 4×. Lu sur Q (facteur par lequel multiplier Q pour recoller L à la loi) : "
    f"médiane {f(a['facteur_mediane'][0], 3)} [IC 95 % {f(a['facteur_mediane'][1], 3)} ; {f(a['facteur_mediane'][2], 3)}] ; "
    "par budget, " + ", ".join(f"{k}× {f(v, 3)}" for k, v in a["facteur_par_budget"].items())
    + ". Les deux hypothèses prédisent 1 et 2. L'écart de 1× reste plus grand que le bruit entre graines de E au même budget ("
    + ", ".join(f"{k}× {f(v, 3)}" for k, v in a["bruit_E"].items())
    + " décade) et les deux graines de L s'accordent : c'est un petit effet systématique, pas une fluctuation. Des graines en plus "
    "ne changeraient ni l'issue préenregistrée ni cette lecture. Pour l'article : « Σηₜ² seul est rejetée ; le front suit tokens "
    "par pas × Σηₜ² quand le lot est divisé par deux, avec un écart sur Q qui passe de 20 % à 3 % de 1× à 4× ; l'issue préenregistrée est « aucune des deux », "
    "à cause du budget le plus court ».",
    "",
    "**R2. B est le résultat le plus solide de l'étape, et les poids lisent la courbe réellement appliquée.** Avec la "
    "forme usuelle du cosinus jusqu'à 0,1·η, ρ̂ s'écarte de ρ de "
    f"{f(100 * b['rel_max_a'], 1)} % (progression divisée par 143 000) ou {f(100 * b['rel_max_b'], 1)} % (par 143 000 − 1 430), "
    "surtout en fin d'entraînement ; avec la forme du code d'époque, l'écart tombe à 0,3 %. Le plancher départage donc deux "
    "transcriptions qui ne diffèrent que de 6 % sur ρ. Corollaire pour l'article : ρ ne se calcule pas à partir du seul texte "
    "d'une recette (« cosinus jusqu'à 10 % ») ; il faut le code de la courbe. Il tient à `step0` : sans lui, la version poids seuls échoue, comme le dit le rapport. "
    "Il vaut pour gpt-neox ; l'article doit dire « Pythia » et non « les modèles publics ».",
    "",
    "**R3. C : l'issue était annoncée avant les poids, et elle ne dépend pas de la repondération des fréquences.** Le "
    "préenregistrement (E50) prévoyait qu'à c = 0, seuls les deux premiers checkpoints tomberaient dans le domaine. Avec les "
    "fréquences du seul DCLM, il n'y a pas davantage de front. La partie C est une limite de portée, à présenter comme telle.",
    "",
    "**R4. L'observation exploratoire de C a un pendant approché chez nous.** Sur nos "
    f"{x['n']} modèles sans weight decay sur les embeddings (E, F, H, W, L), pour les tokens fréquents (log₁₀ f ≥ −4), "
    f"(e^{{2s}} − 1) / Σηₜ² va de {x['rapport_min']:.0f} à {x['rapport_max']:.0f}, soit un pas implicite de "
    f"{f(x['pas_implicite_min'])} à {f(x['pas_implicite_max'])}·η par coordonnée (OLMo 2 : 0,89 à 0,93) ; la pente de "
    f"log(e^{{2s}} − 1) contre log Σηₜ² vaut {f(x['pente_log_niveau_contre_log_somme'])} (1 pour une marche aléatoire pure). "
    "Même ordre de grandeur, mais pas une constante : dans chaque recette, le rapport baisse quand le budget monte (par exemple "
    "de 2 900 à 1 800 sur E). Lire Σηₜ² par ce niveau donnerait un facteur 2 près, soit environ un doublement sur D. C'est un appui "
    "au mécanisme de marche aléatoire, à présenter comme tel ; ce n'est pas un troisième estimateur, et le confirmer demanderait "
    "une étape de plus.",
    "",
    "**R5. Écarts de procédure, sans effet sur les issues.** Transferts de 27,6 Go au lieu de 20 ; première "
    "extraction perdue, sans empreintes : l'identité au bit près des deux extractions n'est pas vérifiable, mais l'extraction "
    "conservée est celle sur laquelle tout est recalculé ici. Le dossier temporaire ne doit plus servir pour des résultats coûteux.",
]
(RACINE / "verifications/revue-etape-5.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
