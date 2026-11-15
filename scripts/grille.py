"""Analyse de la grille budget × ρ : fonctions pures (preenregistrement-etape-1.md, section 5).

Aucune lecture de fichier ici. Les fonctions prennent une `Grille` (un modèle par ligne) et des vecteurs
de valeurs ; elles sont testées sur données synthétiques à réponse connue (tests/test_grille.py).

Conventions :
    u = log₂(D / D_1×)  (0, 1, 2, 3, 4 pour les budgets 1× à 16×)
    r = log₂ ρ,  l = log₂ λ  (valeurs exactes)
    groupe de graine = (budget, échelle) : modèles de même initialisation et de même ordre de données
    cellule = (niveau de ρ, budget)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SEUIL_E = 2.0          # modèle « au bruit de graine près »
SEUIL_R2 = 0.9         # part expliquée pour classer
SEUIL_DPRIME = 3.0
SEUIL_MEDIANE = 0.5    # doublements
SEUIL_MAX = 2.0        # doublements
BORNES_U = (-1.0, 5.0)  # estimation bornée à [0,5× ; 32×]
GAIN_MIN_2E_STAT = 0.2
N_BOOT = 10_000
GRAINE_BOOT = 20261115


@dataclass
class Grille:
    """Un modèle par indice. `niveau` : étiquette du niveau de ρ ; `b` : facteur de budget ; `k` : échelle."""
    niveau: np.ndarray
    b: np.ndarray
    k: np.ndarray
    rho: np.ndarray
    lam: np.ndarray

    def __post_init__(self):
        self.niveau = np.asarray(self.niveau)
        self.b, self.k = np.asarray(self.b, dtype=int), np.asarray(self.k, dtype=int)
        self.rho, self.lam = np.asarray(self.rho, dtype=float), np.asarray(self.lam, dtype=float)
        self.u = np.log2(self.b.astype(float))
        self.r, self.l = np.log2(self.rho), np.log2(self.lam)
        self.groupe = self.b * 1000 + self.k                       # identifiant du groupe de graine
        self.cellule = np.array([f"{n}|{b}" for n, b in zip(self.niveau, self.b)])
        # niveaux regroupés : arrondi à 0,01 en log₂ (les valeurs de la grille sont à moins de 0,003 d'un entier)
        self.cle = {"D": np.round(self.u, 2), "rho": np.round(self.r, 2), "lam": np.round(self.l, 2)}

    def __len__(self) -> int:
        return len(self.b)


# --- bruit de graine -----------------------------------------------------------

def ecart_type_groupe(y: np.ndarray, etiquettes: np.ndarray) -> tuple[float, int]:
    """Écart-type groupé à l'intérieur des groupes désignés par `etiquettes`, et degrés de liberté."""
    ss, ddl = 0.0, 0
    for e in np.unique(etiquettes):
        v = y[etiquettes == e]
        if len(v) > 1:
            ss += float(((v - v.mean()) ** 2).sum())
            ddl += len(v) - 1
    return (math.sqrt(ss / ddl) if ddl > 0 else math.nan), ddl


# --- modèles (section 5.2) -----------------------------------------------------

def predire_niveaux(x_aj: np.ndarray, y_aj: np.ndarray, x: float) -> float:
    """Modèle à une variable : moyenne par niveau. Si le niveau x n'a pas de donnée d'ajustement,
    interpolation linéaire entre les niveaux voisins ; hors plage, prolongement des deux plus proches."""
    niveaux = np.unique(x_aj)
    moy = {float(n): float(y_aj[x_aj == n].mean()) for n in niveaux}
    x = float(x)
    if x in moy:
        return moy[x]
    if len(niveaux) < 2:
        return moy[float(niveaux[0])] if len(niveaux) else math.nan
    bas = [float(n) for n in niveaux if n < x]
    haut = [float(n) for n in niveaux if n > x]
    if bas and haut:
        a, c = bas[-1], haut[0]
    elif bas:
        a, c = bas[-2], bas[-1]
    else:
        a, c = haut[0], haut[1]
    return moy[a] + (x - a) * (moy[c] - moy[a]) / (c - a)


def _plan_quadratique(u: np.ndarray, l: np.ndarray) -> np.ndarray:
    u, l = np.atleast_1d(u).astype(float), np.atleast_1d(l).astype(float)
    return np.column_stack([np.ones_like(u), u, l, u * u, l * l, u * l])


def predire_quadratique(u_aj, l_aj, y_aj, u, l) -> float:
    """Modèle à deux variables : quadratique complète en (u, l), moindres carrés."""
    coef, *_ = np.linalg.lstsq(_plan_quadratique(u_aj, l_aj), y_aj, rcond=None)
    return float((_plan_quadratique(u, l) @ coef)[0])


MODELES = ("M0", "MD", "Mrho", "Mlam", "M2")
VARIABLE = {"MD": "D", "Mrho": "rho", "Mlam": "lam"}


def predire(g: Grille, y: np.ndarray, masque: np.ndarray, u: float, r: float, l: float) -> dict[str, float]:
    """Prédictions des cinq modèles en (u, r, l), ajustés sur les modèles de `masque`."""
    ya = y[masque]
    return {
        "M0": float(ya.mean()),
        "MD": predire_niveaux(g.cle["D"][masque], ya, round(u, 2)),
        "Mrho": predire_niveaux(g.cle["rho"][masque], ya, round(r, 2)),
        "Mlam": predire_niveaux(g.cle["lam"][masque], ya, round(l, 2)),
        "M2": predire_quadratique(g.u[masque], g.l[masque], ya, u, l),
    }


def masque_validation(g: Grille, i: int) -> np.ndarray:
    """Ajustement pour prédire le modèle i : ni sa cellule, ni son groupe de graine."""
    return (g.cellule != g.cellule[i]) & (g.groupe != g.groupe[i])


def validation_croisee(g: Grille, y: np.ndarray) -> dict:
    """E_M (racine de la moyenne des erreurs réduites au carré) et R²_M de chaque modèle."""
    s, ddl = ecart_type_groupe(y, g.cellule)
    z = {m: np.empty(len(g)) for m in MODELES}
    for i in range(len(g)):
        p = predire(g, y, masque_validation(g, i), g.u[i], g.r[i], g.l[i])
        for m in MODELES:
            z[m][i] = (y[i] - p[m]) / s
    E = {m: float(np.sqrt(np.mean(z[m] ** 2))) for m in MODELES}
    denom = E["M0"] ** 2 - 1.0
    R2 = {m: (1.0 - (E[m] ** 2 - 1.0) / denom if denom > 0 else math.nan) for m in MODELES if m != "M0"}
    return {"s": s, "ddl": ddl, "E": E, "R2": R2, "z": z}


def classer(E: dict[str, float], R2: dict[str, float]) -> dict:
    """Règle de classement de la section 5.2."""
    if E["M0"] <= SEUIL_E:
        return {"classe": "insensible", "variable": None, "mention": None}
    meilleur = min(VARIABLE, key=lambda m: E[m])
    if R2[meilleur] >= SEUIL_R2:
        nom = {"MD": "horloge de durée", "Mrho": "mesure de ρ", "Mlam": "mesure de la recette"}[meilleur]
        return {"classe": nom, "variable": VARIABLE[meilleur], "mention": "pure" if E[meilleur] <= SEUIL_E else "dominante"}
    return {"classe": "mixte", "variable": None, "mention": None, "meilleur_modele_une_variable": VARIABLE[meilleur]}


def hors_grille(g: Grille, y: np.ndarray, s: float, pts: list[dict]) -> dict:
    """Erreur réduite de chaque modèle sur des points hors grille.
    pts : [{"b": budget, "k": échelle, "rho": ρ, "lam": λ, "y": valeur}]. Le groupe de graine du point est exclu."""
    z = {m: [] for m in MODELES}
    for p in pts:
        masque = g.groupe != (p["b"] * 1000 + p["k"])
        pr = predire(g, y, masque, math.log2(p["b"]), math.log2(p["rho"]), math.log2(p["lam"]))
        for m in MODELES:
            z[m].append((p["y"] - pr[m]) / s)
    return {"z": {m: np.array(v) for m, v in z.items()},
            "E": {m: float(np.sqrt(np.mean(np.square(v)))) if v else math.nan for m, v in z.items()}}


# --- effet de D à ρ fixe (section 5.1) ------------------------------------------

def separation_dans_niveau(g: Grille, y: np.ndarray, niveau: str) -> dict:
    m = g.niveau == niveau
    budgets = np.unique(g.b[m])
    vals = [y[m & (g.b == b)] for b in budgets]
    moy = np.array([v.mean() for v in vals])
    s, ddl = ecart_type_groupe(y[m], g.b[m])
    delta = np.diff(moy)
    dprime = np.abs(delta) / s if s and s > 0 else np.full(len(delta), math.inf)
    monotone = bool(np.all(delta > 0) or np.all(delta < 0))
    return {"budgets": budgets.tolist(), "moyennes": moy.tolist(), "s": s, "ddl": ddl, "dprime": dprime.tolist(),
            "monotone": monotone, "separe": bool(monotone and np.all(dprime >= SEUIL_DPRIME))}


def effet_recette_apparie(g: Grille, y: np.ndarray, niveau_a: str, niveau_b: str) -> dict:
    """Différences appariées y(niveau_b) − y(niveau_a) à l'intérieur de chaque groupe de graine, par budget."""
    diffs: dict[int, list[float]] = {}
    for gr in np.unique(g.groupe):
        ia = np.where((g.groupe == gr) & (g.niveau == niveau_a))[0]
        ib = np.where((g.groupe == gr) & (g.niveau == niveau_b))[0]
        if len(ia) == 1 and len(ib) == 1:
            diffs.setdefault(int(g.b[ia[0]]), []).append(float(y[ib[0]] - y[ia[0]]))
    budgets = sorted(diffs)
    tous = np.concatenate([np.array(diffs[b]) for b in budgets])
    etiq = np.concatenate([np.full(len(diffs[b]), b) for b in budgets])
    s, ddl = ecart_type_groupe(tous, etiq)
    moy = [float(np.mean(diffs[b])) for b in budgets]
    return {"budgets": budgets, "difference_moyenne": moy, "s_differences": s, "ddl": ddl,
            "effet_reduit": [abs(m) / s if s and s > 0 else math.inf for m in moy]}


# --- courbes d'étalonnage (section 5.3) -----------------------------------------

def courbe_etalonnage(y_et: np.ndarray, cible_et: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Moyenne de la statistique par niveau de la cible. None si ces moyennes ne sont pas strictement monotones.
    Retourne (moyennes croissantes, cibles correspondantes)."""
    niveaux = np.unique(cible_et)
    if len(niveaux) < 2:
        return None
    moy = np.array([y_et[cible_et == n].mean() for n in niveaux])
    d = np.diff(moy)
    if not (np.all(d > 0) or np.all(d < 0)):
        return None
    if d[0] < 0:
        moy, niveaux = moy[::-1], niveaux[::-1]
    return moy, niveaux.astype(float)


def lire_courbe(courbe: tuple[np.ndarray, np.ndarray], v: float) -> float:
    """Interpolation linéaire par morceaux, prolongement linéaire aux extrémités."""
    moy, cible = courbe
    if v <= moy[0]:
        return float(cible[0] + (v - moy[0]) * (cible[1] - cible[0]) / (moy[1] - moy[0]))
    if v >= moy[-1]:
        return float(cible[-1] + (v - moy[-1]) * (cible[-1] - cible[-2]) / (moy[-1] - moy[-2]))
    return float(np.interp(v, moy, cible))


def borner(u: float) -> float:
    return float(min(max(u, BORNES_U[0]), BORNES_U[1])) if math.isfinite(u) else math.nan


def regression(X: np.ndarray, t: np.ndarray):
    """Moindres carrés avec constante ; retourne une fonction de prédiction."""
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    return lambda x: float(np.concatenate([[1.0], np.atleast_1d(x)]) @ coef)


def _transfert_lineaire(g: Grille, Y: np.ndarray, na: str, nb: str) -> float:
    """Erreur médiane |û − u| d'une régression linéaire de u sur les colonnes de Y, ajustée sur un niveau et
    appliquée à l'autre, dans les deux sens."""
    err = []
    for src, dst in ((na, nb), (nb, na)):
        ms, md = g.niveau == src, g.niveau == dst
        f = regression(Y[ms], g.u[ms])
        err += [abs(borner(f(Y[i])) - g.u[i]) for i in np.where(md)[0]]
    return float(np.median(err))


def choisir_statistiques(g: Grille, stats: dict[str, np.ndarray], na: str, nb: str) -> tuple[list[str], list[float]]:
    """Sélection ascendante d'au plus deux statistiques sur les niveaux d'étalonnage na et nb."""
    noms = list(stats)
    e1 = {n: _transfert_lineaire(g, stats[n][:, None], na, nb) for n in noms}
    j1 = min(noms, key=lambda n: e1[n])
    e2 = {n: _transfert_lineaire(g, np.column_stack([stats[j1], stats[n]]), na, nb) for n in noms if n != j1}
    if e2:
        j2 = min(e2, key=lambda n: e2[n])
        if e2[j2] <= (1.0 - GAIN_MIN_2E_STAT) * e1[j1]:
            return [j1, j2], [e1[j1], e2[j2]]
    return [j1], [e1[j1]]


def _erreur_groupes_exclus(g: Grille, Y: np.ndarray) -> float:
    """Erreur médiane |û − u| d'une régression linéaire de u sur les colonnes de Y, chaque groupe de graine étant
    prédit par un ajustement sur les autres (tous niveaux d'étalonnage réunis)."""
    A = np.column_stack([np.ones(len(Y)), Y])
    err = np.empty(len(g))
    for gr in np.unique(g.groupe):
        m = g.groupe != gr
        coef, *_ = np.linalg.lstsq(A[m], g.u[m], rcond=None)
        err[~m] = np.abs(np.clip(A[~m] @ coef, *BORNES_U) - g.u[~m])
    return float(np.median(err))


def choisir_statistiques_groupees(g: Grille, stats: dict[str, np.ndarray]) -> tuple[list[str], float]:
    """Variante exploratoire (deviations.md, E16) : meilleure statistique seule ou meilleure paire, par validation
    croisée sur les groupes de graine, les deux niveaux d'étalonnage réunis. La paire n'est gardée que si elle
    réduit le critère d'au moins 20 %. Recherche exhaustive : la sélection ascendante ne peut pas trouver deux
    statistiques dont aucune n'aide seule."""
    noms = list(stats)
    e1 = {n: _erreur_groupes_exclus(g, stats[n][:, None]) for n in noms}
    j1 = min(noms, key=lambda n: e1[n])
    meilleur, e_min = None, math.inf
    for i, a in enumerate(noms):
        for c in noms[i + 1:]:
            e = _erreur_groupes_exclus(g, np.column_stack([stats[a], stats[c]]))
            if e < e_min:
                meilleur, e_min = [a, c], e
    if meilleur is not None and e_min <= (1.0 - GAIN_MIN_2E_STAT) * e1[j1]:
        return meilleur, e_min
    return [j1], e1[j1]


def choisir_lecteur_lambda(g: Grille, stats: dict[str, np.ndarray], na: str, nb: str) -> tuple[str | None, float]:
    """Statistique dont la courbe vers log₂ λ se transfère le mieux entre les deux niveaux d'étalonnage.
    Écartée si elle n'est pas monotone en λ dans l'un des deux sens."""
    meilleur, e_min = None, math.inf
    for n, y in stats.items():
        err, ok = [], True
        for src, dst in ((na, nb), (nb, na)):
            ms, md = g.niveau == src, g.niveau == dst
            c = courbe_etalonnage(y[ms], g.cle["lam"][ms])
            if c is None:
                ok = False
                break
            err += [abs(lire_courbe(c, y[i]) - g.l[i]) for i in np.where(md)[0]]
        if ok and np.median(err) < e_min:
            meilleur, e_min = n, float(np.median(err))
    return meilleur, e_min


def u_compose(rho_hat: float, l_hat: float, eta: float, pas_unite: int) -> float:
    """log₂(D̂/D_1×) de l'estimateur composé : pas = 2ρ/(η·λ) − 2."""
    if not (math.isfinite(rho_hat) and math.isfinite(l_hat)) or rho_hat <= 0:
        return BORNES_U[0]
    pas = 2.0 * rho_hat / (eta * 2.0 ** l_hat) - 2.0
    return borner(math.log2(pas / pas_unite)) if pas > 0 else BORNES_U[0]


def estimer_recette_non_vue(g: Grille, stats: dict[str, np.ndarray], perte: np.ndarray,
                            rho_poids: np.ndarray, rho_ref: np.ndarray, eta: float, pas_unite: int) -> dict:
    """Section 5.3. Pour chaque rotation : étalonnage sur deux niveaux de ρ, test sur le troisième.
    Retourne, par estimateur, û (log₂ D̂/D_1×, borné) de chaque modèle — NaN si non étalonnable — et les choix faits."""
    niveaux = [str(n) for n in np.unique(g.niveau)]
    noms = list(stats)
    est = {f"stat:{n}": np.full(len(g), np.nan) for n in noms}
    for cle in ("perte", "multi", "multi_groupe", "compose_poids", "compose_ref", "compose_vrai_lambda", "compose_vrai_rho", "ne_sait_rien"):
        est[cle] = np.full(len(g), np.nan)
    choix = {}
    for test in niveaux:
        na, nb = [n for n in niveaux if n != test]
        etal = g.niveau != test
        g_et = Grille(g.niveau[etal], g.b[etal], g.k[etal], g.rho[etal], g.lam[etal])
        stats_et = {n: v[etal] for n, v in stats.items()}
        sel, crit = choisir_statistiques(g_et, stats_et, na, nb)
        lecteur, crit_l = choisir_lecteur_lambda(g_et, stats_et, na, nb)
        sel_g, crit_g = choisir_statistiques_groupees(g_et, stats_et)
        choix[test] = {"etalonnage": [na, nb], "multi": sel, "multi_critere": crit, "lecteur_lambda": lecteur,
                       "lecteur_lambda_critere": crit_l, "multi_groupe": sel_g, "multi_groupe_critere": crit_g}
        for i in np.where(g.niveau == test)[0]:
            m = etal & (g.groupe != g.groupe[i])
            est["ne_sait_rien"][i] = float(np.median(np.unique(g.u[m])))
            for n in noms:
                c = courbe_etalonnage(stats[n][m], g.cle["D"][m])
                if c is not None:
                    est[f"stat:{n}"][i] = borner(lire_courbe(c, stats[n][i]))
            c = courbe_etalonnage(perte[m], g.cle["D"][m])
            if c is not None:
                est["perte"][i] = borner(lire_courbe(c, perte[i]))
            X = np.column_stack([stats[n] for n in sel])
            est["multi"][i] = borner(regression(X[m], g.u[m])(X[i]))
            Xg = np.column_stack([stats[n] for n in sel_g])
            est["multi_groupe"][i] = borner(regression(Xg[m], g.u[m])(Xg[i]))
            est["compose_vrai_lambda"][i] = u_compose(rho_poids[i], g.l[i], eta, pas_unite)
            if lecteur is not None:
                c = courbe_etalonnage(stats[lecteur][m], g.cle["lam"][m])
                if c is not None:
                    l_hat = lire_courbe(c, stats[lecteur][i])
                    est["compose_poids"][i] = u_compose(rho_poids[i], l_hat, eta, pas_unite)
                    est["compose_ref"][i] = u_compose(rho_ref[i], l_hat, eta, pas_unite)
                    est["compose_vrai_rho"][i] = u_compose(g.rho[i], l_hat, eta, pas_unite)
    return {"u_hat": est, "choix": choix}


# --- jugement des estimateurs (sections 5.3, 5.4, 6) ----------------------------

def resume_erreurs(g: Grille, u_hat: np.ndarray) -> dict:
    """Médiane et maximum de |log₂(D̂/D)| par rotation (niveau de test) et sur l'ensemble ; verdict « survit »."""
    err = u_hat - g.u
    par = {}
    for n in np.unique(g.niveau):
        e = np.abs(err[g.niveau == n])
        ok = bool(np.all(np.isfinite(e)))
        par[str(n)] = {"etalonnable": ok, "mediane": float(np.median(e)) if ok else math.nan,
                       "max": float(np.max(e)) if ok else math.nan,
                       "n_non_etalonnables": int(np.sum(~np.isfinite(e)))}
    etal = all(v["etalonnable"] for v in par.values())
    fini = np.abs(err[np.isfinite(err)])
    med = float(np.median(np.abs(err))) if etal else math.nan
    mx = float(np.max(np.abs(err))) if etal else math.nan
    survit = bool(etal and all(v["mediane"] <= SEUIL_MEDIANE for v in par.values()) and mx < SEUIL_MAX)
    return {"par_rotation": par, "etalonnable": etal, "mediane": med, "max": mx, "survit": survit,
            "mediane_sur_etalonnables": float(np.median(fini)) if len(fini) else math.nan,
            "max_sur_etalonnables": float(np.max(fini)) if len(fini) else math.nan, "erreur_signee": err}


def _indices_par_groupe(g: Grille) -> list[np.ndarray]:
    return [np.where(g.groupe == gr)[0] for gr in np.unique(g.groupe)]


def comparer_a_la_perte(g: Grille, u_est: np.ndarray, u_perte: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """Différence d'erreur absolue (estimateur − perte), moyennée par groupe de graine, avec intervalle à 95 %
    par rééchantillonnage des groupes. « bat » : médiane d'ensemble plus faible et intervalle entièrement négatif."""
    ea, ep = np.abs(u_est - g.u), np.abs(u_perte - g.u)
    if not (np.all(np.isfinite(ea)) and np.all(np.isfinite(ep))):
        return {"defini": False, "bat": False}
    d = np.array([float(np.mean(ea[idx] - ep[idx])) for idx in _indices_par_groupe(g)])
    rng = np.random.default_rng(GRAINE_BOOT)
    tirages = rng.integers(0, len(d), size=(n_boot, len(d)))
    moy = d[tirages].mean(axis=1)
    ic = (float(np.quantile(moy, 0.025)), float(np.quantile(moy, 0.975)))
    med_e, med_p = float(np.median(ea)), float(np.median(ep))
    return {"defini": True, "difference_moyenne": float(d.mean()), "ic95": ic, "mediane_estimateur": med_e,
            "mediane_perte": med_p, "n_groupes": len(d), "bat": bool(med_e < med_p and ic[1] < 0)}


def _rangs(x: np.ndarray) -> np.ndarray:
    ordre = np.argsort(x, kind="mergesort")
    rg = np.empty(len(x))
    rg[ordre] = np.arange(len(x), dtype=float)
    for v in np.unique(x):          # rangs moyens en cas d'égalité
        m = x == v
        rg[m] = rg[m].mean()
    return rg


def correlation_erreurs(g: Grille, u_est: np.ndarray, u_perte: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """Corrélations de Pearson et de Spearman entre erreurs signées, intervalle par rééchantillonnage des groupes."""
    a, p = u_est - g.u, u_perte - g.u
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(p))) or np.std(a) == 0 or np.std(p) == 0:
        return {"defini": False}
    def pear(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else math.nan
    idx = _indices_par_groupe(g)
    rng = np.random.default_rng(GRAINE_BOOT)
    bp, bs = [], []
    for _ in range(n_boot):
        sel = np.concatenate([idx[j] for j in rng.integers(0, len(idx), size=len(idx))])
        bp.append(pear(a[sel], p[sel]))
        bs.append(pear(_rangs(a[sel]), _rangs(p[sel])))
    return {"defini": True, "pearson": pear(a, p), "spearman": pear(_rangs(a), _rangs(p)),
            "pearson_ic95": (float(np.nanquantile(bp, 0.025)), float(np.nanquantile(bp, 0.975))),
            "spearman_ic95": (float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975)))}


def combiner(u_est: np.ndarray, u_perte: np.ndarray) -> np.ndarray:
    """Moyenne des deux log₂ D̂, à poids égaux."""
    return 0.5 * (u_est + u_perte)


def complete_la_perte(g: Grille, u_est: np.ndarray, u_perte: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """La combinaison bat la perte seule (critère de `comparer_a_la_perte`) et a une erreur médiane plus faible
    que l'estimateur par les poids seul."""
    c = comparer_a_la_perte(g, combiner(u_est, u_perte), u_perte, n_boot)
    if not c["defini"]:
        return {"defini": False, "complete": False}
    med_est = float(np.median(np.abs(u_est - g.u)))
    c["mediane_combinaison"] = c.pop("mediane_estimateur")
    c["mediane_poids_seul"] = med_est
    c["complete"] = bool(c.pop("bat") and c["mediane_combinaison"] < med_est)
    return c
