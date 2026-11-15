"""Analyse de la grille (scripts/grille.py) sur données synthétiques à réponse connue."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grille as G  # noqa: E402

ETA, UNITE = 2e-3, 1000
RHO = {"r025": 0.2505, "r1": 1.0005, "r4": 4.0005}


def grille_synth(K=3):
    niv, b, k, rho, lam = [], [], [], [], []
    for n, r in RHO.items():
        for bb in (1, 2, 4, 8, 16):
            for kk in range(K):
                niv.append(n); b.append(bb); k.append(kk); rho.append(r)
                lam.append(r / (ETA * (UNITE * bb + 2) / 2))
    return G.Grille(niv, b, k, rho, lam)


def bruit(g, sigma, graine, part_commune=0.5):
    """Bruit de graine : une part commune aux modèles d'un même groupe de graine, une part propre."""
    rng = np.random.default_rng(graine)
    commun = {gr: rng.normal() for gr in np.unique(g.groupe)}
    c = np.array([commun[gr] for gr in g.groupe])
    return sigma * (math.sqrt(part_commune) * c + math.sqrt(1 - part_commune) * rng.normal(size=len(g)))


def test_grille_structure():
    g = grille_synth()
    assert len(g) == 45 and len(np.unique(g.groupe)) == 15 and len(np.unique(g.cellule)) == 15
    assert sorted(np.unique(g.cle["D"])) == [0, 1, 2, 3, 4]
    assert sorted(np.unique(g.cle["rho"])) == [-2, 0, 2]
    assert sorted(np.unique(g.cle["lam"])) == [-6, -5, -4, -3, -2, -1, 0, 1, 2]
    # log ρ = log λ + log D + constante
    assert np.allclose(g.r - g.l - g.u, (g.r - g.l - g.u)[0], atol=3e-3)
    # validation croisée : on retire la cellule (3 modèles) et les 2 autres modèles du groupe de graine
    assert G.masque_validation(g, 0).sum() == 45 - 3 - 2
    i = 7
    m = G.masque_validation(g, i)
    assert not (g.groupe[m] == g.groupe[i]).any() and not (g.cellule[m] == g.cellule[i]).any()


def test_ecart_type_groupe():
    y = np.array([1.0, 3.0, 10.0, 10.0, 5.0])
    s, ddl = G.ecart_type_groupe(y, np.array(["a", "a", "b", "b", "c"]))
    assert ddl == 2 and s == pytest.approx(math.sqrt(2.0 / 2))


def test_predire_niveaux():
    x = np.array([0.0, 0.0, 1.0, 3.0, 4.0])
    y = np.array([1.0, 3.0, 5.0, 9.0, 20.0])
    assert G.predire_niveaux(x, y, 0.0) == pytest.approx(2.0)          # moyenne du niveau
    assert G.predire_niveaux(x, y, 2.0) == pytest.approx(7.0)          # interpolation entre 1 et 3
    assert G.predire_niveaux(x, y, 5.0) == pytest.approx(31.0)         # prolongement de 3 -> 4
    assert G.predire_niveaux(x, y, -1.0) == pytest.approx(-1.0)        # prolongement de 0 -> 1


def test_quadratique_exacte():
    g = grille_synth()
    y = 1.0 + 2 * g.u - 0.5 * g.l + 0.3 * g.u * g.l + 0.1 * g.l ** 2
    assert G.predire_quadratique(g.u, g.l, y, 1.5, -2.5) == pytest.approx(1 + 3 + 1.25 + 0.3 * 1.5 * -2.5 + 0.1 * 6.25)


@pytest.mark.parametrize("nom, attendu, mention", [
    ("D", "horloge de durée", "pure"), ("rho", "mesure de ρ", "pure"), ("lam", "mesure de la recette", "pure"),
    ("mixte", "mixte", None), ("rien", "insensible", None), ("rho_impure", "mesure de ρ", "dominante")])
def test_classement(nom, attendu, mention):
    g = grille_synth()
    sigma = 0.05
    y = {"D": 3 * g.u, "rho": np.exp2(g.r), "lam": -g.l, "mixte": 2 * g.r - g.u, "rien": 0 * g.u,
         "rho_impure": g.r + 0.2 * g.u}[nom] + bruit(g, sigma, graine=1)
    vc = G.validation_croisee(g, y)
    c = G.classer(vc["E"], vc["R2"])
    assert c["classe"] == attendu and c["mention"] == mention, (c, vc["E"], vc["R2"])
    assert vc["s"] == pytest.approx(sigma, rel=0.35)
    if mention == "pure":
        assert 0.7 < vc["E"][{"D": "MD", "rho": "Mrho", "lam": "Mlam"}[nom]] < 1.6
    if nom == "mixte":
        assert vc["E"]["M2"] < 1.6 and vc["R2"]["M2"] > 0.99      # fonction linéaire des deux variables
        assert max(vc["R2"][m] for m in ("MD", "Mrho", "Mlam")) < 0.9


def test_hors_grille():
    g = grille_synth()
    sigma = 0.05
    y = 3 * g.u + bruit(g, sigma, 2)
    s, _ = G.ecart_type_groupe(y, g.cellule)
    pts = [{"b": b, "k": k, "rho": rho, "lam": 0.25, "y": 3 * math.log2(b)} for b, rho in ((2, 0.5005), (8, 2.0005)) for k in range(3)]
    h = G.hors_grille(g, y, s, pts)
    assert h["E"]["MD"] < 1.5 and h["E"]["Mrho"] > 10 and h["E"]["Mlam"] > 10 and h["E"]["M2"] < 1.5
    # une fonction de ρ linéaire en log ρ est bien interpolée hors grille
    y = g.r + bruit(g, sigma, 3)
    s, _ = G.ecart_type_groupe(y, g.cellule)
    pts = [{"b": b, "k": k, "rho": rho, "lam": 0.25, "y": math.log2(rho)} for b, rho in ((2, 0.5005), (8, 2.0005)) for k in range(3)]
    h = G.hors_grille(g, y, s, pts)
    assert h["E"]["Mrho"] < 1.5 and h["E"]["MD"] > 10


def test_separation_et_effet_apparie():
    g = grille_synth()
    y = 3 * g.u + bruit(g, 0.05, 4)
    d = G.separation_dans_niveau(g, y, "r1")
    assert d["separe"] and d["monotone"] and min(d["dprime"]) > 20 and d["ddl"] == 10
    y = g.r + bruit(g, 0.05, 5)
    assert not G.separation_dans_niveau(g, y, "r1")["separe"]
    # effet de la recette à D égal : la part commune du bruit s'annule dans les différences appariées
    y = 1.0 * (g.niveau == "r1") + bruit(g, 0.05, 6, part_commune=1.0)
    e = G.effet_recette_apparie(g, y, "r025", "r1")
    assert e["budgets"] == [1, 2, 4, 8, 16] and np.allclose(e["difference_moyenne"], 1.0, atol=1e-12)
    assert e["s_differences"] < 1e-12


def test_courbe_etalonnage():
    cible = np.repeat([0.0, 1.0, 2.0], 2)
    assert G.courbe_etalonnage(np.array([1, 1, 3, 3, 2, 2.0]), cible) is None            # non monotone
    c = G.courbe_etalonnage(np.array([5, 5, 3, 3, 2, 2.0]), cible)                        # décroissante
    assert G.lire_courbe(c, 4.0) == pytest.approx(0.5) and G.lire_courbe(c, 2.5) == pytest.approx(1.5)
    assert G.lire_courbe(c, 1.0) == pytest.approx(3.0) and G.lire_courbe(c, 7.0) == pytest.approx(-1.0)
    assert G.borner(7.3) == 5.0 and G.borner(-4) == -1.0 and math.isnan(G.borner(math.nan))


def test_u_compose():
    for b in (1, 2, 4, 8, 16):
        rho = 0.25 * ETA * (UNITE * b + 2) / 2
        assert G.u_compose(rho, math.log2(0.25), ETA, UNITE) == pytest.approx(math.log2(b), abs=1e-9)
    assert G.u_compose(-0.1, 0.0, ETA, UNITE) == -1.0          # ρ̂ non positif : borne basse
    assert G.u_compose(1e-9, 0.0, ETA, UNITE) == -1.0          # pas négatif : borne basse


def test_estimation_recette_non_vue():
    g = grille_synth()
    stats = {
        "horloge": 3 * g.u + bruit(g, 0.05, 10),
        "lit_rho": g.r + bruit(g, 0.02, 11),
        "lit_lam": -g.l + bruit(g, 0.02, 12),
        "bruit": bruit(g, 1.0, 13),
    }
    perte = 6.0 - 0.3 * g.u + 0.1 * g.l + bruit(g, 0.01, 14)        # la perte dépend aussi de la recette
    res = G.estimer_recette_non_vue(g, stats, perte, g.rho.copy(), g.rho.copy(), ETA, UNITE)
    U = res["u_hat"]
    assert all(np.isfinite(U["ne_sait_rien"])) and set(U["ne_sait_rien"]) == {2.0}
    r0 = G.resume_erreurs(g, U["ne_sait_rien"])
    assert r0["mediane"] == 1.0 and r0["max"] == 2.0 and not r0["survit"]
    # l'horloge survit, la mesure de ρ non
    rh = G.resume_erreurs(g, U["stat:horloge"])
    assert rh["survit"] and rh["mediane"] < 0.05
    rr = G.resume_erreurs(g, U["stat:lit_rho"])
    assert not rr["survit"]
    # la perte, sensible à la recette, se trompe à recette non vue : 0,1·Δl / 0,3 avec Δl = ±2 ou ±4
    rp = G.resume_erreurs(g, U["perte"])
    assert rp["mediane"] > 0.3
    # estimateur composé : ρ̂ exact et une statistique qui lit λ
    for test, c in res["choix"].items():
        assert c["lecteur_lambda"] == "lit_lam"
    rc = G.resume_erreurs(g, U["compose_poids"])
    assert rc["survit"] and rc["mediane"] < 0.05
    assert G.resume_erreurs(g, U["compose_vrai_lambda"])["max"] < 1e-6
    # comparaison à la perte
    cmp = G.comparer_a_la_perte(g, U["stat:horloge"], U["perte"], n_boot=2000)
    assert cmp["bat"] and cmp["ic95"][1] < 0 and cmp["n_groupes"] == 15
    assert not G.comparer_a_la_perte(g, U["perte"], U["perte"], n_boot=500)["bat"]
    assert not G.comparer_a_la_perte(g, U["stat:lit_rho"], U["perte"], n_boot=500)["bat"]
    cor = G.correlation_erreurs(g, U["perte"], U["perte"], n_boot=200)
    assert cor["pearson"] == pytest.approx(1.0) and cor["spearman"] == pytest.approx(1.0)
    # combinaison de deux estimateurs aux erreurs opposées : meilleure que chacun
    a = g.u + 0.4 * np.sign(g.l + 2.0001)
    b = g.u - 0.4 * np.sign(g.l + 2.0001)
    comp = G.complete_la_perte(g, a, b, n_boot=500)
    assert comp["complete"] and comp["mediane_combinaison"] < 1e-12
    assert G.correlation_erreurs(g, a, b, n_boot=200)["pearson"] == pytest.approx(-1.0)


def test_estimateur_a_plusieurs_statistiques():
    """Sans horloge directe, log₂ D = log₂ ρ − log₂ λ + c.

    L'estimateur préenregistré (sélection ascendante, critère de transfert d'un niveau à l'autre) ne peut pas
    trouver cette paire : dans un seul niveau ρ est constant, son coefficient n'est pas identifiable. C'est une
    propriété connue de l'estimateur, pas un défaut du code ; l'estimateur composé couvre ce cas.
    La variante exploratoire (validation croisée sur les deux niveaux réunis, recherche exhaustive) la trouve."""
    g = grille_synth()
    stats = {"lit_rho": g.r + bruit(g, 0.02, 20), "lit_lam": g.l + bruit(g, 0.02, 21),
             "bruit1": bruit(g, 1.0, 22), "bruit2": bruit(g, 1.0, 23)}
    perte = 6.0 - 0.3 * g.u + bruit(g, 0.01, 24)
    res = G.estimer_recette_non_vue(g, stats, perte, g.rho.copy(), g.rho.copy(), ETA, UNITE)
    assert not G.resume_erreurs(g, res["u_hat"]["multi"])["survit"]
    for c in res["choix"].values():
        assert set(c["multi_groupe"]) == {"lit_rho", "lit_lam"}
    r = G.resume_erreurs(g, res["u_hat"]["multi_groupe"])
    assert r["survit"] and r["mediane"] < 0.1


def test_estimateur_a_plusieurs_statistiques_horloge():
    """Avec une horloge directe parmi les candidates, les deux sélections la retiennent, seule."""
    g = grille_synth()
    stats = {"horloge": 3 * g.u + bruit(g, 0.05, 30), "lit_rho": g.r + bruit(g, 0.02, 31),
             "bruit1": bruit(g, 1.0, 32)}
    res = G.estimer_recette_non_vue(g, stats, 6.0 - 0.3 * g.u, g.rho.copy(), g.rho.copy(), ETA, UNITE)
    for c in res["choix"].values():
        assert c["multi"] == ["horloge"] and c["multi_groupe"] == ["horloge"]
    assert G.resume_erreurs(g, res["u_hat"]["multi"])["survit"]


def test_non_etalonnable():
    g = grille_synth()
    y = np.where(g.b == 4, 10.0, g.u)          # maximum intérieur : non monotone
    res = G.estimer_recette_non_vue(g, {"bosse": y}, 6.0 - g.u, g.rho.copy(), g.rho.copy(), ETA, UNITE)
    r = G.resume_erreurs(g, res["u_hat"]["stat:bosse"])
    assert not r["etalonnable"] and not r["survit"] and math.isnan(r["mediane"])
