"""Les statistiques spectrales retrouvent les valeurs théoriques sur des cas à réponse connue."""
import math

import numpy as np
import pytest

from odometre import stats

N, M, SIGMA = 2048, 256, 0.02


def marchenko_pastur(q, n_grille=400_001):
    """Grille de la loi de Marchenko–Pastur (valeurs propres de WᵀW/N, variance 1, q = M/N ≤ 1)."""
    a, b = (1 - math.sqrt(q)) ** 2, (1 + math.sqrt(q)) ** 2
    x = np.linspace(a, b, n_grille)
    f = np.sqrt(np.maximum((b - x) * (x - a), 0)) / (2 * math.pi * q * x)
    w = f * (x[1] - x[0])
    w /= w.sum()
    return x, w, b


@pytest.fixture(scope="module")
def gauss():
    return np.random.default_rng(0).normal(0, SIGMA, size=(N, M))


def test_normes_gaussiennes(gauss):
    s = stats.stats_matrice(gauss)
    assert s["frobenius"] == pytest.approx(SIGMA * math.sqrt(N * M), rel=5e-3)
    # bord du spectre : σ_max → σ(√N + √M), correction de taille finie négative en N^(-2/3)
    assert s["spectrale"] == pytest.approx(SIGMA * (math.sqrt(N) + math.sqrt(M)), rel=1.5e-2)
    assert s["rang_stable"] == pytest.approx(N * M / (math.sqrt(N) + math.sqrt(M)) ** 2, rel=3e-2)
    # kurtosis en excès d'une gaussienne : 0, erreur type √(24/n) ≈ 0,007
    assert abs(s["kurtosis"]) < 0.03


def test_rang_effectif_marchenko_pastur(gauss):
    x, w, _ = marchenko_pastur(M / N)
    r = np.sqrt(x)
    e_r = np.sum(w * r)
    theorie = M * e_r * math.exp(-np.sum(w * r * np.log(r)) / e_r)
    assert stats.stats_matrice(gauss)["rang_effectif"] == pytest.approx(theorie, rel=2e-3)
    assert theorie < M


def test_alpha_hill_marchenko_pastur(gauss):
    """α de Hill (moitié haute du spectre) d'une matrice gaussienne, contre l'intégrale de la loi MP."""
    x, w, _ = marchenko_pastur(M / N)
    cdf = np.cumsum(w)
    med = x[np.searchsorted(cdf, 0.5)]
    haut = x > med
    theorie = 1 + 1 / (np.sum(w[haut] * np.log(x[haut] / med)) / w[haut].sum())
    assert stats.stats_matrice(gauss)["alpha_hill"] == pytest.approx(theorie, rel=3e-2)


@pytest.mark.parametrize("alpha", [2.0, 3.0, 4.5])
def test_alpha_loi_de_puissance(alpha):
    """Valeurs propres tirées d'une loi de Pareto de densité ∝ λ^(−α) : les deux estimateurs retrouvent α."""
    rng = np.random.default_rng(int(alpha * 10))
    vp = (1 - rng.random(4000)) ** (-1 / (alpha - 1))
    assert stats.alpha_hill(vp) == pytest.approx(alpha, rel=0.06)
    a, xmin, ks = stats.alpha_ks(vp)
    assert a == pytest.approx(alpha, rel=0.06) and ks < 0.05


def test_alpha_ks_ignore_le_bas_du_spectre():
    """Queue en loi de puissance au-dessus d'un bloc uniforme : le seuil KS isole la queue."""
    rng = np.random.default_rng(1)
    vp = np.concatenate([rng.uniform(0.2, 1.0, 1500), (1 - rng.random(1500)) ** (-1 / 1.5)])
    a, xmin, _ = stats.alpha_ks(vp)
    assert a == pytest.approx(2.5, rel=0.1) and 0.8 < xmin < 1.5


def test_invariances(gauss):
    w = gauss[:512]
    s = stats.stats_matrice(w)
    rng = np.random.default_rng(2)
    s_perm = stats.stats_matrice(w[rng.permutation(w.shape[0])][:, rng.permutation(w.shape[1])])
    s_ech = stats.stats_matrice(7.3 * w)
    for k in stats.STATS:
        assert s_perm[k] == pytest.approx(s[k], rel=1e-9, abs=1e-9), k      # permutations de neurones
    for k in stats.INVARIANTES_ECHELLE:
        assert s_ech[k] == pytest.approx(s[k], rel=1e-9, abs=1e-9), k       # rééchelonnage
    assert s_ech["frobenius"] == pytest.approx(7.3 * s["frobenius"])
    assert s_ech["spectrale"] == pytest.approx(7.3 * s["spectrale"])


def test_rangs_cas_exacts():
    assert stats.rang_stable(np.ones(10)) == pytest.approx(10)
    assert stats.rang_effectif(np.ones(10)) == pytest.approx(10)
    assert stats.rang_stable(np.array([1.0, 0, 0])) == pytest.approx(1)
    assert stats.rang_effectif(np.array([1.0, 1e-300, 0])) == pytest.approx(1)


def test_embeddings_synthetiques():
    """Plancher, ρ estimé, fraction au plancher, front et comptage sur une matrice construite à la main."""
    rng = np.random.default_rng(3)
    V, d, sigma, rho, D = 20_000, 256, 0.02, 2.0, 3e5
    f = 1.0 / np.arange(1, V + 1) ** 1.3
    f /= f.sum()
    comptes = rng.poisson(f * D)
    init = np.linalg.norm(rng.normal(0, sigma, (V, d)), axis=1)
    normes = init * math.exp(-rho)
    vus = comptes > 0
    normes[vus] = normes[vus] * (1 + 3 * np.sqrt(comptes[vus]))      # croissance arbitraire avec l'exposition
    P = stats.plancher_population(normes, comptes)
    assert stats.rho_estime(P, sigma, d) == pytest.approx(rho, abs=0.01)
    assert stats.rho_estime(stats.plancher_poids(normes), sigma, d) == pytest.approx(rho, abs=0.02)
    au = stats.au_plancher(normes, stats.plancher_poids(normes))
    assert au.sum() == pytest.approx((~vus).sum(), rel=0.02)
    # comptage du plancher avec les vraies fréquences : retrouve D
    assert stats.D_par_comptage(au.sum(), f) == pytest.approx(D, rel=0.1)
    assert stats.tokens_jamais_vus_attendus(f, D) == pytest.approx((~vus).sum(), rel=0.03)
    # front : avec normes ∝ 1 + 3√c, la médiane franchit le milieu à un compte de quelques unités à dizaines
    front = stats.front_maturation(normes, comptes, P)
    assert 1 < front < 200
    assert math.isinf(stats.D_par_comptage(5, np.concatenate([f[:100], np.zeros(10)])))


def test_extraire_sur_modele():
    import torch
    from odometre.modele import ConfigModele, Decodeur
    torch.manual_seed(0)
    c = ConfigModele(vocab=300, ctx=16, d=32, couches=2, tetes=2)
    m = Decodeur(c)
    scal, tabs = stats.extraire(m.state_dict(), c.d, c.couches)
    assert tabs["normes_emb"].shape == (300,)
    assert scal["emb.frobenius"] == pytest.approx(0.02 * math.sqrt(300 * 32), rel=0.05)
    assert scal["q.frobenius"] == pytest.approx(np.mean([scal["q.c0.frobenius"], scal["q.c1.frobenius"]]))
    assert scal["attn_proj.c0.frobenius"] == pytest.approx(0.02 / 2 * 32, rel=0.1)   # init / sqrt(2·couches)
    assert scal["gain_ln_f.moyenne"] == 1.0
    qkv = m.blocs[0].attn.qkv.weight.detach().numpy()
    assert np.array_equal(stats.matrices(m.state_dict(), 32, 2)["k.c0"], qkv[32:64])
