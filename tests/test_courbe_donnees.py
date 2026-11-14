import numpy as np
import pytest

from odometre import courbe
from odometre.donnees import Expositions, Fenetres, ordre_passage_unique
from odometre.entrainer import entrainer


def test_courbe():
    pas, chauffe, eta = 1000, 50, 2e-3
    t = courbe.tous_les_taux(pas, chauffe, eta)
    assert t[chauffe - 1] == pytest.approx(eta) and t.max() == pytest.approx(eta)
    assert np.all(np.diff(t[:chauffe]) > 0) and np.all(np.diff(t[chauffe:]) < 0)
    assert t[-1] < 1e-5 * eta * 10                      # fin de cosinus : quasi nul
    # Forme fermée : Σηₜ = η·(pas + 2)/2, quel que soit l'échauffement
    assert t.sum() == pytest.approx(eta * (pas + 2) / 2, rel=1e-12)
    assert courbe.rho(t, 0.25) == pytest.approx(0.25 * eta * (pas + 2) / 2, rel=1e-12)
    # donc ρ est proportionnel au budget à 2/pas près
    t16 = courbe.tous_les_taux(16 * pas, 16 * chauffe, eta)
    assert t16.sum() / t.sum() == pytest.approx((16 * pas + 2) / (pas + 2), rel=1e-12)


def test_passage_unique():
    o = ordre_passage_unique(10_000, pas=300, lot=16, graine=3)
    assert o.shape == (300, 16) and len(np.unique(o)) == 300 * 16
    assert not np.array_equal(o, ordre_passage_unique(10_000, 300, 16, graine=4))
    assert np.array_equal(o, ordre_passage_unique(10_000, 300, 16, graine=3))
    with pytest.raises(ValueError):
        ordre_passage_unique(100, pas=10, lot=16, graine=0)


def test_expositions_recomptees(cfg_mini, tmp_path):
    """Les comptes journalisés égalent un recomptage indépendant du flux."""
    res = entrainer(cfg_mini, "expo", facteur=1, graine=5, racine=tmp_path / "runs")
    expo = np.load(tmp_path / "runs" / "expo" / "expositions.npz")
    c = cfg_mini
    fen = Fenetres(c["donnees"]["train"], c["modele"]["ctx"])
    ordre = ordre_passage_unique(fen.n, 100, c["budget"]["lot"], 5)
    L = c["modele"]["ctx"] + 1
    blocs = np.stack([np.asarray(fen.tokens[i * L:(i + 1) * L]) for i in ordre.ravel()]).astype(np.int64)
    entree = np.bincount(blocs[:, :-1].ravel(), minlength=c["modele"]["vocab"])
    cible = np.bincount(blocs[:, 1:].ravel(), minlength=c["modele"]["vocab"])
    assert np.array_equal(expo["entree"], entree) and np.array_equal(expo["cible"], cible)
    assert expo["entree"].sum() == res["tokens_D"] == 100 * c["budget"]["lot"] * c["modele"]["ctx"]
    vus = expo["entree"] > 0
    assert (expo["premier"][vus] >= 0).all() and (expo["dernier"][vus] >= expo["premier"][vus]).all()
    assert (expo["premier"][~vus] == -1).all() and (expo["pas_presents"] <= 100).all()


def test_reprise_identique(cfg_mini, tmp_path):
    """Un run interrompu puis repris donne exactement les mêmes poids qu'un run d'une traite (CPU)."""
    import torch
    entrainer(cfg_mini, "a", 1, 2, tmp_path / "runs")
    assert entrainer(cfg_mini, "b", 1, 2, tmp_path / "runs", arret_apres=37) is None
    assert (tmp_path / "runs" / "b" / "checkpoint.pt").exists()
    entrainer(cfg_mini, "b", 1, 2, tmp_path / "runs")
    assert not (tmp_path / "runs" / "b" / "checkpoint.pt").exists()
    pa = torch.load(tmp_path / "runs" / "a" / "poids_final.pt")
    pb = torch.load(tmp_path / "runs" / "b" / "poids_final.pt")
    assert all(torch.equal(pa[k], pb[k]) for k in pa)
    for f in ("taux.npy", "perte_train.npy", "eval.npy"):
        assert np.array_equal(np.load(tmp_path / "runs" / "a" / f), np.load(tmp_path / "runs" / "b" / f))
