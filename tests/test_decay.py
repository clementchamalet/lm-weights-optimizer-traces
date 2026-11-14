"""Un paramètre sans gradient décroît exactement comme Π(1 − ηₜ·λ), comparé au ρ journalisé."""
import json
import math

import numpy as np
import pytest
import torch

from odometre import courbe
from odometre.entrainer import entrainer


@pytest.mark.parametrize("appareil", ["cpu", "mps"])
def test_lignes_jamais_vues(cfg_mini, tmp_path, appareil):
    if appareil == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS indisponible")
    cfg_mini["divers"]["appareil"] = appareil
    res = entrainer(cfg_mini, "decay", facteur=3, graine=1, racine=tmp_path / "runs")
    d = tmp_path / "runs" / "decay"
    taux = np.load(d / "taux.npy")
    expo = np.load(d / "expositions.npz")
    init = np.load(d / "normes_init.npy")
    final = torch.load(d / "poids_final.pt")["emb.weight"].double().norm(dim=1).numpy()

    jamais = expo["entree"] == 0
    assert jamais.sum() >= 256          # les tokens 256..511 n'existent pas dans le corpus
    assert (expo["entree"][:8] > 0).all()

    lam = cfg_mini["optim"]["lam"]
    attendu = math.exp(courbe.log_produit(taux, lam))
    rapport = final[jamais] / init[jamais]
    # Décroissance exacte, à l'arrondi float32 accumulé près.
    assert np.allclose(rapport, attendu, rtol=1e-4), (rapport.min(), rapport.max(), attendu)
    # Le ρ journalisé est bien λ·Σηₜ, et exp(−ρ) approche le produit au second ordre.
    assert res["rho"] == pytest.approx(lam * taux.sum(), rel=1e-12)
    assert res["rho"] > 1.0
    assert res["log_produit"] == pytest.approx(-res["rho"] - 0.5 * np.sum((taux * lam) ** 2), rel=1e-3)
    # Les lignes vues, elles, ne suivent pas ce facteur.
    vus = expo["entree"] > 100
    assert np.median(np.abs(final[vus] / init[vus] / attendu - 1)) > 0.05
    assert json.loads((d / "resultat.json").read_text())["tokens_jamais_vus"] == int(jamais.sum())


def test_gradient_none_vs_zero():
    """Garde-fou : AdamW saute un paramètre dont le gradient est None, mais décroît un gradient nul."""
    a = torch.nn.Parameter(torch.ones(4))
    b = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([a, b], lr=0.1, weight_decay=0.5)
    b.grad = torch.zeros(4)
    opt.step()
    assert torch.equal(a.detach(), torch.ones(4))
    assert torch.allclose(b.detach(), torch.full((4,), 1 - 0.1 * 0.5))
