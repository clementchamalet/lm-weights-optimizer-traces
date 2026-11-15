"""Le code apprend (surapprentissage minimal) ; deux lancements à graine égale mesurent le non-déterminisme."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from odometre import optim
from odometre.entrainer import entrainer
from odometre.modele import ConfigModele, Decodeur

SANS_WD = {"emb": True, "pos": True, "sortie": True, "gains": True, "matrices": True}


def test_surapprentissage():
    """8 fenêtres de tokens aléatoires répétées : la perte passe de ln(512) ≈ 6,2 à moins de 0,1."""
    torch.manual_seed(0)
    m = Decodeur(ConfigModele(vocab=512, ctx=32, d=64, couches=2, tetes=4))
    x = torch.randint(0, 512, (8, 33))
    opt = optim.construire(m, 3e-3, 0.0, 0.9, 0.95, 1e-8, SANS_WD)
    debut = m(x[:, :-1], x[:, 1:]).item()
    for _ in range(400):
        perte = m(x[:, :-1], x[:, 1:])
        opt.zero_grad(set_to_none=False)
        perte.backward()
        opt.step()
    fin = m(x[:, :-1], x[:, 1:]).item()
    assert debut == pytest.approx(np.log(512), abs=0.3)
    assert fin < 0.1, fin


def test_boucle_apprend_l_unigramme(cfg_mini, tmp_path):
    """Sur un flux i.i.d., la boucle d'entraînement complète descend à l'entropie unigramme, pas plus bas."""
    cfg_mini["optim"].update(eta_pic=3e-3, lam=0.1)
    res = entrainer(cfg_mini, "uni", facteur=4, graine=0, racine=tmp_path / "runs")
    p = 1.0 / np.arange(1, 257)
    p /= p.sum()
    entropie = float(-(p * np.log(p)).sum())
    assert res["perte_eval"] == pytest.approx(entropie, abs=0.08)
    assert res["perte_eval"] < np.log(512) - 1.0


def ecarts(da, db):
    pa, pb = torch.load(da / "poids_final.pt"), torch.load(db / "poids_final.pt")
    return {
        "ecart_max_abs_poids": max(float((pa[k] - pb[k]).abs().max()) for k in pa),
        "ecart_relatif_norme": max(float((pa[k] - pb[k]).norm() / pa[k].norm()) for k in pa),
        "ecart_perte_eval": abs(json.loads((da / "resultat.json").read_text())["perte_eval"]
                                - json.loads((db / "resultat.json").read_text())["perte_eval"]),
        "bit_a_bit": all(torch.equal(pa[k], pb[k]) for k in pa),
    }


def test_meme_graine_cpu_identique(cfg_mini, tmp_path):
    entrainer(cfg_mini, "a", 1, 7, tmp_path)
    entrainer(cfg_mini, "b", 1, 7, tmp_path)
    assert ecarts(tmp_path / "a", tmp_path / "b")["bit_a_bit"]
    entrainer(cfg_mini, "c", 1, 8, tmp_path)
    assert not ecarts(tmp_path / "a", tmp_path / "c")["bit_a_bit"]     # une autre graine change bien le résultat


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS indisponible")
def test_meme_graine_mps_mesure(cfg_mini, tmp_path):
    """Deux lancements MPS à graine égale. Le test MESURE l'écart ; il n'exige pas qu'il soit nul.
    Il exige que tout ce qui ne dépend pas du GPU soit identique, et que l'écart reste petit devant
    l'écart entre deux graines.

    La mesure est écrite dans le dossier temporaire du test, jamais dans le dépôt. Si la variable
    d'environnement ODOMETRE_SORTIE_TESTS désigne un dossier, une copie y est déposée
    (scripts/enregistrer_tests.py s'en sert pour archiver la mesure avec le résultat de la suite)."""
    cfg_mini["divers"]["appareil"] = "mps"
    for nom, g in (("a", 7), ("b", 7), ("c", 8)):
        entrainer(cfg_mini, nom, 3, g, tmp_path)
    for f in ("taux.npy", "normes_init.npy"):
        assert np.array_equal(np.load(tmp_path / "a" / f), np.load(tmp_path / "b" / f))
    ea, eb = np.load(tmp_path / "a" / "expositions.npz"), np.load(tmp_path / "b" / "expositions.npz")
    assert all(np.array_equal(ea[k], eb[k]) for k in ea.files)
    meme, autre = ecarts(tmp_path / "a", tmp_path / "b"), ecarts(tmp_path / "a", tmp_path / "c")
    sortie = {"torch": torch.__version__, "pas": 300, "meme_graine": meme, "graines_differentes": autre}
    (tmp_path / "non_determinisme_mps_test.json").write_text(json.dumps(sortie, indent=2))
    dossier = os.environ.get("ODOMETRE_SORTIE_TESTS")
    if dossier:
        Path(dossier).mkdir(parents=True, exist_ok=True)
        (Path(dossier) / "non_determinisme_mps_test.json").write_text(json.dumps(sortie, indent=2))
    assert meme["ecart_relatif_norme"] < 0.5 * autre["ecart_relatif_norme"]
