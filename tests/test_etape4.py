"""Étape 4 : courbe palier puis chute. Le cosinus est inchangé au bit près par rapport au code de 7d38e3f ; Σηₜ de la
courbe palier égale sa forme fermée ; une ligne sans gradient décroît exactement en Π(1 − ηₜλ) sous la courbe palier."""
import math
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from odometre import courbe
from odometre.entrainer import entrainer

RACINE = Path(__file__).resolve().parent.parent
BUDGETS = (1, 2, 4, 8, 16)


def courbe_7d38e3f() -> types.ModuleType:
    """Le module courbe.py tel qu'au commit 7d38e3f (code des étapes 0 à 3)."""
    src = subprocess.run(["git", "show", "7d38e3f:src/odometre/courbe.py"], cwd=RACINE, capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("courbe_7d38e3f")
    exec(compile(src, "courbe_7d38e3f", "exec"), m.__dict__)
    return m


@pytest.mark.parametrize("b", BUDGETS)
@pytest.mark.parametrize("eta", [1e-3, 2e-3, 3e-3, 4e-3])
def test_cosinus_identique_au_bit_pres(b, eta):
    ancien = courbe_7d38e3f()
    cfg = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())
    pas = cfg["budget"]["pas_unite"] * b
    chauffe = max(1, round(cfg["optim"]["frac_chauffe"] * pas))
    a = ancien.tous_les_taux(pas, chauffe, eta)
    n1 = courbe.tous_les_taux(pas, chauffe, eta)
    n2 = courbe.tous_les_taux(pas, chauffe, eta, "cosinus", None)
    assert a.tobytes() == n1.tobytes() == n2.tobytes()
    assert all(ancien.taux(t, pas, chauffe, eta) == courbe.taux(t, pas, chauffe, eta) for t in (0, chauffe - 1, chauffe, pas // 2, pas - 1))


@pytest.mark.parametrize("b", BUDGETS)
def test_palier_forme_fermee(b):
    pas, eta = 1000 * b, 2e-3
    chauffe, fin = max(1, round(0.05 * pas)), courbe.fin_palier(pas, 0.8)
    t = courbe.tous_les_taux(pas, chauffe, eta, "palier", fin)
    assert fin == 800 * b
    assert t.sum() == pytest.approx(courbe.somme_palier(pas, chauffe, eta, fin), rel=1e-12)
    assert np.all(t[chauffe:fin] == eta) and t[chauffe - 1] == eta
    assert np.all(np.diff(t[:chauffe]) > 0) and np.all(np.diff(t[fin:]) < 0)
    assert t[-1] == pytest.approx(eta / (pas - fin), rel=1e-12)
    # rapport aux sommes du cosinus : Σηₜ ≈ 1,75 fois, Σηₜ² ≈ 2,2 fois
    c = courbe.tous_les_taux(pas, chauffe, eta)
    assert t.sum() / c.sum() == pytest.approx(1.75, abs=0.01)
    assert (t ** 2).sum() / (c ** 2).sum() == pytest.approx(2.23, abs=0.02)


def test_palier_parametres_invalides():
    with pytest.raises(ValueError):
        courbe.taux(500, 1000, 50, 2e-3, "palier", None)
    with pytest.raises(ValueError):
        courbe.taux(500, 1000, 50, 2e-3, "palier", 1000)
    with pytest.raises(ValueError):
        courbe.taux(500, 1000, 50, 2e-3, "lineaire", 800)


@pytest.mark.parametrize("appareil", ["cpu", "mps"])
def test_palier_decroissance_exacte(cfg_mini, tmp_path, appareil):
    """Sous la courbe palier, une ligne jamais vue décroît comme Π(1 − ηₜλ) ; le taux journalisé est la courbe palier."""
    if appareil == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS indisponible")
    cfg_mini["divers"]["appareil"] = appareil
    cfg_mini["optim"].update({"forme": "palier", "frac_palier": 0.8})
    res = entrainer(cfg_mini, "palier", facteur=3, graine=1, racine=tmp_path / "runs")
    d = tmp_path / "runs" / "palier"
    taux = np.load(d / "taux.npy")
    pas = 300
    chauffe, fin = max(1, round(0.05 * pas)), courbe.fin_palier(pas, 0.8)
    assert taux.tobytes() == courbe.tous_les_taux(pas, chauffe, cfg_mini["optim"]["eta_pic"], "palier", fin).tobytes()
    assert res["forme"] == "palier" and res["fin_palier"] == fin
    expo = np.load(d / "expositions.npz")
    init = np.load(d / "normes_init.npy")
    final = torch.load(d / "poids_final.pt")["emb.weight"].double().norm(dim=1).numpy()
    jamais = expo["entree"] == 0
    assert jamais.sum() >= 256
    lam = cfg_mini["optim"]["lam"]
    attendu = math.exp(courbe.log_produit(taux, lam))
    assert np.allclose(final[jamais] / init[jamais], attendu, rtol=1e-4)
    assert res["rho"] == pytest.approx(lam * courbe.somme_palier(pas, chauffe, cfg_mini["optim"]["eta_pic"], fin), rel=1e-12)
    # la courbe cosinus donnerait un autre produit : le test distingue les deux formes
    cos = courbe.tous_les_taux(pas, chauffe, cfg_mini["optim"]["eta_pic"])
    assert abs(math.exp(courbe.log_produit(cos, lam)) / attendu - 1) > 0.1


def test_recettes_etape4_seules_differences():
    e0 = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())
    e3 = yaml.safe_load((RACINE / "configs/etape3_sans_wd_emb.yaml").read_text())
    w = yaml.safe_load((RACINE / "configs/etape4_palier_sans_wd_emb.yaml").read_text())
    v = yaml.safe_load((RACINE / "configs/etape4_palier.yaml").read_text())
    for r, base in ((w, e3), (v, e0)):
        assert r["optim"]["forme"] == "palier" and r["optim"]["frac_palier"] == 0.8
        o = {k: x for k, x in r["optim"].items() if k not in ("forme", "frac_palier")}
        assert dict(r, optim=o) == base
    assert "forme" not in e0["optim"] and "forme" not in e3["optim"]      # recettes antérieures : cosinus par défaut
