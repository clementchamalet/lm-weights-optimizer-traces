"""Étape 3 : recettes d'embeddings. Sans weight decay, une ligne jamais vue reste à son initialisation au bit près ;
avec embeddings liés, la matrice partagée est un seul paramètre, au bon weight decay, et le compte de paramètres est exact."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from odometre import optim
from odometre.entrainer import entrainer
from odometre.modele import ConfigModele, Decodeur

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "scripts"))
PARTOUT = {"emb": True, "pos": True, "sortie": True, "gains": True, "matrices": True}


def init_reconstruite(cm: dict, graine: int) -> dict:
    """Initialisation exacte d'un run, refaite sur CPU comme dans odometre.entrainer."""
    torch.manual_seed(graine)
    return {k: v.detach().clone() for k, v in Decodeur(ConfigModele(**cm)).state_dict().items()}


@pytest.mark.parametrize("appareil", ["cpu", "mps"])
def test_ligne_jamais_vue_inchangee_sans_wd(cfg_mini, tmp_path, appareil):
    if appareil == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS indisponible")
    cfg_mini["divers"]["appareil"] = appareil
    cfg_mini["optim"]["wd_emb"] = False
    graine = 3
    entrainer(cfg_mini, "sans_wd", facteur=3, graine=graine, racine=tmp_path / "runs")
    d = tmp_path / "runs" / "sans_wd"
    expo = np.load(d / "expositions.npz")
    final = torch.load(d / "poids_final.pt")
    init = init_reconstruite(cfg_mini["modele"], graine)
    # l'initialisation reconstruite est celle du run : mêmes normes au bit près que normes_init.npy
    assert np.array_equal(init["emb.weight"].norm(dim=1).double().numpy(), np.load(d / "normes_init.npy"))
    jamais = expo["entree"] == 0
    assert jamais.sum() >= 256                                   # tokens 256..511 absents du corpus
    assert torch.equal(final["emb.weight"][jamais], init["emb.weight"][jamais])   # au bit près, après 300 pas
    vus = expo["entree"] > 0
    assert not torch.equal(final["emb.weight"][vus], init["emb.weight"][vus])
    assert (final["emb.weight"][vus] != init["emb.weight"][vus]).any(dim=1).all()  # chaque ligne vue a bougé
    # les autres familles gardent leur weight decay : la matrice de sortie a changé partout
    assert (final["sortie.weight"] != init["sortie.weight"]).any(dim=1).all()


def test_lies_un_seul_parametre_au_bon_weight_decay():
    torch.manual_seed(0)
    m = Decodeur(ConfigModele(vocab=64, ctx=8, d=16, couches=2, tetes=2, lie=True))
    assert m.sortie.weight is m.emb.weight
    for wd_emb in (True, False):
        gs = optim.groupes(m, 0.5, dict(PARTOUT, emb=wd_emb))
        tous = [p for g in gs for p in g["params"]]
        assert sum(p is m.emb.weight for p in tous) == 1            # enregistrée une seule fois
        assert len({id(p) for p in tous}) == len(tous) == len(list(m.parameters()))
        assert sum(p.numel() for p in tous) == m.n_parametres()
        g_emb = [g for g in gs if any(p is m.emb.weight for p in g["params"])]
        assert len(g_emb) == 1 and g_emb[0]["nom"] == "emb" and g_emb[0]["weight_decay"] == (0.5 if wd_emb else 0.0)
        assert "sortie" not in {g["nom"] for g in gs}
    opt = optim.construire(m, 0.1, 0.5, 0.9, 0.95, 1e-8, PARTOUT)
    assert sum(p is m.emb.weight for g in opt.param_groups for p in g["params"]) == 1


def test_lies_nombre_de_parametres():
    for f in ("etape0.yaml", "etape3_lies.yaml"):
        cm = yaml.safe_load((RACINE / "configs" / f).read_text())["modele"]
        V, T, d, L = cm["vocab"], cm["ctx"], cm["d"], cm["couches"]
        bloc = 2 * d + 3 * d * d + d * d + 4 * d * d + 4 * d * d      # deux gains, QKV, projection, MLP
        attendu = V * d + T * d + L * bloc + d + (0 if cm["lie"] else V * d)
        assert Decodeur(ConfigModele(**cm)).n_parametres() == attendu, f
    n0 = Decodeur(ConfigModele(**yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())["modele"])).n_parametres()
    cl = yaml.safe_load((RACINE / "configs/etape3_lies.yaml").read_text())["modele"]
    assert Decodeur(ConfigModele(**cl)).n_parametres() == n0 - cl["vocab"] * cl["d"]


def test_lies_initialisation_partagee_avec_non_lies():
    """À graine égale, G partage avec E et F l'initialisation des embeddings, des positions et des blocs."""
    cm = dict(vocab=64, ctx=8, d=16, couches=2, tetes=2, sigma_init=0.02)
    a, b = init_reconstruite(dict(cm, lie=False), 7), init_reconstruite(dict(cm, lie=True), 7)
    for k in a:
        if k != "sortie.weight":
            assert torch.equal(a[k], b[k]), k
    assert torch.equal(b["sortie.weight"], b["emb.weight"])


def test_lies_entrainement_et_extraction(cfg_mini, tmp_path):
    import jauge
    from odometre import stats as S
    cfg_mini["modele"]["lie"] = True
    entrainer(cfg_mini, "lie", facteur=1, graine=2, racine=tmp_path / "runs")
    etat = torch.load(tmp_path / "runs" / "lie" / "poids_final.pt")
    assert torch.equal(etat["emb.weight"], etat["sortie.weight"])
    cm = cfg_mini["modele"]
    scal, tabs = S.extraire(etat, cm["d"], cm["couches"])
    assert np.array_equal(tabs["normes_emb"], tabs["normes_sortie"])
    scal_r, normes = jauge.extraire_replie(etat, cm["d"], cm["couches"], cm["tetes"])
    assert normes.shape == (cm["vocab"],) and all(np.isfinite(v) for v in scal_r.values())


def test_recettes_etape3_une_seule_difference():
    base = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())
    e = yaml.safe_load((RACINE / "configs/etape3_sans_wd_emb.yaml").read_text())
    g = yaml.safe_load((RACINE / "configs/etape3_lies.yaml").read_text())
    assert e["optim"]["wd_emb"] is False and dict(e, optim=dict(e["optim"], wd_emb=True)) == base
    assert g["modele"]["lie"] is True and dict(g, modele=dict(g["modele"], lie=False)) == base
