"""Les groupes de paramètres appliquent le weight decay là où la recette le dit, embeddings compris."""
from pathlib import Path

import torch
import yaml

from odometre import optim
from odometre.modele import ConfigModele, Decodeur

RACINE = Path(__file__).resolve().parent.parent
PARTOUT = {"emb": True, "pos": True, "sortie": True, "gains": True, "matrices": True}


def petit(lie=False):
    torch.manual_seed(0)
    return Decodeur(ConfigModele(vocab=64, ctx=8, d=16, couches=2, tetes=2, lie=lie))


def pas_a_gradient_nul(m, wd, eta=0.1, lam=0.5):
    opt = optim.construire(m, eta, lam, 0.9, 0.95, 1e-8, wd)
    avant = {n: p.detach().clone() for n, p in m.named_parameters()}
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    return avant, {n: p.detach() for n, p in m.named_parameters()}, 1 - eta * lam


def test_recette_etape0_decay_partout():
    co = yaml.safe_load((RACINE / "configs" / "etape0.yaml").read_text())["optim"]
    cm = yaml.safe_load((RACINE / "configs" / "etape0.yaml").read_text())["modele"]
    assert cm["lie"] is False
    wd = {"emb": co["wd_emb"], "pos": co["wd_pos"], "sortie": co["wd_sortie"], "gains": co["wd_gains"], "matrices": True}
    assert wd == PARTOUT
    m = petit()
    gs = optim.groupes(m, co["lam"], wd)
    assert all(g["weight_decay"] == co["lam"] > 0 for g in gs)
    assert {g["nom"] for g in gs} == set(optim.FAMILLES)
    ids = [id(p) for g in gs for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))   # chaque paramètre une fois, aucun oublié
    emb = next(g for g in gs if g["nom"] == "emb")
    assert any(p is m.emb.weight for p in emb["params"])


def test_decay_applique_a_tous_les_tenseurs():
    avant, apres, facteur = pas_a_gradient_nul(petit(), PARTOUT)
    for n in avant:
        assert torch.equal(apres[n], avant[n] * facteur), n


def test_decay_coupe_sur_embeddings():
    wd = dict(PARTOUT, emb=False)
    avant, apres, facteur = pas_a_gradient_nul(petit(), wd)
    assert torch.equal(apres["emb.weight"], avant["emb.weight"])
    for n in avant:
        if n != "emb.weight":
            assert torch.equal(apres[n], avant[n] * facteur), n


def test_embeddings_lies_un_seul_tenseur():
    m = petit(lie=True)
    gs = optim.groupes(m, 0.5, PARTOUT)
    assert m.sortie.weight is m.emb.weight
    assert "sortie" not in {g["nom"] for g in gs}
    assert sum(len(g["params"]) for g in gs) == len(list(m.parameters()))


def test_familles():
    noms = dict(petit().named_parameters()).keys()
    f = {n: optim.famille(n) for n in noms}
    assert f["emb.weight"] == "emb" and f["pos.weight"] == "pos" and f["sortie.weight"] == "sortie"
    assert f["blocs.0.ln1.weight"] == f["ln_f.weight"] == "gains"
    assert f["blocs.1.attn.qkv.weight"] == f["blocs.0.proj.weight"] == "matrices"
