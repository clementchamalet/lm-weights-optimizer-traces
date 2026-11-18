"""Jeu replié (scripts/jauge.py) : invariance des statistiques et de la fonction, à réponse connue.

Petit modèle aléatoire en float64 sur CPU. On applique des reparamétrisations exactes (S2 à S6 de jauge.py) et on
vérifie que la fonction (logits) ne bouge pas, que les statistiques repliées ne bougent pas, et que les
statistiques brutes concernées bougent.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import jauge as J  # noqa: E402
from odometre import stats as S  # noqa: E402
from odometre.modele import ConfigModele, Decodeur  # noqa: E402

D, COUCHES, TETES, VOCAB, CTX = 32, 2, 4, 64, 8


@pytest.fixture(scope="module")
def modele():
    torch.manual_seed(0)
    m = Decodeur(ConfigModele(vocab=VOCAB, ctx=CTX, d=D, couches=COUCHES, tetes=TETES)).double()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():                       # gains non triviaux, comme après entraînement
        for n, p in m.named_parameters():
            if p.dim() == 1:
                p.copy_(torch.exp(0.5 * torch.randn(p.shape, generator=g, dtype=torch.float64)))
    return m


def logits(m, etat):
    m2 = Decodeur(ConfigModele(vocab=VOCAB, ctx=CTX, d=D, couches=COUCHES, tetes=TETES)).double()
    m2.load_state_dict({k: torch.as_tensor(v) for k, v in etat.items()})
    x = torch.arange(2 * CTX).remainder(VOCAB).view(2, CTX)
    with torch.no_grad():
        return m2(x)


def orbite(etat, rng):
    """Composition de reparamétrisations exactes S2 (vectorielle), S3, S4, S5, S6."""
    e = {k: v.clone() for k, v in etat.items()}
    dh = D // TETES
    for g, lect in J._lecteurs(COUCHES).items():                   # S2 : c vecteur
        c = torch.as_tensor(np.exp(rng.normal(0, 0.7, D)))
        e[g] = e[g] * c
        for w in lect:
            e[w] = e[w] / c[None, :]
    un = torch.ones(D, dtype=torch.float64)
    for i in range(COUCHES):
        qkv = e[f"blocs.{i}.attn.qkv.weight"]
        q, k, v = qkv[:D].clone(), qkv[D:2 * D].clone(), qkv[2 * D:].clone()
        o = e[f"blocs.{i}.attn.proj.weight"].clone()
        for h in range(TETES):
            sl = slice(h * dh, (h + 1) * dh)
            A = torch.as_tensor(rng.normal(0, 1, (dh, dh)) + 3 * np.eye(dh))
            B = torch.as_tensor(rng.normal(0, 1, (dh, dh)) + 3 * np.eye(dh))
            q[sl], k[sl] = A @ q[sl], torch.linalg.inv(A).T @ k[sl]            # S3
            v[sl], o[:, sl] = B @ v[sl], o[:, sl] @ torch.linalg.inv(B)          # S4
        u = torch.as_tensor(rng.normal(0, 1, (3 * D, 1)))
        # S5 côté lecteur : le lecteur voit γ ⊙ x̂ avec x̂ ⟂ 1, sa direction nulle est donc 1/γ
        e[f"blocs.{i}.attn.qkv.weight"] = torch.cat([q, k, v]) + u * (1 / e[f"blocs.{i}.ln1.weight"])[None, :]
        e[f"blocs.{i}.attn.proj.weight"] = o + un[:, None] * torch.as_tensor(rng.normal(0, 1, (1, D)))  # S5 côté écrivain
        e[f"blocs.{i}.fc.weight"] = e[f"blocs.{i}.fc.weight"] + torch.as_tensor(rng.normal(0, 1, (4 * D, 1))) * (1 / e[f"blocs.{i}.ln2.weight"])[None, :]
        e[f"blocs.{i}.proj.weight"] = e[f"blocs.{i}.proj.weight"] + un[:, None] * torch.as_tensor(rng.normal(0, 1, (1, 4 * D)))
    e["emb.weight"] = e["emb.weight"] + torch.as_tensor(rng.normal(0, 1, (VOCAB, 1))) * un[None, :]
    e["pos.weight"] = e["pos.weight"] + torch.as_tensor(rng.normal(0, 1, (CTX, 1))) * un[None, :]
    e["sortie.weight"] = (e["sortie.weight"] + torch.as_tensor(rng.normal(0, 1, (VOCAB, 1))) * (1 / e["ln_f.weight"])[None, :]
                          + torch.as_tensor(rng.normal(0, 1, (1, D))))                                  # S5 et S6
    return e


def test_orbite_ne_change_pas_la_fonction(modele):
    etat = modele.state_dict()
    a, b = logits(modele, etat), logits(modele, orbite(etat, np.random.default_rng(2)))
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)      # S6 : logits définis à une constante près
    assert torch.max(torch.abs(a - b)).item() < 1e-9


def test_reparametrisations_scalaires_ne_changent_pas_la_fonction(modele):
    etat = modele.state_dict()
    ref = logits(modele, etat)
    for e in (J.replier_gains(etat, COUCHES), J.multiplier_gains(etat, 2.0, COUCHES), J.multiplier_gains(etat, 0.5, COUCHES)):
        assert torch.max(torch.abs(logits(modele, e) - ref)).item() < 1e-10


def test_echelle_residuelle_approximative(modele):
    etat = modele.state_dict()
    ecart = torch.max(torch.abs(logits(modele, J.echelle_residuelle(etat, 2.0, COUCHES)) - logits(modele, etat))).item()
    assert 0 < ecart < 1e-2            # exacte à ε de LayerNorm près seulement


def test_statistiques_repliees_invariantes(modele):
    etat = modele.state_dict()
    a, _ = J.extraire_replie(etat, D, COUCHES, TETES)
    b, _ = J.extraire_replie(orbite(etat, np.random.default_rng(3)), D, COUCHES, TETES)
    for t, inv in J.INVARIANCES.items():
        for s in S.STATS:
            if t not in ("q", "k", "v", "attn_proj"):         # les autres types sont invariants à S2–S6
                assert b[f"{t}.{s}"] == pytest.approx(a[f"{t}.{s}"], rel=1e-7, abs=1e-9, nan_ok=True), (t, s)


def test_statistiques_partielles_bougent(modele):
    """Q, K repliées seules ne sont pas invariantes à S3, V et O pas à S4 ; les brutes pas à S2."""
    etat = modele.state_dict()
    e = orbite(etat, np.random.default_rng(4))
    a, _ = J.extraire_replie(etat, D, COUCHES, TETES)
    b, _ = J.extraire_replie(e, D, COUCHES, TETES)
    for t in ("q", "k", "v", "attn_proj"):
        assert abs(b[f"{t}.frobenius"] / a[f"{t}.frobenius"] - 1) > 1e-3
    brut_a, _ = S.extraire(etat, D, COUCHES)
    brut_b, _ = S.extraire(J.multiplier_gains(etat, 2.0, COUCHES), D, COUCHES)
    assert brut_b["q.frobenius"] == pytest.approx(brut_a["q.frobenius"] / 2, rel=1e-12)
    assert brut_b["mlp_fc.frobenius"] == pytest.approx(brut_a["mlp_fc.frobenius"] / 2, rel=1e-12)
    assert brut_b["attn_proj.frobenius"] == pytest.approx(brut_a["attn_proj.frobenius"], rel=1e-12)


def test_gains_et_repli(modele):
    etat = modele.state_dict()
    r = J.replier_gains(etat, COUCHES)
    assert all(torch.all(r[g] == 1) for g in J._lecteurs(COUCHES))
    a, _ = J.extraire_replie(etat, D, COUCHES, TETES)
    b, _ = J.extraire_replie(J.multiplier_gains(etat, 2.0, COUCHES), D, COUCHES, TETES)
    assert b["gain_ln1.norme"] == pytest.approx(2 * a["gain_ln1.norme"], rel=1e-12)
    assert b["q.frobenius"] == pytest.approx(a["q.frobenius"], rel=1e-12)


def test_bilineaire_rang():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(64, 16)), rng.normal(size=(64, 16))
    st = J.stats_bilineaire(a @ b.T, 16)
    s = np.linalg.svd(a @ b.T, compute_uv=False)[:16]
    assert st["frobenius"] == pytest.approx(np.linalg.norm(a @ b.T), rel=1e-10)
    assert st["rang_stable"] == pytest.approx(np.sum(s ** 2) / s[0] ** 2, rel=1e-10)
    assert np.isfinite(st["alpha_hill"]) and np.isfinite(st["alpha_ks"])
