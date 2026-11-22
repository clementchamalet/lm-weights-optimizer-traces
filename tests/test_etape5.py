"""Étape 5 : recette L (lot de 8 × 256), lecture partielle des safetensors, courbes publiées de Pythia et d'OLMo 2,
fréquences pondérées, domaine fiable et front restreint au domaine. Tests à réponse connue."""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from odometre import courbe
from odometre.entrainer import entrainer

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "scripts"))
import etape5_commun as C5  # noqa: E402


def test_recette_L_seules_differences():
    e = yaml.safe_load((RACINE / "configs/etape3_sans_wd_emb.yaml").read_text())
    l = yaml.safe_load((RACINE / "configs/etape5_lot8.yaml").read_text())
    assert l["budget"] == {"pas_unite": 2000, "lot": 8} and e["budget"] == {"pas_unite": 1000, "lot": 16}
    assert dict(l, budget=e["budget"]) == e
    for b in (1, 2, 4):
        assert l["budget"]["pas_unite"] * b * l["budget"]["lot"] == e["budget"]["pas_unite"] * b * e["budget"]["lot"]
        pas = l["budget"]["pas_unite"] * b
        assert max(1, round(l["optim"]["frac_chauffe"] * pas)) == 100 * b


def test_plan_L():
    p = yaml.safe_load((RACINE / "configs/plan_etape5.yaml").read_text())
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    lam_E = {r["facteur"]: r["lam"] for r in p3["runs"] if r["niveau"] == "E"}
    assert [r["nom"] for r in p["runs"]] == ["L_b01_g10", "L_b02_g10", "L_b04_g10", "L_b01_g11", "L_b02_g11", "L_b04_g11"]
    for r in p["runs"]:
        assert r["graine"] == 1000 * int(r["nom"][-2:]) + r["facteur"] and r["eta"] == 2e-3
        assert r["lam"] == lam_E[r["facteur"]] / 2 and r["config"] == "configs/etape5_lot8.yaml"
        assert p["rho_par_budget"]["L"][r["facteur"]] == pytest.approx(p["rho_E_par_budget"]["E"][r["facteur"]], rel=1e-3)


def test_lot_reduit_memes_tokens(cfg_mini, tmp_path):
    """Lot divisé par deux et deux fois plus de pas : mêmes tokens, comptes exacts, lignes jamais vues inchangées au bit près."""
    cfg_mini["optim"]["wd_emb"] = False
    a = json.loads(json.dumps(cfg_mini))
    b = json.loads(json.dumps(cfg_mini))
    b["budget"] = {"pas_unite": 200, "lot": 4}
    ra = entrainer(a, "a", facteur=1, graine=3, racine=tmp_path / "runs")
    rb = entrainer(b, "b", facteur=1, graine=3, racine=tmp_path / "runs")
    assert ra["tokens_D"] == rb["tokens_D"] == 100 * 8 * 32
    assert rb["pas"] == 200 and rb["lot"] == 4 and rb["chauffe"] == 10
    for nom, r in (("a", ra), ("b", rb)):
        d = tmp_path / "runs" / nom
        expo = np.load(d / "expositions.npz")
        assert int(expo["entree"].sum()) == r["pas"] * r["lot"] * 32
        jamais = torch.from_numpy(expo["entree"] == 0)
        torch.manual_seed(3)
        from odometre.modele import ConfigModele, Decodeur
        init = Decodeur(ConfigModele(**cfg_mini["modele"])).emb.weight.detach()
        fin = torch.load(d / "poids_final.pt")["emb.weight"]
        assert jamais.sum() >= 256 and torch.equal(fin[jamais], init[jamais])
        t = np.load(d / "taux.npy")
        assert t.tobytes() == courbe.tous_les_taux(r["pas"], r["chauffe"], cfg_mini["optim"]["eta_pic"]).tobytes()
    # même ensemble de fenêtres vues, à graine égale : la permutation est tirée avant le découpage en lots
    ea, eb = np.load(tmp_path / "runs/a/expositions.npz"), np.load(tmp_path / "runs/b/expositions.npz")
    assert np.array_equal(ea["entree"], eb["entree"])


def ecrire_safetensors(chemin: Path, tenseurs: dict) -> None:
    entete, pos, octets = {}, 0, []
    for nom, a in tenseurs.items():
        b = a.astype("<f4" if a.dtype == np.float32 else "<f2").tobytes()
        entete[nom] = {"dtype": "F32" if a.dtype == np.float32 else "F16", "shape": list(a.shape), "data_offsets": [pos, pos + len(b)]}
        pos += len(b)
        octets.append(b)
    h = json.dumps(entete).encode()
    chemin.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(octets))


def test_lecture_partielle_safetensors(tmp_path):
    rng = np.random.default_rng(0)
    autre = rng.normal(size=(300, 40)).astype(np.float32)
    emb = rng.normal(size=(50, 16)).astype(np.float32)
    f = tmp_path / "m.safetensors"
    ecrire_safetensors(f, {"couche.weight": autre, "emb.weight": emb, "fin": np.ones(7, dtype=np.float16)})
    lect = C5.LecteurFichier(f)
    E, trace = C5.tenseur(lect, "emb.weight", morceau=1000)
    assert np.array_equal(E, emb) and trace["forme"] == [50, 16] and trace["dtype"] == "F32"
    import hashlib
    assert trace["sha256_octets_lus"] == hashlib.sha256(emb.astype("<f4").tobytes()).hexdigest()
    assert lect.transferes == 8 + 2 * trace["taille_entete"] + emb.nbytes     # en-tête (lu deux fois) et tenseur, rien d'autre
    F, _ = C5.tenseur(C5.LecteurFichier(f), "fin")
    assert F.dtype == np.float16 and np.all(F == 1)


def test_stats_lignes():
    rng = np.random.default_rng(1)
    E0 = rng.normal(size=(20, 8)).astype(np.float32)
    E = E0.copy()
    E[:5] *= np.float32(0.5)
    E[5:10] += rng.normal(size=(5, 8)).astype(np.float32)
    st = C5.stats_lignes(E, E0)
    assert np.allclose(st["rapport0"][:5], 0.5) and np.allclose(1 - st["cos0"][:5], 0, atol=1e-12)
    assert np.all(1 - st["cos0"][5:10] > 1e-3)
    assert st["identique0"][10:].all() and not st["identique0"][:10].any()
    c = E.astype(np.float64) - E.astype(np.float64).mean(1, keepdims=True)
    assert np.allclose(st["cent"], np.linalg.norm(c, axis=1))
    assert C5.representable_f16(E0.astype(np.float16).astype(np.float32)) and not C5.representable_f16(np.array([0.1], np.float32))


def test_courbe_pythia():
    eta, mn = 6e-4, 6e-5
    assert C5.lr_pythia(0, eta, mn) == 0.0
    assert C5.lr_pythia(715, eta, mn) == pytest.approx(eta / 2)
    assert C5.lr_pythia(1430, eta, mn) == pytest.approx(eta)
    assert C5.lr_pythia(1431, eta, mn) == pytest.approx(eta / 2 * (math.cos(math.pi / 143000) + 1))
    assert C5.lr_pythia(142999, eta, mn) == mn             # le cosinus passe sous le plancher avant la fin
    t = C5.taux_pythia(3, eta, mn)
    assert t[0] == 0.0 and t[2] == pytest.approx(eta * 2 / 1430)
    # Σηₜ par une intégrale indépendante (n continu) : échauffement η·1430/2, puis max(η/2·(1 + cos(π(n − 1430)/143000)), min_lr)
    n = np.linspace(1430, 143000, 2_000_001)
    lr = np.maximum(eta / 2 * (1 + np.cos(np.pi * (n - 1430) / 143000)), mn)
    integrale = eta * 1430 / 2 + np.trapezoid(lr, n)
    assert C5.taux_pythia(143000, eta, mn).sum() == pytest.approx(integrale, rel=1e-4)


def test_courbe_olmo():
    W = 8_388_608_000
    assert C5.lr_olmo(0) == 0.0 and C5.lr_olmo(W // 2) == pytest.approx(2e-4) and C5.lr_olmo(W) == pytest.approx(4e-4)
    assert C5.lr_olmo(5_000_000_000_000) == pytest.approx(4e-5)
    assert W == 4000 * C5.B_OLMO
    t = C5.taux_olmo(4001)
    assert t[0] == pytest.approx(1e-7) and t[3999] == pytest.approx(4e-4) and t[4000] < 4e-4


def test_kappa_et_logQ():
    k = C5.kappa()
    assert 2.6 < k < 2.7    # 1 / (0,95·3/8 + 0,05/3) ≈ 2,68
    # sur le cosinus de E au plus grand budget, Q vaut exactement D·η²
    pas, eta = 16000, 2e-3
    t = courbe.tous_les_taux(pas, 800, eta)
    assert C5.logQ(4096, float((t ** 2).sum()), "tokens") == pytest.approx(math.log10(pas * 4096 * eta ** 2), abs=1e-12)
    assert C5.logQ(4096 * 512, 1.0, "tokens") - C5.logQ(4096 * 512, 1.0, "carres_seuls") == pytest.approx(math.log10(512))


def test_frequences_ponderees_et_domaine():
    c = {"x_A": np.array([10, 0, 30]), "x_B": np.array([10, 0, 30]), "y_A": np.array([0, 5, 5]), "y_B": np.array([0, 5, 5])}
    f = C5.frequences(c, {"x": 3.0, "y": 1.0})
    assert np.allclose(f, [0.75 * 20 / 80, 0.25 * 10 / 20, 0.75 * 60 / 80 + 0.25 * 10 / 20]) and f.sum() == pytest.approx(1)
    cl = [{"classe": k, "centre": (k + 0.5) / 4, "n": 100, "ecart_moities": 0.05} for k in range(-30, -10)]
    cl[3]["ecart_moities"] = 0.2           # classe -27 non fiable : le domaine s'arrête au-dessus
    cl[-1]["n"] = 10                       # classe -11 trop petite : le domaine commence en dessous
    d = C5.domaine(cl)
    assert d["classes"] == list(range(-26, -11)) and d["centre_max"] == (-12 + 0.5) / 4


def test_front_restreint_au_domaine():
    rng = np.random.default_rng(2)
    V = 20000
    lf = rng.uniform(-8, -3, V)
    f = 10 ** lf
    s = np.clip((lf + 6.0) * 0.5, 0, None) + rng.normal(0, 0.01, V)   # s franchit 0,25 à log₁₀ f = -5,5
    n0 = 1.3
    n = n0 * np.exp(s)
    dom_large = {"classes": list(range(-32, -12))}
    fr = C5.front_domaine(n, n0, f, dom_large)
    assert fr["0.25"] == pytest.approx(-5.5, abs=0.05)
    dom_haut = {"classes": list(range(-20, -12))}   # au-dessus de -5 : la première classe est déjà au-dessus de s*
    assert math.isnan(C5.front_domaine(n, n0, f, dom_haut)["0.25"])
