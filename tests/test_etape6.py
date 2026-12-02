"""Étape 6 : accumulation de gradients (recette K, lot de 32 × 256 en deux micro-lots de 16 × 256), recettes N (d = 512)
et S (σ_init = 0,04), plan, et code d'entraînement inchangé au bit près pour les recettes existantes. Tests à réponse
connue (deviations.md, E57)."""
import importlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from odometre import courbe
from odometre.entrainer import entrainer
from odometre.modele import ConfigModele, Decodeur

RACINE = Path(__file__).resolve().parent.parent
REFERENCE = "634cb64"   # dernier commit avant l'étape 6 : code d'entraînement des étapes 4 et 5


def _ancien_paquet(tmp_path: Path):
    """Le paquet odometre du commit de référence, sous le nom odometre_ref, importé depuis un dossier temporaire."""
    dest = tmp_path / "ref" / "odometre_ref"
    dest.mkdir(parents=True)
    noms = subprocess.run(["git", "ls-tree", "--name-only", f"{REFERENCE}:src/odometre"], cwd=RACINE,
                          capture_output=True, text=True, check=True).stdout.split()
    for n in noms:
        if n.endswith(".py"):
            src = subprocess.run(["git", "show", f"{REFERENCE}:src/odometre/{n}"], cwd=RACINE, capture_output=True,
                                 text=True, check=True).stdout
            (dest / n).write_text(src)
    sys.path.insert(0, str(tmp_path / "ref"))
    try:
        return importlib.import_module("odometre_ref.entrainer")
    finally:
        sys.path.pop(0)


def _identiques(da: Path, db: Path) -> None:
    wa, wb = torch.load(da / "poids_final.pt"), torch.load(db / "poids_final.pt")
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    for f in ("taux.npy", "perte_train.npy", "norme_grad.npy", "normes_init.npy", "eval.npy"):
        assert np.load(da / f).tobytes() == np.load(db / f).tobytes(), f
    ea, eb = np.load(da / "expositions.npz"), np.load(db / "expositions.npz")
    assert all(np.array_equal(ea[k], eb[k]) for k in ea.files)
    ra, rb = json.loads((da / "resultat.json").read_text()), json.loads((db / "resultat.json").read_text())
    for k in ("duree_s", "tokens_par_s", "commit", "nom"):
        ra.pop(k), rb.pop(k)
    assert ra == rb


@pytest.mark.parametrize("variante", ["base", "sans_wd_emb", "palier"])
def test_recettes_existantes_identiques_au_bit(cfg_mini, tmp_path, variante):
    """Sans `micro_lots`, le nouveau code donne au bit près les poids, journaux et comptes du code de référence."""
    cfg = json.loads(json.dumps(cfg_mini))
    if variante == "sans_wd_emb":
        cfg["optim"]["wd_emb"] = False
    if variante == "palier":
        cfg["optim"].update({"forme": "palier", "frac_palier": 0.8})
    ancien = _ancien_paquet(tmp_path)
    ra = ancien.entrainer(json.loads(json.dumps(cfg)), "ref", facteur=1, graine=5, racine=tmp_path / "runs")
    rb = entrainer(json.loads(json.dumps(cfg)), "nouveau", facteur=1, graine=5, racine=tmp_path / "runs")
    assert ra is not None and rb is not None and "micro_lots" not in rb
    _identiques(tmp_path / "runs/ref", tmp_path / "runs/nouveau")


def _gradients(modele, x, y, micro):
    modele.zero_grad(set_to_none=False)
    if micro == 1:
        modele(x, y).backward()
    else:
        t = x.shape[0] // micro
        for k in range(micro):
            (modele(x[k * t:(k + 1) * t], y[k * t:(k + 1) * t]) / micro).backward()
    return {n: p.grad.detach().clone() for n, p in modele.named_parameters()}


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 1e-6)])
def test_gradient_accumule_egal_au_lot_entier(cfg_mini, dtype, tol):
    """Écart relatif en norme, tenseur par tenseur : arrondi de la précision (ε float32 = 1,2·10⁻⁷, ε float64 = 2,2·10⁻¹⁶)."""
    torch.manual_seed(0)
    m = Decodeur(ConfigModele(**cfg_mini["modele"])).to(dtype)
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 256, (8, 32), generator=g)
    y = torch.randint(0, 256, (8, 32), generator=g)
    a, b = _gradients(m, x, y, 1), _gradients(m, x, y, 2)
    for n in a:
        assert float((a[n] - b[n]).norm() / a[n].norm()) < tol, n
    jamais = torch.ones(cfg_mini["modele"]["vocab"], dtype=torch.bool)
    jamais[x.unique()] = False
    assert torch.all(a["emb.weight"][jamais] == 0) and torch.all(b["emb.weight"][jamais] == 0)


def test_un_pas_accumule_egal_au_pas_du_lot_entier(cfg_mini, tmp_path):
    """Après un pas d'AdamW (CPU, float32) : même mise à jour à 10⁻³ près en norme relative, tenseur par tenseur, même
    perte et même norme de gradient journalisées. Au premier pas, m̂/(√v̂ + ε) ≈ signe(g) : les coordonnées où |g| est de
    l'ordre de l'arrondi bougent de ηₜ·δg/ε, d'où une tolérance plus large que pour le gradient lui-même."""
    a = json.loads(json.dumps(cfg_mini))
    b = json.loads(json.dumps(cfg_mini))
    b["budget"]["micro_lots"] = 2
    for cfg, nom in ((a, "entier"), (b, "accumule")):
        entrainer(cfg, nom, facteur=1, graine=4, racine=tmp_path / "runs", arret_apres=1)
    ca = torch.load(tmp_path / "runs/entier/checkpoint.pt", weights_only=False)
    cb = torch.load(tmp_path / "runs/accumule/checkpoint.pt", weights_only=False)
    torch.manual_seed(4)
    w0 = Decodeur(ConfigModele(**cfg_mini["modele"])).state_dict()
    for k in w0:
        maj = ca["modele"][k] - w0[k]
        if float(maj.norm()) > 0:
            assert float((ca["modele"][k] - cb["modele"][k]).norm() / maj.norm()) < 1e-3, k
    assert ca["perte"][0] == pytest.approx(cb["perte"][0], rel=1e-6)
    assert ca["grad"][0] == pytest.approx(cb["grad"][0], rel=1e-5)
    assert ca["taux"].tobytes() == cb["taux"].tobytes()


@pytest.mark.parametrize("appareil", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS absent"))])
def test_accumulation_comptes_exacts_et_lignes_jamais_vues(cfg_mini, tmp_path, appareil):
    """Lot de 8 en deux micro-lots, deux fois moins de pas que le lot de 4 : mêmes tokens et mêmes fenêtres, comptes
    exacts (pas × lot × contexte), lignes jamais vues identiques au bit près à l'initialisation, courbe exacte."""
    cfg_mini["optim"]["wd_emb"] = False
    cfg_mini["divers"]["appareil"] = appareil
    a = json.loads(json.dumps(cfg_mini))
    a["budget"] = {"pas_unite": 200, "lot": 4}
    b = json.loads(json.dumps(cfg_mini))
    b["budget"] = {"pas_unite": 100, "lot": 8, "micro_lots": 2}
    ra = entrainer(a, "a", facteur=1, graine=3, racine=tmp_path / "runs")
    rb = entrainer(b, "b", facteur=1, graine=3, racine=tmp_path / "runs")
    assert ra["tokens_D"] == rb["tokens_D"] == 200 * 4 * 32 and rb["micro_lots"] == 2 and rb["pas"] == 100
    for nom, r in (("a", ra), ("b", rb)):
        d = tmp_path / "runs" / nom
        expo = np.load(d / "expositions.npz")
        assert int(expo["entree"].sum()) == r["pas"] * r["lot"] * 32
        assert int(expo["pas_presents"].max()) <= r["pas"]
        jamais = torch.from_numpy(expo["entree"] == 0)
        torch.manual_seed(3)
        init = Decodeur(ConfigModele(**cfg_mini["modele"])).emb.weight.detach()
        fin = torch.load(d / "poids_final.pt")["emb.weight"]
        assert jamais.sum() >= 256 and torch.equal(fin[jamais], init[jamais])
        assert np.load(d / "taux.npy").tobytes() == courbe.tous_les_taux(r["pas"], r["chauffe"], cfg_mini["optim"]["eta_pic"]).tobytes()
    ea, eb = np.load(tmp_path / "runs/a/expositions.npz"), np.load(tmp_path / "runs/b/expositions.npz")
    assert np.array_equal(ea["entree"], eb["entree"]) and np.array_equal(ea["cible"], eb["cible"])
    # le pas t du lot de 8 voit les fenêtres des pas 2t et 2t + 1 du lot de 4 : premier et dernier pas présents se correspondent
    vus = ea["entree"] > 0
    assert np.array_equal(eb["premier"][vus], ea["premier"][vus] // 2) and np.array_equal(eb["dernier"][vus], ea["dernier"][vus] // 2)


def test_micro_lots_invalide(cfg_mini, tmp_path):
    cfg_mini["budget"]["micro_lots"] = 3
    with pytest.raises(ValueError):
        entrainer(cfg_mini, "x", facteur=1, graine=0, racine=tmp_path / "runs")


def test_recettes_etape6_seules_differences():
    e = yaml.safe_load((RACINE / "configs/etape3_sans_wd_emb.yaml").read_text())
    n = yaml.safe_load((RACINE / "configs/etape6_largeur.yaml").read_text())
    s = yaml.safe_load((RACINE / "configs/etape6_sigma.yaml").read_text())
    k = yaml.safe_load((RACINE / "configs/etape6_accumulation.yaml").read_text())
    assert n["modele"]["d"] == 512 and dict(n, modele=e["modele"]) == e and dict(n["modele"], d=256) == e["modele"]
    assert s["modele"]["sigma_init"] == 0.04 and dict(s, modele=e["modele"]) == e and dict(s["modele"], sigma_init=0.02) == e["modele"]
    assert k["budget"] == {"pas_unite": 500, "lot": 32, "micro_lots": 2} and dict(k, budget=e["budget"]) == e
    for b in (1, 2, 4, 8):   # mêmes tokens que E au même budget, deux fois moins de pas ; micro-lot de 16 × 256
        assert k["budget"]["pas_unite"] * b * k["budget"]["lot"] == e["budget"]["pas_unite"] * b * e["budget"]["lot"]
        assert k["budget"]["lot"] // k["budget"]["micro_lots"] == 16
    # le MLP suit la largeur (4·d) et les têtes restent 4 : 128 dimensions par tête
    m = Decodeur(ConfigModele(**dict(n["modele"], vocab=64)))
    assert m.blocs[0].fc.weight.shape == (2048, 512) and m.blocs[0].attn.tetes == 4


def test_sigma_double_initialisation_proportionnelle():
    """Même graine : σ_init = 0,04 donne exactement deux fois l'initialisation de σ_init = 0,02 (gains de LayerNorm à 1)."""
    c = dict(vocab=64, ctx=8, d=16, couches=2, tetes=2, lie=False)
    torch.manual_seed(7)
    a = Decodeur(ConfigModele(**c, sigma_init=0.02)).state_dict()
    torch.manual_seed(7)
    b = Decodeur(ConfigModele(**c, sigma_init=0.04)).state_dict()
    for k in a:
        if a[k].dim() >= 2:
            assert torch.allclose(b[k], 2 * a[k], rtol=1e-6, atol=0), k
        else:
            assert torch.equal(a[k], b[k])


def test_plan_etape6():
    p = yaml.safe_load((RACINE / "configs/plan_etape6.yaml").read_text())
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    lam_E = {r["facteur"]: r["lam"] for r in p3["runs"] if r["niveau"] == "E"}
    noms = [r["nom"] for r in p["runs"]]
    assert len(noms) == len(set(noms)) == 6 + 6 + 8 + 2
    attendu = {"N": ("configs/etape6_largeur.yaml", (1, 2, 4), 1), "S": ("configs/etape6_sigma.yaml", (1, 2, 4), 1),
               "K": ("configs/etape6_accumulation.yaml", (1, 2, 4, 8), 2), "L": ("configs/etape5_lot8.yaml", (8,), 0.5)}
    for niv, (cfg, budgets, f_lam) in attendu.items():
        rr = [r for r in p["runs"] if r["niveau"] == niv]
        assert sorted({r["facteur"] for r in rr}) == list(budgets) and {r["config"] for r in rr} == {cfg}
        for r in rr:
            k = int(r["nom"].split("_g")[1])
            assert k in (12, 13) and r["graine"] == 1000 * k + r["facteur"] and r["eta"] == 2e-3
            assert r["lam"] == pytest.approx(lam_E[r["facteur"]] * f_lam, rel=1e-12)
            assert p["rho_par_budget"][niv][r["facteur"]] == pytest.approx(1.0005, rel=3e-3)   # ρ de E (échauffement arrondi au pas)
