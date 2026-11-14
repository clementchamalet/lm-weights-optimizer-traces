import copy

import numpy as np
import pytest

VOCAB, CTX = 512, 32


@pytest.fixture
def cfg_mini(tmp_path):
    """Petit modèle et petit corpus synthétique : seuls les tokens < 256 apparaissent."""
    rng = np.random.default_rng(0)
    p = 1.0 / np.arange(1, 257)
    p /= p.sum()
    for nom, n in (("train", 400_000), ("eval", 20_000)):
        rng.choice(256, size=n, p=p).astype(np.uint16).tofile(tmp_path / f"{nom}.bin")
    cfg = {
        "modele": {"vocab": VOCAB, "ctx": CTX, "d": 48, "couches": 2, "tetes": 4, "lie": False, "sigma_init": 0.02},
        "optim": {"eta_pic": 5e-3, "lam": 2.0, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "clip": 1.0,
                  "frac_chauffe": 0.05, "wd_emb": True, "wd_pos": True, "wd_sortie": True, "wd_gains": True},
        "donnees": {"train": str(tmp_path / "train.bin"), "eval": str(tmp_path / "eval.bin"), "n_eval": 64},
        "budget": {"pas_unite": 100, "lot": 8},
        "divers": {"appareil": "cpu", "journal_pas": 50, "ckpt_minutes": 1000, "pause_s": 0.0, "lot_eval": 16},
    }
    return cfg


@pytest.fixture
def copie():
    return copy.deepcopy
