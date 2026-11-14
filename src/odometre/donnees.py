"""Flux d'entraînement à passage unique sur un fichier de tokens uint16."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Fenetres:
    """Fenêtres disjointes de ctx+1 tokens : entrée = les ctx premiers, cible = les ctx derniers."""

    def __init__(self, chemin: str | Path, ctx: int):
        self.tokens = np.memmap(chemin, dtype=np.uint16, mode="r")
        self.ctx = ctx
        self.n = len(self.tokens) // (ctx + 1)

    def lot(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        L = self.ctx + 1
        bloc = np.stack([self.tokens[i * L:(i + 1) * L] for i in np.sort(indices)]).astype(np.int64)
        return bloc[:, :-1], bloc[:, 1:]


def ordre_passage_unique(n_fenetres: int, pas: int, lot: int, graine: int) -> np.ndarray:
    """Indices des fenêtres vues, sans répétition : tableau (pas, lot)."""
    besoin = pas * lot
    if besoin > n_fenetres:
        raise ValueError(f"corpus trop petit : {besoin} fenêtres demandées, {n_fenetres} disponibles")
    perm = np.random.default_rng([graine, 7919]).permutation(n_fenetres)[:besoin]
    assert len(np.unique(perm)) == besoin
    return perm.reshape(pas, lot)


class Expositions:
    """Comptes exacts par token dans le flux d'entraînement."""

    def __init__(self, vocab: int):
        self.vocab = vocab
        self.entree = np.zeros(vocab, dtype=np.int64)   # occurrences en entrée
        self.cible = np.zeros(vocab, dtype=np.int64)    # occurrences en cible
        self.pas_presents = np.zeros(vocab, dtype=np.int32)  # nombre de pas où le token est en entrée
        self.premier = np.full(vocab, -1, dtype=np.int32)
        self.dernier = np.full(vocab, -1, dtype=np.int32)

    def ajouter(self, t: int, x: np.ndarray, y: np.ndarray) -> None:
        cx = np.bincount(x.ravel(), minlength=self.vocab)
        self.entree += cx
        self.cible += np.bincount(y.ravel(), minlength=self.vocab)
        present = cx > 0
        self.pas_presents[present] += 1
        self.premier[present & (self.premier < 0)] = t
        self.dernier[present] = t

    def etat(self) -> dict[str, np.ndarray]:
        return {"entree": self.entree, "cible": self.cible, "pas_presents": self.pas_presents,
                "premier": self.premier, "dernier": self.dernier}

    def charger(self, d: dict) -> None:
        for k in ("entree", "cible", "pas_presents", "premier", "dernier"):
            setattr(self, k, np.array(d[k]))
