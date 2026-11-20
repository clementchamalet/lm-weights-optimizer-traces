"""Comptes par fenêtre des corpus d'entraînement et de référence (étape 3, comptage des tokens jamais vus).

Usage : uv run python scripts/compter_fenetres.py
Lit data/prep/{train,ref}.bin ; écrit frequences/fenetres.npz :
    n_train, n_ref         nombre de fenêtres du corpus (fenêtres disjointes de ctx + 1 = 257 tokens, comme
                           odometre.donnees.Fenetres ; seuls les 256 premiers tokens sont des entrées)
    fen_train, fen_ref     pour chaque token, nombre de fenêtres où il apparaît au moins une fois en entrée
    jet_train, jet_ref     pour chaque token, nombre d'occurrences en entrée
    fen_ref_q4, jet_ref_q4, n_ref_q4     idem sur le premier quart des fenêtres de référence
    fen_ref_q16, jet_ref_q16, n_ref_q16  idem sur le premier seizième
Ne lit aucun modèle : ce sont des propriétés des corpus.
"""
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
CTX, VOCAB = 256, 50257


def comptes(chemin: Path, n_max: int | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    t = np.memmap(chemin, dtype=np.uint16, mode="r")
    n = len(t) // (CTX + 1)
    if n_max is not None:
        n = min(n, n_max)
    fen = np.zeros(VOCAB, dtype=np.int64)
    jet = np.zeros(VOCAB, dtype=np.int64)
    pas = 20_000
    for i in range(0, n, pas):
        j = min(n, i + pas)
        bloc = np.asarray(t[i * (CTX + 1):j * (CTX + 1)]).reshape(j - i, CTX + 1)[:, :CTX].astype(np.int64)
        jet += np.bincount(bloc.ravel(), minlength=VOCAB)
        s = np.sort(bloc, axis=1)
        nouveau = np.ones_like(s, dtype=bool)
        nouveau[:, 1:] = s[:, 1:] != s[:, :-1]
        fen += np.bincount(s[nouveau], minlength=VOCAB)
    return n, fen, jet


def main() -> None:
    out = {}
    out["n_train"], out["fen_train"], out["jet_train"] = comptes(RACINE / "data/prep/train.bin")
    out["n_ref"], out["fen_ref"], out["jet_ref"] = comptes(RACINE / "data/prep/ref.bin")
    for q in (4, 16):
        out[f"n_ref_q{q}"], out[f"fen_ref_q{q}"], out[f"jet_ref_q{q}"] = comptes(RACINE / "data/prep/ref.bin", out["n_ref"] // q)
    np.savez_compressed(RACINE / "frequences/fenetres.npz", **out)
    for k in ("train", "ref", "ref_q4", "ref_q16"):
        print(k, "fenêtres", int(out[f"n_{k}"]), "tokens présents", int((out[f"fen_{k}"] > 0).sum()))


if __name__ == "__main__":
    main()
