"""Tokenise les fragments d'OpenWebText et les répartit, document par document, en trois ensembles disjoints.

Usage : uv run python scripts/preparer_donnees.py
Sorties : data/prep/{train,ref,eval}.bin (uint16), data/prep/meta.json,
          frequences/comptes_{train,ref,eval}.npy (comptes unigrammes, versionnés).
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

RACINE = Path(__file__).resolve().parent.parent
BRUT, PREP, FREQ = RACINE / "data" / "brut", RACINE / "data" / "prep", RACINE / "frequences"
GRAINE = 20261114
PARTS = (("train", 0.55), ("ref", 0.44), ("eval", 0.01))
FIN_DE_TEXTE, VOCAB = 50256, 50257


def main() -> None:
    PREP.mkdir(parents=True, exist_ok=True)
    FREQ.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(BRUT / "gpt2" / "tokenizer.json"))
    assert tok.get_vocab_size() == VOCAB and tok.token_to_id("<|endoftext|>") == FIN_DE_TEXTE
    rng = np.random.default_rng(GRAINE)
    seuils = np.cumsum([p for _, p in PARTS])
    sorties = {n: open(PREP / f"{n}.bin", "wb") for n, _ in PARTS}
    comptes = {n: np.zeros(VOCAB, dtype=np.int64) for n, _ in PARTS}
    docs = {n: 0 for n, _ in PARTS}
    fragments = sorted((BRUT / "openwebtext" / "plain_text").glob("*.parquet"))
    for frag in fragments:
        for lot in pq.ParquetFile(frag).iter_batches(batch_size=2000, columns=["text"]):
            textes = lot.column("text").to_pylist()
            encodes = tok.encode_batch(textes, add_special_tokens=False)
            tirages = rng.random(len(textes))
            for enc, u in zip(encodes, tirages):
                nom = PARTS[int(np.searchsorted(seuils, u, side="right"))][0]
                ids = np.asarray(enc.ids + [FIN_DE_TEXTE], dtype=np.uint16)
                sorties[nom].write(ids.tobytes())
                comptes[nom] += np.bincount(ids, minlength=VOCAB)
                docs[nom] += 1
        print(frag.name, {n: int(c.sum()) for n, c in comptes.items()}, flush=True)
    for f in sorties.values():
        f.close()
    for n, c in comptes.items():
        np.save(FREQ / f"comptes_{n}.npy", c)
    prov = json.loads((BRUT / "provenance.json").read_text())
    meta = {
        "graine_repartition": GRAINE, "parts": dict(PARTS), "fragments": [f.name for f in fragments],
        "provenance": prov, "documents": docs, "tokens": {n: int(c.sum()) for n, c in comptes.items()},
        "tokens_distincts": {n: int((c > 0).sum()) for n, c in comptes.items()},
        "separateur": "un token <|endoftext|> (50256) après chaque document",
    }
    (PREP / "meta.json").write_text(json.dumps(meta, indent=2))
    (FREQ / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["tokens"]), json.dumps(meta["tokens_distincts"]))


if __name__ == "__main__":
    main()
