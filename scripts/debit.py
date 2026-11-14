"""Mesure le débit d'entraînement (tokens/s) sur MPS pour quelques tailles de modèle.

Usage : uv run python scripts/debit.py > calibrage/debit.json
Tokens aléatoires : le débit ne dépend pas du contenu. fp32, AdamW, clipping, comme l'entraînement réel.
"""
import json
import sys
import time

import torch

from odometre.modele import ConfigModele, Decodeur

CONFIGS = [
    # (d, couches, tetes, ctx, lot)
    (256, 6, 4, 256, 32),
    (256, 6, 4, 256, 16),
    (256, 6, 4, 256, 24),
    (256, 4, 4, 256, 32),
    (192, 6, 4, 256, 32),
    (128, 6, 4, 256, 32),
    (384, 6, 6, 256, 16),
]


def mesurer(d, couches, tetes, ctx, lot, pas=40, chauffe=10):
    dev = torch.device("mps")
    torch.manual_seed(0)
    m = Decodeur(ConfigModele(d=d, couches=couches, tetes=tetes, ctx=ctx)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    x = torch.randint(0, 50257, (lot, ctx), device=dev)
    y = torch.randint(0, 50257, (lot, ctx), device=dev)
    for i in range(chauffe + pas):
        if i == chauffe:
            torch.mps.synchronize()
            t0 = time.perf_counter()
        perte = m(x, y)
        opt.zero_grad(set_to_none=True)
        perte.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    perte.item()
    torch.mps.synchronize()
    dt = (time.perf_counter() - t0) / pas
    return {"d": d, "couches": couches, "tetes": tetes, "ctx": ctx, "lot": lot,
            "parametres": m.n_parametres(), "s_par_pas": round(dt, 4),
            "tokens_par_s": round(lot * ctx / dt)}


if __name__ == "__main__":
    res = []
    for c in CONFIGS:
        r = mesurer(*c)
        print(r, file=sys.stderr, flush=True)
        res.append(r)
    json.dump({"torch": torch.__version__, "mesures": res}, sys.stdout, indent=2)
