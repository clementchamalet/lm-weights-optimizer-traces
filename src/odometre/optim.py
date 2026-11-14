"""Groupes de paramètres AdamW : où le weight decay s'applique, selon la recette."""
from __future__ import annotations

import torch

from .modele import Decodeur

# Familles de paramètres. Chaque paramètre du modèle appartient à exactement une famille.
FAMILLES = ("emb", "pos", "sortie", "gains", "matrices")


def famille(nom: str) -> str:
    if nom == "emb.weight":
        return "emb"
    if nom == "pos.weight":
        return "pos"
    if nom == "sortie.weight":
        return "sortie"
    if ".ln" in nom or nom.startswith("ln_f"):
        return "gains"
    return "matrices"


def groupes(modele: Decodeur, lam: float, wd: dict[str, bool]) -> list[dict]:
    """Un groupe par famille. `wd[famille]` dit si le weight decay s'y applique.

    Avec embeddings liés, la matrice partagée est rangée sous « emb ».
    """
    par_famille: dict[str, list] = {f: [] for f in FAMILLES}
    for nom, p in modele.named_parameters():  # named_parameters dédoublonne les tenseurs liés
        par_famille[famille(nom)].append(p)
    out = []
    for f in FAMILLES:
        if par_famille[f]:
            out.append({"params": par_famille[f], "weight_decay": lam if wd[f] else 0.0, "nom": f})
    return out


def construire(modele: Decodeur, eta: float, lam: float, beta1: float, beta2: float, eps: float,
               wd: dict[str, bool]) -> torch.optim.AdamW:
    # foreach/fused désactivés : la mise à jour est p.mul_(1 − lr·λ) puis le pas d'Adam, tenseur par tenseur.
    return torch.optim.AdamW(groupes(modele, lam, wd), lr=eta, betas=(beta1, beta2), eps=eps,
                             foreach=False, fused=False)
