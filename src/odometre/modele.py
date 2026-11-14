"""Transformer décodeur minimal (pré-LN, sans biais), embeddings d'entrée liés ou non."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ConfigModele:
    vocab: int = 50257
    ctx: int = 256
    d: int = 256
    couches: int = 6
    tetes: int = 4
    lie: bool = False  # True : la matrice d'entrée est aussi la matrice de sortie
    sigma_init: float = 0.02

    def dict(self) -> dict:
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, c: ConfigModele):
        super().__init__()
        self.tetes = c.tetes
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.proj = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q = q.view(b, t, self.tetes, d // self.tetes).transpose(1, 2)
        k = k.view(b, t, self.tetes, d // self.tetes).transpose(1, 2)
        v = v.view(b, t, self.tetes, d // self.tetes).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class Bloc(nn.Module):
    def __init__(self, c: ConfigModele):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d, bias=False)
        self.attn = Attention(c)
        self.ln2 = nn.LayerNorm(c.d, bias=False)
        self.fc = nn.Linear(c.d, 4 * c.d, bias=False)
        self.proj = nn.Linear(4 * c.d, c.d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.proj(F.gelu(self.fc(self.ln2(x))))


class Decodeur(nn.Module):
    def __init__(self, c: ConfigModele):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.ctx, c.d)
        self.blocs = nn.ModuleList(Bloc(c) for _ in range(c.couches))
        self.ln_f = nn.LayerNorm(c.d, bias=False)
        self.sortie = nn.Linear(c.d, c.vocab, bias=False)
        if c.lie:
            self.sortie.weight = self.emb.weight
        self.initialiser()

    def initialiser(self) -> None:
        """Init GPT-2 : N(0, sigma²) partout, projections résiduelles divisées par sqrt(2·couches)."""
        s = self.c.sigma_init
        for nom, p in self.named_parameters():
            if p.dim() < 2:
                continue  # gains de LayerNorm : restent à 1
            if nom.endswith("proj.weight"):
                nn.init.normal_(p, 0.0, s / math.sqrt(2 * self.c.couches))
            else:
                nn.init.normal_(p, 0.0, s)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None, reduction: str = "mean"):
        t = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(t, device=x.device))
        for b in self.blocs:
            h = b(h)
        logits = self.sortie(self.ln_f(h))
        if y is None:
            return logits
        perte = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), reduction=reduction)
        return perte

    def n_parametres(self) -> int:
        return sum(p.numel() for p in self.parameters())
