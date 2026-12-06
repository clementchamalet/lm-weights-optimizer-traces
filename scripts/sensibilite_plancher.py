"""Sensibilité du plancher : à partir de quel écart de recette, et à quels checkpoints, le plancher distingue-t-il le planning
documenté du planning appliqué ? Analyse post hoc, sans nouvelle mesure.

Usage : uv run python scripts/sensibilite_plancher.py
Lit : rapports/pythia-etendu-valeurs.json (resume.rel_max : précision du plancher sur Pythia, ρ ≥ 0,01) et
rapports/etape-6-valeurs.json (B.rel_max : précision sur OLMo 7B). Écrit rapports/sensibilite-plancher-valeurs.json.

Le plancher lit ρ = λ·Σηₜ. Un écart de documentation est détectable au checkpoint t si l'écart relatif de Σ_{s≤t} ηₛ entre
le planning documenté et le planning codé dépasse la plus grande erreur relative observée du plancher sur ce code. Les
plannings codés sont ceux des articles (scripts/etape5_commun.py pour Pythia, scripts/etape6_commun.py pour OLMo 7B) ; les
écarts sont ceux d'une documentation qui se tromperait d'un seul élément. Les taux sont relatifs (η_pic = 1) : les écarts
relatifs de ρ n'en dépendent pas. Grilles : checkpoints tous les 1 000 pas, de 1 000 à 143 000 pour Pythia, de 1 000 au
dernier checkpoint lu (400 000) pour OLMo 7B.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import etape5_commun as C5
import etape6_commun as C6

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "rapports" / "sensibilite-plancher-valeurs.json"


def pythia(t_fin: int, warmup: float = 1430.0, plancher: float = 0.1, fin: int = 143000) -> np.ndarray:
    """Taux des pas 1 à t_fin (le pas k au taux lr(k − 1)), forme codée de gpt-neox, η_pic = 1."""
    return np.array([C5.lr_pythia(k - 1, 1.0, plancher, warmup_iter=warmup, end_iter=fin) for k in range(1, t_fin + 1)])


def olmo(t_fin: int, depart: float = 0.1, t_warmup: float = C6.T_WARMUP, alpha_f: float = C6.ALPHA_F,
         t_max: float = C6.T_MAX) -> np.ndarray:
    """CosWithWarmup d'OLMo 7B (forme du code), paramétrée ; le pas k au taux lr(k·B), η_pic = 1."""
    out = np.empty(t_fin)
    for k in range(1, t_fin + 1):
        tok = k * C6.B_0424
        if tok < t_warmup:
            out[k - 1] = depart + (1 - depart) * tok / t_warmup
        elif tok >= t_max:
            out[k - 1] = alpha_f
        else:
            out[k - 1] = alpha_f + (1 - alpha_f) * (1 + math.cos(math.pi * (tok - t_warmup) / (t_max - t_warmup))) / 2
    return out


def resumer(code: np.ndarray, alt: np.ndarray, grille: np.ndarray, eps: float) -> dict:
    sc, sa = np.cumsum(code)[grille - 1], np.cumsum(alt)[grille - 1]
    rel = np.abs(sa - sc) / sc
    det = rel > eps
    return {"rel_max": float(rel.max()), "rel_dernier": float(rel[-1]), "n_detectes": int(det.sum()), "n": int(len(grille)),
            "premier_detecte": int(grille[det][0]) if det.any() else None,
            "dernier_detecte": int(grille[det][-1]) if det.any() else None,
            "tous": bool(det.all()), "aucun": bool(not det.any()),
            "intervalle": bool(det.any() and det[np.argmax(det):len(det) - np.argmax(det[::-1])].all()),
            "plages": plages(grille, det)}


def plages(grille: np.ndarray, det: np.ndarray) -> list[list[int]]:
    """Plages contiguës de checkpoints détectés, [premier, dernier]."""
    out, debut = [], None
    for g, d in zip(grille, det):
        if d and debut is None:
            debut = int(g)
        if not d and debut is not None:
            out.append([debut, prec])
            debut = None
        prec = int(g)
    if debut is not None:
        out.append([debut, prec])
    return out


def main() -> None:
    eps_p = json.loads((RACINE / "rapports/pythia-etendu-valeurs.json").read_text())["resume"]["rel_max"]
    e6 = json.loads((RACINE / "rapports/etape-6-valeurs.json").read_text())["B"]
    eps_o, fin_o = e6["rel_max"], e6["checkpoints"][-1]["pas"]
    gp, go = np.arange(1000, 143001, 1000), np.arange(1000, fin_o + 1, 1000)

    cp = pythia(143000)
    ref = C5.taux_pythia(2000, 1.0, 0.1)
    assert np.allclose(cp[:2000], ref), "transcription du planning de Pythia"
    co = olmo(fin_o)
    assert np.allclose(co[:5000], [C6.lr_0424(k * C6.B_0424) / C6.LR_0424 for k in range(1, 5001)]), "transcription d'OLMo"
    assert np.allclose(olmo(5000, depart=0.0), [C6.lr_0424(k * C6.B_0424, "usuelle_a") / C6.LR_0424 for k in range(1, 5001)])

    ecarts = {
        "warmup_double": (pythia(143000, warmup=2860.0), olmo(fin_o, t_warmup=2 * C6.T_WARMUP)),
        "sans_warmup": (pythia(143000, warmup=0.0), olmo(fin_o, t_warmup=1.0)),
        "warmup_depuis_zero": (None, olmo(fin_o, depart=0.0)),
        "decroissance_vers_zero": (pythia(143000, plancher=0.0), olmo(fin_o, alpha_f=0.0)),
        "horizon_plus_10": (pythia(143000, fin=157300), olmo(fin_o, t_max=1.1 * C6.T_MAX)),
    }
    out = {"epsilon": {"pythia": eps_p, "olmo7b": eps_o}, "grilles": {"pythia": [1000, 143000], "olmo7b": [1000, fin_o]},
           "warmup_pas": {"pythia": 1430, "olmo7b": C6.T_WARMUP / C6.B_0424}, "ecarts": {}}
    for nom, (ap, ao) in ecarts.items():
        out["ecarts"][nom] = {"pythia": resumer(cp, ap, gp, eps_p) if ap is not None else None,
                              "olmo7b": resumer(co, ao, go, eps_o)}
    # étiquette décalée : plus petit décalage Δ (en pas) détectable au pas t, Δ = ε·Σ_{s≤t}ηₛ / ηₜ
    dec = {}
    for nom, c, g, eps in (("pythia", cp, gp, eps_p), ("olmo7b", co, go, eps_o)):
        s = np.cumsum(c)
        dec[nom] = {str(t): float(eps * s[t - 1] / c[t - 1]) for t in (g[len(g) // 2], g[-1])}
    out["decalage_etiquette"] = dec
    SORTIE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for nom, v in out["ecarts"].items():
        print(nom, {k: (None if x is None else {kk: x[kk] for kk in ("rel_max", "rel_dernier", "plages")}) for k, x in v.items()})
    print("décalage", dec)


if __name__ == "__main__":
    main()
