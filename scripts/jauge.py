"""Jeu replié : statistiques des poids invariantes aux reparamétrisations exactes du réseau (étape 2, partie A).

Fonctions pures sur un état de modèle (state_dict, tenseurs torch ou tableaux numpy). Aucune lecture de fichier.
Testées sur un petit modèle aléatoire (tests/test_jauge.py) : invariance des statistiques repliées et de la fonction.

Architecture (src/odometre/modele.py) : pré-LN, LayerNorm à gain seul (γ, centrage et réduction, ε = 1e-5), aucun biais,
MLP en GELU, embeddings non liés. Symétries exactes de la fonction (numérotation reprise dans
preenregistrement-etape-2.md, section 2) :

    S1  permutations : têtes d'une couche, neurones du MLP, coordonnées du flux résiduel (appliquée partout) ;
    S2  gain ↔ projection : γ → c ⊙ γ (c vecteur > 0), et chaque matrice qui lit la sortie de cette LayerNorm
        W → W · diag(1/c). LN1 alimente Q, K, V ; LN2 la première matrice du MLP ; LN final la matrice de sortie ;
    S3  Q ↔ K par tête : W_Qʰ → A·W_Qʰ, W_Kʰ → A⁻ᵀ·W_Kʰ (A inversible 64 × 64 ; cas scalaire : Q × a, K ÷ a) ;
    S4  V ↔ O par tête : W_Vʰ → B·W_Vʰ, W_Oʰ → W_Oʰ·B⁻¹ ;
    S5  direction nulle 1 du flux résiduel : toute LayerNorm retire la moyenne sur les d coordonnées, donc
        ajouter 1·uᵀ à une matrice qui écrit dans le flux (embeddings, positions, projection d'attention,
        seconde matrice du MLP) ne change rien ; côté lecteur, la sortie normalisée x̂ est orthogonale à 1 mais le
        lecteur voit γ ⊙ x̂ : ajouter u·(1/γ)ᵀ à la matrice lectrice (u·1ᵀ une fois le gain replié) ne change rien ;
    S6  décalage du softmax : ajouter un même vecteur à toutes les lignes de la matrice de sortie ;
    S7  échelle du flux résiduel : multiplier par c tout ce qui écrit dans le flux. Exacte seulement à ε de
        LayerNorm près (LN(c·x) ≠ LN(x) quand ε > 0) : approximative.

Forme canonique (« repliée ») d'une matrice : gains repliés (γ = 1), projection orthogonale à 1 du côté du flux
résiduel (S5), centrage des lignes de la matrice de sortie sur le vocabulaire (S6). C'est le représentant de
norme minimale de l'orbite sous S5 et S6, à γ = 1. S3 et S4 sont traitées par les formes bilinéaires par tête
QKʰ = (W_Qʰ)ᵀ·W_Kʰ et VOʰ = W_Oʰ·W_Vʰ, calculées sur les matrices repliées. S7 n'est pas quotientée.
"""
from __future__ import annotations

import numpy as np

from odometre import stats as S

TYPES_REPLIES = ("q", "k", "v", "attn_proj", "mlp_fc", "mlp_proj", "emb", "pos", "sortie")
TYPES_BILINEAIRES = ("qk", "vo")
FAMILLES_GAINS = ("ln1", "ln2", "ln_f")
STATS_GAINS = ("norme", "moyenne")

# Invariance de chaque type de matrice repliée aux symétries exactes S1 à S6, et à S7 (approximative).
# « échelle » : la statistique n'est invariante que si elle est elle-même invariante à l'échelle de la matrice
# (rang stable, rang effectif, α de Hill, α par KS, kurtosis), pas pour les normes de Frobenius et spectrale.
INVARIANCES = {
    #             S1     S2     S3     S4     S5     S6     S7
    "q":         (True, True, False, True, True, True, True),
    "k":         (True, True, False, True, True, True, True),
    "v":         (True, True, True, False, True, True, True),
    "attn_proj": (True, True, True, False, True, True, "échelle"),
    "mlp_fc":    (True, True, True, True, True, True, True),
    "mlp_proj":  (True, True, True, True, True, True, "échelle"),
    "emb":       (True, True, True, True, True, True, "échelle"),
    "pos":       (True, True, True, True, True, True, "échelle"),
    "sortie":    (True, True, True, True, True, True, True),
    "qk":        (True, True, True, True, True, True, True),
    "vo":        (True, True, True, True, True, True, "échelle"),
}
INVARIANCES_BRUTES = {
    #             S1     S2     S3     S4     S5     S6     S7
    "q":         (True, False, False, True, False, True, True),
    "k":         (True, False, False, True, False, True, True),
    "v":         (True, False, True, False, False, True, True),
    "attn_proj": (True, True, True, False, False, True, "échelle"),
    "mlp_fc":    (True, False, True, True, False, True, True),
    "mlp_proj":  (True, True, True, True, False, True, "échelle"),
    "emb":       (True, True, True, True, False, True, "échelle"),
    "pos":       (True, True, True, True, False, True, "échelle"),
    "sortie":    (True, False, True, True, False, False, True),
}
INVARIANCES_GAINS = (True, False, True, True, True, True, True)


def _np(v) -> np.ndarray:
    return v.detach().cpu().double().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float64)


def centrer_colonnes(w: np.ndarray) -> np.ndarray:
    """W·P avec P = I − 11ᵀ/d : retire de chaque ligne sa moyenne (côté flux résiduel, S5)."""
    return w - w.mean(axis=1, keepdims=True)


def centrer_lignes(w: np.ndarray) -> np.ndarray:
    """P·W : retire de chaque colonne sa moyenne (côté flux résiduel pour une matrice qui écrit, S5 ;
    côté vocabulaire pour la matrice de sortie, S6)."""
    return w - w.mean(axis=0, keepdims=True)


def matrices_repliees(etat: dict, d: int, couches: int, tetes: int) -> dict[str, np.ndarray]:
    """Forme canonique de chaque matrice du modèle, et formes bilinéaires par tête. Clés comme stats.matrices,
    plus « qk.cI.hH » et « vo.cI.hH »."""
    a = {k: _np(v) for k, v in etat.items()}
    dh = d // tetes
    out = {
        "emb": centrer_colonnes(a["emb.weight"]),
        "pos": centrer_colonnes(a["pos.weight"]),
        "sortie": centrer_lignes(centrer_colonnes(a["sortie.weight"] * a["ln_f.weight"][None, :])),
    }
    for i in range(couches):
        g1, g2 = a[f"blocs.{i}.ln1.weight"], a[f"blocs.{i}.ln2.weight"]
        qkv = centrer_colonnes(a[f"blocs.{i}.attn.qkv.weight"] * g1[None, :])
        q, k, v = qkv[:d], qkv[d:2 * d], qkv[2 * d:]
        o = centrer_lignes(a[f"blocs.{i}.attn.proj.weight"])        # écrit dans le flux : P·W_O
        out[f"q.c{i}"], out[f"k.c{i}"], out[f"v.c{i}"], out[f"attn_proj.c{i}"] = q, k, v, o
        out[f"mlp_fc.c{i}"] = centrer_colonnes(a[f"blocs.{i}.fc.weight"] * g2[None, :])
        out[f"mlp_proj.c{i}"] = centrer_lignes(a[f"blocs.{i}.proj.weight"])
        for h in range(tetes):
            sl = slice(h * dh, (h + 1) * dh)
            out[f"qk.c{i}.h{h}"] = q[sl].T @ k[sl]                 # d × d, rang ≤ 64 : logits = x̂ᵀ·QK·x̂ / √64
            out[f"vo.c{i}.h{h}"] = o[:, sl] @ v[sl]                 # d × d, rang ≤ 64
    return out


def stats_bilineaire(w: np.ndarray, rang: int) -> dict[str, float]:
    """Les sept statistiques de stats.stats_matrice, le spectre réduit à ses `rang` valeurs non nulles."""
    s = S.valeurs_singulieres(w)[:rang]
    vp = s ** 2
    return {"frobenius": float(np.sqrt(np.sum(vp))), "spectrale": float(s.max()), "rang_stable": S.rang_stable(s),
            "rang_effectif": S.rang_effectif(s), "alpha_hill": S.alpha_hill(vp), "alpha_ks": S.alpha_ks(vp)[0],
            "kurtosis": S.kurtosis_exces(w)}


def extraire_replie(etat: dict, d: int, couches: int, tetes: int) -> tuple[dict[str, float], np.ndarray]:
    """Statistiques repliées (« type.stat » moyennées sur les couches, et par couche), statistiques des gains,
    et normes des lignes d'embedding d'entrée centrées (pour le plancher)."""
    mats = matrices_repliees(etat, d, couches, tetes)
    scal: dict[str, float] = {}
    for nom, w in mats.items():
        t = nom.split(".")[0]
        st = stats_bilineaire(w, d // tetes) if t in TYPES_BILINEAIRES else S.stats_matrice(w)
        for k, v in st.items():
            scal[f"{nom}.{k}"] = v
    for t in TYPES_REPLIES[:6]:
        for k in S.STATS:
            scal[f"{t}.{k}"] = float(np.mean([scal[f"{t}.c{i}.{k}"] for i in range(couches)]))
    for t in TYPES_BILINEAIRES:
        for k in S.STATS:
            scal[f"{t}.{k}"] = float(np.mean([scal[f"{t}.c{i}.h{h}.{k}"] for i in range(couches) for h in range(tetes)]))
    a = {k: _np(v) for k, v in etat.items()}
    gains = {"ln1": [a[f"blocs.{i}.ln1.weight"] for i in range(couches)],
             "ln2": [a[f"blocs.{i}.ln2.weight"] for i in range(couches)], "ln_f": [a["ln_f.weight"]]}
    for f, gs in gains.items():
        scal[f"gain_{f}.norme"] = float(np.mean([np.linalg.norm(g) / np.sqrt(d) for g in gs]))   # 1 à l'initialisation
        scal[f"gain_{f}.moyenne"] = float(np.mean([g.mean() for g in gs]))
    # autres variables de jauge, retirées par la forme canonique (exploratoire) :
    # S6 : norme de la ligne moyenne de la matrice de sortie repliée ; S5 : composante sur 1 des lignes d'embedding
    w_s = a["sortie.weight"] * a["ln_f.weight"][None, :]
    scal["jauge_s6.sortie_ligne_moyenne"] = float(np.linalg.norm(w_s.mean(axis=0)))
    scal["jauge_s5.emb_composante_1"] = float(np.sqrt(np.mean(a["emb.weight"].mean(axis=1) ** 2 * d)))
    return scal, np.linalg.norm(mats["emb"], axis=1)


# --- reparamétrisations exactes (attaque à coût nul) ------------------------------------------------------

def _copie(etat: dict) -> dict:
    return {k: (v.detach().clone() if hasattr(v, "detach") else np.array(v, copy=True)) for k, v in etat.items()}


def _lecteurs(couches: int) -> dict[str, list[str]]:
    """Gain de LayerNorm -> matrices qui lisent sa sortie."""
    out = {"ln_f.weight": ["sortie.weight"]}
    for i in range(couches):
        out[f"blocs.{i}.ln1.weight"] = [f"blocs.{i}.attn.qkv.weight"]
        out[f"blocs.{i}.ln2.weight"] = [f"blocs.{i}.fc.weight"]
    return out


def multiplier_gains(etat: dict, c: float, couches: int) -> dict:
    """S2 avec c scalaire : γ → c·γ, matrices lectrices ÷ c. La fonction du réseau ne change pas."""
    e = _copie(etat)
    for g, lect in _lecteurs(couches).items():
        e[g] = e[g] * c
        for w in lect:
            e[w] = e[w] / c
    return e


def replier_gains(etat: dict, couches: int) -> dict:
    """S2 avec c = 1/γ : γ → 1, matrices lectrices · diag(γ). La fonction du réseau ne change pas."""
    e = _copie(etat)
    for g, lect in _lecteurs(couches).items():
        for w in lect:
            e[w] = e[w] * e[g][None, :]
        e[g] = e[g] * 0 + 1
    return e


def echelle_residuelle(etat: dict, c: float, couches: int) -> dict:
    """S7 : tout ce qui écrit dans le flux résiduel × c. Exacte seulement à ε de LayerNorm près."""
    e = _copie(etat)
    for w in ["emb.weight", "pos.weight"] + [f"blocs.{i}.{m}.weight" for i in range(couches) for m in ("attn.proj", "proj")]:
        e[w] = e[w] * c
    return e
