"""ρ = λ·Σηₜ de recettes publiques, calculé à partir des hyperparamètres publiés.

Usage : uv run python scripts/rho_publics.py
Sources des hyperparamètres : voir litterature.md (L12, L14). Hypothèses signalées dans la sortie.
"""
import math


def rho_cosinus(eta, eta_min, pas, chauffe, lam):
    s = 0.0
    for t in range(pas):
        if t < chauffe:
            lr = eta * (t + 1) / chauffe
        else:
            p = (t - chauffe) / max(1, pas - chauffe)
            lr = eta_min + 0.5 * (eta - eta_min) * (1 + math.cos(math.pi * p))
        s += lr
    return lam * s


def rho_wsd(eta, pas, chauffe, refroid, lam):
    """Échauffement linéaire, palier, refroidissement linéaire jusqu'à zéro (zéro final : hypothèse)."""
    s = 0.0
    for t in range(pas):
        if t < chauffe:
            lr = eta * (t + 1) / chauffe
        elif t >= pas - refroid:
            lr = eta * (pas - t) / refroid
        else:
            lr = eta
        s += lr
    return lam * s


if __name__ == "__main__":
    print("Pythia-160M (cosinus 6e-4 -> 6e-5, 143000 pas, échauffement 1 %, λ=0,1 ; "
          "hypothèse : decay découplé appliqué à toutes les lignes)")
    print(f"  rho = {rho_cosinus(6e-4, 6e-5, 143000, 1430, 0.1):.2f}")
    print("open-sci-ref, recette principale (η=4e-3, lot 4,12M tokens, λ=0,05, refroidissement 20 % ; "
          "hypothèses : decay découplé de type PyTorch, refroidissement jusqu'à zéro)")
    for nom, pas, chauffe, refroid in [("300B", 72661, 25000, 14532), ("1T", 242204, 25000, 48440)]:
        print(f"  {nom}: rho = {rho_wsd(4e-3, pas, chauffe, refroid, 0.05):.1f}")
