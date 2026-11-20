"""Écrit carte.md : la carte de l'identifiable, une ligne par grandeur, à partir des valeurs des rapports.

Usage : uv run python scripts/generer_carte.py
Lit : rapports/etape-0-valeurs.json, rapports/etape-2-valeurs.json (dont la partie A et la revue de l'étape 2),
      rapports/etape-3-valeurs.json et rapports/etape-3-a-valeurs.json s'ils existent.
Aucun chiffre n'est écrit à la main : tous viennent de ces fichiers.
"""
import json
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
RAP = RACINE / "rapports"


def lire(nom: str) -> dict | None:
    f = RAP / nom
    return json.loads(f.read_text()) if f.exists() else None


def f2(x, spec=".2f") -> str:
    if x is None:
        return "—"
    return format(x, spec).replace(".", ",").replace("-", "−")


def main() -> None:
    e0, e2 = lire("etape-0-valeurs.json"), lire("etape-2-valeurs.json")
    e3a, e3 = lire("etape-3-a-valeurs.json"), lire("etape-3-valeurs.json")
    E, A = e2["est"], e2["A"]["jeux"]

    def rec(cle, R, champ="mediane"):
        return E[cle]["par_recette"][R][champ]

    def trois(cle):
        return " / ".join(f2(rec(cle, R)) for R in "ABC")

    L = ["# Carte de l'identifiable", "",
         "Ce que les poids d'un modèle fini donnent, et ne donnent pas, selon la recette. Plan de l'article. "
         "Produit par `uv run python scripts/generer_carte.py` à partir des valeurs des rapports ; aucun chiffre n'est écrit à la main. "
         f"Erreurs sur D en doublements, |log₂(D̂/D)|, médianes sur les modèles indiqués. Modèle de {f2(e0['parametres'] / 1e6, '.1f')} M de paramètres, "
         "OpenWebText, cosinus jusqu'à zéro, AdamW. A : ρ = 2 ; B : η / 2 ; C : gains sans weight decay ; grille : λ seul varie, ρ ∈ {0,25 ; 1 ; 4}.", "",
         "| Grandeur | Ce qui la lit | Recette | Erreur | Étape |", "|---|---|---|---|---|"]

    # ρ
    if e3a:
        r = e3a["rho"]
        L.append(f"| ρ = λ·Σηₜ | plancher des lignes d'embedding jamais vues, poids seuls (estimateur en deux temps) | non liés, weight decay sur les embeddings ; ρ ≥ 1 | "
                 f"erreur relative max {f2(100 * r['erreur_relative_max_rho_ge_1'], '.1f')} % sur {r['n_rho_ge_1']} modèles (grille, A, B, C) ; "
                 f"à ρ = 0,25 jusqu'à {f2(100 * r['erreur_relative_max_rho_lt_1'], '.0f')} % | 0, 3 (partie A) |")
    else:
        L.append(f"| ρ = λ·Σηₜ | plancher des lignes d'embedding jamais vues, poids seuls (estimateur en deux temps) | non liés, weight decay sur les embeddings | "
                 f"erreur relative max {f2(100 * e0['rho_poids_erreur_relative_max_rho_ge_2'], '.1f')} % à ρ ≥ 2, {f2(100 * e0['rho_poids_erreur_relative_max_rho_lt_1'], '.0f')} % à ρ < 1 (15 modèles) | 0 |")
    L.append(f"| ρ, version exacte | même plancher, lignes de compte nul connu | idem | erreur absolue max {f2(e0['rho_exact_erreur_max'], '.4f')} | 0 |")

    # λ, η
    L.append(f"| λ, traitement des gains | normes repliées de Q et K : « mesure de la recette » | grille ; C | sur C, la norme repliée de Q surestime D de "
             f"{f2(rec('seule:replie:q.frobenius', 'C'))} doublement en médiane : elle suit le weight decay des gains | 1, 2 |")
    L.append(f"| η | aucune statistique isolée ; les normes brutes de Q et K baissent quand η est divisé par deux à (D, λ) égaux | A contre B | "
             f"estimateur brut sur B : {f2(rec('multi_brut', 'B'))} | 2 |")

    # D par les poids hors embeddings
    L.append(f"| D | norme brute de K (jauge gain ↔ projection) | famille « λ seul varie » (A) ; échoue sur B et C | A / B / C : {trois('multi_brut')} | 1, 2 |")
    L.append(f"| D | même estimateur après une reparamétrisation exacte (γ × 2), perte inchangée | grille | déplacement médian "
             f"{f2(e2['A']['attaque']['estimateurs']['brut']['multi']['gains_x2']['mediane_abs'])} doublement, à coût nul | 2 (partie A) |")
    L.append(f"| D | kurtosis de la matrice de sortie et α de Hill de la seconde matrice du MLP, repliées (fonction) | A, B, C, ρ dans l'intervalle d'étalonnage | "
             f"A / B / C : {trois('multi_replie')} ; survie conjointe p = {f2(e2['explo']['p_survie']['multi_replie']['trois'])} ; "
             f"{f2(A['replie']['est']['multi']['par_rotation']['r4'])} en extrapolation (ρ = 4) ; tient à une paire (R1) | 2 |")
    L.append(f"| D | inversion de la perte d'évaluation (référence, P3) | A, B, C ; même données et architecture que l'étalonnage | A / B / C : {trois('perte')} | 2 |")

    # embeddings : étape 3
    if e3a:
        c = e3a["comptage"]
        L.append(f"| D | comptage des tokens jamais vus, sans étalonnage, fréquences de référence, détection sur les poids seuls | "
                 f"non liés, weight decay sur les embeddings (88 modèles) | {c['resume_carte']} | 3 (partie A) |")
    if e3:
        for ligne in e3["lignes_carte"]:
            L.append(ligne)
    else:
        L.append("| D, f·D ou f·D·η | front de maturation, comptage sans weight decay sur les embeddings, embeddings liés | E, F, G | étape 3, partie B : à venir | 3 |")

    L += ["", "Ce que la carte ne couvre pas : une seule taille de modèle et un seul jeu de données ; une seule forme de courbe de taux ; "
          "ρ entre 0,25 et 4 ; la perte de comparaison est toujours étalonnée sur les mêmes données et la même architecture."]
    (RACINE / "carte.md").write_text("\n".join(L) + "\n")
    print("carte.md écrite :", len(L), "lignes")


if __name__ == "__main__":
    main()
