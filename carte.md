# Carte de l'identifiable

Ce que les poids d'un modèle fini donnent, et ne donnent pas, selon la recette. Plan de l'article. Produit par `uv run python scripts/generer_carte.py` à partir des valeurs des rapports ; aucun chiffre n'est écrit à la main. Erreurs sur D en doublements, |log₂(D̂/D)|, médianes sur les modèles indiqués. Modèle de 30,5 M de paramètres, OpenWebText, cosinus jusqu'à zéro, AdamW. A : ρ = 2 ; B : η / 2 ; C : gains sans weight decay ; grille : λ seul varie, ρ ∈ {0,25 ; 1 ; 4}.

| Grandeur | Ce qui la lit | Recette | Erreur | Étape |
|---|---|---|---|---|
| ρ = λ·Σηₜ | plancher des lignes d'embedding jamais vues, poids seuls (estimateur en deux temps) | non liés, weight decay sur les embeddings | erreur relative max 1,1 % à ρ ≥ 2, 49 % à ρ < 1 (15 modèles) | 0 |
| ρ, version exacte | même plancher, lignes de compte nul connu | idem | erreur absolue max 0,0035 | 0 |
| λ, traitement des gains | normes repliées de Q et K : « mesure de la recette » | grille ; C | sur C, la norme repliée de Q surestime D de 1,59 doublement en médiane : elle suit le weight decay des gains | 1, 2 |
| η | aucune statistique isolée ; les normes brutes de Q et K baissent quand η est divisé par deux à (D, λ) égaux | A contre B | estimateur brut sur B : 1,19 | 2 |
| D | norme brute de K (jauge gain ↔ projection) | famille « λ seul varie » (A) ; échoue sur B et C | A / B / C : 0,33 / 1,19 / 0,87 | 1, 2 |
| D | même estimateur après une reparamétrisation exacte (γ × 2), perte inchangée | grille | déplacement médian 1,69 doublement, à coût nul | 2 (partie A) |
| D | kurtosis de la matrice de sortie et α de Hill de la seconde matrice du MLP, repliées (fonction) | A, B, C, ρ dans l'intervalle d'étalonnage | A / B / C : 0,43 / 0,49 / 0,46 ; survie conjointe p = 0,31 ; 1,03 en extrapolation (ρ = 4) ; tient à une paire (R1) | 2 |
| D | inversion de la perte d'évaluation (référence, P3) | A, B, C ; même données et architecture que l'étalonnage | A / B / C : 0,07 / 0,07 / 0,39 | 2 |
| D, f·D ou f·D·η | front de maturation, comptage sans weight decay sur les embeddings, embeddings liés | E, F, G | étape 3, partie B : à venir | 3 |

Ce que la carte ne couvre pas : une seule taille de modèle et un seul jeu de données ; une seule forme de courbe de taux ; ρ entre 0,25 et 4 ; la perte de comparaison est toujours étalonnée sur les mêmes données et la même architecture.
