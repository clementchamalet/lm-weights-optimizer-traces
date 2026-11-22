# Carte de l'identifiable

Ce que les poids d'un modèle fini donnent, et ne donnent pas, selon la recette. Plan de l'article. Produit par `uv run python scripts/generer_carte.py` à partir des valeurs des rapports ; aucun chiffre n'est écrit à la main. Erreurs sur D en doublements, |log₂(D̂/D)|, médianes sur les modèles indiqués. Modèle de 30,5 M de paramètres, OpenWebText, cosinus jusqu'à zéro, AdamW. A : ρ = 2 ; B : η / 2 ; C : gains sans weight decay ; grille : λ seul varie, ρ ∈ {0,25 ; 1 ; 4}.

| Grandeur | Ce qui la lit | Recette | Erreur | Étape |
|---|---|---|---|---|
| ρ = λ·Σηₜ | plancher des lignes d'embedding jamais vues, poids seuls (estimateur en deux temps) | non liés, weight decay sur les embeddings ; ρ ≥ 1 | erreur relative médiane / maximale : grille 0,9 / 7,7 % ; A 0,8 / 0,9 % ; B 14,1 / 15,5 % ; C 5,9 / 7,2 % ; à ρ = 0,25 jusqu'à 55 %. Cause : biais de n̂₀ par les faux positifs, plus fort à petit η (revue de l'étape 3, R3) | 0, 3 (partie A) |
| ρ, version exacte | même plancher, lignes de compte nul connu | idem | erreur absolue max 0,0035 | 0 |
| λ, traitement des gains | normes repliées de Q et K : « mesure de la recette » | grille ; C | sur C, la norme repliée de Q surestime D de 1,59 doublement en médiane : elle suit le weight decay des gains | 1, 2 |
| η | aucune statistique isolée ; les normes brutes de Q et K baissent quand η est divisé par deux à (D, λ) égaux | A contre B | estimateur brut sur B : 1,19 | 2 |
| D | norme brute de K (jauge gain ↔ projection) | famille « λ seul varie » (A) ; échoue sur B et C | A / B / C : 0,33 / 1,19 / 0,87 | 1, 2 |
| D | même estimateur après une reparamétrisation exacte (γ × 2), perte inchangée | grille | déplacement médian 1,69 doublement, à coût nul | 2 (partie A) |
| D | kurtosis de la matrice de sortie et α de Hill de la seconde matrice du MLP, repliées (fonction) | A, B, C, ρ dans l'intervalle d'étalonnage | A / B / C : 0,43 / 0,49 / 0,46 ; survie conjointe p = 0,31 ; 1,03 en extrapolation (ρ = 4) ; tient à une paire (R1) | 2 |
| D | inversion de la perte d'évaluation (référence, P3) | A, B, C ; même données et architecture que l'étalonnage | A / B / C : 0,07 / 0,07 / 0,39 | 2 |
| D (borne) | modèle de tirage : nombre exact de tokens jamais vus, lu dans le journal d'entraînement (détection exacte : n'utilise pas les poids) | grille, A, B, C, E, F, G | médiane, exact sur l'entraînement : 0,04 / 0,02 / 0,02 / 0,02 / 0,03 / 0,03 / 0,03 ; fenêtres de référence : 0,14 / 0,10 / 0,13 / 0,13 / 0,12 / 0,12 / 0,12 ; vaut jusqu'à D_sat ≈ 2,5e+08 tokens (revue, R2 et R4) | 3 |
| D | même comptage, lecture sur les poids seuls (détection \|s\| < 0,15, fréquences de référence) | non liés, weight decay sur les embeddings (88 modèles) | jetons : grille 1,47 / A 0,71 / B 3,45 / C 1,37 | 3 (partie A) |
| D | même lecture sur les poids seuls (fenêtres, référence) | E / F / G | 2,53 / 5,12 / 3,05 ; F − E : −2,65 doublement. Détection : 5,4 et 20,3 lignes détectées par ligne jamais vue sur E et F, en partie par principe (token vu quand ηₜ ≈ 0 ; revue, R2) | 3 |
| D·η² | position du front de maturation, sans weight decay sur les embeddings | E, F | â = 2,79 [2,48 ; 3,18], b̂ = 1,42 : classé NON RÉSOLU par la règle préenregistrée (pente en log D ≠ 1) ; â / b̂ = 1,96 [1,82 ; 2,16] : la position du front suit D·η² (revue, R1, exploratoire) | 3 |
| D | front étalonné sur E, appliqué à F (η différent) | F | 2,02 ; corrigé par η (f·D·η) : 1,22 ; corrigé en D·η² (η connu ; revue, R1, exploratoire) : 0,14 | 3 |
| — | embeddings liés : plancher, détection, comptage | G | écart au plancher ≥ 2676 % ; AUC de −\|s\| au plus 0,003 (\|s\| classe les tokens jamais vus à l'envers de la règle préenregistrée), Magikarp 0,9999 ; comptage par la règle \|s\| < 0,15 : échoue | 3 |
| D·η² (hors échantillon) | position du front, loi figée sur E et F | H (η × 2) | écart médian au front prédit 0,033 décade [0,009 ; 0,047] : LOI D·η² CONFIRMÉE | 4 |
| D, η connu | front inversé par la loi figée (D̂ = Q̂/η²), sans weight decay sur les embeddings | H / W | 0,11 / 1,15 (forme de la courbe ignorée) ; courbe connue (tokens par pas × Σηₜ² (D·⟨η²⟩)) : 0,04 | 4 |
| variable de la courbe | front sous palier puis chute | W | tokens par pas × Σηₜ² (D·⟨η²⟩) RETENUE ; facteur effectif 2,23 (exploratoire) | 4 |
| ρ, comptage, estimateurs figés | sous palier puis chute, sans réétalonnage | V | ρ̂ : 3,0 % au pire ; comptage : jetons 0,50 (r1 1,43), fenêtres 0,19 (r1 1,10) ; perte 0,58 ; replié 0,76 ; tient : ρ̂, comptage (jetons) ; casse : comptage (fenêtres), perte figée, replié figé | 4 |
| D (P3) | front inversé contre l'inversion de la perte figée de l'étape 2 | H (η connu) ; W (courbe connue) | bat une perte étalonnée ailleurs (écart moyen d'erreur : -0,10 ; -0,37 doublement) ; dans la combinaison fixée d'avance, le front pèse 96 % : « complète » y veut dire « remplace » (revue, R5) | 4 |

Ce que la carte ne couvre pas : une seule taille de modèle et un seul jeu de données ; deux formes de courbe (cosinus, palier puis chute) ; ρ entre 0,25 et 4 ; la perte de comparaison est toujours étalonnée sur les mêmes données et la même architecture.
