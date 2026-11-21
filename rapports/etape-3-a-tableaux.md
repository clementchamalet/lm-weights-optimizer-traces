# Étape 3, partie A : tableaux

Produit par `uv run python scripts/analyser_etape3_a.py` le 2026-11-21.

## A.1 ρ̂ par les poids seuls

| Recette | n | ρ | erreur abs. max | erreur rel. max | rel. max à ρ ≥ 1 | exacte, rel. max | référence, rel. max | ρ se lit |
|---|---|---|---|---|---|---|---|---|
| grille | 53 | 0,16, 0,251, 0,5, 1, 2, 4 | 0,134 | 54,9 % | 7,72 % | 1,53 % | 4,12 % | non |
| A | 15 | 2 | 0,019 | 0,9 % | 0,94 % | 0,28 % | 0,55 % | oui |
| B | 10 | 1 | 0,155 | 15,5 % | 15,52 % | 0,55 % | 0,90 % | non |
| C | 10 | 1 | 0,072 | 7,2 % | 7,24 % | 0,55 % | 1,09 % | non |

Par niveau de ρ (tous les modèles) :

| ρ | n | ρ̂ : erreur rel. max | lignes jamais vues | lignes détectées | faux positifs | manquées | erreur signée, jetons réf. | idem, détection exacte |
|---|---|---|---|---|---|---|---|---|
| 0,16 | 1 | 54,9 % | 334 | 699 | 392 | 27 | -2,39 | +0,52 |
| 0,251 | 16 | 53,5 % | 993 | 5830 | 5102 | 266 | -2,60 | -0,04 |
| 0,5 | 3 | 25,8 % | 1073 | 4885 | 4135 | 323 | -2,34 | -0,28 |
| 1 | 10 | 15,5 % | 903 | 9587 | 9018 | 334 | -3,59 | -0,06 |
| 1 | 25 | 7,7 % | 911 | 2108 | 1231 | 35 | -1,37 | -0,03 |
| 2 | 18 | 1,1 % | 828 | 1134 | 308 | 2 | -0,62 | -0,03 |
| 4 | 15 | 0,6 % | 917 | 1034 | 118 | 1 | -0,26 | -0,02 |

## A.2 Comptage, sans étalonnage

Erreur |log₂(D̂/D)| non bornée : médiane [IC 95 %] / maximum ; ✓ survit (médiane ≤ 0,5, maximum < 2).

| Estimateur | grille | A | B | C | survit partout |
|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | 1,47 [1,25 ; 1,54] / 3,02 | 0,71 [0,60 ; 0,76] / 0,81 | 3,45 [3,16 ; 4,09] / 4,33 | 1,37 [1,26 ; 1,50] / 1,54 | non |
| fenêtres, référence, poids (décisif) | 1,15 [0,96 ; 1,23] / 2,73 | 0,39 [0,34 ; 0,44] / 0,50 ✓ | 3,14 [2,84 ; 3,80] / 4,04 | 1,04 [0,97 ; 1,19] / 1,24 | non |
| jetons, entraînement, poids | 1,49 [1,28 ; 1,56] / 3,02 | 0,73 [0,63 ; 0,78] / 0,83 | 3,45 [3,18 ; 4,09] / 4,33 | 1,39 [1,29 ; 1,51] / 1,55 | non |
| exact, entraînement, poids | 1,20 [1,08 ; 1,26] / 2,73 | 0,49 [0,48 ; 0,50] / 0,58 ✓ | 3,16 [2,88 ; 3,80] / 4,04 | 1,15 [1,08 ; 1,21] / 1,25 | non |
| jetons, quart de la référence, poids | 1,66 [1,37 ; 2,15] / ∞ | 0,54 [0,38 ; —] / ∞ | 3,28 [2,59 ; 4,04] / 4,30 | 1,16 [0,64 ; —] / ∞ | non |
| jetons, seizième de la référence, poids | ∞ [2,50 ; —] / ∞ | ∞ [— ; —] / ∞ | 3,62 [1,94 ; —] / ∞ | ∞ [0,50 ; —] / ∞ | non |
| jetons, référence, poids, lignes brutes (étape 0) | 1,47 [1,25 ; 1,55] / 3,03 | 0,71 [0,60 ; 0,76] / 0,81 | 3,45 [3,16 ; 4,10] / 4,34 | 1,37 [1,25 ; 1,50] / 1,55 | non |
| jetons, référence, détection exacte | 0,28 [0,21 ; 0,31] / 0,70 ✓ | 0,24 [0,16 ; 0,27] / 0,50 ✓ | 0,22 [0,12 ; 0,27] / 0,50 ✓ | 0,22 [0,12 ; 0,27] / 0,50 ✓ | oui |
| fenêtres, référence, détection exacte | 0,14 [0,02 ; 0,33] / 0,82 ✓ | 0,10 [0,08 ; 0,25] / 0,62 ✓ | 0,13 [0,08 ; 0,30] / 0,62 ✓ | 0,13 [0,08 ; 0,30] / 0,62 ✓ | oui |
| jetons, entraînement, détection exacte | 0,29 [0,18 ; 0,33] / 0,58 ✓ | 0,23 [0,18 ; 0,29] / 0,39 ✓ | 0,22 [0,14 ; 0,27] / 0,39 ✓ | 0,22 [0,14 ; 0,27] / 0,39 ✓ | oui |
| exact, entraînement, détection exacte | 0,04 [0,02 ; 0,05] / 0,17 ✓ | 0,02 [0,02 ; 0,04] / 0,13 ✓ | 0,02 [0,02 ; 0,06] / 0,11 ✓ | 0,02 [0,02 ; 0,06] / 0,11 ✓ | oui |
| inversion de la perte (figée, étape 2) | 0,31 [0,22 ; 0,38] / 0,84 ✓ | 0,07 [0,05 ; 0,10] / 0,14 ✓ | 0,07 [0,05 ; 0,11] / 0,13 ✓ | 0,39 [0,23 ; 0,44] / 0,51 ✓ | oui |

Erreur signée moyenne log₂(D̂/D) par budget :

| Estimateur | Recette | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | grille | -1,82 | -1,76 | -1,44 | -1,09 | -1,20 |
| jetons, référence, poids (décisif) | A | -0,79 | -0,76 | -0,68 | -0,64 | -0,31 |
| jetons, référence, poids (décisif) | B | -4,33 | -3,87 | -3,45 | -3,20 | -3,10 |
| jetons, référence, poids (décisif) | C | -1,54 | -1,47 | -1,37 | -1,28 | -1,14 |
| fenêtres, référence, poids (décisif) | grille | -1,51 | -1,45 | -1,13 | -0,81 | -0,97 |
| fenêtres, référence, poids (décisif) | A | -0,48 | -0,43 | -0,37 | -0,38 | -0,13 |
| fenêtres, référence, poids (décisif) | B | -4,04 | -3,57 | -3,14 | -2,87 | -2,78 |
| fenêtres, référence, poids (décisif) | C | -1,23 | -1,15 | -1,04 | -0,98 | -0,90 |
| jetons, référence, détection exacte | grille | -0,29 | -0,28 | -0,19 | +0,10 | +0,56 |
| jetons, référence, détection exacte | A | -0,26 | -0,23 | -0,17 | -0,06 | +0,42 |
| jetons, référence, détection exacte | B | -0,26 | -0,21 | -0,20 | -0,01 | +0,39 |
| jetons, référence, détection exacte | C | -0,26 | -0,21 | -0,20 | -0,01 | +0,39 |
| fenêtres, référence, détection exacte | grille | +0,03 | +0,04 | +0,10 | +0,32 | +0,68 |
| fenêtres, référence, détection exacte | A | +0,06 | +0,09 | +0,12 | +0,17 | +0,55 |
| fenêtres, référence, détection exacte | B | +0,07 | +0,12 | +0,10 | +0,21 | +0,52 |
| fenêtres, référence, détection exacte | C | +0,07 | +0,12 | +0,10 | +0,21 | +0,52 |
| exact, entraînement, détection exacte | grille | -0,00 | -0,02 | -0,01 | +0,07 | +0,06 |
| exact, entraînement, détection exacte | A | +0,02 | +0,03 | +0,01 | -0,05 | -0,02 |
| exact, entraînement, détection exacte | B | +0,03 | +0,05 | -0,01 | -0,01 | -0,04 |
| exact, entraînement, détection exacte | C | +0,03 | +0,05 | -0,01 | -0,01 | -0,04 |
| inversion de la perte (figée, étape 2) | grille | +0,05 | +0,09 | +0,02 | +0,05 | +0,01 |
| inversion de la perte (figée, étape 2) | A | -0,07 | -0,10 | +0,00 | +0,07 | +0,12 |
| inversion de la perte (figée, étape 2) | B | -0,07 | -0,12 | -0,09 | -0,04 | -0,06 |
| inversion de la perte (figée, étape 2) | C | +0,48 | +0,40 | +0,42 | +0,30 | +0,14 |

B − A (mêmes D, λ et graines ; η et ρ divisés par deux), différence appariée moyenne de log₂ D̂ [IC 95 %] :

- jetons, référence, poids (décisif) : -2,96 [-3,19 ; -2,76]
- fenêtres, référence, poids (décisif) : -2,93 [-3,18 ; -2,71]
- jetons, entraînement, poids : -2,94 [-3,17 ; -2,74]
- exact, entraînement, poids : -2,82 [-3,12 ; -2,56]
- jetons, quart de la référence, poids : — [— ; —]
- jetons, seizième de la référence, poids : — [— ; —]
- jetons, référence, poids, lignes brutes (étape 0) : -2,97 [-3,20 ; -2,77]
- jetons, référence, détection exacte : +0,00 [+0,00 ; +0,00]
- fenêtres, référence, détection exacte : +0,00 [+0,00 ; +0,00]
- jetons, entraînement, détection exacte : +0,00 [+0,00 ; +0,00]
- exact, entraînement, détection exacte : +0,00 [+0,00 ; +0,00]
- inversion de la perte (figée, étape 2) : -0,08 [-0,13 ; -0,04]

Détection sur les poids, par recette : faux positifs et lignes manquées (moyennes), AUC de −|s| (min / médiane) :

- grille : 2172 faux positifs, 109 manquées ; AUC 0,768 / 0,996
- A : 353 faux positifs, 2 manquées ; AUC 0,991 / 0,999
- B : 9018 faux positifs, 334 manquées ; AUC 0,584 / 0,895
- C : 1214 faux positifs, 35 manquées ; AUC 0,962 / 0,996

## A.3 Grand D

| Fréquences | tokens de fréquence nulle | D_sat (moins de 10 tokens jamais vus informatifs attendus) |
|---|---|---|
| jetons:ref | 284 | 2.51e+08 |
| jetons:ref_q4 | 619 | 8.91e+07 |
| jetons:ref_q16 | 1892 | 3.16e+07 |
| fenetres:ref | 285 | 2.51e+08 |

## A.4 Poids de la combinaison (P3), figés dans `configs/estimateurs_etape3.json`

- jetons, référence, poids (décisif) : erreur quadratique moyenne 4,456 sur 35 estimations finies sur 35
- fenêtres, référence, poids (décisif) : erreur quadratique moyenne 3,527 sur 35 estimations finies sur 35
- inversion de la perte (figée, étape 2) : erreur quadratique moyenne 0,044 sur 35 estimations finies sur 35

P3 sur A, B, C (exploratoire : poids ajustés sur ces mêmes modèles) :

| Estimateur | Recette | médiane est. / perte | bat la perte | combinaison : médiane | complète | r des erreurs |
|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | A | 0,71 / 0,07 | non | 0,08 | non | 0,84 |
| jetons, référence, poids (décisif) | B | 3,45 / 0,07 | non | 0,12 | non | 0,37 |
| jetons, référence, poids (décisif) | C | 1,37 / 0,39 | non | 0,37 | oui | -0,91 |
| fenêtres, référence, poids (décisif) | A | 0,39 / 0,07 | non | 0,08 | non | 0,81 |
| fenêtres, référence, poids (décisif) | B | 3,14 / 0,07 | non | 0,12 | non | 0,38 |
| fenêtres, référence, poids (décisif) | C | 1,04 / 0,39 | non | 0,37 | oui | -0,86 |
