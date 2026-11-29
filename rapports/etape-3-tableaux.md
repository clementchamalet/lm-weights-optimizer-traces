# Étape 3 : tableaux complets

Produit par `uv run python scripts/analyser_etape3.py` le 2026-11-29.

## Comptage

| Estimateur | grille | A | B | C | E | F | G | survit sur les six | F − E [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | 1,47 / 3,02 | 0,71 / 0,81 | 3,45 / 4,33 | 1,37 / 1,54 | 2,84 / 3,41 | 5,41 / 6,84 | 3,36 / 5,48 | non | -2,64 [-2,96 ; -2,34] |
| fenêtres, référence, poids (décisif) | 1,15 / 2,73 | 0,39 / 0,50 ✓ | 3,14 / 4,04 | 1,04 / 1,24 | 2,53 / 3,12 | 5,12 / 6,55 | 3,05 / 5,17 | non | -2,65 [-2,97 ; -2,35] |
| jetons, entraînement, poids | 1,49 / 3,02 | 0,73 / 0,83 | 3,45 / 4,33 | 1,39 / 1,55 | 2,85 / 3,41 | 5,41 / 6,84 | 3,37 / 5,48 | non | -2,63 [-2,95 ; -2,33] |
| exact, entraînement, poids | 1,20 / 2,73 | 0,49 / 0,58 ✓ | 3,16 / 4,04 | 1,15 / 1,25 | 2,55 / 3,12 | 5,12 / 6,55 | 3,07 / 5,19 | non | -2,62 [-2,95 ; -2,31] |
| jetons, quart de la référence, poids | 1,66 / ∞ | 0,54 / ∞ | 3,28 / 4,30 | 1,16 / ∞ | 2,60 / 3,36 | 5,36 / 6,83 | 3,19 / 5,32 | non | -2,99 [-3,17 ; -2,82] |
| jetons, seizième de la référence, poids | ∞ / ∞ | ∞ / ∞ | 3,62 / ∞ | ∞ / ∞ | 3,22 / ∞ | 5,23 / 6,81 | 2,70 / 4,87 | non | — [— ; —] |
| jetons, référence, poids, lignes brutes (étape 0) | 1,47 / 3,03 | 0,71 / 0,81 | 3,45 / 4,34 | 1,37 / 1,55 | 2,85 / 3,42 | 5,42 / 6,85 | 3,34 / 5,45 | non | -2,64 [-2,96 ; -2,34] |
| jetons, référence, détection exacte | 0,28 / 0,70 ✓ | 0,24 / 0,50 ✓ | 0,22 / 0,50 ✓ | 0,22 / 0,50 ✓ | 0,28 / 0,66 ✓ | 0,28 / 0,66 ✓ | 0,28 / 0,66 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| fenêtres, référence, détection exacte | 0,14 / 0,82 ✓ | 0,10 / 0,62 ✓ | 0,13 / 0,62 ✓ | 0,13 / 0,62 ✓ | 0,12 / 0,77 ✓ | 0,12 / 0,77 ✓ | 0,12 / 0,77 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| jetons, entraînement, détection exacte | 0,29 / 0,58 ✓ | 0,23 / 0,39 ✓ | 0,22 / 0,39 ✓ | 0,22 / 0,39 ✓ | 0,30 / 0,53 ✓ | 0,30 / 0,53 ✓ | 0,30 / 0,53 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| exact, entraînement, détection exacte | 0,04 / 0,17 ✓ | 0,02 / 0,13 ✓ | 0,02 / 0,11 ✓ | 0,02 / 0,11 ✓ | 0,03 / 0,11 ✓ | 0,03 / 0,11 ✓ | 0,03 / 0,11 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| inversion de la perte (figée, étape 2) | 0,31 / 0,84 ✓ | 0,07 / 0,14 ✓ | 0,07 / 0,13 ✓ | 0,39 / 0,51 ✓ | 0,24 / 0,30 ✓ | 0,09 / 0,21 ✓ | 0,19 / 0,28 ✓ | oui | -0,13 [-0,15 ; -0,10] |

| Estimateur | Recette | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | E | -3,40 | -3,10 | -2,84 | -2,64 | -2,55 |
| jetons, référence, poids (décisif) | F | -6,83 | -6,04 | -5,41 | -4,87 | -4,58 |
| jetons, référence, poids (décisif) | G | -0,70 | -2,04 | -3,36 | -4,52 | -5,40 |
| fenêtres, référence, poids (décisif) | E | -3,11 | -2,80 | -2,53 | -2,31 | -2,24 |
| fenêtres, référence, poids (décisif) | F | -6,54 | -5,75 | -5,12 | -4,57 | -4,27 |
| fenêtres, référence, poids (décisif) | G | -0,39 | -1,73 | -3,05 | -4,21 | -5,09 |
| jetons, référence, détection exacte | E | -0,29 | -0,24 | -0,24 | +0,02 | +0,58 |
| jetons, référence, détection exacte | F | -0,29 | -0,24 | -0,24 | +0,02 | +0,58 |
| jetons, référence, détection exacte | G | -0,29 | -0,24 | -0,24 | +0,02 | +0,58 |
| fenêtres, référence, détection exacte | E | +0,03 | +0,08 | +0,05 | +0,24 | +0,70 |
| fenêtres, référence, détection exacte | F | +0,03 | +0,08 | +0,05 | +0,24 | +0,70 |
| fenêtres, référence, détection exacte | G | +0,03 | +0,08 | +0,05 | +0,24 | +0,70 |
| exact, entraînement, détection exacte | E | -0,01 | +0,02 | -0,06 | +0,01 | +0,07 |
| exact, entraînement, détection exacte | F | -0,01 | +0,02 | -0,06 | +0,01 | +0,07 |
| exact, entraînement, détection exacte | G | -0,01 | +0,02 | -0,06 | +0,01 | +0,07 |
| inversion de la perte (figée, étape 2) | E | +0,30 | +0,26 | +0,21 | +0,23 | +0,12 |
| inversion de la perte (figée, étape 2) | F | +0,20 | +0,09 | +0,12 | +0,06 | +0,01 |
| inversion de la perte (figée, étape 2) | G | +0,25 | +0,27 | +0,19 | +0,13 | +0,15 |

## Détection

| Recette | lignes jamais vues | détectées sur les poids | faux positifs | manquées | AUC −\|s\| min / médiane | AUC Magikarp min / médiane | ρ̂ des embeddings (min / max) |
|---|---|---|---|---|---|---|---|
| E | 918 | 6448 | 5792 | 262 | 0,721 / 0,948 | 0,657 / 0,831 | -0,139 / -0,098 |
| F | 918 | 20046 | 19394 | 266 | 0,426 / 0,627 | 0,599 / 0,701 | -0,167 / -0,085 |
| G | 918 | 4507 | 4507 | 918 | 0,000 / 0,001 | 0,996 / 1,000 | -1,376 / -0,521 |

## Front

| Seuil s* | â [IC 95 %] | b̂ [IC 95 %] | fronts indéfinis | classe |
|---|---|---|---|---|
| 0,10 | 2,34 [2,27 ; 2,42] | 1,18 [1,16 ; 1,21] | 0 / 20 | f·D·η² |
| 0,25 | 2,79 [2,48 ; 3,18] | 1,42 [1,32 ; 1,53] | 0 / 20 | NON RÉSOLU |
| 0,50 | 3,81 [2,81 ; 4,86] | 1,80 [1,54 ; 2,07] | 2 / 20 | NON RÉSOLU |

| Recette | 1× | 2× | 4× | 8× | 16× | pente en log₁₀ D |
|---|---|---|---|---|---|---|
| E | -5,46 ; -5,46 | -5,86 ; -5,85 | -6,21 ; -6,20 | -6,59 ; -6,62 | -6,96 ; -6,98 | -1,25 |
| F | -4,30 ; -4,30 | -4,99 ; -4,99 | -5,47 ; -5,45 | -5,89 ; -5,90 | -6,26 ; -6,25 | -1,60 |
| G | — ; — | — ; — | — ; — | — ; — | — ; — | — |

| Estimateur | E (étalonnage) | F | G |
|---|---|---|---|
| front, étalonné sur E | 0,02 / 0,05 ✓ | 2,02 / 3,10 | ∞ / ∞ |
| front corrigé par η (η connu) | 0,02 / 0,05 ✓ | 1,22 / 2,31 | ∞ / ∞ |

## P3

| Estimateur | Ensemble | médiane est. / perte | écart moyen à la perte [IC 95 %] | bat | combinaison : médiane | complète | r |
|---|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | E+F+G | 3,43 / 0,18 | +3,71 [+3,56 ; +3,86] | non | 0,13 | oui | 0,54 |
| fenêtres, référence, poids (décisif) | E+F+G | 3,13 / 0,18 | +3,41 [+3,26 ; +3,55] | non | 0,12 | oui | 0,54 |
| front, étalonné sur E | F | 2,02 / 0,09 | +2,14 [+1,91 ; +2,41] | non | 1,98 | non | -0,88 |

## Chaîne et santé

| Critère | Cassé | Runs en cause |
|---|---|---|
| 1. E, F : lignes jamais vues = initialisation au bit près ; normes initiales reconstruites (E, F, G) | non | — |
| 2. comptes d'entrée = pas × lot × contexte | non | — |
| 3. ρ journalisé = λ·Σηₜ du plan | non | — |
| 4. appariement dans les groupes de graine ; η, λ, wd_emb, lie du plan | non | — |
| 5. code identique à 7d38e3f, recettes de l'étape 3 à leur empreinte, tests enregistrés | non | — |
| 6. trace de lancement | non | — |

| Recette | S1 : perte maximale (entropie unigramme 7,488) | S2 | S3 : écart-type max / plus petit écart | S4 | Sain |
|---|---|---|---|---|---|
| E | 6,128 | oui | 0,009 / 0,249 | oui | oui |
| F | 6,167 | oui | 0,006 / 0,268 | oui | oui |
| G | 6,146 | oui | 0,014 / 0,284 | oui | oui |

| Recette | η_pic | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| E | 2e-03 | 6,127 ± 0,000 (n = 2) | 5,773 ± 0,009 (n = 2) | 5,421 ± 0,008 (n = 2) | 5,083 ± 0,007 (n = 2) | 4,834 ± 0,008 (n = 2) |
| F | 1e-03 | 6,163 ± 0,006 (n = 2) | 5,836 ± 0,003 (n = 2) | 5,454 ± 0,004 (n = 2) | 5,131 ± 0,004 (n = 2) | 4,863 ± 0,003 (n = 2) |
| G | 2e-03 | 6,144 ± 0,003 (n = 2) | 5,769 ± 0,005 (n = 2) | 5,430 ± 0,009 (n = 2) | 5,109 ± 0,014 (n = 2) | 4,825 ± 0,000 (n = 2) |
