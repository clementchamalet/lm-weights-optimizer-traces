# Étape 4 : tableaux complets

Produit par `uv run python scripts/analyser_etape4.py` le 2026-11-22.

## H

| Run | x_f(0,25) observé | prédit | écart (décades) |
|---|---|---|---|
| H_b01_g8 | -6,272 | -6,231 | -0,041 |
| H_b02_g8 | -6,617 | -6,603 | -0,013 |
| H_b04_g8 | -6,915 | -6,969 | +0,053 |
| H_b08_g8 | -7,276 | -7,334 (extrapolation) | +0,058 |
| H_b01_g9 | -6,270 | -6,231 | -0,039 |
| H_b02_g9 | -6,576 | -6,603 | +0,027 |
| H_b04_g9 | -6,973 | -6,969 | -0,005 |
| H_b08_g9 | -7,401 | -7,334 (extrapolation) | -0,066 |

## W

| Run | x_f(0,25) observé | prédit : pic | somme | carres | écart : pic | somme | carres |
|---|---|---|---|---|---|---|---|
| W_b01_g8 | -5,909 | -5,462 | -6,093 | -5,931 | -0,447 | +0,184 | +0,022 |
| W_b02_g8 | -6,256 | -5,875 | -6,459 | -6,290 | -0,381 | +0,204 | +0,035 |
| W_b04_g8 | -6,661 | -6,231 | -6,828 | -6,661 | -0,430 | +0,166 | +0,000 |
| W_b08_g8 | -7,103 | -6,603 | -7,193 | -7,027 | -0,500 | +0,090 | -0,076 |
| W_b16_g8 | -7,389 | -6,969 | -7,559 | -7,393 | -0,421 | +0,170 | +0,003 |
| W_b01_g9 | -5,900 | -5,462 | -6,093 | -5,931 | -0,439 | +0,193 | +0,031 |
| W_b02_g9 | -6,287 | -5,875 | -6,459 | -6,290 | -0,412 | +0,173 | +0,004 |
| W_b04_g9 | -6,636 | -6,231 | -6,828 | -6,661 | -0,404 | +0,192 | +0,026 |
| W_b08_g9 | -7,026 | -6,603 | -7,193 | -7,027 | -0,423 | +0,167 | +0,001 |
| W_b16_g9 | -7,395 | -6,969 | -7,559 | -7,393 | -0,427 | +0,163 | -0,003 |

| Hypothèse | écart absolu médian [IC 95 %] / max (décades) | s* = 0,1 | s* = 0,5 |
|---|---|---|---|
| η_pic²·D | 0,43 [0,41 ; 0,44] / 0,50 | 0,38 [0,36 ; 0,42] / 0,52 | 0,43 [0,42 ; 0,57] / 0,67 |
| (Σηₜ)² (D·⟨η⟩²) | 0,17 [0,17 ; 0,19] / 0,20 | 0,18 [0,17 ; 0,22] / 0,23 | 0,18 [0,16 ; 0,22] / 0,24 |
| tokens par pas × Σηₜ² (D·⟨η²⟩) | 0,01 [0,00 ; 0,03] / 0,08 | 0,03 [0,01 ; 0,05] / 0,12 | 0,02 [0,01 ; 0,03] / 0,04 |

## Estimateurs

| Estimateur | H | W | V |
|---|---|---|---|
| front, η_pic connu (forme ignorée) | 0,11 [0,04 ; 0,16] / 0,18 ✓ | 1,15 [1,08 ; 1,16] / 1,37 | — |
| front, courbe connue, hypothèse somme | 0,11 [0,04 ; 0,16] / 0,18 ✓ | 0,46 [0,45 ; 0,53] / 0,55 ✓ | — |
| front, courbe connue, hypothèse carres | 0,11 [0,04 ; 0,16] / 0,18 ✓ | 0,04 [0,01 ; 0,09] / 0,21 ✓ | — |
| inversion de la perte (figée, étape 2) | 0,21 [0,18 ; 0,25] / 0,25 ✓ | 0,41 [0,37 ; 0,48] / 0,52 ✓ | 0,58 [0,45 ; 0,62] / 0,66 |
| kurtosis + α de Hill repliés (figé, étape 2) | 0,43 [0,23 ; 0,51] / 0,72 ✓ | 0,56 [0,35 ; 0,81] / 1,33 | 0,76 [0,60 ; 1,23] / 1,51 |
| jetons, référence, poids (décisif) | 1,27 [1,18 ; 1,34] / 1,36 | 1,61 [1,40 ; 1,84] / 1,97 | 0,50 [0,29 ; 0,57] / 0,65 |
| fenêtres, référence, poids (décisif) | 0,95 [0,89 ; 1,03] / 1,05 | 1,29 [1,10 ; 1,53] / 1,67 | 0,19 [0,10 ; 0,26] / 0,33 ✓ |

## P3

| Estimateur | Ensemble | médiane est. / perte | écart moyen à la perte [IC 95 %] | bat | combinaison bat la perte | bat le contrôle constant | complète | r |
|---|---|---|---|---|---|---|---|---|
| front, η_pic connu (forme ignorée) | H | 0,11 / 0,21 | -0,10 [-0,16 ; -0,04] | oui | oui | oui | oui | -0,44 |
| front, η_pic connu (forme ignorée) | W | 1,15 / 0,41 | +0,72 [+0,66 ; +0,79] | non | non | non | non | -0,16 |
| front, courbe connue, hypothèse carres | W | 0,04 / 0,41 | -0,37 [-0,43 ; -0,31] | oui | oui | oui | oui | -0,16 |

## V

| Mesure | V (palier, ρ = 1) | référence : grille, cosinus, ρ = 1 | tient |
|---|---|---|---|
| ρ̂, erreur relative médiane / max | 2,3 % / 3,0 % | 5,9 % / 7,7 % | oui (borne 15,5 %) |
| jetons, référence, poids (décisif) : médiane / max | 0,50 / 0,65 | 1,43 / 1,57 | oui |
| fenêtres, référence, poids (décisif) : médiane / max | 0,19 / 0,33 ✓ | 1,10 / 1,27 | non |
| inversion de la perte (figée, étape 2) : médiane / max | 0,58 / 0,66 | (étape 2 : A, B, C) | non |
| kurtosis + α de Hill repliés (figé, étape 2) : médiane / max | 0,76 / 1,51 | (étape 2 : A, B, C) | non |

## Chaîne et santé

| Critère | Cassé | Runs en cause |
|---|---|---|
| 1. H, W : lignes jamais vues = initialisation au bit près ; V : plancher = Π(1 − ηₜλ) à 10⁻³ ; normes initiales reconstruites | non | — |
| 2. comptes d'entrée = pas × lot × contexte | non | — |
| 3. ρ journalisé = λ·Σηₜ du plan ; taux journalisés = courbe exacte de la recette | non | — |
| 4. appariement dans les groupes de graine ; η, λ, wd_emb, forme du plan | non | — |
| 5. code et recettes à l'empreinte du préenregistrement de l'étape 4, tests enregistrés | non | — |
| 6. trace de lancement | non | — |

| Recette | S1 : perte maximale (entropie unigramme 7,488) | S2 | S3 : écart-type max / plus petit écart | S4 | Sain |
|---|---|---|---|---|---|
| H | 6,204 | oui | 0,026 / 0,311 | oui | oui |
| W | 6,104 | oui | 0,016 / 0,268 | oui | oui |
| V | 6,024 | oui | 0,013 / 0,251 | oui | oui |

| Recette | η_pic | forme | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|---|
| H | 4e-03 | cosinus | 6,185 ± 0,026 (n = 2) | 5,783 ± 0,004 (n = 2) | 5,407 ± 0,001 (n = 2) | 5,096 ± 0,002 (n = 2) | — |
| W | 2e-03 | palier | 6,101 ± 0,003 (n = 2) | 5,687 ± 0,016 (n = 2) | 5,321 ± 0,010 (n = 2) | 5,031 ± 0,011 (n = 2) | 4,763 ± 0,006 (n = 2) |
| V | 2e-03 | palier | 6,014 ± 0,013 (n = 2) | 5,631 ± 0,011 (n = 2) | 5,293 ± 0,002 (n = 2) | 5,016 ± 0,005 (n = 2) | 4,766 ± 0,003 (n = 2) |
