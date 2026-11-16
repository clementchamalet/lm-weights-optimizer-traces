# Étape 1 — tableaux complets

Produit par `uv run python scripts/analyser_etape1.py`. Ne pas modifier à la main.

## Modèles de la grille

| Run | Niveau | Budget | Échelle | Graine | λ | ρ | Perte d'éval. | ± err. type | ρ̂ poids | ρ̂ référence | Entraîné à l'étape | Durée (min) | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b01_g0 | r025 | 1× | 0 | 1 | 0,25 | 0,2505 | 6,0443 | 0,0095 | 0,1298 | 0,2544 | 0 | 7,3 | 7d38e3f |
| b01_g1 | r025 | 1× | 1 | 1001 | 0,25 | 0,2505 | 6,0512 | 0,0094 | 0,1312 | 0,2518 | 0 | 7,3 | 7d38e3f |
| b01_g2 | r025 | 1× | 2 | 2001 | 0,25 | 0,2505 | 6,0400 | 0,0094 | 0,1289 | 0,2538 | 0 | 7,2 | 7d38e3f |
| r025_b02_g0 | r025 | 2× | 0 | 2 | 0,12512 | 0,2505 | 5,6962 | 0,0094 | 0,1203 | 0,2468 | 1 | 21,3 | 7c06969 |
| r025_b02_g1 | r025 | 2× | 1 | 1002 | 0,12512 | 0,2505 | 5,6695 | 0,0095 | 0,1175 | 0,2521 | 1 | 14,7 | d69dde2 |
| r025_b02_g2 | r025 | 2× | 2 | 2002 | 0,12512 | 0,2505 | 5,7327 | 0,0094 | 0,1176 | 0,2520 | 1 | 16,7 | 338bfdd |
| r025_b04_g0 | r025 | 4× | 0 | 4 | 0,062594 | 0,2505 | 5,3779 | 0,0095 | 0,1189 | 0,2482 | 1 | 35,4 | bab332e |
| r025_b04_g1 | r025 | 4× | 1 | 1004 | 0,062594 | 0,2505 | 5,3670 | 0,0095 | 0,1166 | 0,2447 | 1 | 29,5 | d69dde2 |
| r025_b04_g2 | r025 | 4× | 2 | 2004 | 0,062594 | 0,2505 | 5,3639 | 0,0094 | 0,1254 | 0,2460 | 1 | 36,9 | 338bfdd |
| r025_b08_g0 | r025 | 8× | 0 | 8 | 0,031305 | 0,2505 | 5,0832 | 0,0094 | 0,1412 | 0,2422 | 1 | 59,5 | f586655 |
| r025_b08_g1 | r025 | 8× | 1 | 1008 | 0,031305 | 0,2505 | 5,0849 | 0,0094 | 0,1499 | 0,2444 | 1 | 58,0 | 9f934ba |
| r025_b08_g2 | r025 | 8× | 2 | 2008 | 0,031305 | 0,2505 | 5,0922 | 0,0094 | 0,1432 | 0,2481 | 1 | 62,4 | 7bde2e5 |
| r025_b16_g0 | r025 | 16× | 0 | 16 | 0,015654 | 0,2505 | 4,8436 | 0,0090 | 0,1580 | 0,2438 | 1 | 118,6 | f586655 |
| r025_b16_g1 | r025 | 16× | 1 | 1016 | 0,015654 | 0,2505 | 4,8675 | 0,0092 | 0,1503 | 0,2404 | 1 | 127,7 | 9f934ba |
| r025_b16_g2 | r025 | 16× | 2 | 2016 | 0,015654 | 0,2505 | 4,8626 | 0,0092 | 0,1683 | 0,2430 | 1 | 123,4 | 7bde2e5 |
| r1_b01_g0 | r1 | 1× | 0 | 1 | 0,9985 | 1,0005 | 6,1269 | 0,0094 | 0,9324 | 1,0051 | 1 | 7,2 | f80e47c |
| r1_b01_g1 | r1 | 1× | 1 | 1001 | 0,9985 | 1,0005 | 6,1286 | 0,0094 | 0,9325 | 1,0025 | 1 | 7,4 | d69dde2 |
| r1_b01_g2 | r1 | 1× | 2 | 2001 | 0,9985 | 1,0005 | 6,1219 | 0,0093 | 0,9326 | 1,0045 | 1 | 7,6 | 338bfdd |
| r1_b02_g0 | r1 | 2× | 0 | 2 | 0,49975 | 1,0005 | 5,7727 | 0,0093 | 0,9288 | 0,9972 | 1 | 21,1 | 7c06969 |
| r1_b02_g1 | r1 | 2× | 1 | 1002 | 0,49975 | 1,0005 | 5,7697 | 0,0094 | 0,9249 | 1,0023 | 1 | 14,7 | d69dde2 |
| r1_b02_g2 | r1 | 2× | 2 | 2002 | 0,49975 | 1,0005 | 5,7661 | 0,0094 | 0,9233 | 1,0023 | 1 | 17,0 | 338bfdd |
| b04_g0 | r1 | 4× | 0 | 4 | 0,25 | 1,0005 | 5,4236 | 0,0094 | 0,9464 | 0,9979 | 0 | 30,1 | 7d38e3f |
| b04_g1 | r1 | 4× | 1 | 1004 | 0,25 | 1,0005 | 5,3812 | 0,0094 | 0,9344 | 0,9949 | 0 | 29,2 | 7d38e3f |
| b04_g2 | r1 | 4× | 2 | 2004 | 0,25 | 1,0005 | 5,4140 | 0,0094 | 0,9436 | 0,9948 | 0 | 28,7 | 7d38e3f |
| r1_b08_g0 | r1 | 8× | 0 | 8 | 0,12503 | 1,0005 | 5,0850 | 0,0094 | 0,9535 | 0,9923 | 1 | 60,5 | cd6898f |
| r1_b08_g1 | r1 | 8× | 1 | 1008 | 0,12503 | 1,0005 | 5,0696 | 0,0093 | 0,9511 | 0,9908 | 1 | 60,2 | d69dde2 |
| r1_b08_g2 | r1 | 8× | 2 | 2008 | 0,12503 | 1,0005 | 5,0756 | 0,0094 | 0,9525 | 0,9967 | 1 | 77,3 | 338bfdd |
| r1_b16_g0 | r1 | 16× | 0 | 16 | 0,062523 | 1,0005 | 4,8143 | 0,0089 | 0,9416 | 0,9933 | 1 | 118,7 | f586655 |
| r1_b16_g1 | r1 | 16× | 1 | 1016 | 0,062523 | 1,0005 | 4,8382 | 0,0091 | 0,9468 | 0,9894 | 1 | 118,5 | 9f934ba |
| r1_b16_g2 | r1 | 16× | 2 | 2016 | 0,062523 | 1,0005 | 4,8387 | 0,0091 | 0,9494 | 0,9922 | 1 | 122,5 | 7bde2e5 |
| r4_b01_g0 | r4 | 1× | 0 | 1 | 3,9925 | 4,0005 | 6,5345 | 0,0090 | 4,0081 | 4,0167 | 1 | 7,0 | 7a35381 |
| r4_b01_g1 | r4 | 1× | 1 | 1001 | 3,9925 | 4,0005 | 6,5445 | 0,0090 | 4,0078 | 4,0136 | 1 | 7,3 | d69dde2 |
| r4_b01_g2 | r4 | 1× | 2 | 2001 | 3,9925 | 4,0005 | 6,5371 | 0,0089 | 4,0055 | 4,0151 | 1 | 7,6 | 338bfdd |
| r4_b02_g0 | r4 | 2× | 0 | 2 | 1,9983 | 4,0005 | 6,1486 | 0,0091 | 3,9991 | 4,0024 | 1 | 16,2 | e5e7ffe |
| r4_b02_g1 | r4 | 2× | 1 | 1002 | 1,9983 | 4,0005 | 6,1355 | 0,0091 | 4,0041 | 4,0075 | 1 | 14,7 | d69dde2 |
| r4_b02_g2 | r4 | 2× | 2 | 2002 | 1,9983 | 4,0005 | 6,1469 | 0,0091 | 4,0011 | 4,0076 | 1 | 14,9 | 338bfdd |
| r4_b04_g0 | r4 | 4× | 0 | 4 | 0,99963 | 4,0005 | 5,6984 | 0,0093 | 3,9976 | 4,0006 | 1 | 40,7 | 7c06969 |
| r4_b04_g1 | r4 | 4× | 1 | 1004 | 0,99963 | 4,0005 | 5,7142 | 0,0093 | 3,9954 | 3,9977 | 1 | 29,8 | d69dde2 |
| r4_b04_g2 | r4 | 4× | 2 | 2004 | 0,99963 | 4,0005 | 5,7105 | 0,0092 | 3,9967 | 3,9973 | 1 | 32,4 | 338bfdd |
| r4_b08_g0 | r4 | 8× | 0 | 8 | 0,49994 | 4,0005 | 5,2815 | 0,0093 | 3,9908 | 3,9915 | 1 | 66,4 | 7c06969 |
| r4_b08_g1 | r4 | 8× | 1 | 1008 | 0,49994 | 4,0005 | 5,2727 | 0,0093 | 3,9855 | 3,9905 | 1 | 59,1 | d69dde2 |
| r4_b08_g2 | r4 | 8× | 2 | 2008 | 0,49994 | 4,0005 | 5,2775 | 0,0093 | 3,9911 | 3,9965 | 1 | 68,8 | 338bfdd |
| b16_g0 | r4 | 16× | 0 | 16 | 0,25 | 4,0005 | 4,9082 | 0,0091 | 3,9770 | 3,9883 | 0 | 117,4 | 7d38e3f |
| b16_g1 | r4 | 16× | 1 | 1016 | 0,25 | 4,0005 | 4,9229 | 0,0091 | 3,9837 | 3,9901 | 0 | 115,2 | 7d38e3f |
| b16_g2 | r4 | 16× | 2 | 2016 | 0,25 | 4,0005 | 4,9057 | 0,0090 | 3,9870 | 3,9914 | 0 | 117,6 | 7d38e3f |

## Lancements

| Run | Date | Commit | Arbre propre | Propre hors sorties de runs | Fichiers suivis modifiés | Reprise | Enregistrement de tests |
|---|---|---|---|---|---|---|---|
| r025_b02_g0 | 2026-11-15 20:10:48 | 7c06969 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b02_g0 | 2026-11-15 20:39:09 | 45afb0f | non | oui | — | oui | 2026-11-15_131852_37d4366.json |
| r025_b02_g1 | 2026-11-16 05:46:09 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b02_g2 | 2026-11-16 15:12:27 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b04_g0 | 2026-11-15 20:51:59 | bab332e | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b04_g1 | 2026-11-16 06:01:37 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b04_g2 | 2026-11-16 15:29:58 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b08_g0 | 2026-11-15 22:29:38 | f586655 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b08_g1 | 2026-11-16 07:32:50 | 9f934ba | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b08_g2 | 2026-11-16 17:49:52 | 7bde2e5 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b16_g0 | 2026-11-16 01:29:20 | f586655 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b16_g1 | 2026-11-16 10:30:48 | 9f934ba | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r025_b16_g2 | 2026-11-16 20:56:16 | 7bde2e5 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b01_g0 | 2026-11-15 14:09:39 | f80e47c | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b01_g1 | 2026-11-16 03:36:44 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b01_g2 | 2026-11-16 12:47:37 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b02_g0 | 2026-11-15 19:48:47 | 7c06969 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b02_g1 | 2026-11-16 05:30:41 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b02_g2 | 2026-11-16 14:54:34 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b08_g0 | 2026-11-15 21:28:24 | cd6898f | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b08_g1 | 2026-11-16 06:31:53 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b08_g2 | 2026-11-16 16:07:42 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b16_g0 | 2026-11-15 23:29:51 | f586655 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b16_g1 | 2026-11-16 08:31:33 | 9f934ba | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r1_b16_g2 | 2026-11-16 18:53:02 | 7bde2e5 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b01_g0 | 2026-11-15 14:01:53 | 7a35381 | oui | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b01_g1 | 2026-11-16 03:28:40 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b01_g2 | 2026-11-16 12:39:18 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b02_g0 | 2026-11-15 17:42:43 | e5e7ffe | oui | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b02_g1 | 2026-11-16 03:44:54 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b02_g2 | 2026-11-16 12:55:59 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b04_g0 | 2026-11-15 17:59:46 | 7c06969 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b04_g1 | 2026-11-16 04:00:22 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b04_g2 | 2026-11-16 13:11:40 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b08_g0 | 2026-11-15 18:41:20 | 7c06969 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b08_g1 | 2026-11-16 04:30:52 | d69dde2 | non | oui | — | non | 2026-11-15_131852_37d4366.json |
| r4_b08_g2 | 2026-11-16 13:44:59 | 338bfdd | non | oui | — | non | 2026-11-15_131852_37d4366.json |

## 5.1 Effet de D à ρ fixe

d′ minimal sur les quatre paires de budgets adjacents, par niveau ; « sépare » : monotone et d′ ≥ 3 partout.

| Statistique | d′ min r025 | monotone r025 | sépare r025 | d′ min r1 | monotone r1 | sépare r1 | d′ min r4 | monotone r4 | sépare r4 |
|---|---|---|---|---|---|---|---|---|---|
| norme de Frobenius, Q | 23,1 | oui | oui | 13,5 | oui | oui | 0,39 | oui | non |
| norme spectrale, Q | 4,69 | oui | oui | 3,06 | oui | oui | 0,455 | non | non |
| rang stable, Q | 1,64 | non | non | 0,87 | non | non | 3,32 | oui | oui |
| rang effectif, Q | 2,68 | non | non | 2,97 | non | non | 3,56 | non | non |
| α de Hill, Q | 4,1 | oui | oui | 2,63 | oui | non | 0,679 | oui | non |
| α par KS, Q | 0,299 | non | non | 0,927 | non | non | 0,0228 | oui | non |
| kurtosis en excès, Q | 1,91 | oui | non | 0,614 | non | non | 0,299 | non | non |
| norme de Frobenius, K | 29,2 | oui | oui | 26,1 | oui | oui | 1,06 | oui | non |
| norme spectrale, K | 4,34 | oui | oui | 0,44 | oui | non | 0,0241 | non | non |
| rang stable, K | 2,41 | non | non | 2,16 | non | non | 7,71 | oui | oui |
| rang effectif, K | 5,63 | non | non | 5,18 | non | non | 3,71 | non | non |
| α de Hill, K | 7,39 | oui | oui | 3,74 | oui | oui | 0,218 | non | non |
| α par KS, K | 0,535 | non | non | 1,18 | non | non | 0,1 | non | non |
| kurtosis en excès, K | 0,301 | oui | non | 0,892 | non | non | 0,528 | non | non |
| norme de Frobenius, V | 21,9 | oui | oui | 23,4 | oui | oui | 9,94 | oui | oui |
| norme spectrale, V | 6,68 | oui | oui | 2,28 | oui | non | 1,44 | oui | non |
| rang stable, V | 2,62 | oui | non | 6,97 | oui | oui | 7,3 | oui | oui |
| rang effectif, V | 0,892 | non | non | 6,54 | non | non | 2,72 | non | non |
| α de Hill, V | 10,8 | oui | oui | 5,14 | oui | oui | 1,13 | non | non |
| α par KS, V | 0,687 | non | non | 0,00845 | non | non | 0,123 | non | non |
| kurtosis en excès, V | 1,72 | oui | non | 0,432 | oui | non | 0,0903 | non | non |
| norme de Frobenius, proj. attention | 28 | oui | oui | 21,6 | oui | oui | 14,6 | oui | oui |
| norme spectrale, proj. attention | 6,46 | oui | oui | 4,92 | oui | oui | 3,42 | oui | oui |
| rang stable, proj. attention | 5,25 | oui | oui | 8,58 | oui | oui | 6,9 | oui | oui |
| rang effectif, proj. attention | 3,38 | non | non | 2,09 | non | non | 3,25 | oui | oui |
| α de Hill, proj. attention | 1,55 | non | non | 2,35 | non | non | 0,613 | non | non |
| α par KS, proj. attention | 0,389 | non | non | 0,115 | non | non | 0,0153 | non | non |
| kurtosis en excès, proj. attention | 0,033 | oui | non | 0,203 | non | non | 0,114 | non | non |
| norme de Frobenius, MLP 1 | 109 | oui | oui | 45,6 | oui | oui | 13,5 | oui | oui |
| norme spectrale, MLP 1 | 15,5 | oui | oui | 12,2 | oui | oui | 5,01 | oui | oui |
| rang stable, MLP 1 | 7,31 | oui | oui | 6,79 | oui | oui | 0,0819 | oui | non |
| rang effectif, MLP 1 | 11,2 | non | non | 13,8 | non | non | 1,94 | non | non |
| α de Hill, MLP 1 | 1,31 | non | non | 10,7 | non | non | 3,44 | non | non |
| α par KS, MLP 1 | 1,09 | non | non | 2,87 | non | non | 0,0117 | non | non |
| kurtosis en excès, MLP 1 | 0,93 | non | non | 1,89 | oui | non | 0,693 | non | non |
| norme de Frobenius, MLP 2 | 89,7 | oui | oui | 65,2 | oui | oui | 12,7 | oui | oui |
| norme spectrale, MLP 2 | 12,8 | oui | oui | 13,7 | oui | oui | 5,66 | oui | oui |
| rang stable, MLP 2 | 4,3 | oui | oui | 6,62 | oui | oui | 2,49 | oui | non |
| rang effectif, MLP 2 | 21,6 | oui | oui | 30,1 | oui | oui | 3,01 | oui | oui |
| α de Hill, MLP 2 | 3,71 | non | non | 5,89 | non | non | 7,28 | non | non |
| α par KS, MLP 2 | 0,262 | non | non | 0,437 | non | non | 0,385 | non | non |
| kurtosis en excès, MLP 2 | 0,036 | non | non | 0,804 | non | non | 1,26 | non | non |
| norme de Frobenius, embeddings d'entrée | 88,6 | oui | oui | 108 | oui | oui | 137 | oui | oui |
| norme spectrale, embeddings d'entrée | 17,4 | oui | oui | 11,4 | oui | oui | 5,07 | oui | oui |
| rang stable, embeddings d'entrée | 0,0398 | oui | non | 5,1 | oui | oui | 10,8 | oui | oui |
| rang effectif, embeddings d'entrée | 1,43 | non | non | 1,2 | non | non | 9,14 | oui | oui |
| α de Hill, embeddings d'entrée | 2,82 | oui | non | 1,85 | non | non | 1,05 | non | non |
| α par KS, embeddings d'entrée | 0,22 | non | non | 0,872 | non | non | 0,659 | non | non |
| kurtosis en excès, embeddings d'entrée | 0,572 | oui | non | 0,184 | non | non | 0,526 | oui | non |
| norme de Frobenius, positions | 5,14 | oui | oui | 3,15 | oui | oui | 5,78 | oui | oui |
| norme spectrale, positions | 7,38 | oui | oui | 5,16 | oui | oui | 4,17 | oui | oui |
| rang stable, positions | 1,02 | non | non | 0,685 | non | non | 2,78 | non | non |
| rang effectif, positions | 5,76 | oui | oui | 1,99 | oui | non | 0,687 | non | non |
| α de Hill, positions | 2,11 | oui | non | 1,65 | oui | non | 0,0474 | non | non |
| α par KS, positions | 0,525 | oui | non | 0,87 | oui | non | 0,0101 | non | non |
| kurtosis en excès, positions | 0,0955 | non | non | 0,274 | non | non | 1,32 | non | non |
| norme de Frobenius, matrice de sortie | 8,66 | oui | oui | 4,8 | oui | oui | 2,1 | non | non |
| norme spectrale, matrice de sortie | 8,55 | oui | oui | 4,87 | oui | oui | 2,13 | non | non |
| rang stable, matrice de sortie | 1,28 | non | non | 1,48 | non | non | 0,792 | non | non |
| rang effectif, matrice de sortie | 0,782 | oui | non | 0,202 | non | non | 4,75 | non | non |
| α de Hill, matrice de sortie | 3,2 | non | non | 0,223 | non | non | 3,91 | oui | oui |
| α par KS, matrice de sortie | 3,89 | non | non | 0,57 | non | non | 4,29 | oui | oui |
| kurtosis en excès, matrice de sortie | 0,807 | oui | non | 1,23 | oui | non | 0,0681 | non | non |
| ρ̂ lu sur le plancher (poids seuls) | 0,353 | non | non | 1,78 | non | non | 1,62 | oui | non |
| fraction des lignes au plancher | 8,54 | oui | oui | 3,37 | oui | oui | 8,23 | oui | oui |
| front de maturation (log₁₀ de la fréquence de référence) | 10,9 | oui | oui | 9,92 | oui | oui | 12,4 | oui | oui |
| log₂ de D̂ par comptage du plancher | 41,4 | oui | oui | 20,4 | oui | oui | 13,2 | oui | oui |

## 5.1 Effet de la recette à D égal (différences appariées)

Effet réduit minimal sur les cinq budgets : |différence moyenne| / écart-type groupé des différences.

| Statistique | r025-r1 | r1-r4 |
|---|---|---|
| norme de Frobenius, Q | 0,32 | 0,289 |
| norme spectrale, Q | 1,95 | 0,895 |
| rang stable, Q | 2,69 | 11,5 |
| rang effectif, Q | 11,9 | 4,77 |
| α de Hill, Q | 13 | 5,1 |
| α par KS, Q | 0,992 | 1,65 |
| kurtosis en excès, Q | 0,164 | 0,0979 |
| norme de Frobenius, K | 1,48 | 1,03 |
| norme spectrale, K | 1,25 | 0,833 |
| rang stable, K | 0,165 | 3,83 |
| rang effectif, K | 18,8 | 4,75 |
| α de Hill, K | 13,6 | 6,06 |
| α par KS, K | 0,95 | 1,98 |
| kurtosis en excès, K | 0,414 | 1,17 |
| norme de Frobenius, V | 21,8 | 19 |
| norme spectrale, V | 3,3 | 7,25 |
| rang stable, V | 0,0493 | 2,34 |
| rang effectif, V | 5,86 | 3,05 |
| α de Hill, V | 4,14 | 9,31 |
| α par KS, V | 0,451 | 2,23 |
| kurtosis en excès, V | 2,52 | 2,22 |
| norme de Frobenius, proj. attention | 16,7 | 27,8 |
| norme spectrale, proj. attention | 2,84 | 12,1 |
| rang stable, proj. attention | 1,36 | 2,16 |
| rang effectif, proj. attention | 3,1 | 2,64 |
| α de Hill, proj. attention | 5,36 | 11,7 |
| α par KS, proj. attention | 0,397 | 0,145 |
| kurtosis en excès, proj. attention | 0,263 | 0,0523 |
| norme de Frobenius, MLP 1 | 28,1 | 22,5 |
| norme spectrale, MLP 1 | 9,52 | 11 |
| rang stable, MLP 1 | 1,9 | 0,366 |
| rang effectif, MLP 1 | 2,09 | 5,35 |
| α de Hill, MLP 1 | 1,6 | 10,1 |
| α par KS, MLP 1 | 0,654 | 0,22 |
| kurtosis en excès, MLP 1 | 0,432 | 0,913 |
| norme de Frobenius, MLP 2 | 59,3 | 38,2 |
| norme spectrale, MLP 2 | 22,3 | 17,5 |
| rang stable, MLP 2 | 0,867 | 3,7 |
| rang effectif, MLP 2 | 0,619 | 5,69 |
| α de Hill, MLP 2 | 2,28 | 1,36 |
| α par KS, MLP 2 | 0,0204 | 0,256 |
| kurtosis en excès, MLP 2 | 1,01 | 1,46 |
| norme de Frobenius, embeddings d'entrée | 121 | 211 |
| norme spectrale, embeddings d'entrée | 32,3 | 34,4 |
| rang stable, embeddings d'entrée | 1,36 | 1,71 |
| rang effectif, embeddings d'entrée | 0,993 | 1,71 |
| α de Hill, embeddings d'entrée | 3,94 | 7,43 |
| α par KS, embeddings d'entrée | 1,68 | 0,45 |
| kurtosis en excès, embeddings d'entrée | 0,743 | 0,595 |
| norme de Frobenius, positions | 3,68 | 8,51 |
| norme spectrale, positions | 7 | 16,5 |
| rang stable, positions | 0,25 | 0,527 |
| rang effectif, positions | 0,0866 | 1,07 |
| α de Hill, positions | 0,531 | 2,53 |
| α par KS, positions | 0,033 | 0,399 |
| kurtosis en excès, positions | 0,052 | 0,647 |
| norme de Frobenius, matrice de sortie | 6,17 | 5,67 |
| norme spectrale, matrice de sortie | 5,55 | 5,31 |
| rang stable, matrice de sortie | 0,048 | 1,82 |
| rang effectif, matrice de sortie | 0,262 | 2,95 |
| α de Hill, matrice de sortie | 1,47 | 7,96 |
| α par KS, matrice de sortie | 1,22 | 3,35 |
| kurtosis en excès, matrice de sortie | 0,0139 | 0,271 |
| ρ̂ lu sur le plancher (poids seuls) | 151 | 893 |
| fraction des lignes au plancher | 2,9 | 2,02 |
| front de maturation (log₁₀ de la fréquence de référence) | 7,27 | 27,1 |
| log₂ de D̂ par comptage du plancher | 19,9 | 17,3 |

## 5.2 Ce que chaque statistique lit

E : racine de la moyenne des erreurs réduites au carré (1 = bruit de graine). R² : part expliquée au-delà du bruit de graine.

| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Hors grille : E D | E ρ | E λ | E deux var. | Confirmé hors grille |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kurtosis en excès, matrice de sortie | horloge de durée (pure) | 2,84 | 1,2 | 3,12 | 3,09 | 1,22 | 0,939 | -0,232 | -0,208 | 0,932 | 0,915 | 2,9 | 2,6 | 1,35 | oui |
| norme de Frobenius, Q | horloge de durée (dominante) | 9,13 | 2,94 | 10,2 | 11 | 4,22 | 0,907 | -0,243 | -0,463 | 0,796 | 0,78 | 6,25 | 5,78 | 0,764 | oui |
| α par KS, MLP 1 | horloge de durée (pure) | 4,01 | 1,57 | 4,37 | 4,84 | 1,98 | 0,903 | -0,199 | -0,485 | 0,808 | 0,656 | 3,31 | 2,75 | 1,69 | oui |
| ρ̂ lu sur le plancher (poids seuls) | mesure de ρ (dominante) | 439 | 627 | 3,73 | 507 | 3,17 | -1,041 | 1,000 | -0,336 | 1,000 | 238 | 91,1 | 239 | 42 | oui |
| norme de Frobenius, embeddings d'entrée | mesure de la recette (dominante) | 296 | 321 | 214 | 79,2 | 10,4 | -0,181 | 0,477 | 0,928 | 0,999 | 134 | 132 | 27 | 3,69 | oui |
| norme spectrale, MLP 1 | mesure de la recette (dominante) | 33 | 30,2 | 29,2 | 9,44 | 5,99 | 0,162 | 0,218 | 0,919 | 0,968 | 12,7 | 19,4 | 7,15 | 1,56 | oui |
| norme de Frobenius, positions | mesure de la recette (dominante) | 14,5 | 16 | 10,4 | 4,27 | 2,66 | -0,223 | 0,488 | 0,917 | 0,971 | 6,93 | 6,92 | 2,72 | 2,72 | oui |
| norme de Frobenius, MLP 2 | mesure de la recette (dominante) | 75,5 | 76,2 | 59,7 | 23,3 | 6,77 | -0,020 | 0,374 | 0,905 | 0,992 | 33,9 | 38,6 | 9,49 | 1,83 | oui |
| norme spectrale, positions | mesure de la recette (dominante) | 20,3 | 21,4 | 15,3 | 6,37 | 3,74 | -0,120 | 0,430 | 0,903 | 0,968 | 10,7 | 7,69 | 6,42 | 2,9 | oui |
| norme de Frobenius, V | mixte | 42,2 | 38,7 | 36,3 | 13,6 | 8,39 | 0,159 | 0,257 | 0,897 | 0,961 | 15,4 | 21,7 | 7,28 | 1,54 | — |
| norme spectrale, MLP 2 | mixte | 28,8 | 33,1 | 19,1 | 9,35 | 2,12 | -0,318 | 0,560 | 0,896 | 0,996 | 13,7 | 11,6 | 3,94 | 0,885 | — |
| rang stable, Q | mixte | 14,4 | 16,7 | 9,82 | 4,78 | 3,03 | -0,345 | 0,540 | 0,895 | 0,960 | 6,03 | 6,95 | 2,59 | 1,91 | — |
| norme de Frobenius, K | mixte | 8,94 | 3,09 | 9,93 | 11 | 3,96 | 0,891 | -0,237 | -0,511 | 0,814 | 1,36 | 6,17 | 5,47 | 0,605 | — |
| norme de Frobenius, MLP 1 | mixte | 59,6 | 54,8 | 51,7 | 20,5 | 7,63 | 0,154 | 0,246 | 0,882 | 0,984 | 23,4 | 34,7 | 12 | 2,65 | — |
| norme de Frobenius, proj. attention | mixte | 51 | 45,3 | 44,6 | 18,3 | 7,06 | 0,212 | 0,236 | 0,872 | 0,981 | 18,1 | 26,3 | 11 | 1,83 | — |
| norme spectrale, proj. attention | mixte | 17,2 | 18,1 | 13,3 | 6,71 | 3,78 | -0,109 | 0,409 | 0,851 | 0,955 | 6,18 | 7,55 | 4,45 | 1,37 | — |
| norme de Frobenius, matrice de sortie | mixte | 14 | 15,2 | 10,8 | 5,56 | 2,38 | -0,190 | 0,401 | 0,846 | 0,976 | 5,89 | 4,96 | 3,54 | 1,73 | — |
| norme spectrale, matrice de sortie | mixte | 13,5 | 14,5 | 10,6 | 5,44 | 2,35 | -0,161 | 0,377 | 0,841 | 0,975 | 5,54 | 4,96 | 3,24 | 1,67 | — |
| norme spectrale, V | mixte | 13,9 | 14,9 | 10,5 | 5,66 | 4,87 | -0,151 | 0,430 | 0,837 | 0,881 | 5,92 | 4,74 | 4,13 | 2,19 | — |
| rang effectif, proj. attention | mixte | 10,6 | 12,8 | 7,92 | 4,9 | 2,11 | -0,464 | 0,444 | 0,793 | 0,969 | 5,68 | 4,59 | 1,89 | 0,677 | — |
| α de Hill, MLP 2 | mixte | 47,7 | 22,1 | 51,1 | 49,4 | 12,2 | 0,785 | -0,147 | -0,073 | 0,935 | 2,76 | 35 | 26,1 | 7,06 | — |
| rang effectif, Q | mixte | 11 | 15,3 | 5,2 | 12,5 | 4,33 | -0,922 | 0,784 | -0,281 | 0,853 | 7,85 | 2,6 | 4,31 | 0,374 | — |
| rang stable, embeddings d'entrée | mixte | 17,7 | 8,36 | 19,9 | 20 | 3,33 | 0,780 | -0,254 | -0,276 | 0,968 | 2,46 | 12,6 | 12,5 | 1,74 | — |
| α par KS, MLP 2 | mixte | 5,49 | 2,76 | 6,01 | 5,88 | 3,27 | 0,774 | -0,202 | -0,152 | 0,669 | 1,03 | 5,42 | 4,72 | 2,52 | — |
| rang effectif, K | mixte | 11,2 | 15,6 | 5,44 | 12,6 | 4,35 | -0,925 | 0,771 | -0,261 | 0,857 | 8,11 | 2,74 | 4,34 | 0,26 | — |
| norme spectrale, embeddings d'entrée | mixte | 44 | 56,7 | 21,5 | 25,1 | 2,19 | -0,659 | 0,762 | 0,675 | 0,998 | 23,2 | 12,1 | 14,7 | 1,72 | — |
| rang stable, MLP 1 | mixte | 3,88 | 2,19 | 4,05 | 3,26 | 1,52 | 0,731 | -0,093 | 0,317 | 0,908 | 1,14 | 1,43 | 0,712 | 1,09 | — |
| kurtosis en excès, V | mixte | 5,25 | 7,37 | 2,88 | 5,03 | 2,35 | -1,008 | 0,725 | 0,083 | 0,830 | 2,93 | 1,67 | 2,67 | 0,975 | — |
| rang effectif, MLP 2 | mixte | 20,6 | 18 | 19,1 | 10,8 | 4,18 | 0,233 | 0,141 | 0,725 | 0,961 | 6,56 | 15,2 | 7,43 | 3,59 | — |
| kurtosis en excès, MLP 2 | mixte | 3,29 | 4,43 | 1,98 | 4,55 | 2,68 | -0,890 | 0,702 | -0,999 | 0,374 | 2,62 | 1,68 | 0,544 | 1,27 | — |
| rang effectif, V | mixte | 12,1 | 16,7 | 6,92 | 13,3 | 4,15 | -0,902 | 0,678 | -0,211 | 0,888 | 8,34 | 2,44 | 5,39 | 0,59 | — |
| rang stable, proj. attention | mixte | 16 | 9,73 | 16,7 | 11,1 | 1,76 | 0,635 | -0,089 | 0,519 | 0,992 | 5,25 | 10,2 | 5,93 | 1,64 | — |
| rang stable, V | mixte | 17,2 | 12,1 | 17,5 | 11 | 2,97 | 0,506 | -0,036 | 0,596 | 0,974 | 5,41 | 12,2 | 7,41 | 2,31 | — |
| kurtosis en excès, embeddings d'entrée | mixte | 7 | 9,47 | 4,56 | 5,42 | 1,98 | -0,848 | 0,588 | 0,409 | 0,939 | 4,53 | 3,38 | 3,68 | 2,58 | — |
| α par KS, Q | mixte | 3,54 | 4,43 | 2,4 | 3,66 | 2,08 | -0,616 | 0,586 | -0,075 | 0,713 | 2,42 | 1,74 | 2,05 | 0,986 | — |
| rang stable, MLP 2 | mixte | 16,5 | 10,7 | 16,8 | 11,2 | 4,07 | 0,582 | -0,029 | 0,543 | 0,943 | 6,2 | 10,7 | 6,11 | 1,06 | — |
| rang effectif, MLP 1 | mixte | 13,7 | 17,2 | 8,9 | 10,4 | 3,32 | -0,584 | 0,579 | 0,418 | 0,946 | 6,68 | 5,54 | 2,51 | 1,6 | — |
| rang stable, positions | mixte | 4,79 | 5,66 | 3,74 | 3,27 | 2,49 | -0,417 | 0,407 | 0,557 | 0,762 | 2,65 | 3,82 | 3,66 | 2,92 | — |
| rang stable, K | mixte | 10,4 | 9,07 | 9,96 | 6,95 | 3,67 | 0,240 | 0,081 | 0,557 | 0,883 | 2,02 | 7,76 | 5,8 | 2,97 | — |
| norme spectrale, K | mixte | 5,13 | 3,51 | 5,44 | 8,1 | 2,44 | 0,552 | -0,127 | -1,551 | 0,805 | 1,82 | 1,93 | 3,47 | 0,84 | — |
| α par KS, K | mixte | 3,45 | 4,31 | 2,44 | 3,39 | 2,2 | -0,605 | 0,546 | 0,043 | 0,650 | 2,07 | 1,46 | 1,8 | 0,74 | — |
| log₂ de D̂ par comptage du plancher | mixte | 38,1 | 26 | 37,3 | 58,1 | 3,56 | 0,535 | 0,044 | -1,324 | 0,992 | 13,4 | 25,3 | 34,4 | 2,93 | — |
| front de maturation (log₁₀ de la fréquence de référence) | mixte | 35,5 | 39,5 | 24,8 | 56,3 | 3,18 | -0,236 | 0,511 | -1,516 | 0,993 | 14,9 | 12,8 | 26,8 | 3,96 | — |
| rang effectif, embeddings d'entrée | mixte | 17,2 | 23,1 | 12,4 | 13,4 | 5,41 | -0,814 | 0,485 | 0,391 | 0,904 | 10,5 | 4,59 | 7,92 | 2,72 | — |
| α de Hill, proj. attention | mixte | 22 | 25,4 | 15,8 | 33,8 | 5,91 | -0,333 | 0,485 | -1,369 | 0,930 | 9,47 | 6,95 | 17,3 | 2,95 | — |
| α par KS, matrice de sortie | mixte | 8,75 | 9,93 | 9,91 | 6,32 | 4,37 | -0,293 | -0,288 | 0,485 | 0,760 | 7,06 | 3,98 | 5,77 | 3,05 | — |
| α de Hill, Q | mixte | 20,6 | 15,2 | 19,8 | 32,6 | 4,63 | 0,455 | 0,076 | -1,493 | 0,952 | 7,02 | 13,2 | 18,5 | 2,14 | — |
| kurtosis en excès, MLP 1 | mixte | 4,45 | 5,8 | 3,36 | 5,43 | 3,39 | -0,738 | 0,451 | -0,514 | 0,440 | 3,41 | 2,34 | 0,402 | 1,02 | — |
| α par KS, positions | mixte | 3,69 | 2,88 | 4,11 | 4,5 | 2,57 | 0,419 | -0,262 | -0,527 | 0,556 | 1,11 | 1,95 | 2,58 | 1,01 | — |
| α de Hill, K | mixte | 21,5 | 16,5 | 20,3 | 34,2 | 4,98 | 0,412 | 0,104 | -1,540 | 0,948 | 7,74 | 14 | 19,8 | 2,61 | — |
| rang effectif, positions | mixte | 6,74 | 5,44 | 6,66 | 10,1 | 3,07 | 0,358 | 0,023 | -1,285 | 0,810 | 4,15 | 5,34 | 6,68 | 2,77 | — |
| α de Hill, MLP 1 | mixte | 23,9 | 26,3 | 19,2 | 34,4 | 8,02 | -0,220 | 0,352 | -1,081 | 0,889 | 9,46 | 6,21 | 19 | 1,32 | — |
| α par KS, V | mixte | 2,22 | 2,3 | 1,92 | 2,91 | 1,33 | -0,090 | 0,315 | -0,892 | 0,807 | 1,12 | 1,26 | 2,15 | 1,02 | — |
| α par KS, embeddings d'entrée | mixte | 2,62 | 3,31 | 2,3 | 4,04 | 3,29 | -0,694 | 0,273 | -1,603 | -0,668 | 3,56 | 3,31 | 3,7 | 3,32 | — |
| α de Hill, V | mixte | 30,8 | 29,8 | 26,9 | 49,9 | 5,59 | 0,068 | 0,242 | -1,625 | 0,968 | 14 | 17,8 | 28,5 | 3,74 | — |
| norme spectrale, Q | mixte | 6,91 | 6,11 | 6,44 | 11 | 3,99 | 0,223 | 0,133 | -1,546 | 0,681 | 2,96 | 3,4 | 5,69 | 0,297 | — |
| α de Hill, positions | mixte | 5,66 | 5,04 | 6,35 | 5,24 | 4,71 | 0,215 | -0,266 | 0,149 | 0,319 | 2,58 | 4,04 | 3,5 | 2,19 | — |
| kurtosis en excès, positions | mixte | 3,39 | 4,22 | 3,09 | 5,99 | 4,39 | -0,596 | 0,188 | -2,324 | -0,739 | 2,59 | 1,14 | 1,1 | 1,17 | — |
| kurtosis en excès, proj. attention | mixte | 2,7 | 2,48 | 2,74 | 4,18 | 2,31 | 0,179 | -0,035 | -1,630 | 0,311 | 0,662 | 1,53 | 2 | 0,51 | — |
| α de Hill, embeddings d'entrée | mixte | 29,9 | 27,6 | 28,6 | 44,6 | 9,05 | 0,146 | 0,083 | -1,226 | 0,909 | 11,4 | 16,6 | 28,7 | 3,1 | — |
| rang stable, matrice de sortie | mixte | 5,64 | 5,28 | 5,78 | 8,09 | 2,11 | 0,125 | -0,052 | -1,094 | 0,888 | 2,7 | 4,52 | 4,48 | 1,3 | — |
| rang effectif, matrice de sortie | mixte | 13,2 | 12,5 | 14,7 | 16,6 | 5,86 | 0,108 | -0,241 | -0,591 | 0,808 | 4,12 | 8,22 | 4,48 | 1,8 | — |
| α par KS, proj. attention | mixte | 3,09 | 2,98 | 3,33 | 4,53 | 3,29 | 0,081 | -0,176 | -1,279 | -0,150 | 1,64 | 1,71 | 1,43 | 1,52 | — |
| fraction des lignes au plancher | mixte | 89,4 | 85,9 | 90,8 | 120 | 47,8 | 0,077 | -0,029 | -0,812 | 0,714 | 22,6 | 26,3 | 77,9 | 16,2 | — |
| kurtosis en excès, K | mixte | 4,81 | 4,66 | 4,95 | 7,1 | 4,25 | 0,066 | -0,058 | -1,230 | 0,229 | 1,19 | 2,57 | 3,31 | 1,03 | — |
| α de Hill, matrice de sortie | mixte | 14,1 | 14,9 | 16,2 | 15,2 | 8,1 | -0,116 | -0,310 | -0,161 | 0,675 | 8,04 | 4,51 | 8,96 | 4,45 | — |
| kurtosis en excès, Q | insensible | 1,45 | 1,13 | 1,57 | 1,79 | 1,13 | 0,754 | -0,308 | -0,988 | 0,758 | 0,56 | 0,642 | 0,745 | 0,287 | — |
| *perte d'évaluation (repère)* | mixte | 46,5 | 18,6 | 50,1 | 40,2 | 3,69 | 0,840 | -0,160 | 0,253 | 0,994 | 8 | 33,6 | 24,9 | 3,15 | — |

## 5.2 Point exploratoire (b16_g0_lam_faible)

Erreur réduite de chaque modèle, hors de la plage de la grille.

| Statistique | Classe | E D | E ρ | E λ | E deux var. |
|---|---|---|---|---|---|
| norme de Frobenius, Q | horloge de durée | 2 | 12,3 | 4 | 2,87 |
| norme spectrale, Q | mixte | 1,85 | 9,3 | 3,42 | 4,15 |
| rang stable, Q | mixte | 9,24 | 5,58 | 0,68 | 2,56 |
| rang effectif, Q | mixte | 4,67 | 1,72 | 0,307 | 2,99 |
| α de Hill, Q | mixte | 13,3 | 19,1 | 4,02 | 3,68 |
| α par KS, Q | mixte | 5,57 | 4,08 | 1,29 | 0,732 |
| kurtosis en excès, Q | insensible | 0,0155 | 0,888 | 0,253 | 0,681 |
| norme de Frobenius, K | mixte | 2,67 | 12,4 | 4,02 | 0,633 |
| norme spectrale, K | mixte | 1,45 | 7,01 | 1,23 | 0,0878 |
| rang stable, K | mixte | 1,93 | 7,64 | 3,79 | 2,19 |
| rang effectif, K | mixte | 4,63 | 1,62 | 0,212 | 3,82 |
| α de Hill, K | mixte | 13,7 | 20,6 | 5,19 | 2,41 |
| α par KS, K | mixte | 4,22 | 3,54 | 4,19 | 0,179 |
| kurtosis en excès, K | mixte | 0,91 | 2,96 | 0,636 | 4,02 |
| norme de Frobenius, V | mixte | 30,2 | 40,8 | 10,4 | 12,7 |
| norme spectrale, V | mixte | 14,4 | 14,6 | 3,66 | 6,07 |
| rang stable, V | mixte | 1,06 | 10,9 | 4,32 | 1,97 |
| rang effectif, V | mixte | 2,26 | 4,05 | 0,405 | 3,78 |
| α de Hill, V | mixte | 7,58 | 36,7 | 4,8 | 6,23 |
| α par KS, V | mixte | 3,98 | 3,9 | 7,12 | 5,25 |
| kurtosis en excès, V | mixte | 2,33 | 3,33 | 0,715 | 3,24 |
| norme de Frobenius, proj. attention | mixte | 37 | 51,5 | 10,9 | 12,6 |
| norme spectrale, proj. attention | mixte | 20,3 | 20,3 | 3,42 | 5,5 |
| rang stable, proj. attention | mixte | 0,158 | 11,7 | 3,08 | 2,52 |
| rang effectif, proj. attention | mixte | 1,55 | 0,906 | 1,39 | 3,45 |
| α de Hill, proj. attention | mixte | 9,91 | 16,7 | 2,01 | 4,12 |
| α par KS, proj. attention | mixte | 4,1 | 0,174 | 3,97 | 3,06 |
| kurtosis en excès, proj. attention | mixte | 1,16 | 3,94 | 0,0651 | 2,36 |
| norme de Frobenius, MLP 1 | mixte | 30,8 | 49,9 | 12,9 | 18,1 |
| norme spectrale, MLP 1 | mesure de la recette | 18,5 | 25,7 | 3,26 | 12,9 |
| rang stable, MLP 1 | mixte | 1,19 | 4,45 | 2,29 | 0,197 |
| rang effectif, MLP 1 | mixte | 3,09 | 1,23 | 2,34 | 1,91 |
| α de Hill, MLP 1 | mixte | 7,45 | 6,42 | 11,1 | 3,71 |
| α par KS, MLP 1 | horloge de durée | 1,62 | 3,68 | 4,46 | 2,5 |
| kurtosis en excès, MLP 1 | mixte | 0,507 | 0,11 | 0,0693 | 1,76 |
| norme de Frobenius, MLP 2 | mesure de la recette | 45,9 | 56,2 | 15,1 | 7,16 |
| norme spectrale, MLP 2 | mixte | 26,6 | 21,8 | 5,11 | 3,15 |
| rang stable, MLP 2 | mixte | 0,774 | 12,3 | 2,32 | 1,37 |
| rang effectif, MLP 2 | mixte | 2,34 | 12,7 | 3,32 | 5,52 |
| α de Hill, MLP 2 | mixte | 5,74 | 69,4 | 30,4 | 12,3 |
| α par KS, MLP 2 | mixte | 0,354 | 5,06 | 1,93 | 2,4 |
| kurtosis en excès, MLP 2 | mixte | 0,137 | 0,505 | 0,593 | 0,491 |
| norme de Frobenius, embeddings d'entrée | mesure de la recette | 229 | 218 | 57,9 | 24,8 |
| norme spectrale, embeddings d'entrée | mixte | 47,3 | 25,1 | 3,38 | 1,36 |
| rang stable, embeddings d'entrée | mixte | 7,56 | 14,9 | 7,64 | 3,38 |
| rang effectif, embeddings d'entrée | mixte | 1,67 | 5,21 | 1,22 | 7,31 |
| α de Hill, embeddings d'entrée | mixte | 5,92 | 37 | 2,26 | 8,5 |
| α par KS, embeddings d'entrée | mixte | 0,429 | 0,106 | 0,135 | 0,116 |
| kurtosis en excès, embeddings d'entrée | mixte | 1,17 | 3,93 | 0,882 | 0,0444 |
| norme de Frobenius, positions | mesure de la recette | 8,32 | 7,45 | 2,33 | 1,04 |
| norme spectrale, positions | mesure de la recette | 15,6 | 13,7 | 2,67 | 0,342 |
| rang stable, positions | mixte | 0,257 | 0,362 | 0,977 | 1,25 |
| rang effectif, positions | mixte | 3,47 | 8,16 | 3,62 | 3,98 |
| α de Hill, positions | mixte | 1,78 | 6,94 | 1,35 | 5,13 |
| α par KS, positions | mixte | 0,382 | 4,53 | 0,279 | 2,49 |
| kurtosis en excès, positions | mixte | 0,324 | 0,229 | 0,222 | 1,15 |
| norme de Frobenius, matrice de sortie | mixte | 15,7 | 14,9 | 3,43 | 2,23 |
| norme spectrale, matrice de sortie | mixte | 15,1 | 15 | 3,47 | 2,13 |
| rang stable, matrice de sortie | mixte | 1,78 | 13,2 | 3,4 | 0,213 |
| rang effectif, matrice de sortie | mixte | 7,44 | 29,9 | 17,3 | 5,3 |
| α de Hill, matrice de sortie | mixte | 17,1 | 0,37 | 10,2 | 9,28 |
| α par KS, matrice de sortie | mixte | 10,2 | 1,41 | 2,24 | 6,18 |
| kurtosis en excès, matrice de sortie | horloge de durée | 2,52 | 1,28 | 4,46 | 2,49 |
| ρ̂ lu sur le plancher (poids seuls) | mesure de ρ | 408 | 49,6 | 24,2 | 78,3 |
| fraction des lignes au plancher | mixte | 4,5 | 128 | 6,96 | 5,78 |
| front de maturation (log₁₀ de la fréquence de référence) | mixte | 24,7 | 29,3 | 6,43 | 8,57 |
| log₂ de D̂ par comptage du plancher | mixte | 24,4 | 49,7 | 14,9 | 3,59 |

## 5.3 Estimer D à recette non vue

|log₂(D̂/D)| en doublements.

| Estimateur | Médiane, test r025 | Médiane, test r1 | Médiane, test r4 | Médiane, ensemble | Maximum | Aux bornes | Survit | Écart à la perte, moyenne [IC 95 %] | Bat la perte | Médiane combinée à la perte | Complète la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| inversion de la perte d'évaluation | 0,505 | 0,382 | 0,931 | 0,447 | 1,180 | 3 | — | — | — | — | — |
| ne sait rien (budget médian) | 1,000 | 1,000 | 1,000 | 1,000 | 2,000 | 0 | — | +0,666 [+0,243 ; +1,092] | non | 0,696 | non |
| plusieurs statistiques (préenregistré) | 0,172 | 0,192 | 0,400 | 0,229 | 1,000 | 2 | oui | -0,232 [-0,357 ; -0,084] | oui | 0,300 | non |
| composé, ρ̂ poids seuls | 2,000 | 0,677 | 2,148 | 1,720 | 3,127 | 9 | non | +1,026 [+0,758 ; +1,297] | non | 0,860 | non |
| composé, ρ̂ référence | 1,317 | 0,735 | 2,147 | 1,218 | 3,123 | 6 | non | +0,855 [+0,631 ; +1,096] | non | 0,550 | non |
| diagnostic : ρ̂ poids seuls et vrai λ | 0,951 | 0,088 | 0,003 | 0,088 | 1,104 | 0 | non | -0,200 [-0,278 ; -0,113] | oui | 0,205 | non |
| diagnostic : vrai ρ et λ̂ | 1,281 | 0,747 | 2,146 | 1,171 | 3,119 | 6 | non | +0,850 [+0,628 ; +1,088] | non | 0,547 | non |
| plusieurs statistiques, sélection groupée (exploratoire, E16) | 0,417 | 0,268 | 0,837 | 0,425 | 0,885 | 0 | non | -0,047 [-0,112 ; +0,025] | non | 0,436 | non |
| norme de Frobenius, Q | 0,389 | 0,116 | 0,727 | 0,269 | 1,000 | 4 | non | -0,151 [-0,334 ; +0,061] | non | 0,266 | oui |
| norme de Frobenius, K | 0,313 | 0,237 | 0,797 | 0,350 | 1,015 | 2 | non | -0,103 [-0,272 ; +0,098] | non | 0,274 | oui |
| rang stable, embeddings d'entrée | 0,475 | 0,215 | 1,000 | 0,466 | 2,000 | 9 | non | +0,091 [-0,071 ; +0,248] | non | 0,331 | non |
| rang stable, proj. attention | 0,559 | 0,380 | 1,000 | 0,534 | 2,000 | 6 | non | +0,204 [+0,130 ; +0,283] | non | 0,479 | non |
| rang stable, V | 0,665 | 0,258 | 1,000 | 0,636 | 2,145 | 6 | non | +0,279 [+0,214 ; +0,346] | non | 0,458 | non |
| α par KS, positions | 1,000 | 0,473 | 0,721 | 0,721 | 2,014 | 4 | non | +0,252 [+0,139 ; +0,362] | non | 0,403 | non |
| rang stable, MLP 2 | 0,881 | 0,718 | 1,238 | 0,926 | 2,000 | 6 | non | +0,441 [+0,396 ; +0,497] | non | 0,673 | non |
| α de Hill, Q | 1,329 | 0,114 | 1,607 | 0,999 | 3,000 | 9 | non | +0,573 [+0,310 ; +0,828] | non | 0,253 | non |
| rang effectif, positions | 1,000 | 1,000 | 1,377 | 1,000 | 2,979 | 10 | non | +0,634 [+0,452 ; +0,809] | non | 0,323 | oui |
| α de Hill, K | 1,411 | 0,190 | 1,781 | 1,011 | 3,000 | 9 | non | +0,643 [+0,402 ; +0,874] | non | 0,297 | non |
| rang effectif, MLP 2 | 1,013 | 0,978 | 1,721 | 1,015 | 3,000 | 9 | non | +0,781 [+0,716 ; +0,850] | non | 0,822 | non |
| fraction des lignes au plancher | 1,272 | 0,530 | 1,596 | 1,189 | 2,000 | 6 | non | +0,545 [+0,494 ; +0,595] | non | 0,398 | oui |
| norme spectrale, matrice de sortie | 2,000 | 0,763 | 2,134 | 1,310 | 3,964 | 12 | non | +1,145 [+0,826 ; +1,451] | non | 1,039 | non |
| log₂ de D̂ par comptage du plancher | 1,472 | 0,045 | 1,439 | 1,378 | 1,696 | 6 | non | +0,422 [+0,333 ; +0,518] | non | 0,277 | oui |
| norme de Frobenius, matrice de sortie | 2,000 | 0,787 | 2,182 | 1,409 | 4,022 | 14 | non | +1,182 [+0,866 ; +1,483] | non | 1,088 | non |
| norme spectrale, proj. attention | 2,000 | 0,766 | 2,566 | 1,469 | 3,909 | 12 | non | +1,244 [+0,982 ; +1,479] | non | 1,124 | non |
| norme de Frobenius, proj. attention | 1,801 | 0,649 | 2,190 | 1,577 | 2,727 | 12 | non | +0,922 [+0,745 ; +1,091] | non | 1,141 | non |
| norme de Frobenius, MLP 1 | 1,702 | 0,746 | 2,190 | 1,630 | 2,965 | 9 | non | +0,967 [+0,866 ; +1,062] | non | 1,013 | non |
| norme spectrale, positions | 2,000 | 1,000 | 2,173 | 1,735 | 3,598 | 18 | non | +1,279 [+1,016 ; +1,506] | non | 1,150 | non |
| norme spectrale, MLP 1 | 1,864 | 0,707 | 2,000 | 1,743 | 2,720 | 12 | non | +0,933 [+0,821 ; +1,036] | non | 1,139 | non |
| norme spectrale, V | 2,000 | 0,905 | 2,737 | 1,775 | 4,042 | 14 | non | +1,339 [+1,089 ; +1,557] | non | 1,139 | non |
| norme de Frobenius, V | 1,886 | 0,620 | 2,387 | 1,862 | 2,730 | 12 | non | +0,953 [+0,806 ; +1,095] | non | 1,150 | non |
| norme de Frobenius, positions | 2,507 | 0,849 | 3,000 | 1,943 | 4,000 | 15 | non | +1,348 [+1,177 ; +1,520] | non | 1,125 | non |
| norme de Frobenius, MLP 2 | 2,179 | 0,864 | 2,849 | 2,000 | 3,002 | 15 | non | +1,194 [+1,041 ; +1,338] | non | 1,150 | non |
| norme spectrale, MLP 2 | 2,867 | 0,835 | 3,000 | 2,000 | 4,000 | 18 | non | +1,475 [+1,338 ; +1,604] | non | 1,150 | non |
| norme de Frobenius, embeddings d'entrée | 2,555 | 0,810 | 3,000 | 2,000 | 3,800 | 15 | non | +1,374 [+1,208 ; +1,533] | non | 1,150 | non |
| norme spectrale, embeddings d'entrée | 3,000 | 1,566 | 3,000 | 2,000 | 5,000 | 30 | non | +1,912 [+1,785 ; +2,032] | non | 1,150 | non |
| front de maturation (log₁₀ de la fréquence de référence) | 2,181 | 1,361 | 3,000 | 2,000 | 4,257 | 21 | non | +1,550 [+1,485 ; +1,611] | non | 0,690 | non |
| rang stable, K | 0,813 | 0,361 | non étal. | — | — | 0 | non | — | — | — | — |
| norme spectrale, K | non étal. | 0,431 | 0,934 | — | — | 0 | non | — | — | — | — |
| norme spectrale, Q | non étal. | 0,288 | 2,000 | — | — | 6 | non | — | — | — | — |
| rang stable, MLP 1 | non étal. | 0,144 | 1,072 | — | — | 4 | non | — | — | — | — |
| rang stable, Q | 2,356 | 0,649 | non étal. | — | — | 5 | non | — | — | — | — |
| rang effectif, Q | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α par KS, Q | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, K | non étal. | non étal. | non étal. | — | — | 1 | non | — | — | — | — |
| α de Hill, V | non étal. | 0,655 | 2,722 | — | — | 12 | non | — | — | — | — |
| rang effectif, proj. attention | 1,905 | 0,948 | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, Q | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| rang effectif, K | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α par KS, K | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| rang effectif, V | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α par KS, V | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, proj. attention | non étal. | non étal. | 1,077 | — | — | 9 | non | — | — | — | — |
| kurtosis en excès, V | non étal. | non étal. | 3,000 | — | — | 15 | non | — | — | — | — |
| α de Hill, proj. attention | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α par KS, proj. attention | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| rang effectif, MLP 1 | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α de Hill, MLP 1 | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α par KS, MLP 1 | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, matrice de sortie | 0,452 | non étal. | 0,856 | — | — | 1 | non | — | — | — | — |
| α de Hill, MLP 2 | 0,532 | 0,486 | non étal. | — | — | 0 | non | — | — | — | — |
| rang effectif, embeddings d'entrée | non étal. | non étal. | non étal. | — | — | 1 | non | — | — | — | — |
| rang stable, positions | non étal. | non étal. | non étal. | — | — | 2 | non | — | — | — | — |
| α de Hill, positions | non étal. | non étal. | 1,372 | — | — | 4 | non | — | — | — | — |
| α par KS, MLP 2 | non étal. | non étal. | non étal. | — | — | 3 | non | — | — | — | — |
| α de Hill, embeddings d'entrée | non étal. | 0,313 | non étal. | — | — | 11 | non | — | — | — | — |
| α par KS, matrice de sortie | 1,532 | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| α de Hill, matrice de sortie | 2,130 | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, MLP 1 | non étal. | non étal. | non étal. | — | — | 14 | non | — | — | — | — |
| kurtosis en excès, MLP 2 | non étal. | non étal. | non étal. | — | — | 13 | non | — | — | — | — |
| α par KS, embeddings d'entrée | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, embeddings d'entrée | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| kurtosis en excès, positions | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| rang stable, matrice de sortie | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| rang effectif, matrice de sortie | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |
| ρ̂ lu sur le plancher (poids seuls) | non étal. | non étal. | non étal. | — | — | 0 | non | — | — | — | — |

## 5.3 Erreur signée log₂(D̂/D) par modèle

| Run | Niveau | Budget | perte | plusieurs stat. | composé (poids) | composé (réf.) | sélection groupée |
|---|---|---|---|---|---|---|---|
| b01_g0 | r025 | 1× | +0,767 | +0,410 | -1,000 | -1,000 | +0,416 |
| b01_g1 | r025 | 1× | +0,747 | +0,258 | -1,000 | -1,000 | +0,451 |
| b01_g2 | r025 | 1× | +0,779 | +0,308 | -1,000 | -1,000 | +0,436 |
| r025_b02_g0 | r025 | 2× | +0,650 | +0,242 | -2,000 | -1,447 | +0,489 |
| r025_b02_g1 | r025 | 2× | +0,720 | +0,281 | -2,000 | -1,404 | +0,506 |
| r025_b02_g2 | r025 | 2× | +0,560 | +0,235 | -2,000 | -1,410 | +0,417 |
| r025_b04_g0 | r025 | 4× | +0,468 | +0,127 | -2,451 | -1,387 | +0,475 |
| r025_b04_g1 | r025 | 4× | +0,506 | +0,087 | -2,468 | -1,396 | +0,494 |
| r025_b04_g2 | r025 | 4× | +0,505 | +0,191 | -2,356 | -1,381 | +0,454 |
| r025_b08_g0 | r025 | 8× | +0,300 | +0,154 | -2,109 | -1,330 | +0,378 |
| r025_b08_g1 | r025 | 8× | +0,308 | +0,172 | -2,022 | -1,317 | +0,367 |
| r025_b08_g2 | r025 | 8× | +0,278 | +0,139 | -2,080 | -1,287 | +0,391 |
| r025_b16_g0 | r025 | 16× | +0,109 | +0,109 | -1,836 | -1,210 | +0,234 |
| r025_b16_g1 | r025 | 16× | -0,002 | +0,144 | -1,905 | -1,227 | +0,205 |
| r025_b16_g2 | r025 | 16× | +0,027 | +0,128 | -1,748 | -1,218 | +0,207 |
| r1_b01_g0 | r1 | 1× | +0,447 | +0,137 | +0,829 | +0,937 | +0,425 |
| r1_b01_g1 | r1 | 1× | +0,437 | -0,048 | +0,829 | +0,933 | +0,398 |
| r1_b01_g2 | r1 | 1× | +0,462 | -0,027 | +0,834 | +0,941 | +0,410 |
| r1_b02_g0 | r1 | 2× | +0,388 | +0,324 | +0,574 | +0,677 | +0,287 |
| r1_b02_g1 | r1 | 2× | +0,411 | +0,368 | +0,573 | +0,690 | +0,285 |
| r1_b02_g2 | r1 | 2× | +0,391 | +0,229 | +0,573 | +0,692 | +0,313 |
| b04_g0 | r1 | 4× | +0,323 | +0,189 | +0,550 | +0,627 | +0,302 |
| b04_g1 | r1 | 4× | +0,440 | +0,107 | +0,500 | +0,591 | +0,230 |
| b04_g2 | r1 | 4× | +0,351 | +0,249 | +0,541 | +0,618 | +0,219 |
| r1_b08_g0 | r1 | 8× | +0,326 | -0,099 | +0,677 | +0,735 | +0,268 |
| r1_b08_g1 | r1 | 8× | +0,382 | -0,073 | +0,677 | +0,735 | +0,222 |
| r1_b08_g2 | r1 | 8× | +0,355 | -0,192 | +0,667 | +0,733 | +0,237 |
| r1_b16_g0 | r1 | 16× | +0,258 | -0,401 | +0,747 | +0,824 | +0,239 |
| r1_b16_g1 | r1 | 16× | +0,139 | -0,345 | +0,743 | +0,806 | +0,258 |
| r1_b16_g2 | r1 | 16× | +0,158 | -0,384 | +0,744 | +0,807 | +0,167 |
| r4_b01_g0 | r4 | 1× | -1,000 | -0,636 | -1,000 | -1,000 | -0,861 |
| r4_b01_g1 | r4 | 1× | -1,000 | -1,000 | -1,000 | -1,000 | -0,857 |
| r4_b01_g2 | r4 | 1× | -1,000 | -1,000 | -1,000 | -1,000 | -0,858 |
| r4_b02_g0 | r4 | 2× | -1,180 | -0,211 | -1,720 | -1,718 | -0,864 |
| r4_b02_g1 | r4 | 2× | -1,145 | -0,079 | -1,667 | -1,666 | -0,869 |
| r4_b02_g2 | r4 | 2× | -1,171 | -0,243 | -1,730 | -1,727 | -0,842 |
| r4_b04_g0 | r4 | 4× | -0,898 | +0,345 | -2,197 | -2,196 | -0,805 |
| r4_b04_g1 | r4 | 4× | -0,940 | +0,482 | -2,148 | -2,147 | -0,837 |
| r4_b04_g2 | r4 | 4× | -0,931 | +0,400 | -2,147 | -2,146 | -0,885 |
| r4_b08_g0 | r4 | 8× | -0,654 | -0,083 | -2,860 | -2,859 | -0,770 |
| r4_b08_g1 | r4 | 8× | -0,621 | -0,183 | -2,687 | -2,685 | -0,806 |
| r4_b08_g2 | r4 | 8× | -0,640 | -0,149 | -2,759 | -2,757 | -0,755 |
| b16_g0 | r4 | 16× | -0,246 | -0,951 | -3,127 | -3,123 | -0,605 |
| b16_g1 | r4 | 16× | -0,343 | -0,834 | -3,043 | -3,041 | -0,494 |
| b16_g2 | r4 | 16× | -0,269 | -0,836 | -3,103 | -3,102 | -0,634 |

## Critères de chaîne cassée

| Critère | Cassé | Mesure |
|---|---|---|
| 1. lignes jamais vues contre Π(1 − ηλ) | non | écart médian relatif max 5,7e-06 |
| 2. comptes d'entrée = pas × lot × contexte | non | vérifié sur tous les runs |
| 3. ρ journalisé = ρ cible du niveau | non | écart relatif max 0,0e+00 |
| 4. appariement : mêmes expositions et même initialisation que le modèle de l'étape 0 | non | comptes d'exposition et normes initiales identiques |
| 5. code d'entraînement identique à 7d38e3f, testé, versions identiques | non | empreintes git de src, de la recette et des dépendances ; enregistrement de tests réussi |
| 6. trace de lancement présente | non | 37 lancements tracés |
