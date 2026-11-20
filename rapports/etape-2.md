# Étape 2 — rapport

Analyse du 2026-11-20. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape2.py` à partir des fichiers bruts de `runs/`, de `configs/estimateurs_etape2.json` (estimateurs figés) et de `rapports/etape-2-a-valeurs.json` (partie A, `scripts/analyser_etape2_a.py`) ; le texte est dans `rapports/etape-2.gabarit.md`. Tableaux complets : [etape-2-tableaux.md](etape-2-tableaux.md) et [etape-2-a-tableaux.md](etape-2-a-tableaux.md). Règles appliquées : `preenregistrement-etape-2.md`.

## 1. Issue

**SURVIE SANS AVANTAGE HORS FAMILLE.** P1 (version de l'étape 2) : réfutée.

- **Ce qui survit.** Un seul estimateur décisif survit sur les trois recettes : celui à plusieurs statistiques du jeu replié (identique pour le jeu invariant total), qui combine kurtosis en excès, matrice de sortie (replié) ; α de Hill, MLP 2 (replié). Erreur médiane non bornée : A 0,43, B 0,49, C 0,46 doublement. Erreur maximale : 1,22, 1,05, 0,89.
- **Il ne bat pas la perte.** L'inversion de la perte fait mieux sur chaque recette : 0,07, 0,07, 0,39 doublement. Sur les trois recettes réunies, l'erreur de l'estimateur replié dépasse celle de la perte de 0,31 doublement en moyenne [IC 95 % 0,19 ; 0,43]. Il fait mieux que l'estimateur qui ne sait rien (1,00).
- **La survie est au seuil.** Pour chaque recette, la probabilité que la médiane dépasse 0,5 vaut 0,40 (A), 0,43 (B) et 0,38 (C), par rééchantillonnage des groupes de graine. La probabilité que la survie tienne sur les trois recettes à la fois vaut 0,31 (exploratoire, section 5). Le verdict suit la règle préenregistrée, qui porte sur la médiane observée ; un autre tirage de graines l'aurait plus probablement renversé que confirmé.
- **L'estimateur de l'étape 1 ne survit pas hors de sa famille.** La norme brute de K survit sur A (0,33), qui ne change que ρ, et échoue sur B (1,19) et sur C (0,87). Les normes brutes seules font de même. Ce qui portait D à l'étape 1 dépendait de η et du weight decay des gains.
- **Conséquence fixée d'avance** (préenregistrement, section 9). Les poids portent D hors de la famille de l'étape 1, par une statistique de la fonction, sans rien ajouter à la perte. Le papier devient la carte de l'identifiable, avec cette survie comme résultat ; « estimer D par les poids » n'est plus la thèse centrale.

## 2. Partie A : le résultat de l'étape 1 rejoué sur le jeu replié

Analyse seule des modèles existants, faite avant le préenregistrement de l'étape 2 et avant tout entraînement ; postérieure aux résultats de l'étape 1, donc exploratoire. Règles des sections 5.2 et 5.3 de l'étape 1, inchangées (`scripts/grille.py`), appliquées à quatre jeux de statistiques (`preenregistrement-etape-2.md`, section 2). Le rejeu du jeu brut reproduit l'étape 1 : oui.

| | brut | replié | invariant total | variables de jauge |
|---|---|---|---|---|
| Statistiques | 67 | 81 | 44 | 8 |
| Décision de l'étape 1 rejouée | résultat positif | carte de l'identifiable | carte de l'identifiable | carte de l'identifiable |
| Classe « horloge de durée » | 3 | 1 | 1 | 0 |
| Classe « mesure de ρ » | 1 | 1 | 0 | 0 |
| Classe « mesure de la recette » | 5 | 11 | 3 | 0 |
| Classe « mixte » | 57 | 65 | 39 | 8 |
| Classe « insensible » | 1 | 3 | 1 | 0 |
| Horloges de durée | kurtosis en excès, matrice de sortie ; α par KS, MLP 1 ; norme de Frobenius, Q | kurtosis en excès, matrice de sortie (replié) | kurtosis en excès, matrice de sortie (replié) | aucune |
| Plusieurs statistiques : choix au test r025 | norme de Frobenius, K | kurtosis en excès, matrice de sortie (replié) ; α de Hill, MLP 2 (replié) | kurtosis en excès, matrice de sortie (replié) ; α de Hill, MLP 2 (replié) | moyenne du gain de LN final |
| Plusieurs statistiques : choix au test r1 | norme de Frobenius, Q | α par KS, MLP 2 (replié) | α par KS, MLP 2 (replié) | moyenne du gain de LN final |
| Plusieurs statistiques : choix au test r4 | norme de Frobenius, Q ; rang stable, MLP 2 | rang stable, MLP 2 (replié) ; rang stable, matrice de sortie (replié) | rang stable, MLP 2 (replié) ; rang stable, matrice de sortie (replié) | moyenne du gain de LN final |
| Plusieurs statistiques : médiane au test r025 (bornée) | 0,172 | 0,289 | 0,289 | 0,457 |
| Plusieurs statistiques : médiane au test r1 (bornée) | 0,192 | 0,536 | 0,536 | 0,215 |
| Plusieurs statistiques : médiane au test r4 (bornée) | 0,400 | 1,025 | 1,025 | 1,246 |
| Plusieurs statistiques : médiane d'ensemble, bornée / non bornée | 0,229 / 0,229 | 0,729 / 0,729 | 0,729 / 0,729 | 0,483 / 0,483 |
| Plusieurs statistiques : maximum, borné / non borné | 1,000 / 1,643 | 2,000 / 2,356 | 2,000 / 2,356 | 1,628 / 1,628 |
| Plusieurs statistiques : estimations aux bornes | 2 | 5 | 5 | 0 |
| Plusieurs statistiques : survit / bat la perte | oui / oui | non / non | non / non | non / non |
| Plusieurs statistiques : test r4, IC 95 % de la médiane ; P(médiane > 0,5) | [0,18 ; 0,84] ; 0,22 | [0,97 ; 1,50] ; 1,00 | [0,97 ; 1,50] ; 1,00 | [0,75 ; 1,42] ; 1,00 |
| Norme de Frobenius de Q seule : médiane, bornée / non bornée | 0,269 / 0,269 | 1,875 / 2,317 | — / — | — / — |
| Norme de Frobenius de K seule : médiane, bornée / non bornée | 0,350 / 0,350 | 1,927 / 2,227 | — / — | — / — |
| Forme bilinéaire QK, norme de Frobenius seule : médiane | — | 2,000 | 2,000 | — |
| Composé (ρ̂ du plancher, λ̂ lu) : médiane | 1,720 | 1,446 | 0,699 | — |
| Inversion de la perte : médiane | 0,447 | 0,447 | 0,447 | 0,447 |
| Statistiques seules étalonnables / qui survivent | 28 / 0 | 37 / 0 | 17 / 0 | 6 / 0 |

Médianes et maximums en doublements, |log₂(D̂/D)|, à recette non vue (étalonnage sur deux niveaux de ρ, test sur le troisième). « Bornée » : estimation ramenée à [0,5× ; 32×] comme à l'étape 1. L'intervalle est celui de la médiane au test ρ = 4, par rééchantillonnage des 15 groupes de graine.

Ce que montre ce tableau :

- **Dès que les gains sont repliés, plus rien ne survit.** Avec les règles de l'étape 1, le jeu brut donne « RÉSULTAT POSITIF », le jeu replié et le jeu invariant total « CARTE DE L'IDENTIFIABLE ». L'estimateur à plusieurs statistiques du jeu replié a une médiane de 1,025 au test ρ = 4, au-dessus du seuil de 0,5 avec une probabilité de 1,00 par rééchantillonnage des groupes de graine ; il échoue aussi au test ρ = 1 (0,536).
- **Les normes repliées de Q et de K mesurent la recette.** Une fois le gain replié, la norme de Q devient une « mesure de la recette », et son erreur médiane à recette non vue passe de 0,269 à 1,875 doublement. La forme bilinéaire QK, invariante à toutes les symétries exactes, fait de même (2,000).
- **Une seule horloge de durée survit au repli** : kurtosis en excès, matrice de sortie (replié). Elle ne survit pas comme estimateur.
- **Les variables de jauge ne suffisent pas seules** : le meilleur estimateur qu'elles donnent, avec les règles de l'étape 1, a une médiane de 0,483 et ne survit pas (1,246 au test ρ = 4). C'est la combinaison du gain et de la projection, la norme brute, qui portait D.
- **Le maximum de l'étape 1 était un minorant.** Sans borne, l'erreur maximale de l'estimateur brut à plusieurs statistiques vaut 1,643 doublement au lieu de 1,000 ; elle reste sous 2.

### Attaque à coût nul

Reparamétrisations exactes des 45 modèles de la grille, sans aucun ajustement (`scripts/attaque_jauge.py`). Perte sur les 512 premières fenêtres du jeu d'évaluation, comparée fenêtre par fenêtre à la perte enregistrée en fin d'entraînement ; sans attaque, l'écart est nul au bit près.

| Attaque | Écart maximal de la perte moyenne (nats) | Écart maximal par fenêtre (nats) |
|---|---|---|
| repli (γ = 1) | 4,5e-08 | 9,5e-07 |
| γ × 2 | 0 | 0 |
| γ × 0,5 | 0 | 0 |
| flux résiduel × 2 (exploratoire) | 0,0011 | 0,012 |

Déplacement de chaque estimateur de l'étape 1, même étalonnage que la section 5.3 (médiane / maximum de |û(attaqué) − û(original)|, en doublements, non borné) :

| Jeu | Estimateur | repli (γ = 1) | γ × 2 | γ × 0,5 | flux résiduel × 2 (exploratoire) |
|---|---|---|---|---|---|
| brut | plusieurs statistiques (étape 1) | 2,77 / 8,42 | 1,69 / 1,99 | 1,69 / 1,99 | 0 / 0 |
| brut | norme de Frobenius de Q seule | 2,86 / 9,51 | 1,81 / 3,42 | 1,98 / 3,77 | 0 / 0 |
| brut | norme de Frobenius de K seule | 2,95 / 10,8 | 1,95 / 2,81 | 2,36 / 2,84 | 0 / 0 |
| brut | composé | 0 / 1,11 | 0 / 2,15 | 0 / 2,16 | 0,549 / 3,25 |
| brut | inversion de la perte | 2,61e-08 / 1,48e-07 | 0 / 0 | 0 / 0 | 2,2e-05 / 0,00318 |
| replié | plusieurs statistiques (étape 1) | 3,13e-11 / 1,43e-09 | 0 / 0 | 0 / 0 | 0 / 0 |
| replié | norme de Frobenius de Q seule | 1,47e-10 / 8,26e-10 | 0 / 0 | 0 / 0 | 0 / 0 |
| replié | norme de Frobenius de K seule | 3,1e-10 / 2,83e-09 | 0 / 0 | 0 / 0 | 0 / 0 |
| replié | composé | 0 / 2,43e-10 | 0 / 0 | 0 / 0 | 0,385 / 3,52 |
| replié | inversion de la perte | 2,61e-08 / 1,48e-07 | 0 / 0 | 0 / 0 | 2,2e-05 / 0,00318 |
| invariant total | plusieurs statistiques (étape 1) | 3,13e-11 / 1,43e-09 | 0 / 0 | 0 / 0 | 0 / 0 |
| invariant total | composé | 1,56e-10 / 4,66e-09 | 0 / 0 | 0 / 0 | 0,637 / 3,28 |
| invariant total | inversion de la perte | 2,61e-08 / 1,48e-07 | 0 / 0 | 0 / 0 | 2,2e-05 / 0,00318 |

- Le repli des gains et γ × c ne changent la perte que par l'arrondi du calcul en float32 (au plus 9,5e-07 nats par fenêtre) et déplacent l'estimateur brut à plusieurs statistiques de l'étape 1 de 1,69 doublement en médiane (γ × 2) et de 2,77 (repli) : **P4 se vérifie sans aucun ajustement**.
- Les estimateurs repliés ne bougent pas, à l'arrondi près : le plus grand déplacement de l'estimateur replié à plusieurs statistiques sous les attaques exactes vaut 1,4e-09 doublement (repli ; statistiques repliées : écart maximal 6,7e-06 sur l'échelle d'analyse).
- L'estimateur composé bouge sous le rééchelonnage du flux résiduel, même replié : son ρ̂ vient du plancher des embeddings, une norme, que S7 change.
- Le rééchelonnage du flux résiduel (S7) n'est pas exact : il change la perte de 0,012 nats au plus par fenêtre.

## 3. Partie B : ce qui a été entraîné

Trois recettes hors de la famille de l'étape 1, graines nouvelles (préenregistrement, section 4). 35 runs sur 35 prévus ; non faits : aucun. Échelles complètes : A [3, 4, 5], B [3, 4], C [3, 4]. Minimum pour analyser atteint : oui.

| Recette | η_pic | ρ | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|---|
| A | 0,002 | 2,001 | 6,260 ± 0,004 (n = 3) | 5,908 ± 0,001 (n = 3) | 5,494 ± 0,007 (n = 3) | 5,127 ± 0,009 (n = 3) | 4,833 ± 0,008 (n = 3) |
| B | 0,001 | 1 | 6,264 ± 0,001 (n = 2) | 5,914 ± 0,006 (n = 2) | 5,527 ± 0,016 (n = 2) | 5,162 ± 0,004 (n = 2) | 4,884 ± 0,013 (n = 2) |
| C | 0,002 | 1,001 | 6,060 ± 0,014 (n = 2) | 5,719 ± 0,018 (n = 2) | 5,350 ± 0,001 (n = 2) | 5,062 ± 0,007 (n = 2) | 4,828 ± 0,005 (n = 2) |

Perte d'évaluation, moyenne ± écart-type entre graines, en nats par token. Entraînement cumulé : 26,89 h (limite 40 h), 7,44 min par unité, débit moyen 9181 tokens/s. Runs repris après interruption : aucun.

## 4. Chaîne de mesure et santé

| Critère | Cassé | Mesure |
|---|---|---|
| 1. lignes jamais vues contre Π(1 − ηλ) | non | écart médian relatif max 5,7e-06 |
| 2. comptes d'entrée = pas × lot × contexte | non | vérifié sur tous les runs |
| 3. ρ journalisé = ρ cible de la recette | non | écart relatif max 0,0e+00 |
| 4. appariement dans les groupes de graine ; η, λ, wd_gains du plan | non | expositions et normes initiales identiques dans chaque groupe ; paramètres conformes |
| 5. code identique à 7d38e3f, recette C à son empreinte, tests enregistrés | non | empreintes git et enregistrement de tests vérifiés |
| 6. trace de lancement présente | non | 35 lancements tracés |

- Commits des runs : `fe47f6b`. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : aucun.

| Recette | S1 : perte maximale (entropie unigramme 7,488) | S2 : décroissance stricte | S3 : écart-type max / plus petit écart | S4 : pertes finies | Sain |
|---|---|---|---|---|---|
| A | 6,264 | oui | 0,009 / 0,294 | oui | oui |
| B | 6,264 | oui | 0,016 / 0,278 | oui | oui |
| C | 6,070 | oui | 0,018 / 0,234 | oui | oui |

Recettes malsaines : aucune.

## 5. Estimateurs figés sur les recettes nouvelles

Aucun réétalonnage : les estimateurs sont ceux de `configs/estimateurs_etape2.json`, étalonnés sur les 45 modèles de l'étape 1. Statistiques retenues par la procédure à plusieurs statistiques : brut, norme de Frobenius, K ; replié, kurtosis en excès, matrice de sortie (replié) ; α de Hill, MLP 2 (replié) ; invariant total, kurtosis en excès, matrice de sortie (replié) ; α de Hill, MLP 2 (replié).

| Estimateur | A : médiane [IC 95 %] / max | B | C | Écart à la perte [IC 95 %], bat |
|---|---|---|---|---|
| inversion de la perte d'évaluation | 0,075 [0,05 ; 0,10] / 0,14 | 0,074 [0,05 ; 0,11] / 0,13 | 0,390 [0,23 ; 0,44] / 0,51 | — |
| ne sait rien (budget 4×) | 1,000 [1,00 ; 2,00] / 2,00 | 1,000 [0,50 ; 2,00] / 2,00 | 1,000 [0,50 ; 2,00] / 2,00 | — |
| plusieurs statistiques, jeu brut | 0,329 [0,17 ; 0,49] / 0,57 ✓ | 1,194 [1,06 ; 1,41] / 1,51 | 0,865 [0,72 ; 0,88] / 0,91 | +0,489 [+0,379 ; +0,583] non |
| plusieurs statistiques, jeu replié | 0,430 [0,25 ; 0,59] / 1,22 ✓ | 0,486 [0,18 ; 0,84] / 1,05 ✓ | 0,457 [0,15 ; 0,76] / 0,89 ✓ | +0,309 [+0,192 ; +0,425] non |
| plusieurs statistiques, jeu invariant total | 0,430 [0,25 ; 0,59] / 1,22 ✓ | 0,486 [0,18 ; 0,84] / 1,05 ✓ | 0,457 [0,15 ; 0,76] / 0,89 ✓ | +0,309 [+0,192 ; +0,425] non |
| norme de Frobenius, Q (brute) | 0,323 [0,24 ; 0,48] / 0,63 ✓ | 0,986 [0,65 ; 1,47] / 1,59 | 0,815 [0,49 ; 1,11] / 1,17 | +0,469 [+0,357 ; +0,579] non |
| norme de Frobenius, K (brute) | 0,162 [0,07 ; 0,26] / 0,30 ✓ | 1,387 [0,83 ; 1,53] / 1,70 | 0,832 [0,55 ; 1,02] / 1,16 | +0,398 [+0,264 ; +0,527] non |
| norme de Frobenius, Q (replié) | 0,359 [0,20 ; 0,49] / 0,75 ✓ | 0,255 [0,16 ; 0,33] / 0,39 ✓ | 1,585 [1,21 ; 1,79] / 1,92 | +0,477 [+0,389 ; +0,551] non |
| norme de Frobenius, K (replié) | 0,411 [0,32 ; 0,59] / 0,69 ✓ | 0,420 [0,20 ; 0,57] / 0,59 ✓ | 1,486 [1,23 ; 1,76] / 1,90 | +0,516 [+0,427 ; +0,592] non |
| *secondaires* | | | | |
| kurtosis en excès, matrice de sortie | 0,238 [0,14 ; 0,88] / 7,99 | 0,483 [0,30 ; 0,73] / 1,97 | 1,032 [0,54 ; 3,36] / 7,80 | +1,052 [+0,412 ; +1,841] non |
| kurtosis en excès, matrice de sortie (replié) | non étal. | non étal. | non étal. | — |

Erreur |log₂(D̂/D)| non bornée par recette : médiane [IC 95 % par rééchantillonnage des groupes de graine] / maximum ; ✓ : survit sur la recette (médiane ≤ 0,5, maximum < 2). Dernière colonne : différence moyenne d'erreur absolue avec l'inversion de la perte sur les recettes saines réunies, et verdict « bat la perte ».

| Estimateur | Famille | A | B | C | Bat la perte |
|---|---|---|---|---|---|
| plusieurs statistiques, jeu brut | brute | survit | échoue | échoue | non |
| plusieurs statistiques, jeu replié | repliée | survit | survit | survit | non |
| plusieurs statistiques, jeu invariant total | repliée | survit | survit | survit | non |
| norme de Frobenius, Q (brute) | brute | survit | échoue | échoue | non |
| norme de Frobenius, K (brute) | brute | survit | échoue | échoue | non |
| norme de Frobenius, Q (replié) | repliée | survit | survit | échoue | non |
| norme de Frobenius, K (replié) | repliée | survit | survit | échoue | non |

Erreurs bornées à [0,5× ; 32×], pour comparaison avec l'étape 1 :

| Estimateur | A : médiane bornée / max borné / aux bornes | B : médiane bornée / max borné / aux bornes | C : médiane bornée / max borné / aux bornes |
|---|---|---|---|
| inversion de la perte d'évaluation | 0,075 / 0,139 / 0 | 0,074 / 0,129 / 0 | 0,390 / 0,510 / 0 |
| plusieurs statistiques, jeu brut | 0,329 / 0,568 / 0 | 1,194 / 1,514 / 2 | 0,865 / 0,914 / 0 |
| plusieurs statistiques, jeu replié | 0,430 / 1,222 / 0 | 0,486 / 1,055 / 0 | 0,457 / 0,889 / 0 |
| plusieurs statistiques, jeu invariant total | 0,430 / 1,222 / 0 | 0,486 / 1,055 / 0 | 0,457 / 0,889 / 0 |
| norme de Frobenius, Q (brute) | 0,323 / 0,631 / 0 | 0,986 / 1,595 / 0 | 0,815 / 1,168 / 0 |
| norme de Frobenius, K (brute) | 0,162 / 0,300 / 0 | 1,387 / 1,695 / 0 | 0,832 / 1,162 / 0 |
| norme de Frobenius, Q (replié) | 0,359 / 0,750 / 0 | 0,255 / 0,388 / 0 | 1,585 / 1,922 / 2 |
| norme de Frobenius, K (replié) | 0,411 / 0,689 / 0 | 0,420 / 0,592 / 0 | 1,486 / 1,905 / 2 |
| kurtosis en excès, matrice de sortie | 0,238 / 2,000 / 3 | 0,483 / 1,968 / 0 | 0,948 / 2,000 / 3 |
| kurtosis en excès, matrice de sortie (replié) | — | — | — |

Erreur signée moyenne log₂(D̂/D) par recette et par budget :

| Estimateur | Recette | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| inversion de la perte d'évaluation | A | -0,07 | -0,10 | +0,00 | +0,07 | +0,12 |
| inversion de la perte d'évaluation | B | -0,07 | -0,12 | -0,09 | -0,04 | -0,06 |
| inversion de la perte d'évaluation | C | +0,48 | +0,40 | +0,42 | +0,30 | +0,14 |
| plusieurs statistiques, jeu brut | A | +0,31 | +0,52 | +0,16 | -0,09 | -0,48 |
| plusieurs statistiques, jeu brut | B | -1,13 | -0,96 | -1,19 | -1,36 | -1,50 |
| plusieurs statistiques, jeu brut | C | -0,89 | -0,88 | -0,87 | -0,76 | -0,60 |
| plusieurs statistiques, jeu replié | A | +0,61 | -0,27 | -0,25 | +0,87 | -0,28 |
| plusieurs statistiques, jeu replié | B | +1,05 | -0,17 | -0,67 | -0,31 | -0,27 |
| plusieurs statistiques, jeu replié | C | +0,64 | +0,02 | +0,46 | +0,57 | +0,32 |
| plusieurs statistiques, jeu invariant total | A | +0,61 | -0,27 | -0,25 | +0,87 | -0,28 |
| plusieurs statistiques, jeu invariant total | B | +1,05 | -0,17 | -0,67 | -0,31 | -0,27 |
| plusieurs statistiques, jeu invariant total | C | +0,64 | +0,02 | +0,46 | +0,57 | +0,32 |
| norme de Frobenius, Q (brute) | A | +0,30 | +0,45 | +0,56 | +0,19 | -0,19 |
| norme de Frobenius, Q (brute) | B | -0,67 | -0,62 | -0,99 | -1,41 | -1,58 |
| norme de Frobenius, Q (brute) | C | -0,48 | -0,82 | -1,11 | -1,14 | -0,47 |
| norme de Frobenius, K (brute) | A | +0,27 | +0,20 | +0,05 | +0,02 | -0,23 |
| norme de Frobenius, K (brute) | B | -0,73 | -0,92 | -1,39 | -1,63 | -1,51 |
| norme de Frobenius, K (brute) | C | -0,56 | -0,86 | -1,16 | -0,85 | -0,38 |
| norme de Frobenius, Q (replié) | A | -0,19 | -0,22 | -0,37 | -0,71 | -0,47 |
| norme de Frobenius, Q (replié) | B | +0,36 | +0,19 | -0,12 | -0,25 | -0,31 |
| norme de Frobenius, Q (replié) | C | +1,88 | +1,74 | +1,59 | +1,27 | +1,08 |
| norme de Frobenius, K (replié) | A | -0,24 | -0,32 | -0,60 | -0,48 | -0,48 |
| norme de Frobenius, K (replié) | B | +0,32 | -0,07 | -0,42 | -0,57 | -0,56 |
| norme de Frobenius, K (replié) | C | +1,89 | +1,66 | +1,49 | +1,32 | +1,13 |

Ce que montrent ces tableaux :

- **Normes brutes : elles suivent η.** Sur B, qui divise η par deux à (D, λ) égaux, l'estimateur brut sous-estime D de -1,13 doublement à 1× et de -1,50 à 16×. Les normes brutes de Q et de K baissent nettement de A à B (section 6, A contre B), alors que la perte change peu. Sur C, il sous-estime aussi (-0,89 à 1×). Hors de la famille « λ seul varie », la norme brute lit une combinaison de η, λ et D, ainsi que le traitement des gains.
- **Normes repliées : elles suivent le weight decay des gains.** Elles survivent sur A et sur B et échouent sur C, où elles surestiment D de +1,88 doublement à 1× et de +1,08 à 16× (norme de Q). Sans weight decay, les gains grandissent (section 6, C contre ρ = 1), donc la norme repliée aussi. Elle est invariante aux symétries, mais la recette change la fonction apprise : c'est une mesure de la recette, comme dans la partie A.
- **L'estimateur replié à plusieurs statistiques : du bruit sur A et B, un biais sur C.** Sur A et B, ses erreurs signées changent de signe d'un budget à l'autre (A : +0,61 à 1×, +0,87 à 8×, -0,28 à 16×). Sur C, elles sont positives à tous les budgets, de +0,02 (2×) à +0,64 (1×) : sans weight decay des gains, il surestime D. Son erreur médiane reste juste sous le seuil de 0,5 sur chaque recette (section 1). La kurtosis repliée de la matrice de sortie, seule, n'est pas étalonnable : ses moyennes par budget ne sont pas monotones. Elle ne porte D qu'en combinaison avec l'α de Hill.
- **L'inversion de la perte reste meilleure, même sur C, où elle se dégrade.** C a une perte plus basse à D égal, donc la perte surestime D (+0,48 doublement à 1×). Son erreur médiane sur C reste sous celle de tous les estimateurs par les poids.
- **L'invariance tient.** Sous l'attaque de la partie A, les estimateurs repliés figés ne bougent qu'à l'arrondi près (3,6e-09 doublement au plus). L'estimateur brut bouge de 1,88 doublement sous γ × 2.

Probabilité de survie par rééchantillonnage des groupes de graine (budget, échelle), tirés ensemble pour les trois recettes, qui les partagent. Exploratoire, ajoutée après lecture des résultats (`deviations.md`, E27) ; la décision n'en dépend pas.

| Estimateur | P(survit sur A) | P(survit sur B) | P(survit sur C) | P(survit sur les trois) |
|---|---|---|---|---|
| plusieurs statistiques, jeu brut | 1,00 | 0,00 | 0,00 | 0,00 |
| plusieurs statistiques, jeu replié | 0,60 | 0,53 | 0,56 | 0,31 |
| norme de Frobenius, Q (brute) | 1,00 | 0,00 | 0,02 | 0,00 |
| norme de Frobenius, K (brute) | 1,00 | 0,00 | 0,02 | 0,00 |
| norme de Frobenius, Q (replié) | 0,97 | 1,00 | 0,00 | 0,00 |
| norme de Frobenius, K (replié) | 0,91 | 0,78 | 0,00 | 0,00 |

## 6. Analyses secondaires (hors décision)

**A contre B** (même groupe de graine, mêmes (D, λ), η divisé par deux) : différences appariées moyennes des statistiques des estimateurs figés, sur l'échelle d'analyse.

| Statistique | Jeu | B − A à 1× | B − A à 2× | B − A à 4× | B − A à 8× | B − A à 16× |
|---|---|---|---|---|---|---|
| norme de Frobenius, K | brut | -0,520 | -0,548 | -0,506 | -0,466 | -0,384 |
| norme de Frobenius, Q | brut | -0,525 | -0,530 | -0,545 | -0,465 | -0,369 |
| kurtosis en excès, matrice de sortie | brut | -0,188 | -1,219 | -5,687 | -35,264 | -18,061 |
| α de Hill, MLP 2 (replié) | invariant total | +0,211 | +0,101 | +0,047 | -0,044 | -0,062 |
| kurtosis en excès, matrice de sortie (replié) | invariant total | -0,154 | -1,268 | -5,001 | -14,801 | +0,789 |
| norme de Frobenius, K (replié) | replié | +0,465 | +0,183 | +0,109 | -0,013 | -0,038 |
| α de Hill, MLP 2 (replié) | replié | +0,211 | +0,101 | +0,047 | -0,044 | -0,062 |
| norme de Frobenius, Q (replié) | replié | +0,459 | +0,263 | +0,141 | +0,125 | +0,039 |
| kurtosis en excès, matrice de sortie (replié) | replié | -0,154 | -1,268 | -5,001 | -14,801 | +0,789 |
| perte d'évaluation | — | +0,001 | +0,006 | +0,036 | +0,038 | +0,049 |

**C contre le niveau ρ = 1 de l'étape 1** (mêmes λ, gains sans weight decay dans C, graines différentes) : moyennes par budget, valeurs naturelles.

| Statistique | Recette | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| norme du gain de LN1 (÷√d) | ρ = 1, étape 1 | 0,3325 | 0,3282 | 0,3193 | 0,2975 | 0,2961 |
| norme du gain de LN1 (÷√d) | C | 0,8785 | 0,8126 | 0,7174 | 0,5828 | 0,493 |
| norme du gain de LN final (÷√d) | ρ = 1, étape 1 | 0,685 | 0,8718 | 1,174 | 1,621 | 2,285 |
| norme du gain de LN final (÷√d) | C | 1,19 | 1,319 | 1,605 | 2,043 | 2,787 |
| norme de la ligne moyenne de la matrice de sortie (S6) | ρ = 1, étape 1 | 1,058 | 1,674 | 2,727 | 4,503 | 7,069 |
| norme de la ligne moyenne de la matrice de sortie (S6) | C | 1,517 | 2,153 | 3,105 | 4,933 | 8,007 |
| norme de Frobenius, Q (brute) | ρ = 1, étape 1 | 5,861 | 9,568 | 13,7 | 18,48 | 25,9 |
| norme de Frobenius, Q (brute) | C | 4,32 | 6,199 | 9,099 | 13,68 | 21,52 |
| norme de Frobenius, Q (replié) | ρ = 1, étape 1 | 1,962 | 3,183 | 4,477 | 5,799 | 7,846 |
| norme de Frobenius, Q (replié) | C | 3,809 | 5,033 | 6,481 | 7,983 | 10,24 |

**Estimateurs figés sous l'attaque de la partie A** (grille de l'étape 1, médiane / maximum de |Δû| en doublements) :

| Estimateur figé | Repli (γ = 1) | γ × 2 | γ × 0,5 | Flux résiduel × 2 (exploratoire) |
|---|---|---|---|---|
| plusieurs statistiques, jeu brut | 2,86 / 10,1 | 1,88 / 1,88 | 1,88 / 1,88 | 0 / 0 |
| plusieurs statistiques, jeu replié | 2,19e-10 / 3,55e-09 | 0 / 0 | 0 / 0 | 0 / 0 |
| plusieurs statistiques, jeu invariant total | 2,19e-10 / 3,55e-09 | 0 / 0 | 0 / 0 | 0 / 0 |
| norme de Frobenius, Q (brute) | 2,89 / 6,86 | 1,5 / 2,62 | 2,59 / 2,64 | 0 / 0 |
| norme de Frobenius, K (brute) | 2,89 / 6,99 | 1,73 / 2,38 | 2,3 / 2,39 | 0 / 0 |
| norme de Frobenius, Q (replié) | 1,19e-10 / 8,29e-10 | 0 / 0 | 0 / 0 | 0 / 0 |
| norme de Frobenius, K (replié) | 3,13e-10 / 2,81e-09 | 0 / 0 | 0 / 0 | 0 / 0 |
| kurtosis en excès, matrice de sortie | 0,18 / 3,83 | 0 / 0 | 0 / 0 | 0 / 0 |

## 7. Limites

- **Survie au seuil.** Le verdict « P1 réfutée » tient à une médiane observée sous 0,5 sur chaque recette. Par rééchantillonnage, il ne tient sur les trois recettes à la fois qu'avec une probabilité de 0,31 (section 5). C'est un résultat faible, à confirmer avec plus de graines avant d'en faire un résultat de papier.
- **Interpolation en ρ.** Les recettes nouvelles ont ρ = 2 (A) ou ρ = 1 (B, C), à l'intérieur de l'intervalle d'étalonnage [0,25 ; 4]. Avec les règles de l'étape 1, le même jeu replié échouait en extrapolation (médiane 1,03 au test ρ = 4, partie A). La survie hors de [0,25 ; 4] n'est pas testée.
- **Ce qui n'a pas varié.** Une seule architecture et une seule taille (embeddings non liés), un seul jeu de données, une seule courbe de taux (cosinus jusqu'à zéro), AdamW. η ne varie que d'un facteur 2, et un seul autre choix de weight decay a été testé, celui des gains.
- **Peu de graines.** Trois groupes de graine pour A, deux pour B et C (10 modèles chacune). Les intervalles de la section 5 sont larges ; celui de la médiane sur B va de 0,18 à 0,84.
- **Même référence pour tous les estimateurs.** Les estimateurs par les poids et l'inversion de la perte sont étalonnés sur la même grille, même architecture et mêmes données. La comparaison ne dit rien du cas où la perte d'évaluation ne serait pas mesurable.
- **Partie A exploratoire.** Le jeu replié et ses conclusions ont été définis après les résultats de l'étape 1 ; seule la partie B est préenregistrée.
- **Revérification** (`verifications/revue-etape-2.md`, faite après les résultats : constats exploratoires ; ajout du 20 novembre 2026, `deviations.md`, E28). Elle reproduit les chiffres de ce rapport avec un code séparé. R1 : la survie tient à la paire retenue d'avance. Des quatre secondes statistiques suivantes du critère de sélection, ajustées chacune avec la kurtosis de sortie, 4 échouent sur au moins une recette (α par KS, MLP 1 (replié), échoue sur A, C ; α par KS, proj. attention (replié), échoue sur B, C ; kurtosis en excès, K (replié), échoue sur A, B, C ; kurtosis en excès, forme bilinéaire VO par tête, échoue sur A, B, C). R3 : P3 n'était pas testée. Les erreurs signées des poids et de la perte sont décorrélées (r = 0,02 sur A, -0,07 sur B, 0,05 sur C), mais la moyenne simple des deux estimations fait moins bien que la perte seule (erreur médiane 0,20 contre 0,07 sur A, 0,26 contre 0,07 sur B, 0,43 contre 0,39 sur C). Décision prise ensuite : aucune graine de plus n'est entraînée pour confirmer cette survie, présentée dans le papier comme un résultat faible (thèse, section 7 ; `deviations.md`, E29).

## 8. Écarts au préenregistrement

Détail dans `deviations.md`.

- **Avant l'entraînement** : E20 à E26 (ordre des étapes, corrections des rapports des étapes 0 et 1 et de la thèse, P1 réécrite, choix de la partie A, outillage).
- **Pendant l'entraînement** : aucun. 35 runs sur 35, sans interruption ni reprise, tous lancés depuis le commit `fe47f6b`, sans fichier suivi modifié. Durée cumulée de 26,9 h, sous le garde-fou de 40 h. Le débit par run a varié de 7757 à 9756 tokens/s, plus bas pendant la journée du 19 novembre ; macOS n'a enregistré aucun bridage thermique, et la cause n'a pas été vérifiée.
- **Après les résultats (E27).** Le script d'analyse a été exécuté tel que commité avant l'entraînement ; il a donné l'issue et tous les tableaux. Ont été ajoutés ensuite : les textes d'interprétation (prévus, à écrire après les résultats), la probabilité de survie conjointe de la section 5 (exploratoire), le débit minimal et maximal par run, et la lecture des clés entières (budgets) dans le gabarit ; aucune valeur de la décision n'a changé. Dans la thèse, le verdict de P1 et l'issue de l'étape 2 ont été reportés, et les renvois à la section des issues du préenregistrement corrigés (section 9, et non 6).

## 9. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs           # poids -> statistiques brutes (poids finaux nécessaires)
uv run python scripts/extraire_stats_replie.py --racine runs    # poids -> jeu replié
uv run python scripts/attaque_jauge.py                          # partie A.3 (MPS)
uv run python scripts/analyser_etape2_a.py                      # partie A
uv run python scripts/analyser_etape2.py                        # partie B et ce rapport
```
