# Étape 1 — rapport

Analyse du 2026-11-18. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape1.py` à partir des fichiers bruts de `runs/` ; le texte est dans `rapports/etape-1.gabarit.md`. Tableaux complets : [etape-1-tableaux.md](etape-1-tableaux.md). Valeurs nommées : `etape-1-valeurs.json`. Règles appliquées : `preenregistrement-etape-1.md`.

## 1. Décision

**RÉSULTAT POSITIF.** P1 (version réécrite) : non réfutée par le critère préenregistré.

*Corrigé le 18 novembre 2026 après la revérification de l'étape 1 ([verifications/revue-etape-1.md](../verifications/revue-etape-1.md), `deviations.md`, E21) : deux phrases de la liste ci-dessous et une limite (section 8). Les chiffres et la décision sont inchangés. La revue a reproduit tous les chiffres de ce rapport avec un code indépendant ; ses constats sont postérieurs aux résultats, donc exploratoires, et l'étape 2 les rejoue sous préenregistrement.*

Règle : préenregistrement, section 6. Un estimateur qui n'utilise que les poids « survit » s'il estime D à recette non vue (étalonné sur deux niveaux de ρ, testé sur le troisième) avec une erreur médiane d'au plus 0,5 doublement dans chacune des trois rotations et une erreur maximale inférieure à 2.

- Estimateurs qui survivent : 1 (plusieurs statistiques (préenregistré)), dont statistiques seules : 0. Parmi les survivants, nombre qui battent l'inversion de la perte : 1 ; qui la complètent : 0.
- Inversion de la perte, même protocole : erreur médiane 0,447 doublement, maximale 1,180. Estimateur qui ne sait rien : 1,000 et 2,000.
- Estimateur à plusieurs statistiques : médiane 0,229, maximum 1,000, survit : oui.
- Estimateur composé (ρ̂ lu sur le plancher, λ̂ lu sur une statistique) : médiane 1,720, maximum 3,127, survit : non.
- Classement des 67 statistiques : 3 horloges de durée, 1 mesures de ρ, 5 mesures de la recette (λ), 57 mixtes, 1 insensibles.
- Chaîne de mesure cassée : non. Tous les niveaux sains : oui.

« Résultat positif » est l'étiquette de la règle préenregistrée. Ce qu'elle recouvre ici, et ce qu'elle ne recouvre pas :

- **Un seul estimateur survit, et il repose sur des normes.** C'est l'estimateur à plusieurs statistiques. Dans deux rotations sur trois il ne retient qu'une statistique, la norme de Frobenius d'une matrice d'attention (Q ou K ; section 6). Aucune statistique seule ne survit.
- **La marge est faible quand le niveau ρ = 4 est absent de l'étalonnage** : médiane 0,400 pour un seuil de 0,5 (contre 0,172 et 0,192 dans les deux autres rotations).
- **Le maximum est un minorant.** Les estimations sont bornées à [0,5× ; 32×] (préenregistrement, 5.3). 2 estimations sur 45 de cet estimateur sont à une borne (3 pour la perte) : leur erreur réelle est au moins celle affichée. Le critère sur les médianes n'en dépend pas.
- **La perte battue est l'inversion de la perte à recette non vue, pour une seule taille de modèle.** Elle est biaisée par la recette (section 6, erreurs signées). La barre complète de P3, perte(N, D), n'est pas testée.
- **L'estimateur motivé par la théorie échoue.** Le composé (ρ̂ du plancher divisé par λ̂) ne survit dans aucune variante : la lecture de λ ne se transporte pas à un niveau non vu.
- **P1 est non réfutée par le critère préenregistré, et ce qui porte D est une jauge.** La règle demande qu'une norme classée « horloge de durée » survive seule. La norme de Frobenius brute de W_Q est classée horloge de durée (dominante, R²_D = 0,907) et ne survit pas seule ; c'est pourtant elle, ou celle de W_K, que retient l'estimateur qui survit. Sa version repliée, ‖W_Q·diag(γ)‖, où γ est le gain de la LayerNorm qui alimente Q, K et V, est classée « mesure de la recette (dominante) » (R²_λ = 0,977) et donne à recette non vue une erreur médiane de 1,875 doublement (revue, B3). Or (γ, W_Q, W_K, W_V) → (cγ, W_Q/c, W_K/c, W_V/c) ne change pas la fonction du réseau : l'information sur D est dans la répartition d'échelle entre le gain et la projection, que fixe l'optimiseur, pas dans ce que calcule le réseau.
- **« Recette non vue » veut dire ici : une combinaison (D, λ) non vue, pas un λ non vu.** Les valeurs de λ du niveau de test (arrondies en log₂) figurent à l'étalonnage, à d'autres budgets : 3 sur 5 au test ρ = 0,25, 5 sur 5 au test ρ = 1, 3 sur 5 au test ρ = 4 (revue, B2). Tout le reste est commun à l'étalonnage et au test (section 8).

## 2. Ce qui a été entraîné

Grille de 5 budgets × 3 niveaux de ρ, à η_pic = 0,002 ; λ est fixé par la cellule, de 0,01565 à 3,993. Échelles complètes analysées : 3, soit 45 modèles en 15 groupes de graine. 36 modèles ont été entraînés à cette étape ; 9 viennent de l'étape 0 (diagonale λ = 0,25), sans réentraînement.

| Niveau | ρ | | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|---|
| r025 | 0,2505 | λ | 0,25 | 0,1251 | 0,06259 | 0,0313 | 0,01565 |
| | | perte | 6,045 ± 0,006 | 5,699 ± 0,032 | 5,370 ± 0,007 | 5,087 ± 0,005 | 4,858 ± 0,013 |
| r1 | 1,0005 | λ | 0,9985 | 0,4998 | 0,25 | 0,125 | 0,06252 |
| | | perte | 6,126 ± 0,003 | 5,770 ± 0,003 | 5,406 ± 0,022 | 5,077 ± 0,008 | 4,830 ± 0,014 |
| r4 | 4,0005 | λ | 3,993 | 1,998 | 0,9996 | 0,4999 | 0,25 |
| | | perte | 6,539 ± 0,005 | 6,144 ± 0,007 | 5,708 ± 0,008 | 5,277 ± 0,004 | 4,912 ± 0,009 |

Perte : moyenne ± écart-type entre graines, en nats par token.

Entraînement cumulé de l'étape : 28,36 h (limite 40 h), débit moyen 8665 tokens/s. Runs repris après interruption : r025_b02_g0.

![Perte d'évaluation](figures/etape-1-perte.png)

## 3. Chaîne de mesure et santé des niveaux

| Critère | Cassé | Mesure |
|---|---|---|
| 1. lignes jamais vues contre Π(1 − ηλ) | non | écart médian relatif max 5,7e-06 |
| 2. comptes d'entrée = pas × lot × contexte | non | vérifié sur tous les runs |
| 3. ρ journalisé = ρ cible du niveau | non | écart relatif max 0,0e+00 |
| 4. appariement : mêmes expositions et même initialisation que le modèle de l'étape 0 | non | comptes d'exposition et normes initiales identiques |
| 5. code d'entraînement identique à 7d38e3f, testé, versions identiques | non | empreintes git de src, de la recette et des dépendances ; enregistrement de tests réussi |
| 6. trace de lancement présente | non | 37 lancements tracés |

- **Code.** Les runs ont été lancés aux commits `7a35381`, `7bde2e5`, `e5e7ffe`, `338bfdd`, `d69dde2`, `f80e47c`, `f586655`, `9f934ba`, `7c06969`, `cd6898f`, `bab332e`. L'empreinte git de `src/`, de la recette et de `uv.lock` y est celle du commit `7d38e3f` de l'étape 0.
- **Tests.** 1 passage(s) de la suite enregistré(s) pour ce code avant les entraînements : « 27 passed in 26.58s », au commit `37d4366`, le 2026-11-15 13:18:52. La suite ne modifie aucun fichier suivi : oui.
- **Arbre git au lancement.** 37 lancements tracés. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : 0 (aucun).

Santé des niveaux (préenregistrement, section 3), sur les échelles complètes :

| Niveau | ρ | S1 : perte maximale (entropie unigramme 7,488) | S2 : décroissance stricte | S3 : écart-type max / plus petit écart | S4 : pertes finies | Sain |
|---|---|---|---|---|---|---|
| r025 | 0,2505 | 6,051 | oui | 0,032 / 0,229 | oui | oui |
| r1 | 1,0005 | 6,129 | oui | 0,022 / 0,246 | oui | oui |
| r4 | 4,0005 | 6,544 | oui | 0,009 / 0,365 | oui | oui |

## 4. Effet de D à ρ fixe

Avec les seuils de l'étape 0 (monotone, d′ ≥ 3 sur les quatre paires de budgets adjacents), le nombre de statistiques qui séparent les budgets est de 29 au niveau ρ = 0,25, 27 au niveau ρ = 1 et 24 au niveau ρ = 4, sur 67. 16 séparent dans les trois niveaux ; 30 dans aucun.

Ce comptage ne dit pas ce que ces statistiques lisent : dans un niveau, λ varie comme 1/D. C'est l'objet de la section 5.

À budget égal, les différences appariées entre niveaux voisins dépassent trois écarts-types à chacun des cinq budgets pour 25 statistiques (ρ = 0,25 contre 1) et 33 (ρ = 1 contre 4) ; 24 pour les deux paires.

## 5. Ce que lisent les statistiques

Cinq modèles sont ajustés à chaque statistique : constante, fonction de D seul, de ρ seul, de λ seul, et quadratique des deux variables. Chaque modèle de la grille est prédit sans sa cellule ni son groupe de graine. E est l'erreur de prédiction en écarts-types entre graines (1 = bruit de graine) ; R² est la part expliquée au-delà de ce bruit. Une statistique est classée sur une variable si R² ≥ 0,9, « pure » si de plus E ≤ 2.

| Classe | Statistiques | dont pures | dont normes |
|---|---|---|---|
| Horloge de durée | 3 | 2 | 1 |
| Mesure de ρ | 1 | 0 | 0 |
| Mesure de la recette | 5 | 0 | 5 |
| Mixte | 57 | — | 12 |
| Insensible | 1 | — | 0 |

Statistiques exclues (valeur non finie pour au moins un modèle) : aucune.

| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Hors grille : E D | E ρ | E λ | E deux var. | Confirmé hors grille |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kurtosis en excès, matrice de sortie | horloge de durée (pure) | 2,84 | 1,2 | 3,12 | 3,09 | 1,22 | 0,939 | -0,232 | -0,208 | 0,932 | 0,915 | 2,9 | 2,6 | 1,35 | oui |
| α par KS, MLP 1 | horloge de durée (pure) | 4,01 | 1,57 | 4,37 | 4,84 | 1,98 | 0,903 | -0,199 | -0,485 | 0,808 | 0,656 | 3,31 | 2,75 | 1,69 | oui |
| norme de Frobenius, Q | horloge de durée (dominante) | 9,13 | 2,94 | 10,2 | 11 | 4,22 | 0,907 | -0,243 | -0,463 | 0,796 | 0,78 | 6,25 | 5,78 | 0,764 | oui |
| ρ̂ lu sur le plancher (poids seuls) | mesure de ρ (dominante) | 439 | 627 | 3,73 | 507 | 3,17 | -1,041 | 1,000 | -0,336 | 1,000 | 238 | 91,1 | 239 | 42 | oui |
| norme de Frobenius, positions | mesure de la recette (dominante) | 14,5 | 16 | 10,4 | 4,27 | 2,66 | -0,223 | 0,488 | 0,917 | 0,971 | 6,93 | 6,92 | 2,72 | 2,72 | oui |
| norme spectrale, positions | mesure de la recette (dominante) | 20,3 | 21,4 | 15,3 | 6,37 | 3,74 | -0,120 | 0,430 | 0,903 | 0,968 | 10,7 | 7,69 | 6,42 | 2,9 | oui |
| norme spectrale, MLP 1 | mesure de la recette (dominante) | 33 | 30,2 | 29,2 | 9,44 | 5,99 | 0,162 | 0,218 | 0,919 | 0,968 | 12,7 | 19,4 | 7,15 | 1,56 | oui |
| norme de Frobenius, MLP 2 | mesure de la recette (dominante) | 75,5 | 76,2 | 59,7 | 23,3 | 6,77 | -0,020 | 0,374 | 0,905 | 0,992 | 33,9 | 38,6 | 9,49 | 1,83 | oui |
| norme spectrale, embeddings d'entrée | mixte | 44 | 56,7 | 21,5 | 25,1 | 2,19 | -0,659 | 0,762 | 0,675 | 0,998 | 23,2 | 12,1 | 14,7 | 1,72 | — |
| norme spectrale, MLP 2 | mixte | 28,8 | 33,1 | 19,1 | 9,35 | 2,12 | -0,318 | 0,560 | 0,896 | 0,996 | 13,7 | 11,6 | 3,94 | 0,885 | — |
| front de maturation (log₁₀ de la fréquence de référence) | mixte | 35,5 | 39,5 | 24,8 | 56,3 | 3,18 | -0,236 | 0,511 | -1,516 | 0,993 | 14,9 | 12,8 | 26,8 | 3,96 | — |
| log₂ de D̂ par comptage du plancher | mixte | 38,1 | 26 | 37,3 | 58,1 | 3,56 | 0,535 | 0,044 | -1,324 | 0,992 | 13,4 | 25,3 | 34,4 | 2,93 | — |
| *perte d'évaluation (repère)* | mixte | 46,5 | 18,6 | 50,1 | 40,2 | 3,69 | 0,840 | -0,160 | 0,253 | 0,994 | 8 | 33,6 | 24,9 | 3,15 | — |

Tableau complet : [etape-1-tableaux.md](etape-1-tableaux.md). Carte des R² : [figures/etape-1-lectures.png](figures/etape-1-lectures.png).

**Horloge de durée** — exemple : kurtosis en excès, matrice de sortie.

![kurtosis en excès, matrice de sortie](figures/etape-1-vues-sortie_kurtosis.png)

**Mesure de ρ** — exemple : ρ̂ lu sur le plancher (poids seuls).

![ρ̂ lu sur le plancher (poids seuls)](figures/etape-1-vues-emb_rho_poids.png)

**Mesure de la recette** — exemple : norme de Frobenius, positions.

![norme de Frobenius, positions](figures/etape-1-vues-pos_frobenius.png)

**Mixte** — exemple : norme spectrale, embeddings d'entrée.

![norme spectrale, embeddings d'entrée](figures/etape-1-vues-emb_spectrale.png)

**Hors grille.** Les modèles de l'étape 0 aux budgets 2× et 8× (λ = 0,25) ne sont pas dans la grille. Sur les 9 statistiques classées sur une variable, 9 sont confirmées : le modèle retenu y a la plus petite erreur des trois. Ces points sont à des niveaux de D et de λ de la grille, pas de ρ : le test est plus dur pour le modèle « ρ seul », qui doit interpoler.

**Horloges « pures ».** Les deux statistiques classées horloges pures ont aussi la plus faible erreur du modèle constant parmi les statistiques classées (colonne « E constante ») : leur variation sur toute la grille ne dépasse que de peu leur bruit de graine. Elles suivent D sans le mesurer finement ; aucune ne survit comme estimateur (section 6).

**Statistiques mixtes.** 27 des 57 sont décrites à R² ≥ 0,9 par le modèle quadratique à deux variables ; 4 le sont au bruit de graine près.

## 6. Estimer D à recette non vue

Étalonnage sur deux niveaux de ρ, test sur le troisième, trois rotations. Erreur : |log₂(D̂/D)|, en doublements. L'écart à la perte est la différence d'erreur absolue moyenne (négatif : mieux que la perte), avec un intervalle à 95 % par rééchantillonnage des 15 groupes de graine.

| Estimateur | Médiane, test r025 | Médiane, test r1 | Médiane, test r4 | Médiane, ensemble | Maximum | Aux bornes | Survit | Écart à la perte, moyenne [IC 95 %] | Bat la perte | Médiane combinée à la perte | Complète la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| inversion de la perte d'évaluation | 0,505 | 0,382 | 0,931 | 0,447 | 1,180 | 3 | — | — | — | — | — |
| ne sait rien (budget médian) | 1,000 | 1,000 | 1,000 | 1,000 | 2,000 | 0 | — | +0,666 [+0,243 ; +1,092] | non | 0,696 | non |
| plusieurs statistiques (préenregistré) | 0,172 | 0,192 | 0,400 | 0,229 | 1,000 | 2 | oui | -0,232 [-0,357 ; -0,084] | oui | 0,300 | non |
| composé, ρ̂ poids seuls | 2,000 | 0,677 | 2,148 | 1,720 | 3,127 | 9 | non | +1,026 [+0,758 ; +1,297] | non | 0,860 | non |
| norme de Frobenius, Q | 0,389 | 0,116 | 0,727 | 0,269 | 1,000 | 4 | non | -0,151 [-0,334 ; +0,061] | non | 0,266 | oui |
| norme de Frobenius, K | 0,313 | 0,237 | 0,797 | 0,350 | 1,015 | 2 | non | -0,103 [-0,272 ; +0,098] | non | 0,274 | oui |
| rang stable, embeddings d'entrée | 0,475 | 0,215 | 1,000 | 0,466 | 2,000 | 9 | non | +0,091 [-0,071 ; +0,248] | non | 0,331 | non |
| rang stable, proj. attention | 0,559 | 0,380 | 1,000 | 0,534 | 2,000 | 6 | non | +0,204 [+0,130 ; +0,283] | non | 0,479 | non |
| rang stable, V | 0,665 | 0,258 | 1,000 | 0,636 | 2,145 | 6 | non | +0,279 [+0,214 ; +0,346] | non | 0,458 | non |
| α par KS, positions | 1,000 | 0,473 | 0,721 | 0,721 | 2,014 | 4 | non | +0,252 [+0,139 ; +0,362] | non | 0,403 | non |
| rang stable, MLP 2 | 0,881 | 0,718 | 1,238 | 0,926 | 2,000 | 6 | non | +0,441 [+0,396 ; +0,497] | non | 0,673 | non |
| α de Hill, Q | 1,329 | 0,114 | 1,607 | 0,999 | 3,000 | 9 | non | +0,573 [+0,310 ; +0,828] | non | 0,253 | non |

Les huit dernières lignes sont les statistiques seules les plus précises parmi les 28 étalonnables dans les trois rotations ; 8 statistiques font mieux en médiane que l'estimateur qui ne sait rien. Toutes les statistiques : [etape-1-tableaux.md](etape-1-tableaux.md).

![Erreurs à recette non vue](figures/etape-1-estimateurs.png)

Choix faits dans chaque rotation, sur les seuls niveaux d'étalonnage :

| Niveau de test | Étalonnage | Plusieurs statistiques : choix | Statistique choisie pour λ̂ | Sa classe (5.2) | Erreur de transfert sur log₂ λ | Sélection groupée (exploratoire) |
|---|---|---|---|---|---|---|
| r025 | r1 + r4 | norme de Frobenius, K | norme de Frobenius, MLP 1 | mixte | 0,083 | norme de Frobenius, embeddings d'entrée ; front de maturation (log₁₀ de la fréquence de référence) |
| r1 | r025 + r4 | norme de Frobenius, Q | norme de Frobenius, embeddings d'entrée | mesure de la recette | 0,390 | norme de Frobenius, embeddings d'entrée ; log₂ de D̂ par comptage du plancher |
| r4 | r025 + r1 | norme de Frobenius, Q ; rang stable, MLP 2 | norme spectrale, embeddings d'entrée | mixte | 0,289 | norme de Frobenius, embeddings d'entrée ; log₂ de D̂ par comptage du plancher |

Variantes et diagnostics, hors décision :

| Estimateur | Médiane, test r025 | Médiane, test r1 | Médiane, test r4 | Médiane, ensemble | Maximum | Aux bornes | Survit | Écart à la perte, moyenne [IC 95 %] | Bat la perte | Médiane combinée à la perte | Complète la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| composé, ρ̂ référence | 1,317 | 0,735 | 2,147 | 1,218 | 3,123 | 6 | non | +0,855 [+0,631 ; +1,096] | non | 0,550 | non |
| diagnostic : ρ̂ poids seuls et vrai λ | 0,951 | 0,088 | 0,003 | 0,088 | 1,104 | 0 | non | -0,200 [-0,278 ; -0,113] | oui | 0,205 | non |
| diagnostic : vrai ρ et λ̂ | 1,281 | 0,747 | 2,146 | 1,171 | 3,119 | 6 | non | +0,850 [+0,628 ; +1,088] | non | 0,547 | non |
| plusieurs statistiques, sélection groupée (exploratoire, E16) | 0,417 | 0,268 | 0,837 | 0,425 | 0,885 | 0 | non | -0,047 [-0,112 ; +0,025] | non | 0,436 | non |

L'estimateur composé suppose connus η_pic, la forme de la courbe, la taille de lot et σ_init.

Erreur signée moyenne, log₂(D̂/D), par niveau de test et par budget (ajout après résultats, `deviations.md`, E19) :

| Estimateur | Niveau de test | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| inversion de la perte d'évaluation | r025 | +0,76 | +0,64 | +0,49 | +0,30 | +0,04 |
| inversion de la perte d'évaluation | r1 | +0,45 | +0,40 | +0,37 | +0,35 | +0,18 |
| inversion de la perte d'évaluation | r4 | -1,00 | -1,17 | -0,92 | -0,64 | -0,29 |
| plusieurs statistiques (préenregistré) | r025 | +0,33 | +0,25 | +0,14 | +0,15 | +0,13 |
| plusieurs statistiques (préenregistré) | r1 | +0,02 | +0,31 | +0,18 | -0,12 | -0,38 |
| plusieurs statistiques (préenregistré) | r4 | -0,88 | -0,18 | +0,41 | -0,14 | -0,87 |

La colonne « Aux bornes » des tableaux ci-dessus compte les estimations ramenées à 0,5× ou 32× (même ajout).

Lecture, sans aller au-delà des tableaux :

- L'inversion de la perte se trompe dans un sens qui dépend du niveau : elle surestime D quand le niveau de test est plus faible que ceux de l'étalonnage, et le sous-estime quand il est plus fort. À budget égal, un ρ plus élevé donne une perte plus haute (section 2) ; l'inversion lit cette différence comme une différence de durée.
- L'estimateur à plusieurs statistiques a des erreurs plus petites dans les trois rotations. Sa plus grande erreur systématique est au niveau ρ = 4, aux deux bouts de la plage de budgets.
- La sélection groupée (exploratoire, E16) ne fait pas mieux : elle ne survit pas et ne bat pas la perte.
- Diagnostic du composé : avec le vrai λ, ρ̂ lu sur les poids donne D à peu de chose près aux niveaux ρ = 1 et ρ = 4, pas au niveau ρ = 0,25. Avec le vrai ρ et λ̂ lu sur une statistique, l'erreur reste proche de celle du composé. Dans ces données, c'est la lecture de λ qui limite le composé.

## 7. Erreurs des poids et erreurs de la perte

| Estimateur par les poids | Pearson [IC 95 %] | Spearman [IC 95 %] | Médiane seul | Médiane de la combinaison | Médiane de la perte seule |
|---|---|---|---|---|---|
| plusieurs statistiques (préenregistré) | +0,46 [+0,18 ; +0,69] | +0,51 [+0,16 ; +0,75] | 0,229 | 0,300 | 0,447 |
| composé, ρ̂ poids seuls | +0,38 [+0,33 ; +0,47] | +0,27 [+0,05 ; +0,47] | 1,720 | 0,860 | 0,447 |

Sont listés : l'estimateur à plusieurs statistiques, l'estimateur composé, et au plus six statistiques seules parmi celles qui survivent.

La combinaison est la moyenne des deux log₂ D̂, à poids égaux.

Les erreurs de l'estimateur à plusieurs statistiques et celles de la perte sont corrélées positivement, et leur combinaison a une erreur médiane plus grande que l'estimateur par les poids seul : il bat la perte, il ne la complète pas au sens du préenregistrement.

![Erreurs signées](figures/etape-1-erreurs-croisees.png)

## 8. Limites

- **Échelle des modèles.** 30,5 M de paramètres, dont 4,8 M dans le corps du réseau ; de 0,13 à 2,1 tokens par paramètre. Les modèles à poids ouverts notables de 2025 sont entraînés à environ 300 tokens par paramètre (`litterature.md`, E3). Rien ici n'établit que le classement des statistiques se transporte à cette échelle.
- **Les grands ρ sont atteints par un produit η·λ élevé, pas par un entraînement long.** Au budget 1× du niveau le plus haut, la fenêtre d'oubli au pic vaut 125 pas. Un ρ de 4 obtenu en un million de pas avec un λ usuel n'est pas testé.
- **« Recette non vue » est étroit.** Seule la combinaison (D, λ) change d'une recette à l'autre ; la plupart des valeurs de λ du test sont vues à l'étalonnage (section 1). η, la forme de la courbe, la taille de lot, la taille du modèle et la recette d'embeddings sont fixes ; l'étalonnage et le test partagent tout le reste.
- **Trois niveaux de ρ.** Le modèle « ρ seul » est saturé (trois niveaux, trois moyennes) : il ne peut être mis en défaut que hors grille.
- **3 graines par cellule, appariées entre niveaux.** s repose sur 30 degrés de liberté nominaux, non indépendants.
- **67 statistiques testées une à une.** Une statistique seule qui survit est à confirmer par des graines nouvelles.
- **Estimations bornées.** Les bornes [0,5× ; 32×] plafonnent l'erreur des budgets extrêmes du côté extérieur de la plage : le critère « maximum < 2 » ne peut pas échouer de ce côté.
- **L'estimateur qui survit n'est pas stable d'une rotation à l'autre** : les statistiques retenues changent (section 6). Sa survie est celle d'une procédure de sélection fixée d'avance, pas celle d'une statistique identifiée ; elle est à confirmer par des graines nouvelles et par une recette qui change autre chose que λ.
- Le texte de référence a la distribution du corpus d'entraînement.
- L'inversion de la perte est celle d'une seule taille de modèle : la barre de P3 complète, perte(N, D), n'est pas testée.

## 9. Écarts au préenregistrement

Détail dans `deviations.md`. Aucun écart ne change une règle de décision.

- **E12.** P1 réécrite comme comparaison de modèles, avant tout entraînement.
- **E13.** Corrections de littérature dans des documents déjà commités.
- **E14.** Trois défauts de l'étape 0 corrigés (test qui écrivait dans un fichier suivi, enregistrement des tests, état de l'arbre git).
- **E15.** Entraînements lancés depuis un worktree git.
- **E16.** Limite de l'estimateur à plusieurs statistiques constatée sur données synthétiques avant tout résultat ; variante exploratoire ajoutée, hors décision.
- **E17.** Chaîne interrompue une fois puis relancée détachée ; un run repris à son checkpoint ; une mise en veille pendant un run.
- **E18.** Plafond de temps d'entraînement relevé avant la fin de l'échelle 0.
- **E19.** Ajouts au script d'analyse après lecture des résultats : compte des estimations aux bornes, tableau des erreurs signées. Ils décrivent ; ils n'entrent pas dans la décision.

## 10. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs      # poids -> statistiques (demande les poids finaux)
uv run python scripts/analyser_etape1.py                   # statistiques -> tableaux, figures, rapport
```
