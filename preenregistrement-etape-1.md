# Préenregistrement de l'étape 1

Écrit le 15 novembre 2026 **avant tout entraînement de l'étape 1**. Il fixe la grille, les critères de santé et leur repli, les statistiques, l'analyse, les définitions de « survit » et « bat la perte », et la décision. Le préenregistrement de l'étape 0 (`preenregistrement.md`) n'est pas modifié. Tout écart ultérieur va dans `deviations.md`, daté, avec sa raison.

## 1. But

À l'étape 0, ρ était proportionnel à D : une statistique qui sépare les budgets pouvait lire ρ sans rien savoir de D. Un bras unique à ρ constant ne règle pas le problème : à η fixe il impose λ ∝ 1/D, et une statistique peut y lire λ. L'étape 1 croise les deux.

À η_pic fixe, ρ = λ·η_pic·(pas + 2)/2, donc **log ρ = log λ + log D + constante**. Sur une grille budget × ρ, deux de ces trois variables varient librement. Une statistique qui lit D est constante le long des lignes « D fixe », une statistique qui lit ρ le long des niveaux de ρ, une statistique qui lit λ le long des diagonales « λ fixe ». Les trois lectures prédisent donc une constance dans trois directions différentes.

L'étape 1 teste P1 dans sa version réécrite (`thèse de recherche.md`, section 5 ; `deviations.md`, E12) et prend la décision de la section 7 de la thèse.

## 2. Configuration

### 2.1 Ce qui ne change pas

Modèle, optimiseur, courbe de taux, données, lot, évaluation : ceux de l'étape 0 (`preenregistrement.md`, section 2 ; `configs/etape0.yaml`). η_pic = 2·10⁻³. Weight decay sur tous les tenseurs, gains de LayerNorm compris. Le code d'entraînement (`src/odometre`) est celui du commit `7d38e3f` qui a produit les modèles de l'étape 0 : l'analyse vérifie que son empreinte git est identique au commit de chaque run.

### 2.2 La grille

5 budgets (1×, 2×, 4×, 8×, 16×) × 3 niveaux de ρ. Le ρ cible d'un niveau est le ρ journalisé de la cellule de l'étape 0 qui lui appartient ; λ = ρ_cible / Σηₜ, sommé sur la courbe exacte du budget. Valeurs exactes : `configs/plan_etape1.yaml`, produit par `scripts/generer_plan_etape1.py`.

λ de chaque cellule (arrondi à 4 chiffres) ; **en gras**, les cellules de l'étape 0, réutilisées sans réentraînement :

| Niveau | ρ | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| r025 | 0,2505 | **0,25** | 0,1251 | 0,06259 | 0,03130 | 0,01565 |
| r1 | 1,0005 | 0,9985 | 0,4998 | **0,25** | 0,1250 | 0,06252 |
| r4 | 4,0005 | 3,993 | 1,998 | 0,9996 | 0,4999 | **0,25** |

- **Cellules à entraîner** : 12 par échelle.
- **Points hors grille** : les budgets 2× et 8× de l'étape 0 (λ = 0,25 ; ρ = 0,5005 et 2,0005), trois graines chacun. Ils sont à des niveaux de D et de λ de la grille, mais pas à un niveau de ρ.
- **Point exploratoire** : le contrôle de l'étape 0 (16×, λ = 0,01, ρ = 0,16), hors de la plage de ρ et de λ de la grille. Rapporté à part, sans poids dans les décisions.

### 2.3 Graines et appariement

Graine = 1000 × numéro d'échelle + facteur de budget, comme à l'étape 0. Une cellule nouvelle a donc la même initialisation et le même ordre de données que le modèle de l'étape 0 de même budget et de même échelle : à budget et échelle égaux, les trois niveaux de ρ ne diffèrent que par λ, et leurs comptes d'exposition sont identiques. C'est voulu.

Conséquence pour l'analyse : les 45 modèles forment 15 **groupes de graine** (budget × échelle) de trois modèles appariés. Deux modèles de budgets différents, ou d'échelles différentes, sont indépendants ; deux modèles d'un même groupe ne le sont pas. Les règles qui en découlent sont en 5.0.

### 2.4 Ordre, coût, limite

Ordre : toute l'échelle 0, puis l'échelle 1, puis l'échelle 2. Dans une échelle : (1× ; r4) et (1× ; r1) d'abord, les deux cellules les moins chères et les plus risquées ; puis le reste du niveau r4 ; puis le reste, du moins cher au plus cher.

Coût : 72 unités par échelle, 216 en tout. Au débit de l'étape 0 (13,37 h pour 110 unités), environ 26,3 h. **Limite : 27 h d'entraînement cumulé**, appliquée par `scripts/lancer.py` sur les seuls runs de ce plan.

Minimum pour analyser : deux échelles complètes. Les analyses portent sur les échelles complètes ; les modèles d'une échelle incomplète figurent dans les tableaux, pas dans les analyses.

Les deux premières cellules sont de vraies cellules de l'échelle 0, pas des pilotes : elles sont lancées après le commit de ce document et gardées quel que soit leur résultat.

## 3. Santé des niveaux et repli

λ ≈ 4 au budget 1× est très fort, et le weight decay s'applique aussi aux gains de LayerNorm. Ces modèles peuvent n'apprendre presque rien. Un niveau de ρ est **sain** si :

- **S1.** la perte d'évaluation de chaque cellule est inférieure à l'entropie unigramme du jeu d'évaluation (7,488 nats à l'étape 0) ;
- **S2.** la perte d'évaluation décroît strictement avec le budget dans le niveau ;
- **S3.** le plus grand écart-type entre graines de la perte, dans le niveau, est inférieur au plus petit écart de perte entre budgets adjacents du niveau ;
- **S4.** aucun run du niveau n'a de perte non finie.

Jugement, produit par `scripts/sante_etape1.py` :

1. **Après le niveau r4 de l'échelle 0** (15 unités) : S1, S2 et S4 sur les valeurs de cette seule échelle. La cellule (16× ; r4) existe déjà.
2. **Après l'échelle 1** : S1 à S4 sur les moyennes de deux graines.
3. **À la fin** : S1 à S4 sur toutes les échelles complètes. C'est le jugement que rapporte le rapport.

**Repli.** Si le niveau r4 échoue au point 1, il est remplacé par **ρ = 2,0005** (niveau r2 : λ ≈ 1,997 ; 0,9993 ; 0,4999 ; 0,25 ; 0,1250 ; la cellule 8× existe déjà). Les cellules r4 déjà entraînées sont gardées et décrites, hors analyse. Les points hors grille deviennent 2× (ρ = 0,5) et 16× (ρ = 4, au-delà de la plage de la grille). Avec le repli, la limite de 27 h ne permet pas trois échelles complètes : l'échelle 2 est lancée tant que la limite le permet, et l'analyse porte sur les échelles complètes.

Si le niveau r4 n'échoue qu'au point 2, l'échelle 2 n'est pas lancée : le temps restant va au niveau r2 des échelles 0 et 1, et l'analyse porte sur deux échelles.

Si un niveau échoue au point 3 sans avoir pu être remplacé, il est déclaré malsain : chaque analyse est donnée avec et sans lui, et aucune conclusion positive ne repose sur lui seul.

Si le niveau r1 échoue, ou le niveau r2 après repli, il n'y a pas de second repli : arrêt et décision de l'auteur.

## 4. Statistiques

Celles de l'étape 0 (`preenregistrement.md`, section 4), en comptant le plancher et ρ̂ pour une seule : **67 statistiques**.

- 63 primaires : sept grandeurs × (six types de matrices moyennés sur les couches + trois matrices uniques).
- 4 d'embedding : ρ̂ lu sur le plancher (poids seuls) ; fraction des lignes au plancher ; front de maturation (log₁₀ de la fréquence de référence) ; log₂ de D̂ par comptage du plancher.

**Échelle d'analyse.** Logarithme népérien pour les normes de Frobenius et spectrales, le rang stable et le rang effectif ; valeur brute pour les autres. Tous les calculs des sections 5.2 à 5.4 se font sur cette échelle.

**Exclusion.** Une statistique non finie pour au moins un modèle de la grille est exclue des analyses 5.2 et 5.3 et listée dans le rapport.

**Repère.** La perte d'évaluation reçoit les mêmes analyses. Elle n'est pas une statistique des poids.

**Bruit de graine.** s = écart-type groupé à l'intérieur des 15 cellules, sur l'échelle d'analyse. Avec trois échelles, 30 degrés de liberté nominaux ; ils ne sont pas indépendants (trois cellules d'un même budget partagent leurs graines), le nombre effectif est compris entre 10 et 30.

## 5. Analyse

### 5.0 Règles communes (appariement)

- **Jamais de prédiction à partir de la même graine.** Quand un modèle est prédit (5.2, 5.3), les modèles de son groupe de graine sont retirés de l'ajustement, en plus de ce que le protocole retire déjà.
- **Les incertitudes se calculent sur les groupes de graine**, unités indépendantes : rééchantillonnage des groupes (10 000 tirages, graine 20261115), pas des modèles.
- **Les différences entre niveaux de ρ à budget égal sont des différences appariées**, calculées à l'intérieur de chaque groupe.

### 5.1 Effet de D à ρ fixe

Dans chaque niveau, pour chaque statistique : moyenne et écart-type par budget, écart-type groupé du niveau, d′ des quatre paires de budgets adjacents. Seuils de l'étape 0 : une statistique **sépare les budgets dans un niveau** si elle est monotone sur les cinq moyennes et si d′ ≥ 3 pour les quatre paires. Le rapport donne le nombre de statistiques qui séparent dans chaque niveau et dans les trois.

Ce résultat ne dit pas ce que la statistique lit (section 1). Il est rapporté, pas interprété seul.

**Effet de la recette à D égal.** Pour chaque statistique, chaque budget et chaque paire de niveaux adjacents (r025–r1, r1–r4) : différence appariée moyenne, rapportée à l'écart-type groupé de ces différences. Descriptif.

### 5.2 Ce que la statistique lit

Variables : u = log₂ D, r = log₂ ρ, l = log₂ λ. Cinq modèles par statistique y :

| Modèle | Forme |
|---|---|
| M₀ | constante |
| M_D | fonction de u seul |
| M_ρ | fonction de r seul |
| M_λ | fonction de l seul |
| M₂ | quadratique complète en (u, l) : six coefficients. La famille est la même en (u, r) ou en (r, l) |

Un modèle à une variable est une moyenne par niveau : la prédiction en un niveau est la moyenne des modèles d'ajustement de ce niveau. Si le niveau n'en a aucun, elle est interpolée linéairement, en log₂ de la variable, entre les deux niveaux voisins qui en ont ; hors de leur plage, elle prolonge linéairement les deux niveaux les plus proches. Les niveaux de λ sont regroupés à l'entier le plus proche en log₂ (écart maximal au niveau nominal : 0,003).

**Validation croisée.** Chaque modèle de la grille est prédit par un ajustement qui exclut sa cellule entière et son groupe de graine. Erreur réduite z = (y − ŷ)/s. Pour chaque modèle M, **E_M = racine de la moyenne des z²** sur les modèles de la grille. Un modèle exact donne E ≈ 1 : il reste le bruit de graine du modèle prédit.

Part expliquée au-delà du bruit de graine : **R²_M = 1 − (E_M² − 1)/(E₀² − 1)**.

**Règle de classement**, fixée ici :

1. **Insensible** si E₀ ≤ 2 : la statistique ne varie pas sur la grille au-delà du bruit de graine.
2. Sinon, soit X la variable dont le modèle à une variable a le plus petit E. Si R²_X ≥ 0,9, la statistique est :
   - **horloge de durée** si X = D ;
   - **mesure de ρ** si X = ρ ;
   - **mesure de la recette** si X = λ ;

   avec la mention **pure** si E_X ≤ 2 (le modèle prédit au bruit de graine près), **dominante** sinon (un résidu dépasse le bruit de graine).
3. Sinon : **mixte**. Le rapport donne R²_D, R²_ρ, R²_λ, et E₂ et R²₂ du modèle à deux variables.

Sur la grille, D et ρ sont orthogonaux, et λ est corrélé à chacun (R² linéaire de 0,43 avec D et de 0,57 avec ρ) : deux modèles à une variable ne peuvent pas atteindre 0,9 ensemble.

**Points hors grille.** Chacun des six modèles hors grille est prédit par chaque modèle ajusté sur la grille sans son groupe de graine. Le rapport donne la racine de la moyenne des z² par modèle. Le classement d'une statistique est **confirmé hors grille** si le modèle à une variable retenu a la plus petite erreur hors grille des trois. Réserve fixée ici : les points hors grille sont à des niveaux de D et de λ de la grille, pas de ρ ; M_ρ y interpole entre deux niveaux distants d'un facteur 4, M_D et M_λ n'interpolent pas. Le test est donc plus dur pour M_ρ.

### 5.3 Estimer D à recette non vue

C'est le test qui compte pour l'article.

**Protocole.** Trois rotations : étalonnage sur deux niveaux de ρ, test sur le troisième. Chaque modèle de test est estimé par un étalonnage qui exclut son groupe de graine. Toute estimation est bornée à [0,5× ; 32×], un doublement au-delà des budgets de la grille.

**Métrique.** |log₂(D̂/D)| : médiane et maximum, par rotation et sur les trois rotations réunies (45 modèles avec trois échelles).

**Estimateurs comparés, même protocole :**

1. **Chaque statistique seule.** Courbe d'étalonnage de l'étape 0 : moyennes de la statistique par budget sur les modèles d'étalonnage, interpolation linéaire par morceaux vers log₂ D, prolongement linéaire aux extrémités. Si les cinq moyennes ne sont pas strictement monotones, la statistique est **non étalonnable** dans cette rotation.
2. **Estimateur à plusieurs statistiques.** Régression linéaire de log₂ D sur au plus deux statistiques, choisies par sélection ascendante sur les seuls niveaux d'étalonnage. Critère de sélection : erreur médiane de transfert entre les deux niveaux d'étalonnage (ajusté sur l'un, appliqué à l'autre, dans les deux sens). La seconde statistique n'est gardée que si elle réduit ce critère d'au moins 20 %. Le choix des statistiques est fait une fois par rotation ; les coefficients sont réajustés pour chaque modèle de test sans son groupe de graine.
3. **Inversion de la perte.** Même courbe d'étalonnage que pour une statistique, avec la perte d'évaluation. La taille N étant unique, la loi perte(N, D) se réduit à perte(D).
4. **Estimateur composé.** Le nombre de pas vaut 2ρ/(η·λ) − 2, donc D̂ = lot × contexte × (2ρ̂/(η_pic·λ̂) − 2).
   - ρ̂ : lu sur le plancher, version poids seuls (variante principale) ; version référence (variante secondaire, qui demande un texte de référence).
   - λ̂ : lu sur une statistique par une courbe d'étalonnage vers log₂ λ (moyennes par niveau de λ, linéaire par morceaux). La statistique est choisie, dans chaque rotation et sur les seuls niveaux d'étalonnage, comme celle dont l'erreur médiane de transfert sur log₂ λ entre les deux niveaux est la plus faible ; une statistique non monotone en λ dans l'un des deux sens est écartée. Si aucune n'est admissible, l'estimateur composé n'existe pas pour cette rotation, et le rapport le dit.
   - Supposés connus : η_pic, la forme de la courbe, la taille de lot, σ_init. Ce sont des hypothèses fortes ; l'estimateur mesure ce que donne la théorie quand elles tiennent.
   - Diagnostics, hors comparaison : le même estimateur avec le vrai λ, et avec le vrai ρ.
5. **Estimateur qui ne sait rien** : le budget médian de l'étalonnage (4×). Son erreur vaut 2, 1, 0, 1, 2 doublements selon le budget : médiane 1, maximum 2.

Le rapport indique, pour l'estimateur composé, si la statistique choisie pour λ̂ est classée « mesure de la recette » par l'analyse 5.2. Ce classement utilise toute la grille : il n'entre pas dans le choix.

### 5.4 Erreurs des poids contre erreurs de la perte

Pour l'estimateur à plusieurs statistiques, l'estimateur composé et chaque statistique qui survit : corrélation de Pearson et de Spearman entre son erreur signée log₂(D̂/D) et celle de l'inversion de la perte, sur les modèles de test des trois rotations, avec intervalle à 95 % par rééchantillonnage des groupes de graine.

**Combinaison** : moyenne des deux log₂ D̂, à poids égaux, sans ajustement.

## 6. Définitions et décision

**Survit.** Un estimateur (statistique seule, plusieurs statistiques, composé) survit si, à recette non vue :
- il est étalonnable dans les trois rotations ;
- son erreur médiane est ≤ 0,5 doublement dans **chacune** des trois rotations (la moitié de l'erreur médiane de l'estimateur qui ne sait rien) ;
- son erreur maximale sur les trois rotations est < 2 doublements (le maximum de l'estimateur qui ne sait rien).

**Bat la perte.** Un estimateur bat l'inversion de la perte si son erreur médiane sur les trois rotations réunies est plus faible, et si l'intervalle à 95 % de la différence moyenne d'erreur absolue (estimateur − perte, moyennée par groupe de graine) est entièrement négatif.

**Complète la perte.** Même critère, appliqué à la combinaison de 5.4 contre la perte seule, la combinaison devant aussi avoir une erreur médiane plus faible que l'estimateur par les poids seul.

**Décision** (thèse, section 7), sur les estimateurs qui n'utilisent que les poids : statistique seule, plusieurs statistiques, composé en variante poids seuls.

- **Résultat positif** : au moins un survit, et il bat la perte ou la complète.
- **Survie sans avantage** : au moins un survit, aucun ne bat ni ne complète la perte. Les poids portent D d'une recette à l'autre, mais n'ajoutent rien à ce que donne la perte.
- **Carte de l'identifiable** : aucun ne survit. Le résultat est le classement de la section 5.2 : ce que chaque statistique lit, et ce que les poids ne donnent pas.

Dans les trois cas le rapport donne le classement 5.2 complet. Les trois issues sont publiables ; aucune n'est forcée.

**P1** (version réécrite) est réfutée si une norme de Frobenius ou spectrale est classée « horloge de durée » et survit.

**Comparaisons multiples.** 67 statistiques sont testées une à une. Une statistique seule qui survit est un résultat à confirmer par des graines supplémentaires (thèse, étape 4) ; l'estimateur à plusieurs statistiques et l'estimateur composé sont chacun un seul estimateur, fixé ici.

## 7. Ce qui ferait conclure que la chaîne de mesure est cassée

Aucun résultat n'est interprété avant correction si, pour un run de l'étape 1 :

1. la médiane du rapport norme finale / norme initiale des lignes jamais vues s'écarte de Π(1 − ηₜ·λ) de plus de 10⁻³ en valeur relative ;
2. la somme des comptes d'entrée diffère de pas × lot × contexte ;
3. le ρ journalisé s'écarte du ρ cible du niveau de plus de 10⁻⁹ en valeur relative ;
4. les comptes d'exposition ou les normes initiales diffèrent de ceux du modèle de l'étape 0 de même budget et de même échelle (l'appariement serait faux) ;
5. le code d'entraînement du commit du run diffère de celui du commit `7d38e3f`, ou aucun passage réussi de la suite de tests n'est enregistré pour ce code (`verifications/tests/`) ;
6. le run n'a pas de trace de lancement (`runs/<nom>/lancement.json`).

Une perte non finie n'est pas un critère de chaîne cassée ici : elle relève de S4 (section 3).

## 8. Ce que l'étape 1 ne corrige pas

À reporter dans la section « Limites » du rapport :

- **L'échelle des modèles.** 30,5 M de paramètres, dont 4,8 M dans le corps du réseau ; de 0,13 à 2,1 tokens par paramètre. Les modèles publics récents sont entraînés à des rapports bien plus élevés.
- **Les grands ρ sont atteints par un produit η·λ élevé, pas par un entraînement long.** À ρ = 4 et au budget 1×, la fenêtre d'oubli au pic vaut environ 125 pas.
- η, la forme de la courbe, la taille de lot, la taille du modèle et la recette d'embeddings ne varient pas. « Recette non vue » veut dire ici : un niveau de ρ, donc une plage de λ, absent de l'étalonnage.
- Trois graines par cellule au plus, appariées entre niveaux.
- Le texte de référence a la distribution du corpus d'entraînement.
