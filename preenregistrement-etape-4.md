# Préenregistrement de l'étape 4

Écrit le 21 novembre 2026, **avant tout entraînement de l'étape 4**. Les préenregistrements précédents ne sont pas modifiés. Tout écart ultérieur va dans `deviations.md`, daté, avec sa raison. Ce document est produit par `uv run python scripts/figer_front_etape4.py` à partir de `preenregistrement-etape-4.gabarit.md` : chaque chiffre y est injecté depuis la partie A. C'est un fichier figé : le script le relit et s'arrête s'il diffère. La loi, ses seuils et les poids de P3 sont dans `configs/front_etape4.json` (figé de la même façon) ; les λ et les graines dans `configs/plan_etape4.yaml` (`scripts/generer_plan_etape4.py`).

## 1. Question

La position du front de maturation est-elle une fonction de D·η² hors de l'échantillon où cette loi a été trouvée ? Quand la forme de la courbe de taux change, quelle grandeur la remplace : η_pic²·D, (Σηₜ)² ou tokens par pas × Σηₜ² ? Ce que la carte dit de ρ et des estimateurs figés tient-il sous une autre forme de courbe ?

## 2. Ce qui est connu avant ce document

- **Étape 3** (`rapports/etape-3.md`, section 5) : sans weight decay sur les embeddings, le front x_f(0,25) existe sur les 20 modèles de E (η_pic = 2·10⁻³) et F (1·10⁻³). La régression préenregistrée l'a classé « non résolu ».
- **Revue de l'étape 3, R1** (`verifications/revue-etape-3.md`, exploratoire) : â / b̂ = 1,96 [1,82 ; 2,16] ; F au budget b et E au budget b/4 ont le même front à 0,03 décade près en médiane. La loi D·η² a donc été **trouvée sur E et F** ; elle n'y est pas testée. Elle repose sur un contraste d'un facteur 2 en η.
- **Sur ces 20 modèles** (partie A ci-dessous) : aux trois niveaux de D·η² que E et F partagent, leurs fronts moyens diffèrent d'au plus 0,043 décade. La pente dx_f / d log₁₀(D·η²) va de -2,28 au niveau le plus bas à -1,21 au plus haut : la loi est courbe à petit D·η² et presque droite sur ses trois derniers segments (-1,18, -1,24, -1,21).
- **Littérature** (`litterature.md`, section H, 21 novembre 2026) : aucun article trouvé n'établit cette loi ni n'estime D par le front.
- Rien n'a été entraîné ni mesuré pour H, W et V avant ce document.

## 3. Loi du front figée (partie A)

**Variable.** Q = D·η_pic² sur le cosinus (D en tokens, η_pic sans unité). Sur E et F, les trois hypothèses de la section 4 donnent exactement cette variable (vérifié par le script).

**Forme.** x_f(0,25) = g(log₁₀ Q), g linéaire par morceaux entre les moyennes de x_f par niveau distinct de log₁₀ Q (arrondi à 10⁻³ décade), prolongée linéairement par le segment extrême ; g⁻¹ est la même polyligne lue dans l'autre sens. C'est la forme de l'estimateur `perte` des étapes 2 et 3 (`scripts/grille.py`, `lire_courbe`). Justification, sans données nouvelles : (1) la loi a 7 niveaux de Q pour 20 modèles, avec 2 à 4 modèles par niveau ; une interpolation ne suppose aucune forme fonctionnelle, alors que la courbure à petit Q (section 2) exclut une droite ; (2) c'est la règle déjà utilisée pour la perte, donc pas un choix fait pour cette étape ; (3) les prédictions de H à 1×, 2× et 4× tombent exactement sur des niveaux de la loi (Q de E à 4×, 8× et 16×), sans interpolation. Une loi non monotone ne serait pas étalonnable ; elle l'est aux trois seuils.

| log₁₀(D·η²) | x_f(0,10) (n) | x_f(0,25) (n) | x_f(0,50) (n) |
|---|---|---|---|
| 0,612 | -5,140 (2) | -4,299 (2) | — (0) |
| 0,913 | -5,492 (2) | -4,987 (2) | -3,609 (2) |
| 1,214 | -5,846 (4) | -5,461 (4) | -4,783 (4) |
| 1,515 | -6,162 (4) | -5,874 (4) | -5,399 (4) |
| 1,816 | -6,523 (4) | -6,231 (4) | -5,863 (4) |
| 2,118 | -6,924 (2) | -6,604 (2) | -6,247 (2) |
| 2,419 | -7,270 (2) | -6,969 (2) | -6,602 (2) |

Seuils de contrôle 0,1 et 0,5 : même construction (colonnes du tableau ; à 0,5, les deux modèles F à 1× n'ont pas de front et le niveau le plus bas manque).

**Dans l'échantillon** (E et F) : résidu absolu médian 0,012 décade, maximum 0,028.

**Estimateur inverse, à η connu.** D̂ = 10^{g⁻¹(x_f)} / η_pic² (`front_pic`). Dans l'échantillon : erreur |log₂(D̂/D)| médiane 0,033, maximum 0,078 doublement. Variantes à courbe connue (section 4) : D̂ = 10^{g⁻¹(x_f)} / (η_pic²·c_h), c_h le facteur de l'hypothèse h calculé sur la courbe exacte du run (`front_somme`, `front_carres`).

## 4. Trois hypothèses pour la courbe de taux, et prédictions

Chaque hypothèse remplace η_pic² dans Q par une fonctionnelle de la courbe, normalisée pour donner exactement D·η_pic² sur le cosinus au même nombre de pas (c'est là que la loi est étalonnée) :

| Hypothèse | Q | Sens |
|---|---|---|
| `pic` | η_pic²·D | seul le pic compte |
| `somme` | D·η_pic²·(Σηₜ / Σηₜ^cos)² : (Σηₜ)², ramené à D·⟨η⟩² | dérive : les pas s'ajoutent, la courbe entre par son aire |
| `carres` | D·η_pic²·Σηₜ² / Σ(ηₜ^cos)² : tokens par pas × Σηₜ² | marche aléatoire : un token de fréquence f reçoit environ f·(tokens par pas) expositions par pas, chacune de taille ηₜ |

Sommes calculées sur la courbe exacte de chaque run (`scripts/etape4_commun.py`, `variables`). Sur W, par le calcul : Σηₜ / Σηₜ^cos va de 1,7485 à 1,7499 et Σηₜ² / Σ(ηₜ^cos)² de 2,2313 à 2,2344 selon le budget (consigne : environ 1,75 et 2,2). Sur H (cosinus), les trois hypothèses prédisent le même front. Sur W, les prédictions sont séparées d'au moins 0,162 décade (somme contre carres) et 0,416 (pic contre carres). V a du weight decay sur les embeddings : la loi ne s'y applique pas et aucune prédiction n'est faite.

**Prédictions** de x_f(0,25), par run (\* : extrapolation au-delà du plus grand Q de E et F ; la loi est prolongée par son dernier segment) :

| Run | D (tokens) | η_pic | forme | Σηₜ / Σηₜ^cos | Σηₜ² / Σ(ηₜ^cos)² | log₁₀ Q : pic / somme / carres | x_f prédit : pic | somme | carres |
|---|---|---|---|---|---|---|---|---|---|
| H_b01_g8 | 4.1e+06 | 4e-03 | cosinus | 1,0000 | 1,0000 | 1,816 / 1,816 / 1,816 | -6,23 | -6,23 | -6,23 |
| H_b02_g8 | 8.19e+06 | 4e-03 | cosinus | 1,0000 | 1,0000 | 2,118 / 2,118 / 2,118 | -6,60 | -6,60 | -6,60 |
| H_b04_g8 | 1.64e+07 | 4e-03 | cosinus | 1,0000 | 1,0000 | 2,419 / 2,419 / 2,419 | -6,97 | -6,97 | -6,97 |
| H_b08_g8 | 3.28e+07 | 4e-03 | cosinus | 1,0000 | 1,0000 | 2,720 / 2,720 / 2,720 | -7,33\* | -7,33\* | -7,33\* |
| H_b01_g9 | 4.1e+06 | 4e-03 | cosinus | 1,0000 | 1,0000 | 1,816 / 1,816 / 1,816 | -6,23 | -6,23 | -6,23 |
| H_b02_g9 | 8.19e+06 | 4e-03 | cosinus | 1,0000 | 1,0000 | 2,118 / 2,118 / 2,118 | -6,60 | -6,60 | -6,60 |
| H_b04_g9 | 1.64e+07 | 4e-03 | cosinus | 1,0000 | 1,0000 | 2,419 / 2,419 / 2,419 | -6,97 | -6,97 | -6,97 |
| H_b08_g9 | 3.28e+07 | 4e-03 | cosinus | 1,0000 | 1,0000 | 2,720 / 2,720 / 2,720 | -7,33\* | -7,33\* | -7,33\* |
| W_b01_g8 | 4.1e+06 | 2e-03 | palier | 1,7485 | 2,2313 | 1,214 / 1,700 / 1,563 | -5,46 | -6,09 | -5,93 |
| W_b02_g8 | 8.19e+06 | 2e-03 | palier | 1,7493 | 2,2330 | 1,515 / 2,001 / 1,864 | -5,87 | -6,46 | -6,29 |
| W_b04_g8 | 1.64e+07 | 2e-03 | palier | 1,7496 | 2,2338 | 1,816 / 2,302 / 2,166 | -6,23 | -6,83 | -6,66 |
| W_b08_g8 | 3.28e+07 | 2e-03 | palier | 1,7498 | 2,2342 | 2,118 / 2,603 / 2,467 | -6,60 | -7,19\* | -7,03\* |
| W_b16_g8 | 6.55e+07 | 2e-03 | palier | 1,7499 | 2,2344 | 2,419 / 2,905 / 2,768 | -6,97 | -7,56\* | -7,39\* |
| W_b01_g9 | 4.1e+06 | 2e-03 | palier | 1,7485 | 2,2313 | 1,214 / 1,700 / 1,563 | -5,46 | -6,09 | -5,93 |
| W_b02_g9 | 8.19e+06 | 2e-03 | palier | 1,7493 | 2,2330 | 1,515 / 2,001 / 1,864 | -5,87 | -6,46 | -6,29 |
| W_b04_g9 | 1.64e+07 | 2e-03 | palier | 1,7496 | 2,2338 | 1,816 / 2,302 / 2,166 | -6,23 | -6,83 | -6,66 |
| W_b08_g9 | 3.28e+07 | 2e-03 | palier | 1,7498 | 2,2342 | 2,118 / 2,603 / 2,467 | -6,60 | -7,19\* | -7,03\* |
| W_b16_g9 | 6.55e+07 | 2e-03 | palier | 1,7499 | 2,2344 | 2,419 / 2,905 / 2,768 | -6,97 | -7,56\* | -7,39\* |

Si la règle de repli de H s'applique (section 5), H est remplacé par H3 (η_pic = 3·10⁻³), avec ces prédictions :

| Run | log₁₀ Q | x_f prédit |
|---|---|---|
| H3_b01_g8 | 1,567 | -5,94 |
| H3_b02_g8 | 1,868 | -6,29 |
| H3_b04_g8 | 2,169 | -6,67 |
| H3_b08_g8 | 2,470 | -7,03\* |
| H3_b01_g9 | 1,567 | -5,94 |
| H3_b02_g9 | 1,868 | -6,29 |
| H3_b04_g9 | 2,169 | -6,67 |
| H3_b08_g9 | 2,470 | -7,03\* |

## 5. Partie B : recettes, graines, coût

| Recette | Courbe | η_pic | Embeddings d'entrée | λ | Budgets | Fichier |
|---|---|---|---|---|---|---|
| H | cosinus | 4·10⁻³ | non liés, sans weight decay | celui de E à budget égal (ρ = 2,0 sur le reste) | 1×, 2×, 4×, 8× | `configs/etape3_sans_wd_emb.yaml` |
| W | palier puis chute | 2·10⁻³ | non liés, sans weight decay | celui de E à budget égal (ρ ≈ 1,75) | 1× à 16× | `configs/etape4_palier_sans_wd_emb.yaml` |
| V | palier puis chute | 2·10⁻³ | non liés, **avec** weight decay | 1 / Σηₜ (ρ = 1) | 1× à 16× | `configs/etape4_palier.yaml` |

« Palier puis chute » : échauffement linéaire de 5 % des pas, palier à η_pic jusqu'au pas 0,8·pas exclu, puis η_pic·(pas − t)/(pas − 0,8·pas), qui atteindrait zéro au pas `pas` (`src/odometre/courbe.py`, forme `palier`). Chaque nouveau fichier de recette ne diffère de sa base (`configs/etape3_sans_wd_emb.yaml` pour W, `configs/etape0.yaml` pour V) que par `forme` et `frac_palier` (test `tests/test_etape4.py`). Le reste est la recette de l'étape 3 : modèle de 30,5 M de paramètres, lot de 16 × 256, AdamW, gains avec weight decay.

**Graines.** 8000 + budget et 9000 + budget (échelles 8 et 9), jamais utilisées : vérifié par `scripts/generer_plan_etape4.py` contre tous les plans et tous les runs existants (`runs/`, `calibrage/`). À budget et échelle égaux, H, W et V forment un groupe de graine : même ordre des données, même initialisation.

**Ordre.** `h1` : H_b01_g8 seul. Puis `h` : le reste de H (échelle 8, puis 9, budgets croissants). Puis `e8` : W et V à l'échelle 8, budgets croissants, W puis V. Puis `e9` : idem à l'échelle 9. Coût : 2 × (15 + 31 + 31) = 154 unités, environ 20 h au débit de l'étape 3 (7,9 min par unité). **Limite : 40 h d'entraînement cumulé** (`scripts/lancer.py`).

**Règle de repli de H.** Si H_b01_g8 a une perte non finie (fichier `ECHEC`) ou une perte d'évaluation au-dessus de l'entropie unigramme du jeu d'évaluation, H passe à η_pic = 3·10⁻³ pour tous ses runs : la recette H3 (`h3`, mêmes graines, mêmes λ, H3_b01_g8 compris) remplace H dans toute l'analyse, avec les prédictions H3 de la section 4. Appliquée par `scripts/enchainer_etape4.py`, recalculée par `scripts/analyser_etape4.py`.

**Santé** (critères S1 à S4 de l'étape 3, par recette, sur ses propres budgets : `scripts/sante_etape1.py`). Contrôle 1 après H (ou H3), échelles 8 et 9 : S1 à S4. Contrôle 2 après `e8` : W et V, S1, S2, S4. Contrôle 3 après `e9` : W et V, S1 à S4. Un contrôle échoué arrête l'enchaînement ; la décision revient à l'auteur. Une recette malsaine est rapportée avec et sans elle ; aucune issue ne la compte comme une recette où une loi ou un estimateur tient.

## 6. Chaîne de mesure cassée

Aucun résultat de la partie B n'est interprété avant correction si, pour un run :

1. **H et W** : une ligne de compte d'entrée nul diffère de son initialisation au bit près (initialisation reconstruite sur CPU à partir de la graine) ; **V** : la médiane, sur les lignes de compte nul, du rapport norme finale / norme initiale s'écarte de Π(1 − ηₜλ) de plus de 10⁻³ en valeur relative ; **tous** : les normes de l'initialisation reconstruite diffèrent de `normes_init.npy` au bit près ;
2. la somme des comptes d'entrée diffère de pas × lot × contexte ;
3. le ρ journalisé s'écarte de λ·Σηₜ du plan (`rho_par_budget`) de plus de 10⁻⁹ en valeur relative, ou `taux.npy` diffère au bit près de la courbe exacte de la recette (forme, échauffement, palier) ;
4. **appariement** : dans un groupe de graine, les comptes d'exposition ou `normes_init.npy` diffèrent entre H, W et V ; ou η_pic, λ, `wd_emb`, `forme` et `lie` de `config.json` ne sont pas ceux du plan ;
5. le code d'entraînement du commit du run (`src`, `configs/etape0.yaml`, `uv.lock`, `pyproject.toml` et les quatre fichiers de recette des étapes 2 à 4 : `CHEMINS_ENTRAINEMENT` de `scripts/enregistrer_tests.py`) diffère de son empreinte au commit qui introduit ce document ; ou aucun passage réussi de la suite de tests n'est enregistré pour ces empreintes. **Adapté de l'étape 3** : la référence n'est plus `08b0b76`, puisque `src/odometre` change (courbe palier, `deviations.md`, E43) ; avec `forme: cosinus`, les taux sont identiques au bit près à ceux de `08b0b76` (test) ;
6. le run n'a pas de trace de lancement (`runs/<nom>/lancement.json`).

## 7. Mesures et règles de décision

Tout est lu sur les poids finaux par les définitions de l'étape 3 (`preenregistrement-etape-3.md`, section 3 ; lignes centrées, n̂₀ par `plancher_poids`), sans réétalonnage : la loi, ses seuils et tous les estimateurs sont figés avant le premier entraînement. Écart d'un run : e = x_f observé − x_f prédit (décades), à s* = 0,25 ; un front indéfini a un écart infini. Seuil : **0,10 décade**. Raison : sur E et F, deux recettes à η différents ont le même front à 0,043 décade près au pire au même D·η², et la loi y a un résidu maximal de 0,028 ; à l'opposé, l'hypothèse concurrente la plus proche (f·D·η, k = 1) placerait H à un Q deux fois plus petit, soit un front décalé d'au moins 0,356 décade (pente minimale de la loi × log₁₀ 2) ; sur W, les trois hypothèses sont séparées d'au moins 0,162 décade : si l'une est vraie avec un écart de l'ordre du résidu, les deux autres ont un écart au-dessus du seuil.

### 7.1 H : la loi D·η² hors échantillon

- **Écart** : médiane de |e| sur les 6 modèles de H à 1×, 2× et 4× (prédictions sur des niveaux de la loi), IC à 95 % par rééchantillonnage des 6 groupes de graine. *Sous le seuil* si la borne haute de l'IC est ≤ 0,10 ; *au-dessus* si la borne basse est > 0,10. Les deux modèles à 8× (extrapolation) sont rapportés à part et avec les six autres, hors décision.
- **Estimateur** `front_pic` (η_pic connu) sur les 8 modèles de H : *survit* si l'erreur médiane non bornée est ≤ 0,5 doublement et le maximum < 2.
- **Composante « loi »** :
  - **LOI D·η² CONFIRMÉE** : écart sous le seuil et `front_pic` survit sur H ;
  - **LOI INFIRMÉE** : `front_pic` ne survit pas sur H, ou plus de 2 des 8 fronts de H sont indéfinis ;
  - **LOI PARTIELLE** : sinon (l'estimateur survit, mais l'écart n'est pas sous le seuil) : la loi donne D à moins d'un demi-doublement près, sans prédire le front à 0,10 décade.

### 7.2 W : quelle grandeur de la courbe

- Pour chaque hypothèse h : médiane de |e_h| sur les 10 modèles de W, IC à 95 % par rééchantillonnage des 10 groupes de graine.
- **h est retenue** si la borne haute de son IC est ≤ 0,10 et si la borne basse de l'IC de chacune des deux autres est au-dessus de cette borne haute (intervalles disjoints). **NON DÉPARTAGÉE** si au moins une hypothèse est sous le seuil sans qu'une seule soit retenue ; **AUCUNE DES TROIS** si aucune n'est sous le seuil.
- Estimateurs de D sur W, même critère de survie : `front_pic` (η_pic connu, forme ignorée), `front_somme` et `front_carres` (courbe connue). « D se lit à courbe connue sur W » si l'estimateur de l'hypothèse retenue survit ; « D se lit à η_pic seul » si `front_pic` survit.
- La composante « courbe » n'a de sens que si la loi n'est pas infirmée sur H ; sinon elle est rapportée sans conséquence.

### 7.3 P3 : le front contre la perte

Perte : l'estimateur `perte` figé de l'étape 2 (`configs/estimateurs_etape2.json`), sans réétalonnage ; sur H et W, il est hors de son étalonnage (η, weight decay des embeddings ou forme de la courbe changent). Ensembles : `front_pic` sur H ; `front_pic` sur W ; l'estimateur de l'hypothèse retenue sur W, s'il diffère.
- **Bat la perte** : définition de l'étape 2 (médiane plus faible et IC à 95 % de la différence moyenne d'erreur absolue, par groupe de graine, entièrement négatif).
- **Complète la perte** : la combinaison (moyenne pondérée de log₂ D̂, poids inverses de l'erreur quadratique : front 620, mesurée sur E et F, son étalonnage, donc optimiste ; perte 22,8, de `configs/estimateurs_etape3.json`) bat la perte **et** bat la même combinaison où le front est remplacé par un log₂ D̂ constant (médiane de ses estimations sur l'ensemble). Cette seconde condition reprend le contrôle E36 de l'étape 3, ici fixé d'avance.
- **P3 pour le front** : réfutée si, sur aucun ensemble, le front ne bat la perte ni ne la complète.

### 7.4 V : la carte sous une autre forme de courbe

Référence cosinus comparable : les 15 modèles de la grille à ρ = 1 (niveau r1, η_pic = 2·10⁻³, weight decay partout ; valeurs de `rapports/etape-3-a-valeurs.json`).
- **ρ̂ par les poids seuls** (estimateur en deux temps, lignes brutes, σ_init = 0,02 supposé connu) : erreur relative |ρ̂/ρ − 1|, médiane et maximum ; **tient** si le maximum est ≤ l'erreur maximale de l'étape 3 à ρ ≥ 1 (0,155, lue dans `rapports/etape-3-a-valeurs.json`). Version exacte rapportée (critère de chaîne 1).
- **Comptage sur les poids** (`jetons:ref`, `fenetres:ref`, détection |s| < 0,15, sans étalonnage) : **tient** si son verdict de survie sur V est celui de la référence r1.
- **Estimateurs figés de l'étape 2** (`perte`, `multi_replie`, sans réétalonnage) : **tient** si l'estimateur survit sur V, comme il survivait sur A, B et C.
- **Composante « V »** : la liste de ce qui tient et de ce qui casse.

### 7.5 Rapporté, hors décision

Contrôles de forme (s* = 0,1 et 0,5) pour H et W ; k = â / b̂ réestimé sur E, F et H ; facteur effectif de la courbe palier (décalage de log₁₀ Q qui minimise l'écart médian sur W) ; comptages sur H et W ; figure des fronts contre log₁₀ Q.

## 8. Intervalles

Erreurs non bornées. Médianes, IC à 95 % et probabilités par rééchantillonnage des groupes de graine (budget, échelle), 10 000 tirages, graine 20261121.

## 9. Issues et conséquences, fixées d'avance

| Composante | Issue | P2 (branche 2 réécrite : « la position du front suit D·η² ») | P3 | Thèse, section 7, et carte |
|---|---|---|---|---|
| loi | CONFIRMÉE | confirmée hors échantillon, sur un troisième η | verdict de 7.3 | la carte gagne une ligne : **D à η connu, par le front, sans weight decay sur les embeddings**, avec l'erreur de `front_pic` sur H. L'article présente la même confusion que la recette B de l'étape 2 (η et D mêlés), mais avec une loi d'échelle explicite ; η est souvent publié |
| loi | PARTIELLE | confirmée en ordre de grandeur, pas à la précision fixée | idem | ligne « D à η connu, approximatif » avec son erreur ; la forme de la loi est une limite |
| loi | INFIRMÉE | réfutée : R1 était un accident d'un contraste à deux points | — | la carte garde « pas de lecture par le front » |
| courbe | `pic` retenue | — | — | D se lit à η_pic connu, quelle que soit la courbe (sur les deux formes testées) |
| courbe | `somme` ou `carres` retenue | — | — | D se lit à courbe connue ; la ligne de la carte nomme la grandeur ; pour un modèle public, il faut la courbe publiée, pas seulement η_pic |
| courbe | NON DÉPARTAGÉE ou AUCUNE | — | — | la lecture à η connu est limitée au cosinus ; la carte le dit |
| V | ce qui tient | — | — | la ligne correspondante de la carte vaut pour deux formes de courbe |
| V | ce qui casse | — | — | la ligne est restreinte au cosinus, avec l'erreur sous palier puis chute |

Une chaîne cassée suspend toute issue. Une recette malsaine ne compte pour aucune issue positive.

## 10. Ce que l'étape 4 ne corrige pas

- Une taille de modèle, un vocabulaire, un corpus, AdamW, un lot de 16 × 256.
- Trois valeurs de η_pic au plus pour la loi (1, 2 et 4·10⁻³) ; deux formes de courbe ; une seule fraction de palier (80 %).
- La loi est mesurée sans weight decay sur les embeddings ; avec weight decay (V), le front n'est pas modélisé.
- La perte de comparaison reste étalonnée sur les mêmes données ; elle est hors de son étalonnage en η, en weight decay des embeddings et en forme de courbe.
- Le comptage reste un mécanisme de petit D (revue de l'étape 3, R4).
