# Préenregistrement de l'étape 2

Écrit le 18 novembre 2026, **avant tout entraînement de l'étape 2** et après sa partie A (analyse seule des 53 modèles existants). Les nombres tirés des données (coefficients, statistiques retenues, λ, empreintes, résultats de la partie A) sont injectés par `uv run python scripts/figer_estimateurs_etape2.py` à partir de `preenregistrement-etape-2.gabarit.md` ; les estimateurs figés sont dans `configs/estimateurs_etape2.json`. Les préenregistrements des étapes 0 et 1 ne sont pas modifiés. Tout écart ultérieur va dans `deviations.md`, daté, avec sa raison.

## 1. Question

L'information sur D trouvée à l'étape 1 survit-elle hors de la famille « λ seul varie », sur des graines jamais vues ? Vit-elle dans la fonction du réseau, ou seulement dans sa jauge ?

À l'étape 1, un seul estimateur par les poids a survécu à recette non vue (`rapports/etape-1.md`). La revue de l'étape 1 (`verifications/revue-etape-1.md`, postérieure aux résultats) y a trouvé quatre limites : la statistique qui porte D, la norme de W_Q ou de W_K, n'est pas invariante à une reparamétrisation exacte (B3) ; la survie au test ρ = 4 dépend du tirage des graines (B1) ; « recette non vue » voulait dire « combinaison (D, λ) non vue » (B2) ; une horloge de durée plus faible résiste au repli des gains (B4). L'étape 2 rejoue ces constats sous préenregistrement : partie A sur les modèles existants (faite, section 3), partie B sur 30 à 35 modèles nouveaux.

## 2. Jeu replié

### 2.1 Symétries exactes

Architecture : pré-LN, LayerNorm à gain seul (γ ; centrage, réduction, ε = 10⁻⁵), aucun biais, MLP en GELU, embeddings non liés (`src/odometre/modele.py`). Transformations qui laissent la fonction inchangée (`scripts/jauge.py`, vérifiées sur un petit modèle en float64 par `tests/test_jauge.py`) :

| | Symétrie | Transformation |
|---|---|---|
| S1 | permutations | têtes d'une couche, neurones du MLP, coordonnées du flux résiduel |
| S2 | gain ↔ projection | γ → c ⊙ γ (c > 0, par coordonnée) ; chaque matrice qui lit la sortie de cette LayerNorm × diag(1/c). LN1 → Q, K, V ; LN2 → première matrice du MLP ; LN final → matrice de sortie |
| S3 | Q ↔ K par tête | W_Qʰ → A·W_Qʰ, W_Kʰ → A⁻ᵀ·W_Kʰ, A inversible 64 × 64 |
| S4 | V ↔ O par tête | W_Vʰ → B·W_Vʰ, W_Oʰ → W_Oʰ·B⁻¹ |
| S5 | direction 1 du flux résiduel | toute LayerNorm retire la moyenne sur les d coordonnées : ajouter 1·uᵀ à une matrice qui écrit dans le flux, ou u·1ᵀ à une matrice lectrice une fois son gain replié |
| S6 | décalage des logits | ajouter un même vecteur à toutes les lignes de la matrice de sortie |
| S7 | échelle du flux résiduel | tout ce qui écrit dans le flux × c. **Exacte seulement à ε près** : non quotientée |

### 2.2 Forme canonique et statistiques

Chaque matrice est mise sous sa forme canonique : gain replié (γ = 1, lecteur · diag(γ)), projection orthogonale à 1 du côté du flux résiduel (S5), lignes de la matrice de sortie centrées sur le vocabulaire (S6). Pour S5 et S6, c'est le représentant de norme minimale de l'orbite. S3 et S4 sont traitées par les **formes bilinéaires par tête** QKʰ = (W_Qʰ)ᵀ·W_Kʰ et VOʰ = W_Oʰ·W_Vʰ (matrices 256 × 256 de rang 64), calculées sur les matrices canoniques ; leur spectre est réduit à ses 64 valeurs non nulles.

Sur ces matrices, les sept grandeurs de l'étape 0 (norme de Frobenius, norme spectrale, rang stable, rang effectif, α de Hill, α par KS, kurtosis), moyennées sur les couches (et sur les têtes pour les formes bilinéaires), et les quatre statistiques d'embedding de l'étape 1 calculées sur les lignes centrées. Échelle d'analyse de l'étape 1 (logarithme pour les normes, le rang stable et le rang effectif).

| Jeu | Contenu | Statistiques |
|---|---|---|
| brut | les statistiques de l'étape 1, inchangées | {{n_cles.brut}} |
| replié | 9 types de matrices canoniques et 2 formes bilinéaires × 7 grandeurs, plus 4 statistiques d'embedding | {{n_cles.replie}} |
| invariant total | statistiques du jeu replié invariantes à S1–S7 (pour S7 : grandeurs invariantes à l'échelle seulement) | {{n_cles.invariant}} |
| variables de jauge | norme (÷ √d) et moyenne des gains de LN1, LN2 et LN final ; norme de la ligne moyenne de la matrice de sortie repliée (S6) ; composante sur 1 des lignes d'embedding (S5) | {{n_cles.jauge}} |

La consigne de l'étape 2 définissait le jeu replié par le seul repli des gains. Le retrait des directions S5 et S6 et le jeu invariant total sont ajoutés ici (`deviations.md`, E25) : sans eux, une statistique repliée reste modifiable à coût nul.

Invariances (oui : la statistique ne change pas ; pour S7, seules les grandeurs invariantes à l'échelle de la matrice ne changent pas) :

{{tableau_invariances}}

Les statistiques d'embedding sont invariantes à S1–S6 sur les lignes centrées ; le plancher (ρ̂) ne l'est pas à S7. Jeu invariant total : {{liste_invariant}}.

## 3. Ce que la partie A a établi (exploratoire)

La partie A a été faite sur les modèles existants avant ce document (`rapports/etape-2-a-tableaux.md`, `rapports/etape-2-a-valeurs.json`, `scripts/analyser_etape2_a.py`). Elle rejoue les analyses 5.2 et 5.3 de l'étape 1, règles inchangées, sur chaque jeu, et applique aux 45 modèles de la grille des reparamétrisations exactes. Elle est postérieure aux résultats de l'étape 1 : exploratoire. Elle a servi à écrire ce document, en particulier le choix des jeux ; les estimateurs de la section 7 en sont la conséquence, pas une sélection parmi plusieurs essais.

- Le rejeu du jeu brut reproduit l'étape 1 : {{A.reproduit_etape1}}.
- Décision de l'étape 1 rejouée : jeu brut « {{A.jeux.brut.decision}} », jeu replié « {{A.jeux.replie.decision}} », jeu invariant total « {{A.jeux.invariant.decision}} ».
- Estimateur à plusieurs statistiques, médiane d'ensemble à recette non vue (non bornée) : brut {{A.jeux.brut.est.multi.non_borne.mediane|.3f}}, replié {{A.jeux.replie.est.multi.non_borne.mediane|.3f}}, invariant {{A.jeux.invariant.est.multi.non_borne.mediane|.3f}} ; au test ρ = 4 : {{A.jeux.brut.est.multi.non_borne.par_rotation.r4|.3f}}, {{A.jeux.replie.est.multi.non_borne.par_rotation.r4|.3f}}, {{A.jeux.invariant.est.multi.non_borne.par_rotation.r4|.3f}}.
- Classement 5.2 : horloges de durée {{A.jeux.brut.n_classe.horloge de durée}} (brut), {{A.jeux.replie.n_classe.horloge de durée}} (replié), {{A.jeux.invariant.n_classe.horloge de durée}} (invariant) ; mesures de la recette {{A.jeux.brut.n_classe.mesure de la recette}}, {{A.jeux.replie.n_classe.mesure de la recette}}, {{A.jeux.invariant.n_classe.mesure de la recette}}.
- Attaque à coût nul (γ × 2) : déplacement médian de l'estimateur brut à plusieurs statistiques {{A.attaque.estimateurs.brut.multi.gains_x2.mediane_abs|.3f}} doublement (maximum {{A.attaque.estimateurs.brut.multi.gains_x2.max_abs|.3f}}) ; du replié {{A.attaque.estimateurs.replie.multi.gains_x2.max_abs|.2g}} au plus. Perte : écart maximal par fenêtre {{A.attaque.perte.gains_x2.ecart_fenetre_max|.2g}} nats (γ × 2), {{A.attaque.perte.repli.ecart_fenetre_max|.2g}} (repli).

## 4. Recettes, graines, coût

Trois recettes nouvelles, cinq budgets chacune (1× à 16×, 4,1 à 65,5 M tokens). Tout le reste est celui de l'étape 1 : modèle, données, lot de 16 × 256, cosinus jusqu'à zéro avec 5 % d'échauffement, évaluation, code d'entraînement du commit `08b0b76`. λ = ρ_cible / Σηₜ sur la courbe exacte de chaque budget (`scripts/generer_plan_etape2.py`, `configs/plan_etape2.yaml`).

{{tableau_recettes}}

- **A** teste des graines nouvelles et un niveau de ρ intermédiaire non vu (ρ = 2, le niveau de repli préenregistré à l'étape 1).
- **B** change η seul : mêmes (D, λ) et mêmes graines que A, η_pic divisé par deux, donc ρ divisé par deux. A et B ne diffèrent que par η.
- **C** reprend les λ du niveau ρ = 1 de l'étape 1 et coupe le weight decay sur les gains de LayerNorm (`configs/etape2_sans_wd_gains.yaml`, seule différence avec `configs/etape0.yaml` : `wd_gains`). Elle teste l'hypothèse de jauge. Les implémentations publiques ne traitent pas toutes les gains de la même façon (`litterature.md`, F) : C est une recette répandue, pas forcément la plus courante.

**Graines.** 1000 × échelle + budget, échelles 3 et 4 (graines 3001 à 3016 et 4001 à 4016), jamais utilisées. À budget et échelle égaux, A, B et C partagent initialisation et ordre des données : ils forment un **groupe de graine**. Une troisième graine (échelle 5) pour A seulement, si le temps le permet.

**Ordre et coût.** Échelle 3 ({{n_runs.3}} runs, {{unites.3}} unités), puis échelle 4 ({{n_runs.4}} runs, {{unites.4}} unités), puis échelle 5 ({{n_runs.5}} runs, {{unites.5}} unités). Dans une échelle : budgets croissants, A, B, C à chaque budget. Au débit de l'étape 1 ({{min_par_unite|.2f}} min par unité) : {{heures_principal|.1f}} h pour les échelles 3 et 4, {{heures_total|.1f}} h avec l'échelle 5. **Limite : 40 h d'entraînement cumulé**, appliquée par `scripts/lancer.py` ; un run qui la ferait dépasser n'est pas lancé. Minimum pour analyser : les échelles 3 et 4 complètes pour les trois recettes.

## 5. Santé des recettes

Reprise des critères S1 à S4 de l'étape 1, appliqués à chaque recette (à la place de chaque niveau de ρ) par `scripts/sante_etape1.py` sur `configs/plan_etape2.yaml` :

- **S1.** la perte d'évaluation de chaque modèle est inférieure à l'entropie unigramme du jeu d'évaluation ;
- **S2.** la perte d'évaluation moyenne décroît strictement avec le budget ;
- **S3.** le plus grand écart-type entre graines de la perte est inférieur au plus petit écart de perte entre budgets adjacents ;
- **S4.** aucun run n'a de perte non finie.

Contrôles appliqués par `scripts/enchainer_etape2.py` : après l'échelle 3, S1, S2 et S4 ; après l'échelle 4, S1 à S4. Un contrôle échoué arrête l'enchaînement, et la décision de continuer revient à l'auteur. Une recette qui échoue au jugement final (S1 à S4 sur toutes les échelles complètes) est **malsaine** : les analyses sont données avec et sans elle, et aucune issue de la section 9 ne la compte comme une recette où un estimateur survit.

## 6. Chaîne de mesure cassée

Aucun résultat n'est interprété avant correction si, pour un run de l'étape 2 :

1. la médiane du rapport norme finale / norme initiale des lignes d'embedding jamais vues s'écarte de Π(1 − ηₜ·λ) de plus de 10⁻³ en valeur relative (les trois recettes appliquent le weight decay aux embeddings) ;
2. la somme des comptes d'entrée diffère de pas × lot × contexte ;
3. le ρ journalisé s'écarte du ρ cible de sa recette de plus de 10⁻⁹ en valeur relative ;
4. **appariement** : les comptes d'exposition ou les normes initiales diffèrent entre les runs d'un même groupe de graine (A, B, C de même budget et de même échelle) ; ou η_pic, λ et `wd_gains` enregistrés dans `config.json` ne sont pas ceux du plan ;
5. le code d'entraînement du commit du run (`src`, `configs/etape0.yaml`, `uv.lock`, `pyproject.toml`) diffère de celui du commit `08b0b76` ; ou la recette C (`configs/etape2_sans_wd_gains.yaml`) n'a pas l'empreinte `{{empreinte_recette_C}}` ; ou aucun passage réussi de la suite de tests n'est enregistré pour ces empreintes (`verifications/tests/`) ;
6. le run n'a pas de trace de lancement (`runs/<nom>/lancement.json`).

Une perte non finie relève de S4.

## 7. Estimateurs figés

Étalonnés sur les 45 modèles de la grille de l'étape 1 (trois niveaux de ρ réunis), **sans réétalonnage** ensuite. Valeurs exactes : `configs/estimateurs_etape2.json`. u = log₂(D / D_1×), D_1× = 4 096 000 tokens ; les statistiques sont sur l'échelle d'analyse.

**Plusieurs statistiques.** Procédure de l'étape 1 (section 5.3, point 2 : au plus deux statistiques, sélection ascendante, la seconde gardée si elle réduit le critère d'au moins 20 %), rejouée sur les trois niveaux réunis. Critère de sélection fixé ici : erreur médiane |û − u| (bornée, comme à l'étape 1) d'une régression ajustée sur un niveau et appliquée à un autre, réunie sur les six paires ordonnées de niveaux. Coefficients : moindres carrés sur les 45 modèles.

{{tableau_multi}}

**Statistiques seules et inversion de la perte.** Courbe d'étalonnage de l'étape 1 (moyenne par budget sur les 45 modèles, interpolation linéaire par morceaux vers u, prolongement linéaire aux extrémités ; non étalonnable si les cinq moyennes ne sont pas monotones).

{{tableau_courbes}}

**Estimateur qui ne sait rien** : u = 2 (budget 4×) ; erreur 2, 1, 0, 1, 2 selon le budget.

Estimateurs **décisifs** (section 9) : `multi_brut`, `multi_replie`, `multi_invariant`, et les quatre normes de Frobenius seules (Q, K ; brutes, repliées). Les kurtosis de la matrice de sortie sont **secondaires** (horloge faible de la revue, B4) : rapportées, hors décision. Famille brute : `multi_brut`, `seule:brut:*`. Famille repliée : `multi_replie`, `multi_invariant`, `seule:replie:*`.

## 8. Mesures

Pour chaque estimateur et chaque recette : erreur |log₂(D̂/D)|, médiane et maximum sur les modèles de la recette.

- **Erreurs non bornées et bornées.** La décision porte sur les erreurs **non bornées**. Les erreurs bornées à [0,5× ; 32×] (règle de l'étape 1) sont rapportées à côté, avec le nombre d'estimations ramenées à une borne. Raison : à l'étape 1, deux estimations sur 45 de l'estimateur retenu étaient à une borne, et leur erreur réelle était plus grande que celle affichée (revue, A).
- **Intervalles.** Intervalle à 95 % de la médiane par recette, par rééchantillonnage des groupes de graine de la recette (10 000 tirages, graine 20261118), et probabilité que la médiane dépasse 0,5.
- **Bat la perte.** Sur les modèles des recettes saines réunies : erreur médiane non bornée plus faible que celle de l'inversion de la perte, et intervalle à 95 % de la différence moyenne d'erreur absolue (estimateur − perte, moyennée par groupe de graine, rééchantillonnage des groupes) entièrement négatif.
- **Erreur signée** moyenne par recette et par budget, pour les estimateurs décisifs et la perte.

## 9. Issues, fixées d'avance

Un estimateur **survit sur une recette** si, sur les modèles de cette recette, son erreur médiane non bornée est ≤ 0,5 doublement et son erreur maximale non bornée < 2, et s'il est étalonnable. Les issues sont examinées dans cet ordre ; la première qui s'applique est retenue.

1. **Confirmé hors famille** : un estimateur décisif survit sur A, sur B et sur C, et bat l'inversion de la perte. Mention **« dans la fonction »** si l'un d'eux est de la famille repliée, **« par la jauge »** sinon.
2. **Survie sans avantage hors famille** : un estimateur décisif survit sur A, B et C, aucun ne bat la perte.
3. **Artefact de jauge** : un estimateur de la famille brute survit sur A et sur B et échoue sur C, et aucun estimateur de la famille repliée ne survit sur aucune des trois recettes.
4. **Limité à la famille λ** : un estimateur décisif survit sur A, et aucun ne survit à la fois sur A et sur B.
5. **Rien ne survit** : aucun estimateur décisif ne survit sur aucune des trois recettes.
6. **Issue partielle** : tout autre cas. Le rapport décrit chaque estimateur, recette par recette, sans étiquette ; le résultat de l'étape 1 est alors « non confirmé ».

Conséquences, fixées d'avance :

| Issue | P1 (version de l'étape 2, thèse section 5) | Thèse, section 7 et suite du projet |
|---|---|---|
| Confirmé, dans la fonction | **réfutée** : une statistique invariante porte D d'une recette à l'autre | Résultat positif du papier ; l'étape 3 (P2) s'appuie sur l'estimateur replié |
| Confirmé, par la jauge | non réfutée | Résultat positif, borné aux poids publiés tels qu'entraînés : l'estimateur lit la jauge que laisse AdamW, qu'un export qui replie les gains efface à coût nul. Le papier présente l'estimateur et sa fragilité ensemble |
| Survie sans avantage | réfutée si la famille repliée survit, non réfutée sinon | Les poids portent D hors famille sans rien ajouter à la perte. Carte de l'identifiable, avec cette survie comme résultat |
| Artefact de jauge | non réfutée | Le résultat positif de l'étape 1 est requalifié : une propriété du weight decay sur les gains, pas de la fonction. Le papier devient la carte de l'identifiable, avec la jauge comme résultat |
| Limité à la famille λ | non réfutée | Le résultat de l'étape 1 tient à η fixe : les poids lisent une combinaison de η, λ et D, pas D. Carte de l'identifiable |
| Rien ne survit | non réfutée | La survie de l'étape 1 tenait au tirage des graines ou à la famille. Carte de l'identifiable, avec la jauge comme résultat |
| Partielle | non réfutée, sauf survie d'un estimateur replié sur les trois recettes | Non confirmé ; le rapport dit ce qui manque |

## 10. Analyses secondaires, hors décision

- Les estimateurs secondaires (kurtosis de la matrice de sortie, brute et repliée).
- A contre B, différences appariées par groupe de graine : ce que change η à (D, λ) égaux, pour chaque statistique.
- C contre le niveau ρ = 1 de l'étape 1 (mêmes λ, graines différentes) : ce que change le weight decay des gains, en particulier pour les variables de jauge.
- Déplacement des estimateurs figés sous l'attaque de la partie A (γ × 2, γ × 0,5, repli ; flux résiduel × 2 en exploratoire), sur la grille de l'étape 1.

## 11. Ce que l'étape 2 ne corrige pas

- Taille du modèle, forme de la courbe, taille de lot, recette d'embeddings : fixes.
- Deux graines par recette (trois pour A au mieux).
- L'étalonnage reste celui d'une seule taille de modèle : l'inversion de la perte n'est pas perte(N, D).
- Sous Adam, la jauge n'est pas inerte (`litterature.md`, F) : « vit dans la jauge » décrit ce que lit une statistique, pas un mécanisme sans effet sur l'apprentissage.
- S7 n'est exacte qu'à ε près et n'est pas quotientée : les normes des matrices qui écrivent dans le flux résiduel y restent sensibles.
