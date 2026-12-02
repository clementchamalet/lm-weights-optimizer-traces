# Préenregistrement de l'étape 3

Écrit le 20 novembre 2026, **avant le calcul de la partie A et avant tout entraînement de l'étape 3**. Les préenregistrements précédents ne sont pas modifiés. Tout écart ultérieur va dans `deviations.md`, daté, avec sa raison. Les valeurs exactes de λ sont dans `configs/plan_etape3.yaml` (`scripts/generer_plan_etape3.py`) ; les poids de la combinaison de P3 seront figés dans `configs/estimateurs_etape3.json` à la fin de la partie A, avant le premier entraînement.

## 1. Question

Que disent les embeddings d'entrée sur D, selon leur recette ? Existe-t-il une horloge de D qui ne dépend ni de η ni de λ ?

Deux mécanismes, séparés :

1. **Comptage des tokens jamais vus.** Être vu est un fait binaire. Le nombre de tokens jamais vus dépend de D et des fréquences, pas de l'optimiseur. Ce qui peut dépendre de l'optimiseur, c'est sa **détection sur les poids** : au plancher exp(−ρ) avec weight decay, à l'initialisation sans.
2. **Front de maturation.** Sans weight decay, P2 prédit que l'état d'une ligne, en fonction de la fréquence de son token, se superpose d'un budget à l'autre en fonction de f·D. Sous Adam, un token rare se déplace d'environ η par exposition : le déplacement attendu suit f·D·η si les pas s'ajoutent, f·D·η² en norme s'ils s'ajoutent comme une marche aléatoire. Les recettes E et F (même D, même λ, mêmes graines, η divisé par deux) séparent ces hypothèses.

## 2. Ce qui est déjà connu avant ce document

À dire, parce que la partie A réanalyse des modèles dont une partie des résultats a été vue :

- **Étape 0** (15 modèles, λ = 0,25, ρ de 0,25 à 4) : le comptage préenregistré, sans étalonnage, avec les fréquences de référence et la détection sur les poids (statistique `emb.log2_D_comptage`, lignes brutes), a une erreur signée de −3,03 doublements à 1× et de +0,23 à 16× (`rapports/etape-0.md`, 6.3) ; à ρ = 0,25, 13 673 des 15 215 lignes comptées au plancher avaient été vues. ρ̂ par les poids seuls : erreur relative maximale 1,1 % à ρ ≥ 2, 49 % à ρ < 1 (6.1). Le front, sur les mêmes modèles, ne se superpose pas en f·D (6.2).
- **Étape 1** : `emb.log2_D_comptage` et le front, étalonnés comme des statistiques parmi d'autres, sont classés « mixte ».
- **Étape 2** : les valeurs de `emb.log2_D_comptage` (brutes et sur lignes centrées) et de ρ̂ existent pour A, B et C dans les sorties des runs ; **personne ne les a examinées par recette**, ni avec un autre modèle de comptage, ni avec les fréquences d'entraînement. Le plancher suit Π(1 − ηₜλ) à 5,7·10⁻⁶ près (critère de chaîne 1).
- **Corpus** (propriétés calculées avant ce document, sans modèle : `scripts/compter_fenetres.py`, `frequences/fenetres.npz`) : 483 186 fenêtres d'entraînement, 392 662 de référence ; 49 979 tokens présents dans le corpus d'entraînement, 49 972 dans la référence, sur 50 257.

Le résultat à petit ρ est donc connu d'avance : la détection sur les poids échoue à ρ = 0,25, et le comptage avec elle. Ce que la partie A apporte : le comptage par recette (η, λ et gains qui varient), avec la décomposition détection × fréquences × modèle combinatoire.

## 3. Définitions, sur les poids seuls

Aucune ne lit `normes_init.npy`, `expositions.npz` ni `config.json` : un modèle public ne les a pas. Les versions « exactes », qui lisent les comptes d'exposition, servent seulement au diagnostic et sont nommées comme telles.

- **Lignes.** Matrice d'embedding d'entrée E (V × d ; pour G, la matrice partagée). Ligne centrée w̃ᵥ = wᵥ − moyenne(wᵥ)·1, invariante à la direction nulle S5 ; norme nᵥ = ‖w̃ᵥ‖ (`lignes_replie.npz`). Version brute : nᵥ = ‖wᵥ‖ (`lignes.npz`), rapportée à côté.
- **Niveau de référence** n̂₀ = `plancher_poids(n)` (`src/odometre/stats.py`) : quantile à 0,5 % des normes, puis médiane des lignes entre e^−0,05 et e^0,30 fois ce quantile. Avec weight decay sur les embeddings, c'est le plancher ; sans, c'est le niveau des lignes restées à l'initialisation.
- **État d'une ligne** sᵥ = ln(nᵥ / n̂₀). Invariant aux symétries S1 à S6 et, comme rapport de deux normes, à l'échelle S7.
- **Détection « jamais vu » sur les poids** : |sᵥ| < 0,15 (`au_plancher`, tolérance de l'étape 0). n̂ = nombre de lignes détectées. Version exacte : n = nombre de tokens de compte d'entrée nul.
- **Courbe médiane** : médiane de sᵥ par classe de 0,25 décade de log₁₀ f_ref, au moins 30 tokens par classe (`courbe_mediane`), tokens de fréquence de référence nulle exclus. f_ref = comptes du corpus de référence / total.
- **Front** x_f(s\*) : log₁₀ f_ref où la courbe médiane franchit s\* en montant pour la première fois, en partant de la classe la plus rare, par interpolation linéaire entre centres de classes ; indéfini si la première classe est déjà au-dessus de s\* ou si s\* n'est jamais franchi. **s\* = 0,25** pour la décision ; 0,1 et 0,5 en contrôle de forme.

## 4. Partie A : analyse seule des 88 modèles existants

Modèles : les 53 des étapes 0 et 1 (« grille » : η = 2·10⁻³, λ varie, ρ de 0,16 à 4), A (15), B (10), C (10). Tous ont des embeddings non liés avec weight decay. Script : `scripts/analyser_etape3_a.py`, écrit après ce document et avant son exécution.

**A.1. ρ̂ par les poids seuls.** ρ̂ = ln(σ_init·√d / n̂₀) sur les lignes brutes, σ_init = 0,02 supposé connu (estimateur en deux temps de l'étape 0). Par recette : erreur absolue |ρ̂ − ρ| et relative |ρ̂/ρ − 1|, médiane et maximum, et en fonction de ρ. Version exacte (médiane des lignes de compte nul) et version référence (lignes absentes du corpus de référence) à côté. **Critère** : « ρ se lit sur les poids » dans une recette si l'erreur relative maximale est ≤ 5 % sur ses modèles de ρ ≥ 1.

**A.2. Comptage, sans aucun étalonnage.** D̂ résout M(D̂) = n̂, par dichotomie en log D entre 10³ et 10¹³ tokens. Trois modèles M du nombre attendu de tokens jamais vus après D tokens d'entrée :

| Modèle | M(D) | Données |
|---|---|---|
| jetons | Σᵥ exp(−fᵥ·D) (`D_par_comptage`, celui de l'étape 0) | fᵥ : fréquences de jetons |
| fenêtres | Σᵥ (1 − pᵥ)^(D/256) | pᵥ : fraction des fenêtres de 256 tokens d'entrée qui contiennent v (prend en compte la répétition d'un token rare dans un même document) |
| exact | Σᵥ C(N − nᵥ, k) / C(N, k), k = D/256 | N fenêtres du corpus d'entraînement, nᵥ fenêtres qui contiennent v : espérance exacte du tirage sans remise de l'entraînement |

Si n̂ ≤ M(+∞) (tokens de fréquence nulle), D̂ = +∞ et l'erreur est infinie.

Variantes, toutes calculées sur les 88 modèles :

| Estimateur | Modèle | Fréquences | Détection | Rôle |
|---|---|---|---|---|
| `comptage:jetons:ref` | jetons | référence | poids seuls, lignes centrées | **décisif** (cas réaliste) |
| `comptage:fenetres:ref` | fenêtres | référence | poids seuls, lignes centrées | **décisif** (cas réaliste) |
| `comptage:jetons:ref:brut` | jetons | référence | poids seuls, lignes brutes | rapporté (statistique de l'étape 0) |
| `comptage:jetons:train`, `comptage:exact:train` | jetons, exact | entraînement | poids seuls | cas idéal des fréquences |
| `…:oracle` (quatre) | jetons, fenêtres (référence) ; jetons, exact (entraînement) | | comptes exacts | borne de la détection |

L'oracle exact sur le corpus d'entraînement borne ce que la méthode peut faire : il ne garde que le hasard du tirage.

Mesures par recette (grille, A, B, C) et par budget : erreur |log₂(D̂/D)| non bornée, médiane et maximum, erreur signée moyenne. Sensibilité aux fréquences : `comptage:jetons:ref` recalculé avec les fréquences du premier quart et du premier seizième du corpus de référence. Diagnostic de la détection : faux positifs (lignes détectées mais vues) et lignes manquées (jamais vues, non détectées), en fonction de ρ.

**A.3. Grand D.** Avec les fréquences de référence, nombre attendu de tokens jamais vus **informatifs** (de fréquence de référence non nulle), M(D) − M(+∞), en fonction de D ; D_sat, le D où il tombe sous 10 tokens, pour les trois tailles de référence. Au-delà, le comptage ne dit plus que « D ≥ D_sat ».

**A.4. Poids de la combinaison de P3**, figés à la fin de la partie A (section 8).

## 5. Partie B : recettes, graines, coût

Chaque recette à 5 budgets (1× à 16×, 4,1 à 65,5 M tokens), deux graines jamais utilisées. λ du niveau ρ = 1 de l'étape 1, identique pour E, F, G à budget égal. Gains avec weight decay. Le reste est la recette de `configs/etape0.yaml` ; code d'entraînement inchangé (`src/odometre` identique au commit `08b0b76`).

| Recette | η_pic | Embeddings d'entrée | Fichier | Ce qu'elle teste |
|---|---|---|---|---|
| E | 2·10⁻³ | non liés, sans weight decay | `configs/etape3_sans_wd_emb.yaml` | lignes jamais vues à l'initialisation exacte, front, comptage |
| F | 1·10⁻³ | non liés, sans weight decay | idem | mêmes graines et mêmes (D, λ) que E : variable de superposition |
| G | 2·10⁻³ | liés, weight decay | `configs/etape3_lies.yaml` | P2 prédit ni plancher, ni front, ni tokens jamais vus détectables |

Chaque fichier ne diffère de `configs/etape0.yaml` que par `wd_emb` ou `lie` (test `tests/test_etape3.py`).

**Graines.** 1000 × échelle + budget, échelles 6 et 7 (6001 à 6016, 7001 à 7016). La consigne demandait 5000 + budget et 6000 + budget ; les graines 5001 à 5016 ont servi à la recette A de l'étape 2 (`deviations.md`, E32). À budget et échelle égaux, E, F et G forment un **groupe de graine** : même ordre des données ; E et F ont toute leur initialisation en commun ; G partage celle des embeddings, des positions et des blocs (test `test_lies_initialisation_partagee_avec_non_lies`).

**Ordre et coût.** Échelle 6 (15 runs, 93 unités), puis échelle 7 (15 runs, 93 unités) ; dans une échelle, budgets croissants, E, F, G à chaque budget. Au débit de l'étape 2 (7,44 min par unité) : environ 23 h ; G a 12,9 M paramètres de moins. **Limite : 40 h d'entraînement cumulé**, appliquée par `scripts/lancer.py`. Minimum pour analyser : les deux échelles complètes pour les trois recettes.

**Santé** (critères S1 à S4 de l'étape 2, par recette, `scripts/sante_etape1.py` sur `configs/plan_etape3.yaml`) : perte d'évaluation sous l'entropie unigramme ; décroissance stricte avec le budget ; bruit entre graines sous le plus petit écart entre budgets adjacents ; pertes finies. `scripts/enchainer_etape3.py` contrôle S1, S2, S4 après l'échelle 6 et S1 à S4 après l'échelle 7 ; un contrôle échoué arrête l'enchaînement et la décision revient à l'auteur. Une recette malsaine est rapportée avec et sans elle ; aucune issue ne la compte comme une recette où un estimateur survit.

## 6. Chaîne de mesure cassée

Aucun résultat de la partie B n'est interprété avant correction si, pour un run :

1. **E et F** : une ligne de compte d'entrée nul diffère de son initialisation au bit près (initialisation reconstruite sur CPU à partir de la graine, comme dans `odometre.entrainer`), ou les normes de l'initialisation reconstruite diffèrent de `normes_init.npy` au bit près. **G** : seule la seconde condition (le plancher n'y est pas attendu ; c'est une mesure, section 7) ;
2. la somme des comptes d'entrée diffère de pas × lot × contexte ;
3. le ρ journalisé s'écarte de λ·Σηₜ attendu pour la recette (`rho_par_budget` du plan) de plus de 10⁻⁹ en valeur relative ;
4. **appariement** : dans un groupe de graine, les comptes d'exposition diffèrent entre E, F et G, ou `normes_init.npy` diffère entre E, F et G ; ou η_pic, λ, `wd_emb` et `lie` de `config.json` ne sont pas ceux du plan ;
5. le code d'entraînement du commit du run (`src`, `configs/etape0.yaml`, `uv.lock`, `pyproject.toml`) diffère de celui du commit `08b0b76` ; ou les deux fichiers de recette de l'étape 3 n'ont pas l'empreinte qu'ils ont au commit qui introduit ce document ; ou aucun passage réussi de la suite de tests n'est enregistré pour ces empreintes ;
6. le run n'a pas de trace de lancement (`runs/<nom>/lancement.json`).

## 7. Mesures de la partie B

**Comptage** sur E, F, G : les mêmes estimateurs qu'en A.2. Sur E et F, les lignes jamais vues sont exactement à l'initialisation : la détection lit l'amas de l'initialisation (n̂₀), et un token vu peu de fois, ou seulement en fin de courbe quand ηₜ est petit, reste près de cet amas. **Dépendance à η** : différence appariée moyenne de log₂ D̂, F − E, par groupe de graine (décisive) ; B − A rapportée (η et ρ y changent ensemble).

**Front et superposition** (E et F, 20 modèles). Régression x_f(0,25) = c − b·log₁₀ D − a·log₁₀ η_pic ; intervalles à 95 % de â et b̂ par rééchantillonnage des 10 groupes de graine. Prédictions : b = 1 dans les trois cas ; a = 0 (f·D, P2), a = 1 (f·D·η, pas qui s'ajoutent), a = 2 (f·D·η², marche aléatoire). Classement :

- **f·D** si IC(â) ⊂ [−0,5 ; 0,5] et IC(b̂) ⊂ [0,5 ; 1,5] ;
- **f·D·η** si IC(â) ⊂ [0,5 ; 1,5] et IC(b̂) ⊂ [0,5 ; 1,5] ;
- **f·D·η²** si IC(â) ⊂ [1,5 ; 2,5] et IC(b̂) ⊂ [0,5 ; 1,5] ;
- **pas de front** si x_f(0,25) est indéfini pour plus de 2 des 20 modèles ;
- **non résolu** sinon (valeurs et intervalles rapportés).

Contrôle de forme, hors décision : â et b̂ à s\* = 0,1 et 0,5. Courbes rapportées en figure, en fonction de f, de f·D et de f·D·η. Sur les 88 modèles avec weight decay et sur G, x_f et sa pente en log D sont rapportés sans critère.

**Estimateur de D par le front.** u = log₂(D / D_1×) = α + β·x_f(0,25), moindres carrés sur les 10 modèles de E ; appliqué à F **sans réétalonnage** (`front`, décisif). Variante secondaire, η supposé connu : x_f(0,25) + log₁₀(η_pic / 2·10⁻³) à la place de x_f (`front_eta`, l'hypothèse f·D·η). Prédiction sous f·D·η : `front` sous-estime D d'un doublement sur F. Erreurs sur E (dans l'échantillon) rapportées.

**G : embeddings liés.**
- G1, plancher : médiane, sur les lignes de compte nul, du rapport norme finale / norme initiale (`normes_init.npy`, diagnostic) comparée à Π(1 − ηₜλ). « Pas de plancher » si l'écart relatif dépasse 10⁻² sur chaque modèle de G.
- G2, détection : aire sous la courbe ROC (AUC) qui sépare les tokens jamais vus des tokens vus, parmi les tokens de fréquence de référence non nulle, pour deux scores lus sur les poids seuls : −|sᵥ| (proximité de l'amas n̂₀), et un score à la Magikarp, cos(w̃ᵥ − m, r − m), m moyenne des lignes centrées, r moyenne des lignes des tokens absents du corpus de référence. « Non détectables » si les deux AUC sont ≤ 0,7 sur chaque modèle de G. Les mêmes AUC sont rapportées pour E, F et les 88 modèles.
- G3, comptage : les deux comptages décisifs échouent sur G (médiane > 0,5 ou maximum ≥ 2).
- G4, front : x_f et sa pente en log D sur G, rapportés.

## 8. P3 : chaque estimateur par les embeddings contre la perte

**Perte** : l'estimateur `perte` figé de l'étape 2 (`configs/estimateurs_etape2.json`, courbe d'étalonnage sur les 45 modèles de la grille), sans réétalonnage. Sur G, la perte vient d'une autre architecture (12,9 M paramètres de moins) : c'est un premier cas de perte non comparable.

**Bat la perte** (définition de l'étape 2) : sur l'ensemble de modèles concerné, erreur médiane non bornée plus faible que celle de la perte, et intervalle à 95 % de la différence moyenne d'erreur absolue (estimateur − perte, moyennée par groupe de graine, rééchantillonnage des groupes) entièrement négatif.

**Combinaison, règle fixée ici** : moyenne pondérée de log₂ D̂ de l'estimateur et de la perte, poids inversement proportionnels à l'erreur quadratique moyenne signée de chacun. Pour un comptage et pour la perte, cette erreur est mesurée sur les 35 modèles A, B, C (hors de l'étalonnage de la perte) par le script de la partie A et figée dans `configs/estimateurs_etape3.json` avant le premier entraînement ; pour `front`, sur E (son étalonnage, donc optimiste). Une estimation non finie laisse la combinaison à l'autre estimateur. **Complète la perte** : la combinaison bat la perte au sens ci-dessus.

Ensembles de décision : E ∪ F ∪ G pour les deux comptages décisifs ; F pour `front`. Rapportés en plus, exploratoires : grille, A, B, C pour les comptages (la combinaison y est évaluée sur ses propres données d'étalonnage pour A, B, C).

**Verdict de P3 pour les embeddings** : réfutée si aucun estimateur décisif par les embeddings ne bat la perte ni ne la complète sur son ensemble de décision ; non réfutée sinon, avec le nom de l'estimateur.

## 9. Intervalles

Erreurs **non bornées** (une estimation infinie a une erreur infinie). Pour chaque estimateur et chaque ensemble : médiane, intervalle à 95 % de la médiane et probabilité qu'elle dépasse 0,5, par rééchantillonnage des groupes de graine (10 000 tirages, graine 20261120). Groupes : (budget, échelle). Les 53 modèles de la grille sont rééchantillonnés par (budget, échelle) comme à l'étape 2. Probabilité de survie conjointe sur toutes les recettes d'une issue, en exploratoire.

## 10. Issues, fixées d'avance

Un estimateur **survit sur une recette** si son erreur médiane non bornée y est ≤ 0,5 doublement et son erreur maximale < 2. L'issue de l'étape 3 réunit quatre composantes.

**Composante 1 : ρ** (partie A.1). « ρ se lit » ou « ρ ne se lit pas » selon le critère de A.1, par recette.

**Composante 2 : comptage**, examinée dans cet ordre :
1. **Horloge combinatoire** : un comptage décisif survit sur chacune des recettes grille, A, B, C, E, F, et l'IC à 95 % de la différence appariée F − E de log₂ D̂ est contenu dans [−0,25 ; 0,25]. Une horloge de D qui ne passe pas par l'optimiseur.
2. **Horloge combinatoire limitée par la détection** : 1 échoue, mais un comptage de référence avec détection exacte (`…:ref:oracle`) survit sur les six recettes. Les fréquences et le modèle suffisent ; c'est la lecture des poids qui échoue (le diagnostic de A.2 dit où : petit ρ, petit η).
3. **Horloge combinatoire limitée aux fréquences d'entraînement** : 1 et 2 échouent, un comptage avec fréquences d'entraînement et détection exacte survit sur les six recettes.
4. **Domaine partiel** : un comptage décisif survit sur au moins une recette, sans 1 à 3. Le rapport dit lesquelles.
5. **Pas d'horloge combinatoire** : sinon.

Dans tous les cas, A.3 dit ce qu'elle devient à grand D : quand presque tous les tokens ont été vus, il ne reste que les tokens absents du corpus et le comptage ne borne plus D que par en dessous. Pour un modèle public, D_sat est fixé par le vocabulaire et par la taille du corpus de référence : on ne peut pas estimer la fréquence d'un token plus rare que 1 / (taille de la référence).

**Composante 3 : front** : f·D, f·D·η, f·D·η², non résolu ou pas de front (section 7). Si f·D·η ou f·D·η² : « le front lit l'exposition pondérée par le taux, pas D ».

**Composante 4 : liés** : **rien** si G1, G2 et G3 tiennent ; **signal résiduel** sinon, en nommant ce qui reste.

Conséquences, fixées d'avance :

| Composante | Issue | P2 | Thèse, section 7 et article |
|---|---|---|---|
| ρ | se lit (ρ ≥ 1) | branche 1 confirmée hors de la famille λ (η, λ, gains varient) | ρ entre dans la carte comme la grandeur lue sans hypothèse, à ρ ≥ 1 |
| ρ | ne se lit pas | branche 1 réfutée hors famille | carte : ρ seulement dans la famille de l'étape 0 |
| comptage | horloge combinatoire | — (P2 ne la prévoyait pas) | **résultat positif de l'article** : une horloge de D indépendante de η et λ, avec son domaine (jusqu'à D_sat) et sa dépendance au corpus de référence |
| comptage | limitée par la détection | — | résultat positif conditionnel : D est dans les poids par le comptage, la lecture sur les poids seuls est le verrou ; l'article chiffre où elle tient |
| comptage | limitée aux fréquences d'entraînement | — | le comptage dépend de ce que l'extérieur ne connaît pas ; il entre dans la carte comme limite |
| comptage | domaine partiel ou pas d'horloge | — | carte de l'identifiable sans horloge combinatoire |
| front | f·D | branche 2 confirmée | horloge du front : D à fréquences connues, sans connaître η |
| front | f·D·η ou f·D·η² | branche 2 réfutée telle qu'écrite ; réécrite : le front lit f·D·η (ou f·D·η²) | le front donne D seulement si η est connu ; l'article le présente comme la même confusion que la recette B de l'étape 2 |
| front | non résolu ou pas de front | branche 2 réfutée | carte : pas de lecture par le front |
| liés | rien | branche 3 confirmée | les modèles liés (open-sci-ref, SmolLM3) n'ont aucune horloge d'embedding : validation publique limitée à P1 |
| liés | signal résiduel | branche 3 réfutée | ce qui reste est décrit et entre dans la carte |

P2 est **réfutée** si une de ses trois branches l'est ; le rapport dit laquelle. P3 : verdict de la section 8.

## 11. Ce que l'étape 3 ne corrige pas

- Une taille de modèle, un vocabulaire (GPT-2, 50 257 tokens), un corpus (OpenWebText), une courbe de taux (cosinus jusqu'à zéro), AdamW, un lot de 16 × 256.
- **Référence de même distribution que l'entraînement** (`deviations.md`, E4) : c'est le cas favorable pour les fréquences. La sensibilité à la taille de la référence est mesurée (A.2) ; à une autre distribution, non.
- Deux graines par recette dans la partie B ; la grille de la partie A n'a qu'un η.
- Le comptage suppose un tirage des fenêtres uniforme sans répétition (passage unique) ; plusieurs époques ou un mélange de sources pondéré le changeraient.
- La perte de comparaison reste étalonnée sur les mêmes données que les modèles testés ; seul G change l'architecture.
