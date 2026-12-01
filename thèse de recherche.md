# Thèse de recherche

**Les poids d'un LLM fini se souviennent-ils de la durée de son entraînement ?**

Document de cadrage du projet. État de la littérature vérifié au 18 novembre 2026. P1 et les critères de l'étape 1 ont été réécrits le 15 novembre 2026, avant tout entraînement de l'étape 1 (`deviations.md`, E12). Révision du 18 novembre 2026, après l'étape 1 et sa revérification, avant tout entraînement de l'étape 2 : verdict de P1 et P1 réécrite sur des statistiques invariantes (section 5), ordre des étapes (6.1), précaution d'invariance rendue concrète (6.2), Power Lines (6.5), un facteur de confusion (9) ; `deviations.md`, E20 et E22. Révision du 20 novembre 2026, après l'étape 2 : verdict de P1 (section 5) et issue de l'étape 2 (section 7) ; `deviations.md`, E27. Révision du 20 novembre 2026, avant l'étape 3 : verdict de P3 (section 5), décision sur la survie de l'étape 2 (section 7), carte de l'identifiable (`carte.md`) ; `deviations.md`, E29 à E31 Révision du 21 novembre 2026, après l'étape 3 : verdicts de P2 et de P3 pour les embeddings (section 5), issue de l'étape 3 (section 7) ; `deviations.md`, E35 et E36. Révision du 21 novembre 2026, après la revue de l'étape 3 et avant l'étape 4 : verdict de P2 et section 7 réécrits (revue, R1, R2, R4), étape 4 réorientée vers la loi du front et la forme de la courbe, validation sur modèles publics renvoyée à l'étape 5 (6.1) ; `deviations.md`, E37 et E39. Révision du 22 novembre 2026, après l'étape 4 : verdicts de P2 (branche front) et de P3 pour le front (section 5), issue de l'étape 4 (section 7) ; `deviations.md`, E45. Révision du 29 novembre 2026, après l'étape 5 : C3 tranchée (4.3), verdicts de P2 sur les modèles publics (section 5), issue de l'étape 5 (section 7) ; `deviations.md`, E52. Révision du 30 novembre 2026, après l'étape 6 et sa revue : un second code public (4.3), verdicts de P2 sur le mécanisme du front, le lot et OLMo 7B April 2024 (section 5), issue de l'étape 6 (section 7) ; `deviations.md`, E59.

---

## 1. Résumé

Un modèle de langage publié est un fichier de poids. Ce projet demande ce que ce fichier retient de la quantité d'entraînement qui l'a produit : peut-on, sans données ni journal d'entraînement, estimer le nombre de tokens vus par un modèle fini ?

La réponse n'est pas évidente. L'optimiseur AdamW se comporte comme une moyenne glissante des mises à jour récentes : il oublie le début de l'entraînement. Mais la perte, qui est une fonction des poids, continue de baisser bien au-delà de cette fenêtre d'oubli. La durée est donc inscrite quelque part dans les poids ; la question est de savoir si une statistique calculée sur les poids seuls peut la lire, dans quelles conditions, et avec quelle précision.

Le projet produit une carte de ce qui est identifiable et de ce qui ne l'est pas, validée par des entraînements contrôlés puis par des modèles publics.

## 2. Question de recherche

> À partir des seuls poids d'un modèle de langage entraîné jusqu'au bout, peut-on estimer le nombre de tokens vus pendant son pré-entraînement ? Sous quelles recettes d'entraînement cette information est-elle lisible, et sous lesquelles est-elle effacée ?

**Grandeur estimée.** `D` = nombre de tokens traités par des mises à jour de gradient pendant un pré-entraînement à partir de zéro. Le calcul d'entraînement s'en déduit par l'approximation usuelle `C ≈ 6 · N · D`, où `N` est le nombre de paramètres, lisible directement dans les poids.

**Hors périmètre.** Les modèles obtenus par distillation, élagage ou fusion d'un autre modèle, les pré-entraînements poursuivis et le post-entraînement : `D` y est mal défini. Ils sont traités comme facteurs de confusion (section 9), pas comme cibles.

## 3. Pourquoi la question compte

1. **Science de l'entraînement.** On sait décrire comment les poids évoluent pendant l'entraînement ; on sait mal ce qu'un modèle fini conserve de sa trajectoire. La question relie la dynamique d'AdamW, les spectres de matrices de poids et la statistique des tokens rares.
2. **Budgets non divulgués.** Le nombre de tokens d'entraînement n'est pas toujours publié. Epoch AI le signale pour les modèles fermés, dont il ne peut pas estimer le rapport tokens par paramètre ; pour des modèles à poids ouverts sans taille de jeu publiée, il déduit les tokens du calcul estimé par `C = 6·N·D` ([tokens par paramètre](https://epoch.ai/data-insights/training-tokens-per-parameter)). Pour 11 modèles, dont GPT-4o et Claude 3.5 Sonnet, il impute le calcul d'entraînement à partir de scores de benchmarks ([tendances de calcul en Chine](https://epoch.ai/data-insights/china-compute-trends)).
3. **Gouvernance du calcul, en arrière-plan.** Des règles s'expriment en calcul d'entraînement, comme le seuil de 10^25 FLOP de l'article 51(2) de l'AI Act européen ([rapport du JRC](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC143255/JRC143255_01.pdf)). Vérifier le calcul dépensé pour un entraînement figure parmi les problèmes ouverts de la gouvernance technique : les approches envisagées ne sont pas praticables aujourd'hui à grande échelle ([Open Problems in Technical AI Governance](https://arxiv.org/pdf/2407.14981), section 5.2.2). Le projet ne promet pas d'outil d'audit : la plupart des modèles concernés sont fermés. Ce point reste une section d'implications.

## 4. Cadre théorique

### 4.1 AdamW comme moyenne glissante

Avec un weight decay découplé, chaque pas multiplie les poids par `(1 − ηₜ·λ)`, où `ηₜ` est le taux d'apprentissage et `λ` le weight decay. Les poids sont alors une moyenne glissante exponentielle des mises à jour récentes, sur une fenêtre d'environ `1 / (η·λ)` pas ([Wang & Aitchison, ICML 2025](https://proceedings.mlr.press/v267/wang25b.html)).

Ordre de grandeur : avec `η = 3·10⁻⁴` et `λ = 0,1`, la fenêtre vaut environ 33 000 pas au pic du taux d'apprentissage.

### 4.2 La variable clé : ρ

On définit la **profondeur d'oubli**

```
ρ = λ · Σₜ ηₜ
```

C'est le nombre de « durées de mémoire » écoulées pendant l'entraînement. Un paramètre qui ne reçoit jamais de gradient finit à `w_final ≈ w_initial · exp(−ρ)`.

- Si `ρ` est petit, les poids gardent la trace de toute la trajectoire.
- Si `ρ` est grand, la contribution des premières mises à jour est effacée et les statistiques de norme tendent vers un équilibre fixé par `η` et `λ`, pas par `D`.

La forme de la courbe de taux d'apprentissage entre dans `ρ` par la somme : une décroissance en cosinus vers zéro et un palier suivi d'une chute rapide ne donnent pas le même `ρ` pour le même nombre de pas.

### 4.3 Les embeddings comme cas particulier

Dans un modèle à embeddings d'entrée **non liés**, la ligne d'un token ne reçoit de gradient qu'aux pas où ce token apparaît dans le batch.

- Pour un token rare de fréquence `f`, le nombre d'expositions vaut environ `f · D`.
- Pour un token fréquent, présent dans chaque batch, il plafonne au nombre de pas.
- Le terme de momentum d'Adam prolonge chaque exposition sur quelques pas : c'est un facteur constant par exposition, qui ne change pas le compte.

Les fréquences des tokens s'étalent sur plus de six ordres de grandeur (loi de Zipf). Une seule matrice d'embeddings contient donc des lignes à tous les stades de maturation.

Trois recettes donnent trois comportements :

| Recette | Ce que les lignes rares enregistrent |
|---|---|
| Non liés, weight decay appliqué aux embeddings | Les tokens jamais vus décroissent en `exp(−ρ)` : leur norme donne `ρ`. Les tokens rares reflètent la récence de leur dernière exposition plus que leur nombre. |
| Non liés, sans weight decay sur les embeddings | Les lignes accumulent leurs expositions sans oubli : leur état dépend de `f · D`. |
| Liés (même matrice en entrée et en sortie) | Chaque ligne reçoit un gradient à chaque pas par la couche de sortie : plus de gradient creux, plus d'odomètre. |

OLMo 2 relève de la deuxième recette : son article indique que le weight decay est désactivé sur les embeddings ([2 OLMo 2 Furious](https://arxiv.org/html/2501.00656v3), section 3.4.2).

Une quatrième recette est possible : un weight decay appliqué seulement aux lignes présentes dans le batch. Les lignes jamais vues restent alors à leur valeur initiale et chaque ligne décroît en proportion de ses expositions. [Fishing for Magikarp](https://arxiv.org/abs/2405.05417) (p. 6–7) attribue ce comportement à Pythia, alors que la configuration et le code gpt-neox actuel indiquent un weight decay de 0,1 sur toute la matrice. Contradiction **tranchée par la mesure à l'étape 5** (`rapports/etape-5.md`, section 4) : les lignes jamais vues de Pythia décroissent en exp(−λ·Σηₜ), à 0,3 % près, sur trois tailles et 24 checkpoints. Pythia relève de la première recette ; la quatrième n'est observée sur aucun modèle étudié. L'étape 6 ajoute un second code public : les lignes jamais vues d'OLMo 7B April 2024 décroissent elles aussi en exp(−λ·Σηₜ), à 0,05 % près sur 10 checkpoints, avec la courbe telle que codée (`rapports/etape-6.md`, section 5).

Le mécanisme de la première recette est déjà vérifié expérimentalement par [Liu et al., 2026](https://arxiv.org/abs/2611.04449) : à taux d'apprentissage constant, des lignes jamais vues décroissent selon `(1 − ηλ)^pas` à cinq chiffres significatifs (annexe A) ; et sur un modèle public fini, OLMoE-1B-7B, l'amas des lignes quasi nulles correspond à une décroissance cumulée de 26,3 en logarithme, « cohérente en ordre de grandeur » avec `Σ ηₜ·λ ≈ 26–27` calculé sur la courbe publiée (section 2.2 et annexe A). L'article va de la recette vers le plancher ; il ne s'en sert pas pour estimer `ρ` ni une durée, et ne compare pas des budgets.

### 4.4 Identifiabilité

Les poids ne peuvent identifier que certaines combinaisons : `ρ` (un produit de `λ`, `η` et du nombre de pas) et `f · D` (qui suppose de connaître les fréquences des tokens rares dans les données d'entraînement). Passer de ces quantités à `D` demande des hypothèses sur la recette. Chiffrer ce que coûtent ces hypothèses fait partie du résultat.

## 5. Hypothèses

**P1 — Oubli.** Les statistiques de norme et d'échelle spectrale d'un modèle fini lisent la recette, pas la durée. Sur une grille qui croise le budget `D` et la profondeur d'oubli `ρ` à `η` fixe (donc `log ρ = log λ + log D + constante`), chaque statistique est comparée à quatre modèles : fonction de `log D` seul, de `log ρ` seul, de `log λ` seul, fonction des deux variables. P1 prédit que les normes sont décrites par `ρ`, par `λ` ou par les deux, et qu'aucune n'est une fonction de `D` seul.
*Réfutée si* une statistique de norme ou d'échelle spectrale est classée « horloge de durée » par la règle préenregistrée (`preenregistrement-etape-1.md`, section 5) et permet d'estimer `D` à recette non vue.

Version antérieure, retirée le 15 novembre 2026 : « réfutée si ces statistiques séparent encore les budgets à `ρ` constant ». À `η` fixe, tenir `ρ` constant impose `λ ∝ 1/D` : une statistique qui sépare les budgets à `ρ` constant peut lire `λ` sans rien savoir de `D`. Ce critère ne distinguait donc pas les deux.

**Verdict de l'étape 1 : non réfutée par le critère préenregistré** (`rapports/etape-1.md`, section 1). Ce que recouvre ce verdict (revue de l'étape 1, B3) : la norme de Frobenius brute de W_Q est classée « horloge de durée », et c'est elle, ou celle de W_K, que retient le seul estimateur qui survit ; sa version repliée, ‖W_Q·diag(γ)‖ avec γ le gain de la LayerNorm qui alimente Q, K et V, est classée « mesure de la recette » et n'estime plus `D`. La norme brute n'est pas une propriété de la fonction : (γ, W_Q, W_K, W_V) → (cγ, W_Q/c, W_K/c, W_V/c) la change sans changer une sortie. Le critère des étapes 0 et 1 n'exigeait pas l'invariance que demandait la section 6.2 ; le verdict ne dit donc rien de ce que lit la fonction.

**P1 pour les étapes suivantes** (réécrite le 18 novembre 2026, avant tout entraînement de l'étape 2 ; `deviations.md`, E22). Les statistiques de norme et d'échelle spectrale **invariantes aux symétries exactes du réseau** (jeu replié, `preenregistrement-etape-2.md`, section 2) lisent la recette, pas la durée. *Réfutée si* un estimateur qui n'utilise que le jeu replié, figé sur la grille de l'étape 1, estime `D` sur les trois recettes hors famille de l'étape 2 (critère « survit » de `preenregistrement-etape-2.md`, section 9). Les statistiques qui ne sont pas invariantes (normes brutes, gains de LayerNorm, ligne moyenne de la matrice de sortie) sont rapportées comme **variables de jauge** : ce qu'elles lisent renseigne sur l'optimiseur, pas sur la fonction apprise, et un export peut les changer à coût nul.

**Verdict de l'étape 2 : réfutée par le critère préenregistré, au seuil** (`rapports/etape-2.md`, sections 1 et 7). L'estimateur replié qui combine la kurtosis de la matrice de sortie et l'α de Hill de la seconde matrice du MLP survit sur A, B et C, avec une erreur médiane juste sous 0,5 doublement sur chacune ; par rééchantillonnage des groupes de graine, la survie conjointe est moins probable que son contraire. Les normes repliées de Q et de K, elles, lisent la recette (elles échouent sans weight decay des gains). Le verdict dit qu'une statistique de la fonction porte de l'information sur `D` hors de la famille de l'étape 1 ; il ne dit pas que cette information est utilisable : elle ne bat pas la perte.

**P2 — Deux horloges résiduelles.** Dans les embeddings d'entrée non liés :
- avec weight decay, la norme plancher des tokens jamais vus permet d'estimer `ρ` ;
- sans weight decay, la courbe « état de la ligne en fonction de la fréquence du token » se décale avec `D`, et les courbes de modèles de budgets différents se superposent une fois tracées en fonction de `f · D` ;
- avec embeddings liés, aucun des deux signaux n'existe.

*Réfutée si* les courbes ne se superposent pas, ou si le plancher ne suit pas `exp(−ρ)`.

**Verdict de l'étape 3 (21 novembre 2026) : réfutée sur ses trois branches** (`rapports/etape-3.md`, sections 1, 2.1, 5 et 6).
- Plancher : le critère préenregistré (erreur relative maximale ≤ 5 % à `ρ` ≥ 1) n'est atteint que sur la recette A. Mais `ρ` se lit par les poids seuls à environ 15 % près au pire, et à moins de 1 % à 14 % en médiane selon la recette ; l'erreur est un biais de l'estimation du plancher dû aux faux positifs, plus fort à petit η ; la version exacte tient partout (revue de l'étape 3, R3).
- Front : **réfutée telle qu'écrite** (superposition en `f · D`). La position du front dépend de η, et seulement par `D · η²` (revue de l'étape 3, R1, exploratoire : un contraste de deux valeurs de η) ; la règle préenregistrée l'a classée « non résolu » parce que la pente en log D vaut environ 1,4 et non 1. Branche réécrite : **la position du front suit `D · η²`**, testée hors échantillon à l'étape 4 (`preenregistrement-etape-4.md`). **Verdict de l'étape 4 (22 novembre 2026) : confirmée hors échantillon, sur un troisième η** (`rapports/etape-4.md`, sections 1 et 3). La loi figée sur E et F prédit le front de H (η doublé) à quelques centièmes de décade, sous le seuil fixé de 0,10. Sous palier puis chute (W), la grandeur que suit le front n'est pas η_pic²·D mais tokens par pas × Σηₜ², soit `D · ⟨η²⟩`, qui vaut `D · η²` au cosinus à un facteur près. Le lot étant fixe, la part « tokens par pas » n'est pas testée.
- Embeddings liés : pas de plancher, mais les tokens jamais vus sont parfaitement détectables, par l'écart à l'amas et par un score à la Magikarp.

**Verdict de l'étape 5 (29 novembre 2026), modèles publics et lot** (`rapports/etape-5.md`, section 1).
- Plancher : **tient sur un modèle public**. Sur Pythia (70M, 160M, 410M), la version exacte (lignes alignées sur `step0`) lit ρ = λ·Σηₜ à 0,3 % près au pire, sur 24 checkpoints et ρ de 0,01 à 7,4. La version poids seuls échoue (−64 à −88 % au dernier checkpoint) : Pythia n'a qu'environ 240 lignes jamais vues, trop peu pour elle.
- Front, facteur du lot (L, lot divisé par deux à tokens égaux) : Σηₜ² seul est rejetée (écart médian 0,32 décade) ; tokens par pas × Σηₜ² colle en médiane (0,034 décade) mais n'est pas retenue par la règle (borne haute de l'IC 0,106 pour un seuil de 0,10, à cause du budget 1×) : **issue AUCUNE DES DEUX** ; le facteur « tokens par pas » reste ouvert au sens de la règle.
- Front sur un modèle public (OLMo 2 1B, début d'entraînement) : **non testable** (DOMAINE TROP ÉTROIT). Avec 2,1 M de tokens par pas, aucune transition en fréquence n'apparaît dans le domaine où les fréquences sont fiables ; le front, s'il existe, est à des fréquences qu'on ne sait pas estimer. Exploratoire : le niveau commun de s y suit Σηₜ² à 9 % près, comme une marche aléatoire de pas proche de η par coordonnée.

**Verdict de l'étape 6 (30 novembre 2026), mécanisme du front, lot et second code public** (`rapports/etape-6.md`, section 1 ; revue : `verifications/revue-etape-6.md`).
- Front, mécanisme : **les deux prédictions de la marche aléatoire sont retenues**, chacune contre une concurrente fixée d'avance. Avec d = 512, le front est celui de E au même Q (écart médian 0,047 décade, borne haute de l'IC 0,096, à cause du budget 1×) ; avec σ_init doublé sur tout le réseau, il est celui de Q / 4 (0,004 décade, au plus 0,014). La branche front de P2 devient une loi prédite : **e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², indépendante de d**.
- Front, lot : β̂ = 0,78 [0,77 ; 0,79] sur trois lots (2 048, 4 096, 8 192 tokens par pas) : **tokens par pas × Σηₜ² retenue** au sens de la tolérance préenregistrée ([0,75 ; 1,25]) ; l'exposant exact 1 est exclu. Budget par budget, β̂ monte de 0,58 (1×) à 0,96 (8×) : le lot compte comme le dit la loi à grand budget, moins que proportionnellement à petit budget. Exploratoire, après tous les résultats et sans paramètre ajusté (`rapports/adam.md`, `deviations.md`, E61) : chaque pas où un token est présent donne à sa ligne une impulsion d'Adam de 5,84 η par coordonnée, réduite quand ces pas se rapprochent. Ce modèle prédit la croissance par pas de présence (1,07 fois la prédiction en médiane sur 66 runs), les fronts (0,084 décade derrière en médiane) et β = 0,79 (0,58 → 0,95 par budget) ; sans le recouvrement, β = 1,00 partout. La cause du β < 1 des petits budgets serait donc la mémoire d'Adam ; c'est une lecture exploratoire. Le retard du modèle, qui grandit avec le nombre de pas de présence, suggère une petite composante cohérente du gradient. Le plancher se lit aussi sans `step0`, par les seules lignes de remplissage et la norme d'initialisation publiée (0,32 % près à ρ ≥ 1). La règle de l'étape 5 appliquée au lot doublé seul ne retient aucune des deux ; au lot divisé par deux à 8×, elle retient tokens par pas × Σηₜ².
- Plancher : **tient sur un second code public** (OLMo 7B April 2024), à 0,045 % près sur 10 checkpoints, ρ de 0,008 à 9,6. Avec l'échauffement de la fiche (depuis 0 au lieu de 0,1·η), l'erreur monte à 40 % au premier checkpoint : ρ demande le code de la courbe. La version poids seuls échoue encore (−68 % au dernier checkpoint).

Ce que P2 ne prévoyait pas : **le nombre de tokens jamais vus détermine `D` sans passer par l'optimiseur**. Avec le compte exact des tokens jamais vus, lu dans le journal d'entraînement, un modèle de comptage sans étalonnage retrouve `D` avec une erreur médiane sous un demi-doublement sur les sept recettes : c'est le modèle de tirage qui est validé, pas une lecture des poids (revue de l'étape 3, R2). Les poids ne livrent l'ensemble des tokens jamais vus que de façon imparfaite (5 à 20 fois trop de lignes sans weight decay ; règle inversée pour les embeddings liés), et en partie par principe : un token vu une seule fois quand ηₜ est presque nul ne se distingue pas d'un token jamais vu. Le mécanisme ne vaut qu'à petit `D` : au-delà de la saturation du vocabulaire (environ 2,5·10⁸ tokens avec notre corpus de référence), il ne reste que les tokens absents du corpus ; il ne concerne pas les modèles publics (R4).

**P3 — La barre à battre.** Un estimateur simple existe déjà : mesurer la perte du modèle sur un corpus de référence et inverser une loi d'échelle `perte(N, D)`. L'estimateur par les poids n'a d'intérêt que dans l'un de ces deux cas :
- il est plus précis que cette inversion ;
- ses erreurs sont décorrélées des siennes, de sorte que la combinaison des deux fait mieux que chacun.

*Réfutée si* l'estimateur par les poids est à la fois moins précis et redondant.

**Verdict après l'étape 2 (20 novembre 2026 ; `deviations.md`, E30).** Dans le cadre de l'étape 2, l'estimateur par les poids qui survit est moins précis que l'inversion de la perte sur chaque recette (A, B, C ; `rapports/etape-2.md`, section 5). Ses erreurs sont décorrélées de celles de la perte, mais la moyenne simple des deux fait moins bien que la perte seule (revue de l'étape 2, R3, exploratoire ; aucune pondération optimale n'a été testée). P3 est donc réfutée pour les statistiques de la fonction, dans ce cadre. Limite de la comparaison : la perte y est étalonnée sur les mêmes données, le même tokenizer et la même architecture que le modèle testé, le cas où elle est la plus forte. Le seul cas où un estimateur par les poids pourrait servir, une perte non comparable (données, tokenizer ou architecture différents, ou perte non mesurable), n'a pas été testé. L'étape 3 teste P3 pour les estimateurs par les embeddings, avec une règle de combinaison fixée d'avance (`preenregistrement-etape-3.md`).

**Verdict après l'étape 3 (21 novembre 2026 ; `deviations.md`, E36).** Aucun estimateur par les embeddings ne bat la perte. La règle fixée d'avance déclare que les deux comptages décisifs la « complètent », donc P3 est non réfutée au sens strict pour les embeddings. Mais un estimateur constant, sans information sur `D`, la complète aussi avec les mêmes poids, et la vraie combinaison ne fait pas mieux que lui (`rapports/etape-3.md`, section 7, exploratoire). Le gain est une correction du biais de la perte sur ces recettes. Le papier ne présente donc pas les embeddings comme un complément de la perte. Le cas d'une perte non comparable reste non testé : sur G, l'architecture change, et pourtant la perte figée y reste meilleure que les comptages.

**Verdict après l'étape 4 (22 novembre 2026 ; `rapports/etape-4.md`, section 6).** P3 est **non réfutée pour le front**. Le front inversé à η connu bat la perte figée sur H, et sur W à courbe connue (D·⟨η²⟩). La règle fixée d'avance le déclare aussi « complémentaire », au-delà du contrôle constant ; mais dans cette combinaison le front pèse 96 % des poids (revue de l'étape 4, R5) : la combinaison est le front, et « complète » y veut dire « remplace » (`deviations.md`, E48). Ce qui est montré : à η connu (H) et à courbe connue (W), le front bat une perte étalonnée ailleurs. Limite : la perte y est hors de son étalonnage (η, weight decay des embeddings, forme de courbe), ce qui avantage le front. C'est le premier estimateur par les poids qui bat la perte dans ce projet, mais il demande η, et même la courbe de taux, connus.

**P4 — Fragilité (secondaire).** Une renormalisation des embeddings suivie d'un court ajustement déplace fortement l'estimation par les poids pour une perte de qualité négligeable.
*Réfutée si* l'estimation résiste à cette manipulation.

Chaque issue est publiable : un estimateur qui marche dans un régime délimité, ou une démonstration chiffrée de ce qui est effacé et pourquoi.

## 6. Méthode

### 6.1 Expérience centrale : des modèles finis, pas des checkpoints

Un checkpoint pris au milieu d'un entraînement n'est pas un modèle fini : son taux d'apprentissage n'a pas terminé sa décroissance. Prédire le numéro de pas le long d'une seule trajectoire est facile et ne répond pas à la question. Le cœur du projet est donc une famille de petits modèles **entraînés jusqu'au bout**, chacun avec sa propre courbe de taux d'apprentissage.

**Modèle.** Transformer décodeur de 10 à 50 M de paramètres, tokenizer fixe, corpus public tenant sur un disque (sous-ensemble d'OpenWebText ou équivalent).

**Budgets.** Échelle géométrique : 1×, 2×, 4×, 8×, 16×. Le coût total d'une échelle vaut 31 fois le budget unitaire, dominé par le plus gros modèle.

**Facteurs croisés, introduits par étapes.**

| Étape | Ce qui varie | But | Nombre de runs |
|---|---|---|---|
| 0 | Budget seul, recette fixe (non liés, weight decay partout, cosinus) | Critère d'arrêt | 5, plus 2 graines répétées |
| 1 | Grille complète : 5 budgets × 3 niveaux de `ρ` (0,25 ; 1 ; 4), `η` fixe, `λ` fixé par la cellule. Chaque niveau est un bras à `ρ` constant, la règle de réglage recommandée par Wang & Aitchison (tenir l'échelle de temps constante en époques) ; la diagonale `λ` = 0,25 est l'étape 0 | Tester P1 ; estimer `D` à recette non vue | + 12 cellules × 3 échelles |
| 2 | Hors de la famille « λ seul varie », graines nouvelles : ρ intermédiaire non vu (A), `η` divisé par deux à (D, λ) égaux (B), gains de LayerNorm sans weight decay (C). Estimateurs figés sur l'étape 1, bruts et repliés | Confirmer ou réfuter le résultat de l'étape 1 hors de sa famille ; dire s'il vit dans la fonction ou dans la jauge | 3 recettes × 5 budgets × 2 graines, + 1 graine pour A si le temps le permet |
| 3 | Recette d'embeddings : weight decay coupé, puis embeddings liés, avec les graines supplémentaires nécessaires | Tester P2 | + 10 au moins |
| 4 | Loi du front et forme de la courbe : H (cosinus, η_pic × 2) ; W (palier puis chute, sans weight decay sur les embeddings) ; V (palier puis chute, avec, ρ = 1) | La position du front est-elle une fonction de `D · η²` hors échantillon ; quelle grandeur de la courbe la remplace ; la carte tient-elle sous une autre forme de courbe | 3 recettes, 2 graines : 28 runs (154 unités) |
| 5 | Validation sur modèles publics (6.5) | Transfert | — |

Ordre révisé le 18 novembre 2026 (`deviations.md`, E20). L'étape 2 prévue (P2, recettes d'embeddings) devient l'étape 3, la forme de la courbe l'étape 4. Raison : le résultat positif de l'étape 1 est la thèse centrale du papier, et il est à la fois fragile (marge faible au test ρ = 4, qui dépend du tirage des graines : revue, B1) et peut-être dû à une jauge (revue, B3) ; il faut le confirmer ou le réfuter avant de bâtir dessus. Les graines supplémentaires ne sont plus une étape à part : elles entrent dans les étapes 2 et 3.

Étape 4 réorientée le 21 novembre 2026, avant tout calcul de l'étape 4 (`deviations.md`, E37). La revue de l'étape 3 (R1) a trouvé que la position du front ne dépend de η que par `D · η²`. Si cette loi tient hors échantillon, `D` se lit à η connu, et η est souvent publié avec la recette. L'étape 4 teste donc cette loi (recette H), cherche quelle grandeur de la courbe de taux la remplace quand la forme change (recette W), et vérifie sous une autre forme de courbe ce que la carte dit de `ρ` et des estimateurs figés (recette V). La forme de la courbe, prévue comme contrôle réduit, y entre par ces deux dernières recettes. La validation sur modèles publics devient l'étape 5, puis vient la rédaction.

### 6.2 Statistiques mesurées sur les poids

Toutes sont calculées sans données d'entraînement.

- **Normes** : norme de Frobenius par couche et par type de matrice.
- **Spectre** : rang stable, rang effectif, exposant de loi de puissance des valeurs singulières (cadre *Heavy-Tailed Self-Regularization* de Martin & Mahoney).
- **Distribution des poids** : kurtosis par couche.
- **Embeddings** : norme de chaque ligne en fonction de la fréquence du token, norme plancher des tokens jamais vus, position du front de maturation.

Deux précautions :
- calculer les statistiques sur une forme canonique du réseau, invariante à ses reparamétrisations exactes. Dans notre architecture (pré-LN, LayerNorm à gain seul, sans biais), elles sont : les permutations ; la symétrie **gain ↔ projection**, γ → c ⊙ γ avec les matrices qui lisent la sortie de la LayerNorm multipliées par diag(1/c) ; la direction 1 du flux résiduel, que toute LayerNorm retire ; le décalage commun des logits ; Q ↔ K et V ↔ O par tête. La forme canonique **replie chaque gain dans les matrices qui lisent sa sortie** (γ = 1, comme le fait un export qui replie la normalisation dans la couche suivante, par exemple FlashNorm, arXiv 2407.09577), retire les deux directions nulles, et traite Q ↔ K et V ↔ O par les formes bilinéaires par tête. Définitions : `scripts/jauge.py` et `preenregistrement-etape-2.md`, section 2. Les étapes 0 et 1 ont oublié cette précaution pour Q, K, V, la première matrice du MLP et la matrice de sortie : une reparamétrisation exacte (γ × 2) déplace l'estimateur retenu à l'étape 1 sans changer une sortie (revue, B3). Le rééchelonnage de tout le flux résiduel n'est exact qu'à ε de LayerNorm près : les normes des matrices qui écrivent dans le flux n'y sont pas invariantes ;
- estimer les fréquences des tokens sur un corpus de référence générique, **pas** sur les données d'entraînement, puis mesurer la sensibilité du résultat à ce choix.

### 6.3 Estimateurs de comparaison

- **Inversion de loi d'échelle** : ajuster `perte(N, D)` sur les modèles d'entraînement, puis retrouver `D` à partir de la perte mesurée et de `N`. C'est la barre de P3.
- **Dégradation par quantification** (optionnel) : la perte de qualité après quantification à peu de bits croît avec le niveau d'entraînement ([Ouyang et al., ACL 2025](https://arxiv.org/html/2411.17691v1)).

### 6.4 Évaluation

- **Métrique** : facteur d'erreur multiplicatif sur `D`, soit la médiane de `|log₂(D estimé / D réel)|`.
- **Protocoles** : laisser un budget de côté ; laisser une recette de côté.
- **Complémentarité** : corrélation entre les erreurs de l'estimateur par les poids et celles de l'inversion de loi d'échelle.

### 6.5 Validation sur modèles publics

À faire seulement après l'expérience centrale.

| Suite | Ce qu'elle apporte | Limite |
|---|---|---|
| [open-sci-ref](https://laion.ai/blog/open-sci-ref-001/) (LAION ; [arXiv 2509.09009](https://arxiv.org/abs/2509.09009)) | Modèles finis de 0,13 à 1,7 milliard de paramètres, weight decay fixe à 0,05, palier puis refroidissement linéaire sur 20 %, jusqu'à zéro d'après les commandes d'entraînement publiées. Quatre tailles à 300 milliards de tokens ; 1 000 milliards pour 1,7 milliard de paramètres seulement ; 50 milliards pour des runs de réglage à 1,3 milliard. La paire 300 / 1 000 milliards partage taux d'apprentissage et taille de batch | **Embeddings liés** : sert à P1, pas à P2. Au mieux deux budgets par taille. `ρ` ≈ 11 et ≈ 41 pour la paire principale : régime d'oubli profond. Les runs à 50 milliards changent taux et batch |
| [OLMo 2](https://arxiv.org/html/2501.00656v3) | Cas réel sans weight decay sur les embeddings | Un seul budget par taille |
| Pythia | 154 checkpoints par taille, tokens connus ; embeddings non liés, weight decay 0,1 | Trajectoires, pas modèles finis ; même budget pour toutes les tailles ; cosinus arrêté à 10 % du pic ; application du weight decay aux lignes jamais vues à vérifier sur les poids |
| [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints/commit/8007a2cbc2fffe72bf540664977b3cc7d760f9cf) | Un checkpoint tous les 94,4 milliards de tokens | Trajectoire unique ; **embeddings liés** |
| [OLMo 2 1B, début d'entraînement](https://huggingface.co/allenai/OLMo-2-0425-1B-early-training) | Un checkpoint tous les 1 000 pas sur 37 000 pas | Régime de début uniquement ; checkpoints régénérés après coup, pas identiques à l'entraînement d'origine |

Les trajectoires servent de contrôle de cohérence dans le régime où `ρ` est petit, pas de preuve.

**Power Lines** (Bergsma et al., arXiv 2505.13738v2, vérifié dans le texte : éq. 2 p. 3, Finding 3 p. 5, annexe p. 24). L'article normalise l'échelle de temps d'AdamW en τ = B/(η·λ·D) et trouve un optimum τ_opt ≈ 1,084·TPP^−0,527, TPP = D/N, avec une décroissance linéaire jusqu'à zéro. Pour une courbe qui finit à zéro (cosinus ou linéaire), τ ≈ 1/(2ρ). Trois conséquences pour ce projet :
1. la correction de C1 (`litterature.md`, E5) : le bras à `ρ` constant n'est pas le régime bien réglé ;
2. une recette bien réglée selon cette loi n'est pas à `ρ` constant : son `ρ` croît comme TPP^0,53. Le `ρ` lu sur le plancher (P2) porte donc une information sur D/N **sous l'hypothèse que la recette a été réglée ainsi**. C'est un estimateur candidat pour la validation sur modèles publics, conditionnel à une hypothèse sur les pratiques, pas une propriété des poids ;
3. un contrôle à faire à la validation : comparer le `ρ` des recettes publiques (`scripts/rho_publics.py`) à celui que prédit cette loi.

Rien n'est entraîné pour Power Lines à l'étape 2.

### 6.6 Une seule attaque

Renormaliser les lignes d'embeddings, puis ajuster brièvement le modèle. Mesurer le déplacement de l'estimation, la perte de qualité et le calcul dépensé par l'attaquant.

## 7. Critères d'arrêt

Après l'étape 0 :
- **Si aucune statistique des poids ne sépare les budgets à recette fixe**, le projet bascule vers la version « pourquoi c'est impossible » : mesurer `ρ`, montrer l'effacement, s'arrêter là.

Après l'étape 1 (définitions exactes dans `preenregistrement-etape-1.md`, section 6) :
- **Un estimateur « survit »** s'il estime `D` à recette non vue : étalonné sur deux niveaux de `ρ`, testé sur le troisième, dans les trois rotations. S'il survit et qu'il bat l'inversion de la perte ou la complète, c'est le résultat positif du papier.
- **Si rien ne survit**, le papier devient la carte de l'identifiable : ce que chaque statistique lit (`D`, `ρ`, `λ` ou un mélange), ce que les poids donnent (`ρ`, `f · D` selon la recette) et ce qu'ils ne donnent pas.
- Un bras unique à `ρ` constant ne suffit pas à trancher : voir P1.

Après l'étape 2 (définitions exactes et conséquences de chaque issue pour P1 et pour cette section : `preenregistrement-etape-2.md`, section 9) : le résultat de l'étape 1 est **confirmé hors famille**, **survit sans avantage**, est déclaré **artefact de jauge**, **limité à la famille λ**, **rien ne survit**, ou l'issue est **partielle**. Seule la première issue garde « estimer `D` par les poids » comme thèse centrale.

**Issue de l'étape 2 : survie sans avantage hors famille** (`rapports/etape-2.md`, section 1). Un estimateur du jeu replié survit sur les trois recettes nouvelles, au seuil, sans battre l'inversion de la perte ; l'estimateur brut de l'étape 1 échoue dès que η ou le weight decay des gains change. Suite fixée d'avance : le papier est la carte de l'identifiable, avec cette survie comme résultat.

**Décision du 20 novembre 2026 : la survie n'est pas confirmée par plus de graines** (`deviations.md`, E29). Qu'elle se confirme ou non, la conclusion du papier est la même : l'estimateur ne bat pas la perte, il échoue en extrapolation hors de l'intervalle de ρ de l'étalonnage (partie A de l'étape 2) et sa survie tient à une seule paire de statistiques (revue de l'étape 2, R1). Le papier la présente comme un **résultat faible**, avec son intervalle et sa probabilité de survie conjointe (`rapports/etape-2.md`, sections 1 et 5). Le calcul va à l'étape 3 (P2).

Après l'étape 3 (issues et conséquences fixées d'avance : `preenregistrement-etape-3.md`, section 10).

**Issue de l'étape 3** (`rapports/etape-3.md`, section 1) :
- `ρ` ne se lit pas par les poids seuls hors de la recette A ;
- comptage : **horloge combinatoire limitée par la détection** ;
- front : non résolu ;
- embeddings liés : signal résiduel, des tokens jamais vus détectables.

Conséquence fixée d'avance : un résultat positif conditionnel, que la revue de l'étape 3 (R2, R4) restreint. Le comptage des tokens jamais vus détermine `D` sans étalonnage et indépendamment de l'optimiseur : le modèle de tirage est validé. Les poids ne livrent l'ensemble des tokens jamais vus que de façon imparfaite, en partie par principe ; et le mécanisme ne vaut qu'à petit `D`. Le papier reste la carte de l'identifiable (`carte.md`), avec ce résultat présenté comme un mécanisme de petit `D` et une borne, pas comme une lecture de `D` sur les poids. Trois limites le bornent :
- la saturation du vocabulaire (D_sat), qui dépend de la taille du corpus de référence ;
- une règle de détection pour les embeddings liés, non préenregistrée, qui serait nécessaire pour les modèles publics liés ;
- la détection sur les poids seuls, limitée en partie par principe (tokens vus quand ηₜ est presque nul).

Front : réfuté tel qu'écrit ; sa position suit `D · η²` (revue, R1, exploratoire).

**Issue de l'étape 4** (`rapports/etape-4.md`, section 1 ; issues fixées d'avance : `preenregistrement-etape-4.md`, section 9) :
- loi : **LOI D·η² CONFIRMÉE** hors échantillon (H) ;
- courbe : **tokens par pas × Σηₜ² retenue** sous palier puis chute (W) ; η_pic seul ne suffit pas ;
- V : ρ̂ tient sous palier puis chute ; les deux estimateurs figés de l'étape 2 cassent ; le comptage sur les poids change de précision avec la forme (fenêtres : de l'échec à la survie).

Conséquences fixées d'avance :
- la carte gagne la ligne « `D` à η connu, par le front, sans weight decay sur les embeddings », à courbe de taux connue ;
- pour un modèle public, il faut la courbe publiée, pas seulement η_pic ;
- les lignes des estimateurs figés de l'étape 2 sont restreintes au cosinus.

C'est le résultat positif du papier, avec trois réserves :
- le weight decay doit être absent des embeddings ;
- la courbe de taux doit être connue ;
- la taille du lot n'a pas varié, et le facteur « tokens par pas » reste à tester.

L'étape 5 (modèles publics) en dépend.

**Issue de l'étape 5** (`rapports/etape-5.md`, section 1 ; issues fixées d'avance : `preenregistrement-etape-5.md`, section 8) :
- A : **AUCUNE DES DEUX** ; Σηₜ² seul rejetée, tokens par pas × Σηₜ² juste au-dessus du seuil par la borne haute de son intervalle ;
- B : **LE PLANCHER DE PYTHIA GARDE ρ** ; C3 tranchée ;
- C : **DOMAINE TROP ÉTROIT**.

Conséquences fixées d'avance :
- le plancher lit ρ d'un modèle public, à λ et courbe publiés, avec `step0` (ligne « ρ sur un modèle public » de la carte) ;
- la ligne du front garde la réserve du lot ; le front ne se lit pas en absolu sur un modèle public ;
- le front n'est pas testable sur OLMo 2 1B : résultat sur la portée de la méthode.

Le papier est la carte de l'identifiable (`carte.md`). Résultat positif sur un modèle public : ρ par le plancher. Le front est un résultat de nos entraînements contrôlés (loi D·⟨η²⟩) dont la portée s'arrête aux lots et aux fréquences mesurables. Rédaction ensuite.

**Issue de l'étape 6** (`rapports/etape-6.md`, section 1 ; issues fixées d'avance : `preenregistrement-etape-6.md`, section 7) :
- A1 : **PAS PAR COORDONNÉE RETENU** ; A2 : **MARCHE ALÉATOIRE (Q / σ_init²) RETENUE** ;
- A3 : **TOKENS PAR PAS × Σηₜ² RETENUE** (β̂ = 0,78, dans la tolérance, sous 1) ;
- B : **LE PLANCHER D'OLMo 0424 GARDE ρ**.

Conséquences fixées d'avance :
- le front est une loi prédite, Q / σ_init², indépendante de d (ligne de la carte) ; l'article présente la prédiction et la teste ;
- la réserve du lot est levée de 2 048 à 8 192 tokens par pas ; D se lit à courbe et lot connus ; le passage aux lots des modèles publics reste une extrapolation, dite comme telle ; s'y ajoute, d'après la lecture du rapport, que la proportionnalité au lot n'est qu'approchée aux petits budgets ;
- ρ par le plancher vaut sur deux familles et deux codes (gpt-neox, OLMo).

Révision de l'article ensuite (consigne de l'étape 6, partie C).

## 8. Données et calcul

- **Entraînements** : un GPU grand public ou une instance louée. Le budget unitaire est à calibrer à l'étape 0 pour que l'échelle complète tienne en quelques jours.
- **Analyse** : décompositions en valeurs singulières sur CPU. Pour les modèles publics, seules la matrice d'embeddings et quelques couches sont nécessaires.
- **Données** : corpus publics et poids publics sur Hugging Face. Aucune donnée privée.

## 9. Facteurs de confusion et limites

- Forme de la courbe de taux d'apprentissage. Testée à l'étape 4 sur deux formes : le front suit tokens par pas × Σηₜ².
- Taille de batch, qui sépare le nombre de pas du nombre de tokens.
- Moyenne de plusieurs checkpoints avant publication.
- Modèles distillés ou élagués à partir d'un plus gros, qui portent l'histoire du modèle d'origine.
- Pré-entraînement poursuivi, données synthétiques, post-entraînement.
- Fréquences réelles des tokens rares dans les données d'entraînement, inconnues de l'extérieur.
- Transfert des petits modèles vers les grands : à établir, pas à supposer.
- **Répartition d'échelle entre normalisation et projection.** Le gain d'une LayerNorm et les matrices qui lisent sa sortie se partagent une échelle que la fonction ne voit pas ; c'est l'optimiseur qui la fixe. Une statistique de norme brute peut lire cette répartition plutôt que la fonction : elle dépend alors du traitement des gains (weight decay ou non, ce que les implémentations publiques ne font pas toutes de la même façon : Wang et al., arXiv 2605.26895v2, §2.2), et un export qui replie les gains la change à coût nul. AdamW fait d'ailleurs dériver les paramètres le long de ces orbites de symétrie, ce que la descente de gradient ne fait pas (Shirodkar, arXiv 2606.29176v1, §5.2 ; Singh, arXiv 2608.05136v1, résumé et §1).

## 10. Positionnement dans la littérature

Aucun travail trouvé n'estime la durée d'entraînement d'un modèle de langage à partir de ses seuls poids (recherche refaite le 18 novembre 2026, détail dans `litterature.md`, sections D, E et F).

| Travail | Ce qu'il fait | Ce qu'il laisse ouvert |
|---|---|---|
| [Wang & Aitchison, ICML 2025](https://proceedings.mlr.press/v267/wang25b.html) | AdamW comme moyenne glissante ; échelle de temps optimale à peu près constante en époques | Ne pose pas la question de ce qui reste lisible dans un modèle fini |
| [Spectral Signatures of LLMs](https://arxiv.org/html/2607.03377) (2026) | Signature spectrale pour la lignée ; note qu'elle se fige après 16 000 pas le long d'un entraînement (annexe 7.1, Fig. 8 ; le modèle n'est nommé ni dans le texte ni dans la figure) | Cherche ce qui ne bouge pas ; n'estime ni tokens ni calcul |
| [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/html/2411.17691v1) (ACL 2025) | Relie dégradation par quantification et tokens vus, sur des checkpoints de Pythia ; propose cette dégradation comme mesure du niveau d'entraînement (section 4.2) | Dit si un modèle est « pleinement entraîné » et combien de tokens il faudrait ; n'estime pas les tokens vus par un modèle donné ; trajectoires ; demande des données |
| [Dataset Size Recovery from LoRA Weights](https://arxiv.org/pdf/2406.19395) (2024) | Retrouve la taille du jeu de fine-tuning par le spectre | LoRA sur images, pas le pré-entraînement |
| [Fishing for Magikarp](https://arxiv.org/abs/2405.05417) (EMNLP 2024) | Détecte les tokens sous-entraînés par la norme d'embedding ; montre que ces indicateurs suivent le nombre exact d'occurrences de chaque token sur OLMo v1.7 (Fig. 2) | Un seul modèle ; ne remonte pas au total de tokens ; ne compare pas des budgets |
| [Near-Zero Token Embeddings](https://arxiv.org/abs/2611.04449) (nov. 2026) | Recense les lignes d'entrée quasi nulles dans 291 dépôts (67 des 190 non liés, aucun des 101 liés) ; vérifie la décroissance en `(1 − ηλ)^pas` des lignes jamais vues ; retrouve sur OLMoE-1B-7B un plancher cohérent en ordre de grandeur avec `Σ ηₜ·λ` de la recette publiée | S'intéresse aux explosions de gradient ; va de la recette au plancher, n'estime ni `ρ` ni durée, ne compare pas des budgets |
| [Model Zoos](https://arxiv.org/pdf/2209.14764) (2022) | Prédit des propriétés d'entraînement depuis les poids, dont l'époque : R² de 98 à 99,9 % à recette fixe, 14 à 19 % quand les hyperparamètres varient (Tableau 3) | L'époque est un indice de checkpoint dans un entraînement de longueur fixe ; CNN et ResNet-18 de vision ; pas de modèles de langage |
| [Who Built This Model?](https://arxiv.org/html/2608.07786v1), [empreintes spectrales](https://arxiv.org/html/2610.30626v1) (2026) | Lignée par les poids | Pas de quantité d'entraînement |
| [Approximating Training Data from Weights](https://arxiv.org/html/2506.15553v1) (2025) | Reconstruit des données d'entraînement | Suppose le nombre de pas connu |
| Wang et al., [*On Scale Vectors in LLMs*](https://arxiv.org/abs/2605.26895) (2026) | En pré-norm, les gains de normalisation n'ajoutent pas d'expressivité ; le weight decay sur ces gains varie d'une implémentation publique à l'autre ; sans weight decay sur γ, sa norme n'est pas bornée (modèle linéaire, SGD) | Ne relie pas les gains à la durée d'entraînement |
| Shirodkar, [*Dead-Direction Conditioners*](https://arxiv.org/abs/2606.29176) (2026) ; Singh, [*The Loss Does Not See the Basis, but Adam Does*](https://arxiv.org/abs/2608.05136) (2026) | Adam dérive le long des orbites de symétrie (échelle de LayerNorm, décalage des logits, base QK par tête) ; deux transformers de même fonction initiale finissent différents | Ne lisent pas la durée dans la position sur l'orbite |
| Martin & Mahoney, *Heavy-Tailed Self-Regularization* ([JMLR 22(165), 2021](https://jmlr.org/papers/v22/20-410.html)) ; Martin, Peng & Mahoney ([Nature Communications 2021](https://arxiv.org/abs/2002.06716)) ; Martin & Hinrichs, [SETOL](https://arxiv.org/abs/2507.17912) (2025) ; [AlphaPruning](https://arxiv.org/abs/2410.10912) | Mesure sans données de la qualité d'entraînement d'une couche | Pas d'estimation de durée ni de budget |

## 11. Points à vérifier avant de démarrer

Traités le 14 novembre 2026. Le registre `litterature.md` donne pour chaque point la source, l'endroit, une citation et le statut. Ce qui a changé dans ce document à la suite de ces vérifications :

- section 4.3 : quatrième recette possible (weight decay limité aux lignes du batch), contradiction ouverte sur Pythia, mécanisme du plancher déjà vérifié par Liu et al. (2026) ;
- section 6.1 : le bras à `ρ` constant est la règle de Wang & Aitchison ;
- section 6.5 : open-sci-ref et SmolLM3 ont des embeddings liés ; grille d'open-sci-ref incomplète ; `ρ` ≈ 11 et ≈ 41 ;
- section 10 : lignes Model Zoos, quantification, Magikarp et Martin & Mahoney précisées ; ligne Liu et al. ajoutée.

Repris le 15 novembre 2026 (`litterature.md`, section E) :
- Spectral Signatures : le modèle de la figure d'évolution reste invérifiable. Ce document ne l'attribue à aucun modèle ;
- open-sci-ref : le texte de l'article ne dit pas où finit le refroidissement ; les commandes d'entraînement publiées donnent un taux final nul (section 6.5) ;
- section 3 : les trois sources de motivation ont été lues ; deux formulations trop fortes ont été corrigées ;
- Liu et al. : le chiffre de 35,3 % est confirmé (67 dépôts non liés sur 190) ; la comparaison sur OLMoE-1B-7B, omise jusque-là, est ajoutée (sections 4.3 et 10).

Reste ouvert :
- l'application du weight decay aux lignes jamais vues de Pythia est à mesurer sur les poids.
