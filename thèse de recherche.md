# Thèse de recherche

**Les poids d'un LLM fini se souviennent-ils de la durée de son entraînement ?**

Document de cadrage du projet. État de la littérature vérifié au 14 novembre 2026.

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
2. **Budgets non divulgués.** Beaucoup de laboratoires ne publient ni le calcul ni le nombre de tokens de leurs modèles ouverts. Epoch AI le signale et doit imputer certains budgets à partir de scores de benchmarks ([tokens par paramètre](https://epoch.ai/data-insights/training-tokens-per-parameter), [tendances de calcul en Chine](https://epoch.ai/data-insights/china-compute-trends)).
3. **Gouvernance du calcul, en arrière-plan.** Des règles s'expriment en calcul d'entraînement, comme le seuil de 10^25 FLOP de l'AI Act européen ([rapport du JRC](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC143255/JRC143255_01.pdf)), et la littérature note qu'un développeur n'a aucun moyen de prouver le calcul dépensé ([Open Problems in Technical AI Governance](https://arxiv.org/pdf/2407.14981)). Le projet ne promet pas d'outil d'audit : la plupart des modèles concernés sont fermés. Ce point reste une section d'implications.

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

Une quatrième recette est possible : un weight decay appliqué seulement aux lignes présentes dans le batch. Les lignes jamais vues restent alors à leur valeur initiale et chaque ligne décroît en proportion de ses expositions. [Fishing for Magikarp](https://arxiv.org/abs/2405.05417) (p. 6–7) attribue ce comportement à Pythia, alors que la configuration et le code gpt-neox actuel indiquent un weight decay de 0,1 sur toute la matrice. Contradiction non tranchée (registre `litterature.md`, C3).

Le mécanisme de la première recette est déjà vérifié expérimentalement à taux d'apprentissage constant : dans [Liu et al., 2026](https://arxiv.org/abs/2611.04449) (annexe), des lignes jamais vues décroissent selon `(1 − ηλ)^pas` à cinq chiffres significatifs. Cet article ne s'en sert pas pour estimer `ρ` ni une durée.

### 4.4 Identifiabilité

Les poids ne peuvent identifier que certaines combinaisons : `ρ` (un produit de `λ`, `η` et du nombre de pas) et `f · D` (qui suppose de connaître les fréquences des tokens rares dans les données d'entraînement). Passer de ces quantités à `D` demande des hypothèses sur la recette. Chiffrer ce que coûtent ces hypothèses fait partie du résultat.

## 5. Hypothèses

**P1 — Oubli.** À recette fixe, les statistiques de norme et d'échelle spectrale distinguent des modèles finis de budgets différents tant que `ρ` reste faible. Quand `ρ` est grand, ou quand `ρ` est maintenu constant d'un budget à l'autre, elles ne dépendent plus que de `η` et `λ`.
*Réfutée si* ces statistiques séparent encore les budgets à `ρ` constant.

**P2 — Deux horloges résiduelles.** Dans les embeddings d'entrée non liés :
- avec weight decay, la norme plancher des tokens jamais vus permet d'estimer `ρ` ;
- sans weight decay, la courbe « état de la ligne en fonction de la fréquence du token » se décale avec `D`, et les courbes de modèles de budgets différents se superposent une fois tracées en fonction de `f · D` ;
- avec embeddings liés, aucun des deux signaux n'existe.

*Réfutée si* les courbes ne se superposent pas, ou si le plancher ne suit pas `exp(−ρ)`.

**P3 — La barre à battre.** Un estimateur simple existe déjà : mesurer la perte du modèle sur un corpus de référence et inverser une loi d'échelle `perte(N, D)`. L'estimateur par les poids n'a d'intérêt que dans l'un de ces deux cas :
- il est plus précis que cette inversion ;
- ses erreurs sont décorrélées des siennes, de sorte que la combinaison des deux fait mieux que chacun.

*Réfutée si* l'estimateur par les poids est à la fois moins précis et redondant.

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
| 1 | Régime de `ρ` : `λ` fixe (`ρ` croît avec le budget) contre `λ ∝ 1/pas` (`ρ` constant). Le second bras est la règle de réglage recommandée par Wang & Aitchison (tenir l'échelle de temps constante en époques), pas un contrôle artificiel | Tester P1 | + 5 |
| 2 | Recette d'embeddings : weight decay coupé, puis embeddings liés | Tester P2 | + 10 |
| 3 | Forme de la courbe : cosinus contre palier puis chute | Robustesse | + 5 |
| 4 | Graines supplémentaires sur les cellules décisives | Barres d'erreur | selon résultats |

### 6.2 Statistiques mesurées sur les poids

Toutes sont calculées sans données d'entraînement.

- **Normes** : norme de Frobenius par couche et par type de matrice.
- **Spectre** : rang stable, rang effectif, exposant de loi de puissance des valeurs singulières (cadre *Heavy-Tailed Self-Regularization* de Martin & Mahoney).
- **Distribution des poids** : kurtosis par couche.
- **Embeddings** : norme de chaque ligne en fonction de la fréquence du token, norme plancher des tokens jamais vus, position du front de maturation.

Deux précautions :
- privilégier les versions invariantes aux reparamétrisations exactes du réseau (permutations de neurones, rééchelonnages entre couches) ;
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
| [open-sci-ref](https://laion.ai/blog/open-sci-ref-001/) (LAION ; [arXiv 2509.09009](https://arxiv.org/abs/2509.09009)) | Modèles finis de 0,13 à 1,7 milliard de paramètres, weight decay fixe à 0,05, palier puis refroidissement linéaire sur 20 %. Quatre tailles à 300 milliards de tokens ; 1 000 milliards pour 1,7 milliard de paramètres seulement ; 50 milliards pour des runs de réglage à 1,3 milliard. La paire 300 / 1 000 milliards partage taux d'apprentissage et taille de batch | **Embeddings liés** : sert à P1, pas à P2. Au mieux deux budgets par taille. `ρ` ≈ 11 et ≈ 41 pour la paire principale : régime d'oubli profond. Les runs à 50 milliards changent taux et batch |
| [OLMo 2](https://arxiv.org/html/2501.00656v3) | Cas réel sans weight decay sur les embeddings | Un seul budget par taille |
| Pythia | 154 checkpoints par taille, tokens connus ; embeddings non liés, weight decay 0,1 | Trajectoires, pas modèles finis ; même budget pour toutes les tailles ; cosinus arrêté à 10 % du pic ; application du weight decay aux lignes jamais vues à vérifier sur les poids |
| [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints/commit/8007a2cbc2fffe72bf540664977b3cc7d760f9cf) | Un checkpoint tous les 94,4 milliards de tokens | Trajectoire unique ; **embeddings liés** |
| [OLMo 2 1B, début d'entraînement](https://huggingface.co/allenai/OLMo-2-0425-1B-early-training) | Un checkpoint tous les 1 000 pas sur 37 000 pas | Régime de début uniquement ; checkpoints régénérés après coup, pas identiques à l'entraînement d'origine |

Les trajectoires servent de contrôle de cohérence dans le régime où `ρ` est petit, pas de preuve.

### 6.6 Une seule attaque

Renormaliser les lignes d'embeddings, puis ajuster brièvement le modèle. Mesurer le déplacement de l'estimation, la perte de qualité et le calcul dépensé par l'attaquant.

## 7. Critères d'arrêt

Après l'étape 0 :
- **Si aucune statistique des poids ne sépare les budgets à recette fixe**, le projet bascule vers la version « pourquoi c'est impossible » : mesurer `ρ`, montrer l'effacement, s'arrêter là.

Après l'étape 1 :
- **À `ρ` constant, les normes doivent échouer.** Si une statistique survit, c'est le résultat positif du papier.
- **Si rien ne survit**, le papier devient la carte de l'identifiable : ce que les poids donnent (`ρ`, `f · D` selon la recette) et ce qu'ils ne donnent pas.

## 8. Données et calcul

- **Entraînements** : un GPU grand public ou une instance louée. Le budget unitaire est à calibrer à l'étape 0 pour que l'échelle complète tienne en quelques jours.
- **Analyse** : décompositions en valeurs singulières sur CPU. Pour les modèles publics, seules la matrice d'embeddings et quelques couches sont nécessaires.
- **Données** : corpus publics et poids publics sur Hugging Face. Aucune donnée privée.

## 9. Facteurs de confusion et limites

- Forme de la courbe de taux d'apprentissage.
- Taille de batch, qui sépare le nombre de pas du nombre de tokens.
- Moyenne de plusieurs checkpoints avant publication.
- Modèles distillés ou élagués à partir d'un plus gros, qui portent l'histoire du modèle d'origine.
- Pré-entraînement poursuivi, données synthétiques, post-entraînement.
- Fréquences réelles des tokens rares dans les données d'entraînement, inconnues de l'extérieur.
- Transfert des petits modèles vers les grands : à établir, pas à supposer.

## 10. Positionnement dans la littérature

Aucun travail trouvé n'estime la durée d'entraînement d'un modèle de langage à partir de ses seuls poids (recherche refaite le 14 novembre 2026, détail dans `litterature.md`, section D).

| Travail | Ce qu'il fait | Ce qu'il laisse ouvert |
|---|---|---|
| [Wang & Aitchison, ICML 2025](https://proceedings.mlr.press/v267/wang25b.html) | AdamW comme moyenne glissante ; échelle de temps optimale à peu près constante en époques | Ne pose pas la question de ce qui reste lisible dans un modèle fini |
| [Spectral Signatures of LLMs](https://arxiv.org/html/2607.03377) (2026) | Signature spectrale pour la lignée ; note qu'elle se fige après 16 000 pas (annexe ; modèle non nommé dans le texte) | Cherche ce qui ne bouge pas ; n'estime ni tokens ni calcul |
| [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/html/2411.17691v1) (ACL 2025) | Relie dégradation par quantification et tokens vus, sur des checkpoints de Pythia ; propose cette dégradation comme mesure du niveau d'entraînement (section 4.2) | Dit si un modèle est « pleinement entraîné » et combien de tokens il faudrait ; n'estime pas les tokens vus par un modèle donné ; trajectoires ; demande des données |
| [Dataset Size Recovery from LoRA Weights](https://arxiv.org/pdf/2406.19395) (2024) | Retrouve la taille du jeu de fine-tuning par le spectre | LoRA sur images, pas le pré-entraînement |
| [Fishing for Magikarp](https://arxiv.org/abs/2405.05417) (EMNLP 2024) | Détecte les tokens sous-entraînés par la norme d'embedding ; montre que ces indicateurs suivent le nombre exact d'occurrences de chaque token sur OLMo v1.7 (Fig. 2) | Un seul modèle ; ne remonte pas au total de tokens ; ne compare pas des budgets |
| [Near-Zero Token Embeddings](https://arxiv.org/abs/2611.04449) (nov. 2026) | Recense les lignes d'entrée quasi nulles dans 291 dépôts (non liés seulement) ; vérifie la décroissance en `(1 − ηλ)^pas` des lignes jamais vues | S'intéresse aux explosions de gradient ; n'estime ni `ρ` ni durée |
| [Model Zoos](https://arxiv.org/pdf/2209.14764) (2022) | Prédit des propriétés d'entraînement depuis les poids, dont l'époque : R² de 98 à 99,9 % à recette fixe, 14 à 19 % quand les hyperparamètres varient (Tableau 3) | L'époque est un indice de checkpoint dans un entraînement de longueur fixe ; CNN et ResNet-18 de vision ; pas de modèles de langage |
| [Who Built This Model?](https://arxiv.org/html/2608.07786v1), [empreintes spectrales](https://arxiv.org/html/2610.30626v1) (2026) | Lignée par les poids | Pas de quantité d'entraînement |
| [Approximating Training Data from Weights](https://arxiv.org/html/2506.15553v1) (2025) | Reconstruit des données d'entraînement | Suppose le nombre de pas connu |
| Martin & Mahoney, *Heavy-Tailed Self-Regularization* ([JMLR 22(165), 2021](https://jmlr.org/papers/v22/20-410.html)) ; Martin, Peng & Mahoney ([Nature Communications 2021](https://arxiv.org/abs/2002.06716)) ; Martin & Hinrichs, [SETOL](https://arxiv.org/abs/2507.17912) (2025) ; [AlphaPruning](https://arxiv.org/abs/2410.10912) | Mesure sans données de la qualité d'entraînement d'une couche | Pas d'estimation de durée ni de budget |

## 11. Points à vérifier avant de démarrer

Traités le 14 novembre 2026. Le registre `litterature.md` donne pour chaque point la source, l'endroit, une citation et le statut. Ce qui a changé dans ce document à la suite de ces vérifications :

- section 4.3 : quatrième recette possible (weight decay limité aux lignes du batch), contradiction ouverte sur Pythia, mécanisme du plancher déjà vérifié par Liu et al. (2026) ;
- section 6.1 : le bras à `ρ` constant est la règle de Wang & Aitchison ;
- section 6.5 : open-sci-ref et SmolLM3 ont des embeddings liés ; grille d'open-sci-ref incomplète ; `ρ` ≈ 11 et ≈ 41 ;
- section 10 : lignes Model Zoos, quantification, Magikarp et Martin & Mahoney précisées ; ligne Liu et al. ajoutée.

Reste ouvert :
- le modèle de la figure d'évolution de Spectral Signatures n'est nommé nulle part dans le texte (seul le chemin du fichier dit Pythia) ;
- le texte d'open-sci-ref ne dit pas si le refroidissement finit à zéro ;
- l'application du weight decay aux lignes jamais vues de Pythia est à mesurer sur les poids.
