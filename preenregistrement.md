# Préenregistrement de l'étape 0

Version 1, écrite le 14 novembre 2026 **avant tout entraînement**, pilotes compris. Elle fixe les statistiques, l'analyse, les seuils et les critères de chaîne cassée. La section 2 (configuration exacte) est remplie après le calibrage et commitée avant le premier entraînement de l'étape 0 ; rien d'autre ne sera modifié à ce moment-là. Tout écart ultérieur va dans `deviations.md`.

Amendement du 14 novembre 2026, avant tout entraînement : l'estimateur « poids seuls » du plancher était le quantile à 0,5 % seul. Un test sur matrice synthétique a montré qu'il tombe dans la queue basse de l'amas des lignes jamais vues et biaise ρ̂ de +0,11. Il est remplacé par la version en deux temps de la section 4.

## 1. But de l'étape 0

Établir que la chaîne de mesure fonctionne, donner le plancher de bruit entre graines, et décider du critère d'arrêt de la section 7 de la thèse. L'étape 0 ne teste pas P1 : à η et λ fixes, ρ est proportionnel à D par construction, donc toute statistique qui dépend de ρ sépare les budgets. Le test de P1 est l'étape 1.

## 2. Configuration exacte

Remplie le 14 novembre 2026 après le calibrage, avant le premier entraînement de l'étape 0. Fichiers de référence : `configs/etape0.yaml` (recette) et `configs/plan_etape0.yaml` (runs, graines, ordre). Résultats du calibrage : `calibrage/resume.md`.

**Modèle.** Transformer décodeur pré-LN, 6 couches, d = 256, 4 têtes, contexte 256, MLP ×4 en GELU, positions apprises, aucun biais, LayerNorm avec gain seul. Vocabulaire GPT-2 (50 257 tokens). Embeddings d'entrée **non liés** à la matrice de sortie. Initialisation N(0 ; 0,02²), projections résiduelles divisées par √12. 30 519 040 paramètres, dont 25 731 584 dans les deux matrices de vocabulaire. Float32, MPS.

**Optimiseur.** AdamW découplé de PyTorch 2.15.0, β = (0,9 ; 0,95), ε = 10⁻⁸, écrêtage de la norme du gradient à 1. **Weight decay λ = 0,25 sur tous les tenseurs** : embeddings d'entrée, positions, matrice de sortie, gains de LayerNorm, matrices des couches.

**Courbe.** η_pic = 2·10⁻³. Échauffement linéaire sur 5 % des pas, puis cosinus jusqu'à zéro. Chaque budget a sa propre courbe complète. Forme fermée : Σηₜ = η_pic·(pas + 2)/2, donc ρ = λ·η_pic·(pas + 2)/2.

**Budgets.** Lot de 16 fenêtres de 256 tokens : 4 096 tokens par pas. Unité = 1 000 pas = 4 096 000 tokens.

| Budget | Pas | D (tokens) | ρ prévu |
|---|---|---|---|
| 1× | 1 000 | 4 096 000 | 0,2505 |
| 2× | 2 000 | 8 192 000 | 0,5005 |
| 4× | 4 000 | 16 384 000 | 1,0005 |
| 8× | 8 000 | 32 768 000 | 2,0005 |
| 16× | 16 000 | 65 536 000 | 4,0005 |

**Choix de η.** Pilotes au budget 2×, même graine (902), même ρ : η_pic = 2·10⁻³ avec λ = 0,25 donne une perte d'évaluation plus basse que η_pic = 10⁻³ avec λ = 0,5 (`calibrage/resume.md`). Règle de la section 8 appliquée telle quelle.

**Données.** OpenWebText (`Skylion007/openwebtext`, licence CC0), 2 fragments parquet sur 80, tokenizer GPT-2 ; révisions dans `frequences/meta.json`. Chaque document est affecté au hasard (graine 20261114) à l'un de trois ensembles disjoints : entraînement 55 %, référence 44 %, évaluation 1 %. Tailles en tokens dans `frequences/meta.json` : 124,2 M, 100,9 M et 2,2 M.
- Pourquoi ce corpus : texte web varié, celui que la thèse nomme, avec un vocabulaire GPT-2 dont les fréquences mesurées s'étalent sur 6,6 décades et dont 278 tokens n'apparaissent jamais dans l'ensemble d'entraînement.
- **Passage unique.** L'ensemble d'entraînement est découpé en 483 186 fenêtres disjointes de 257 tokens (256 entrées, 256 cibles décalées d'un rang). Chaque run tire sans remise les fenêtres dont il a besoin ; le budget 16× en consomme 256 000, soit 53 %. Aucune fenêtre n'est vue deux fois dans un run.
- **Évaluation.** Les 4 096 premières fenêtres de l'ensemble d'évaluation, les mêmes pour tous les modèles ; perte moyenne par fenêtre enregistrée.
- **Fréquences de référence.** Comptes unigrammes de l'ensemble de référence (`frequences/comptes_ref.npy`).

**Graines.** Trois échelles complètes (graines 0, 1, 2), soit trois modèles par budget. Graine d'un run = 1000 × numéro d'échelle + facteur de budget : initialisation et ordre des données sont indépendants d'un run à l'autre. Un doublon du budget 1× de l'échelle 0, même graine, mesure le non-déterminisme de MPS. Un contrôle au budget 16× avec λ = 0,01 (25 fois plus faible, ρ ≈ 0,16) reprend la graine du run 16× de l'échelle 0.

**Coût.** 110 unités, soit 110 000 pas. Au débit mesuré sur les pilotes : environ 13 h (`calibrage/resume.md`). Limite : 24 h d'entraînement cumulé, appliquée par `scripts/lancer.py`.

**Plage de ρ.** De 0,25 à 4, avec deux budgets sous 1, un à 1 et deux au-dessus. À titre de repère, ρ calculé sur des recettes publiques vaut environ 4,7 (Pythia-160M) et 11 à 41 (open-sci-ref), voir `scripts/rho_publics.py`. La fenêtre d'oubli 1/(η·λ) vaut ici 2 000 pas au pic, plus courte que dans ces recettes : ρ = 4 est atteint en 16 000 pas par un produit η·λ élevé, pas par un entraînement long.

## 3. Ce qui est journalisé pendant l'entraînement

- le taux d'apprentissage appliqué à chaque pas (float64), d'où ρ = λ·Σηₜ et le produit exact Π(1 − ηₜ·λ) ;
- pour chaque token du vocabulaire : nombre d'occurrences en entrée, nombre d'occurrences en cible, nombre de pas où il apparaît en entrée, premier et dernier pas d'apparition ;
- la perte d'entraînement de chaque pas ;
- la norme initiale de chaque ligne de la matrice d'embeddings d'entrée ;
- à la fin : la perte par fenêtre sur le jeu d'évaluation tenu à l'écart, identique pour tous les modèles.

## 4. Statistiques mesurées sur les poids finaux

Pour chaque matrice (embeddings d'entrée, embeddings de position, matrice de sortie, et par couche : Q, K, V, projection d'attention, première et seconde matrice du MLP) :

| Statistique | Définition | Invariante à l'échelle de la matrice |
|---|---|---|
| Norme de Frobenius | ‖W‖_F | non |
| Norme spectrale | σ_max | non |
| Rang stable | ‖W‖_F² / σ_max² | oui |
| Rang effectif | exp(entropie de pᵢ = σᵢ/Σσⱼ) | oui |
| α de Hill | 1 + k / Σᵢ≤k ln(λᵢ/λ_{k+1}), λᵢ = σᵢ² décroissants, k = ⌊n/2⌋ | oui |
| α par KS | exposant du maximum de vraisemblance d'une loi de puissance continue sur les λᵢ, seuil choisi par minimisation de la distance de Kolmogorov–Smirnov | oui |
| Kurtosis | kurtosis en excès des coefficients | oui |

Toutes sont invariantes aux permutations de neurones. Statistiques **primaires** : ces sept grandeurs, moyennées sur les couches pour chacun des six types de matrice par couche, plus les trois matrices uniques. Les valeurs couche par couche sont exploratoires.

Sur la matrice d'embeddings d'entrée, en plus :

- **plancher** P : trois estimateurs de la norme des lignes jamais vues —
  - *exact* : médiane des normes des lignes dont le compte d'entrée journalisé est nul ;
  - *référence* : médiane des normes des lignes absentes du texte de référence ;
  - *poids seuls* : quantile à 0,5 % des normes de lignes, puis médiane des lignes dont la norme est comprise entre e^(−0,05) et e^(0,30) fois ce quantile ;
- **ρ estimé** : ρ̂ = ln(σ_init·√d / P), avec σ_init supposé connu ;
- **fraction au plancher** : part des lignes telles que |ln(‖e‖/P_poids)| < 0,15 ;
- **front de maturation** : médiane des normes par classe de 0,25 décade d'expositions (classes d'au moins 30 tokens) ; le front est l'abscisse où cette médiane, en logarithme, franchit le milieu entre le plancher et son maximum. Abscisse = compte exact (version exacte) ou fréquence de référence (version référence) ;
- **estimateur de D par comptage du plancher** : D̂ tel que Σ_v exp(−f_v·D̂) égale le nombre de lignes au plancher, f_v étant la fréquence de référence.

Chaque analyse d'embeddings est produite en deux versions : comptes exacts journalisés, et fréquences estimées sur un texte de référence disjoint du corpus d'entraînement.

## 5. Analyse prévue

**A1. Contrôle de la chaîne.** Pour chaque modèle, rapport norme finale / norme initiale des lignes jamais vues, comparé à Π(1 − ηₜ·λ).

**A2. Séparation des budgets.** Pour chaque statistique : moyenne et écart-type entre graines à chaque budget ; écart-type groupé s sur tous les budgets. Pour chaque paire de budgets adjacents, d′ = |différence des moyennes| / s.

**A3. D et ρ.** Chaque statistique est tracée en fonction de D et de ρ (même abscisse à un facteur près dans cette étape ; les deux axes sont affichés). Saturation : comparaison de d′ entre 8× et 16× à d′ entre 1× et 2×, et rapport des variations absolues.

**A4. Plancher de bruit.** s pour chaque statistique, et sa conversion en doublements de budget : s divisé par la pente locale de la statistique par doublement.

**A5. Erreur d'estimation dans la recette.** Pour chaque statistique qui sépare : courbe d'étalonnage linéaire par morceaux entre la statistique et log₂ D, construite sans le modèle testé ; erreur |log₂(D̂/D)| pour chaque modèle ; médiane et maximum. Même calcul avec la perte d'évaluation à la place de la statistique (repère pour P3) et avec l'estimateur par comptage du plancher. Ces erreurs sont internes à une recette connue : elles bornent par le bas ce qu'on obtiendra à recette inconnue.

**A6. Non-déterminisme.** Un budget est lancé deux fois avec la même graine. L'écart entre ces deux modèles est comparé à l'écart-type entre graines différentes, statistique par statistique.

**A7. Version exacte contre version référence** pour le plancher, le front et la courbe norme–exposition.

## 6. Seuils de décision

Une statistique **sépare deux budgets adjacents** si d′ ≥ 3. Avec trois graines par budget et dix degrés de liberté pour s, cela correspond à p ≈ 0,004 par comparaison.

Une statistique **sépare les budgets** si elle est monotone en D sur les cinq moyennes et sépare les quatre paires adjacentes.

Une statistique **sature à grand ρ** si elle sépare 1×–2× mais pas 8×–16×, ou si sa variation de 8× à 16× est inférieure au quart de sa variation de 1× à 2×.

Décision du critère d'arrêt (thèse, section 7) :

- **Continuer vers l'étape 1** si au moins une statistique primaire ou d'embedding sépare les budgets et donne une erreur médiane A5 ≤ 0,5 (moins d'un demi-doublement).
- **Continuer avec réserve** si aucune ne sépare les cinq budgets mais qu'au moins une sépare les paires à ρ < 1. C'est ce que P1 prédit ; l'étape 1 reste informative.
- **Basculer** vers la version « pourquoi c'est impossible » si aucune statistique ne sépare aucune paire adjacente.

Si moins de trois graines sont disponibles à un budget (repli de la section 8), s est calculé sur les degrés de liberté disponibles et le rapport le dit.

## 7. Ce qui ferait conclure que la chaîne de mesure est cassée

Si l'un de ces points est vrai, aucun résultat n'est interprété avant correction :

1. pour un modèle, la médiane du rapport norme finale / norme initiale des lignes jamais vues s'écarte de Π(1 − ηₜ·λ) de plus de 10⁻³ en valeur relative ;
2. la somme des comptes d'entrée diffère de pas × lot × contexte, ou une fenêtre d'entraînement est utilisée deux fois dans un même run ;
3. le ρ journalisé s'écarte du ρ prévu par la formule de la courbe de plus de 10⁻⁹ en valeur relative ;
4. une perte non finie apparaît dans un run ;
5. la perte d'évaluation du budget 1× n'est pas inférieure à l'entropie unigramme du jeu d'évaluation (le modèle n'a rien appris) ;
6. la perte d'évaluation moyenne ne décroît pas strictement avec le budget ;
7. l'écart-type entre graines de la perte d'évaluation dépasse le plus petit écart de perte entre budgets adjacents ;
8. un test du dépôt échoue au commit utilisé pour les entraînements.

Les points 6 et 7 invalident aussi la recette : l'échelle n'aurait pas de sens comme échelle de budgets.

## 8. Protocole de calibrage (avant l'étape 0)

Les pilotes utilisent des graines réservées (≥ 900), jamais réutilisées à l'étape 0, et leurs résultats restent dans `calibrage/`.

1. **Débit.** Mesure du débit soutenu sur la machine, d'où le budget unitaire. Contrainte : entraînement total de l'étape 0 ≤ 24 h.
2. **Cible de ρ.** ρ ≈ 0,25 au budget 1× et ρ ≈ 4 au budget 16×, soit η_pic·λ·pas(16×) ≈ 8.
3. **Choix de η.** Deux pilotes au budget 2×, η_pic ∈ {10⁻³, 2·10⁻³} avec λ ajusté pour le même ρ. On garde la perte d'évaluation la plus basse.
4. **Santé de la recette.** Elle est jugée a posteriori par les points 5 à 7 de la section 7 et par un run de contrôle à 16× avec λ divisé par 25 (ρ ≈ 0,16) : l'écart de perte entre ce contrôle et le run 16× de la recette mesure ce que coûte le weight decay fort. Cet écart est rapporté, sans seuil.

Ordre de lancement, pour que le plan se dégrade proprement si le temps manque : échelle complète graine 0, échelle complète graine 1, doublon du budget 1× graine 0, graine 2 des budgets 1× à 8×, contrôle à λ faible, graine 2 du budget 16×. Minimum pour analyser : deux échelles complètes.
