# Étape 4 — rapport

Analyse du 2026-11-22. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape4.py` à partir des fichiers bruts de `runs/`, de la loi figée (`configs/front_etape4.json`) et des prédictions de la partie A (`rapports/etape-4-a-valeurs.json`, `scripts/figer_front_etape4.py`) ; le texte est dans `rapports/etape-4.gabarit.md`. Tableaux complets : [etape-4-tableaux.md](etape-4-tableaux.md) et [etape-4-a-tableaux.md](etape-4-a-tableaux.md). Règles appliquées : `preenregistrement-etape-4.md`.

## 1. Issue

**loi : LOI D·η² CONFIRMÉE · courbe : tokens par pas × Σηₜ² (D·⟨η²⟩) RETENUE · V : TIENT : ρ̂, comptage (jetons) · CASSE : comptage (fenêtres), perte figée, replié figé**

P3 pour le front : non réfutée (front_pic:H, front_carres:W). Recette H effective : H (repli : non).

**Lecture** (texte écrit après les résultats, `deviations.md`, E45).

- **La loi tient hors échantillon.** Figée sur E et F, elle prédit le front d'une recette jamais vue (H, η_pic doublé) à 0,033 décade près en médiane [IC 95 % 0,009 ; 0,047], sans biais (-0,003), et à 0,040 extrapolation à 8× comprise. Inversée, elle donne D à η connu à 0,11 doublement près en médiane (maximum 0,18), mieux que l'inversion de la perte (0,21), elle-même hors de son étalonnage sur H.
- **Sous palier puis chute, η_pic ne suffit pas, la courbe connue suffit.** Avec η_pic²·D, le front de W est décalé de -0,43 décade en moyenne et D̂ est faux de 1,15 doublement. Avec Q = tokens par pas × Σηₜ² (soit D·⟨η²⟩), l'écart médian tombe à 0,013 décade et l'erreur sur D à 0,04 doublement ; (Σηₜ)² laisse un décalage de +0,17 décade, hors du seuil. Le décalage qui recolle W à la loi, cherché librement (facteur 2,23), coïncide avec Σηₜ² / Σ(ηₜ^cos)² (2,231 à 2,234). Les contrôles de forme donnent le même classement à s* = 0,1 et 0,5.
- **Une lecture compatible, non testée ici** : une ligne rare se déplace à chaque passage d'un pas de taille ηₜ dans une direction peu corrélée aux précédentes ; le carré du déplacement s'additionne alors en Σ ηₜ² sur les passages, et le nombre de passages d'un token de fréquence f est f × tokens par pas. Le front, où ce déplacement atteint une fraction fixe de la norme initiale, suit alors f·tokens par pas·Σηₜ², soit f·D·⟨η²⟩. Rien dans l'étape 4 ne teste ce mécanisme ; il motive seulement la grandeur retenue.
- **Conséquence pour l'article** (préenregistrement, section 9) : D se lit à courbe connue, pas à η_pic seul ; pour un modèle public, il faut la courbe de taux publiée, pas seulement sa valeur de pic.

## 2. Ce qui a été entraîné

28 runs sur 28 prévus ; non faits : aucun. Paramètres : 3,05e+07. Entraînement cumulé : 19,32 h (limite 40 h), 7,53 min par unité.

| Recette | η_pic | forme | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|---|
| H | 4e-03 | cosinus | 6,185 ± 0,026 (n = 2) | 5,783 ± 0,004 (n = 2) | 5,407 ± 0,001 (n = 2) | 5,096 ± 0,002 (n = 2) | — |
| W | 2e-03 | palier | 6,101 ± 0,003 (n = 2) | 5,687 ± 0,016 (n = 2) | 5,321 ± 0,010 (n = 2) | 5,031 ± 0,011 (n = 2) | 4,763 ± 0,006 (n = 2) |
| V | 2e-03 | palier | 6,014 ± 0,013 (n = 2) | 5,631 ± 0,011 (n = 2) | 5,293 ± 0,002 (n = 2) | 5,016 ± 0,005 (n = 2) | 4,766 ± 0,003 (n = 2) |

Perte d'évaluation, moyenne ± écart-type entre graines, en nats par token.

### Chaîne de mesure et santé

| Critère | Cassé | Runs en cause |
|---|---|---|
| 1. H, W : lignes jamais vues = initialisation au bit près ; V : plancher = Π(1 − ηₜλ) à 10⁻³ ; normes initiales reconstruites | non | — |
| 2. comptes d'entrée = pas × lot × contexte | non | — |
| 3. ρ journalisé = λ·Σηₜ du plan ; taux journalisés = courbe exacte de la recette | non | — |
| 4. appariement dans les groupes de graine ; η, λ, wd_emb, forme du plan | non | — |
| 5. code et recettes à l'empreinte du préenregistrement de l'étape 4, tests enregistrés | non | — |
| 6. trace de lancement | non | — |

- Commits des runs : `9fed840`. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : aucun. Runs repris : aucun. Écart maximal du plancher de V à Π(1 − ηₜλ) : 2,06e-04.

| Recette | S1 : perte maximale (entropie unigramme 7,488) | S2 | S3 : écart-type max / plus petit écart | S4 | Sain |
|---|---|---|---|---|---|
| H | 6,204 | oui | 0,026 / 0,311 | oui | oui |
| W | 6,104 | oui | 0,016 / 0,268 | oui | oui |
| V | 6,024 | oui | 0,013 / 0,251 | oui | oui |

Recettes malsaines : aucune.

## 3. La loi D·η² hors échantillon (H)

Front x_f(0,25) observé et prédit par la loi figée sur E et F (η_pic²·D ; H à b a le D·η² de E à 4b) :

| Run | x_f(0,25) observé | prédit | écart (décades) |
|---|---|---|---|
| H_b01_g8 | -6,272 | -6,231 | -0,041 |
| H_b02_g8 | -6,617 | -6,603 | -0,013 |
| H_b04_g8 | -6,915 | -6,969 | +0,053 |
| H_b08_g8 | -7,276 | -7,334 (extrapolation) | +0,058 |
| H_b01_g9 | -6,270 | -6,231 | -0,039 |
| H_b02_g9 | -6,576 | -6,603 | +0,027 |
| H_b04_g9 | -6,973 | -6,969 | -0,005 |
| H_b08_g9 | -7,401 | -7,334 (extrapolation) | -0,066 |

Écart absolu médian sur H, budgets 1× à 4× (décision) : 0,033 décade [IC 95 % 0,009 ; 0,047], maximum 0,053, écart signé moyen -0,003 ; seuil 0,10. Sur les huit modèles, extrapolation à 8× comprise : 0,040 [0,013 ; 0,058]. Contrôles de forme : 0,089 à s* = 0,1, 0,016 à s* = 0,5.

Composante « loi » : **LOI D·η² CONFIRMÉE**.

## 4. Quelle grandeur de la courbe le front lit-il (W)

| Run | x_f(0,25) observé | prédit : pic | somme | carres | écart : pic | somme | carres |
|---|---|---|---|---|---|---|---|
| W_b01_g8 | -5,909 | -5,462 | -6,093 | -5,931 | -0,447 | +0,184 | +0,022 |
| W_b02_g8 | -6,256 | -5,875 | -6,459 | -6,290 | -0,381 | +0,204 | +0,035 |
| W_b04_g8 | -6,661 | -6,231 | -6,828 | -6,661 | -0,430 | +0,166 | +0,000 |
| W_b08_g8 | -7,103 | -6,603 | -7,193 | -7,027 | -0,500 | +0,090 | -0,076 |
| W_b16_g8 | -7,389 | -6,969 | -7,559 | -7,393 | -0,421 | +0,170 | +0,003 |
| W_b01_g9 | -5,900 | -5,462 | -6,093 | -5,931 | -0,439 | +0,193 | +0,031 |
| W_b02_g9 | -6,287 | -5,875 | -6,459 | -6,290 | -0,412 | +0,173 | +0,004 |
| W_b04_g9 | -6,636 | -6,231 | -6,828 | -6,661 | -0,404 | +0,192 | +0,026 |
| W_b08_g9 | -7,026 | -6,603 | -7,193 | -7,027 | -0,423 | +0,167 | +0,001 |
| W_b16_g9 | -7,395 | -6,969 | -7,559 | -7,393 | -0,427 | +0,163 | -0,003 |

| Hypothèse | écart absolu médian [IC 95 %] / max (décades) | s* = 0,1 | s* = 0,5 |
|---|---|---|---|
| η_pic²·D | 0,43 [0,41 ; 0,44] / 0,50 | 0,38 [0,36 ; 0,42] / 0,52 | 0,43 [0,42 ; 0,57] / 0,67 |
| (Σηₜ)² (D·⟨η⟩²) | 0,17 [0,17 ; 0,19] / 0,20 | 0,18 [0,17 ; 0,22] / 0,23 | 0,18 [0,16 ; 0,22] / 0,24 |
| tokens par pas × Σηₜ² (D·⟨η²⟩) | 0,01 [0,00 ; 0,03] / 0,08 | 0,03 [0,01 ; 0,05] / 0,12 | 0,02 [0,01 ; 0,03] / 0,04 |

Composante « courbe » : **tokens par pas × Σηₜ² (D·⟨η²⟩) RETENUE**. Facteur effectif de la courbe palier sur D·η² (exploratoire, décalage qui minimise l'écart médian) : 2,23, à comparer aux facteurs exacts de la partie A : 1 (η_pic²·D), Σηₜ / Σηₜ^cos = 1,7499 au carré (somme), Σηₜ² / Σ(ηₜ^cos)² = 2,2344 (carres), à 16×.

![Front](figures/etape-4-front.png)

## 5. Estimateurs de D

Erreur |log₂(D̂/D)| non bornée : médiane [IC 95 %] / maximum ; ✓ survit (médiane ≤ 0,5, maximum < 2).

| Estimateur | H | W | V |
|---|---|---|---|
| front, η_pic connu (forme ignorée) | 0,11 [0,04 ; 0,16] / 0,18 ✓ | 1,15 [1,08 ; 1,16] / 1,37 | — |
| front, courbe connue, hypothèse somme | 0,11 [0,04 ; 0,16] / 0,18 ✓ | 0,46 [0,45 ; 0,53] / 0,55 ✓ | — |
| front, courbe connue, hypothèse carres | 0,11 [0,04 ; 0,16] / 0,18 ✓ | 0,04 [0,01 ; 0,09] / 0,21 ✓ | — |
| inversion de la perte (figée, étape 2) | 0,21 [0,18 ; 0,25] / 0,25 ✓ | 0,41 [0,37 ; 0,48] / 0,52 ✓ | 0,58 [0,45 ; 0,62] / 0,66 |
| kurtosis + α de Hill repliés (figé, étape 2) | 0,43 [0,23 ; 0,51] / 0,72 ✓ | 0,56 [0,35 ; 0,81] / 1,33 | 0,76 [0,60 ; 1,23] / 1,51 |
| jetons, référence, poids (décisif) | 1,27 [1,18 ; 1,34] / 1,36 | 1,61 [1,40 ; 1,84] / 1,97 | 0,50 [0,29 ; 0,57] / 0,65 |
| fenêtres, référence, poids (décisif) | 0,95 [0,89 ; 1,03] / 1,05 | 1,29 [1,10 ; 1,53] / 1,67 | 0,19 [0,10 ; 0,26] / 0,33 ✓ |

Lecture de D à η connu sur W : courbe connue oui ; η_pic seul non.

## 6. P3 : le front contre la perte

| Estimateur | Ensemble | médiane est. / perte | écart moyen à la perte [IC 95 %] | bat | combinaison bat la perte | bat le contrôle constant | complète | r |
|---|---|---|---|---|---|---|---|---|
| front, η_pic connu (forme ignorée) | H | 0,11 / 0,21 | -0,10 [-0,16 ; -0,04] | oui | oui | oui | oui | -0,44 |
| front, η_pic connu (forme ignorée) | W | 1,15 / 0,41 | +0,72 [+0,66 ; +0,79] | non | non | non | non | -0,16 |
| front, courbe connue, hypothèse carres | W | 0,04 / 0,41 | -0,37 [-0,43 ; -0,31] | oui | oui | oui | oui | -0,16 |

**Lecture** (texte ajouté le 22 novembre 2026 d'après la revue de l'étape 4, R5 ; `deviations.md`, E48). La colonne « complète » applique la règle fixée d'avance. Ce qu'elle montre est plus étroit : dans la combinaison, le front pèse 96,5 % des poids (inverses de l'erreur quadratique : 620 pour le front, mesuré sur son propre étalonnage, contre 22,8 pour la perte) ; la combinaison est donc le front, à peu de chose près. Et la perte de comparaison est hors de son étalonnage sur H et W. Ce qui est montré : **à η connu (H) et à courbe connue (W), le front bat une perte étalonnée ailleurs**. « Complète la perte » veut dire ici « remplace une perte étalonnée ailleurs ».

## 7. V : la carte sous une autre forme de courbe

| Mesure | V (palier, ρ = 1) | référence : grille, cosinus, ρ = 1 | tient |
|---|---|---|---|
| ρ̂, erreur relative médiane / max | 2,3 % / 3,0 % | 5,9 % / 7,7 % | oui (borne 15,5 %) |
| jetons, référence, poids (décisif) : médiane / max | 0,50 / 0,65 | 1,43 / 1,57 | oui |
| fenêtres, référence, poids (décisif) : médiane / max | 0,19 / 0,33 ✓ | 1,10 / 1,27 | non |
| inversion de la perte (figée, étape 2) : médiane / max | 0,58 / 0,66 | (étape 2 : A, B, C) | non |
| kurtosis + α de Hill repliés (figé, étape 2) : médiane / max | 0,76 / 1,51 | (étape 2 : A, B, C) | non |

Composante « V » : **TIENT : ρ̂, comptage (jetons) · CASSE : comptage (fenêtres), perte figée, replié figé**.

Deux verdicts se lisent avec leur chiffre (texte écrit après les résultats, E45). La règle compte comme « casse » tout changement de verdict par rapport à r1, dans un sens ou dans l'autre.
- Comptage par les jetons : « tient » parce qu'il échoue comme sur r1, mais sa médiane (0,5004) est au seuil de 0,5, contre 1,43 sur r1.
- Comptage par les fenêtres : « casse » parce qu'il survit sur V (0,19, maximum 0,33) alors qu'il échouait sur r1 (1,10). C'est une amélioration, pas une dégradation.
- L'erreur signée des deux comptages monte avec le budget : jetons -0,63 à 1×, -0,07 à 16× ; fenêtres -0,32 à 1×, +0,09 à 16×.

Le comptage sur les poids à ρ = 1 dépend donc de la forme de la courbe ; la cause n'est pas établie ici. Les deux estimateurs figés de l'étape 2 cassent sous palier puis chute. La perte surestime D de 0,53 doublement en moyenne : à D égal, la perte de V est plus basse que ce qu'attend l'étalonnage fait sur le cosinus. Le plancher, donc ρ̂, tient, avec une erreur plus faible que sur r1.

## 8. Exploratoire

- k = â / b̂ réestimé sur E, F et H : 1,95 (pente b̂ = 1,38).

## 9. Limites

Texte écrit après les résultats (E45). S'ajoutent à la section 10 du préenregistrement (une taille de modèle, un corpus, AdamW, un lot de 16 × 256 ; le front non modélisé avec weight decay sur les embeddings ; le comptage, mécanisme de petit D) :

- **Une seule courbe alternative.** W départage trois grandeurs fixées d'avance, sur une forme (palier jusqu'à 80 % des pas, chute linéaire). Une autre fonctionnelle de la courbe qui donne aussi un facteur proche de 2,23 sur cette forme n'est pas exclue ; une seconde fraction de palier, ou une courbe à chute plus longue, la départagerait.
- **Lot fixe : le facteur « tokens par pas » n'est pas testé.** Toutes les recettes ont le même lot (16 × 256 tokens). Sur elles, tokens par pas × Σηₜ² et Σηₜ² seul ne diffèrent que d'une constante : l'étape 4 ne dit pas lequel des deux le front suit. Les modèles publics ont des lots bien plus grands ; il faudrait un contraste de taille de lot pour départager les deux.
- **Trois η_pic, une seule forme pour la loi.** La loi est figée sur deux η_pic et testée sur un troisième (1, 2 et 4·10⁻³), au cosinus seulement. Le front à s* = 0,1 sur H est moins bien prédit qu'à 0,25 : écart médian 0,089 [0,016 ; 0,160], de signe constant (+0,088). Le bas de la courbe d'état ne se superpose donc pas tout à fait d'un η à l'autre ; la décision repose sur s* = 0,25, fixé d'avance.
- **P3 avantage le front.** La perte de comparaison est hors de son étalonnage sur H, W et V (η, weight decay des embeddings, forme de courbe). Le poids du front dans la combinaison (620) est mesuré sur son propre étalonnage. « Bat la perte » veut dire ici « bat une perte étalonnée ailleurs ».
- **Le front suppose l'absence de weight decay sur les embeddings.** Pour chaque modèle public, c'est à vérifier à l'étape 5. Avec weight decay (V), aucune prédiction du front n'a été faite.
- **Deux graines par point.** Les IC rééchantillonnent les groupes de graine (budget, échelle).
- **Non vérifié indépendamment.** Les fronts et les erreurs viennent du code d'analyse de l'étape 3, déjà revu, appliqué par `scripts/analyser_etape4.py`. Ils n'ont pas été recalculés par un code séparé comme l'a fait la revue de l'étape 3.

## 10. Écarts au préenregistrement

Détail dans `deviations.md`, E45 et E46. Aucune règle de décision, aucun seuil ni aucun ensemble n'a changé. Écrits ou modifiés après les résultats :
- le texte de lecture (sections 1 et 7) et les limites (section 9) ;
- la ligne V de la carte, qui donne aussi l'erreur du comptage par les jetons.

## 11. Régénérer ce rapport

```bash
uv run python scripts/figer_front_etape4.py      # partie A : relit les fichiers figés, s'arrête s'ils diffèrent
uv run python scripts/analyser_etape4.py         # partie B et ce rapport
uv run python scripts/generer_carte.py           # carte.md
```
