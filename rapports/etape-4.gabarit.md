# Étape 4 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape4.py` à partir des fichiers bruts de `runs/`, de la loi figée (`configs/front_etape4.json`) et des prédictions de la partie A (`rapports/etape-4-a-valeurs.json`, `scripts/figer_front_etape4.py`) ; le texte est dans `rapports/etape-4.gabarit.md`. Tableaux complets : [etape-4-tableaux.md](etape-4-tableaux.md) et [etape-4-a-tableaux.md](etape-4-a-tableaux.md). Règles appliquées : `preenregistrement-etape-4.md`.

## 1. Issue

**{{issue_complete}}**

P3 pour le front : {{P3_front}}. Recette H effective : {{recette_H}} (repli : {{repli}}).

**Lecture** (texte écrit après les résultats, `deviations.md`, E45).

- **La loi tient hors échantillon.** Figée sur E et F, elle prédit le front d'une recette jamais vue (H, η_pic doublé) à {{H.decision.mediane|.3f}} décade près en médiane [IC 95 % {{H.decision.ic95.0|.3f}} ; {{H.decision.ic95.1|.3f}}], sans biais ({{H.decision.signe_moyen|+.3f}}), et à {{H.tous.mediane|.3f}} extrapolation à 8× comprise. Inversée, elle donne D à η connu à {{estimateurs.front_pic.H.mediane|.2f}} doublement près en médiane (maximum {{estimateurs.front_pic.H.max|.2f}}), mieux que l'inversion de la perte ({{estimateurs.perte.H.mediane|.2f}}), elle-même hors de son étalonnage sur H.
- **Sous palier puis chute, η_pic ne suffit pas, la courbe connue suffit.** Avec η_pic²·D, le front de W est décalé de {{W.par_hyp.pic.signe_moyen|+.2f}} décade en moyenne et D̂ est faux de {{estimateurs.front_pic.W.mediane|.2f}} doublement. Avec Q = tokens par pas × Σηₜ² (soit D·⟨η²⟩), l'écart médian tombe à {{W.par_hyp.carres.mediane|.3f}} décade et l'erreur sur D à {{estimateurs.front_carres.W.mediane|.2f}} doublement ; (Σηₜ)² laisse un décalage de {{W.par_hyp.somme.signe_moyen|+.2f}} décade, hors du seuil. Le décalage qui recolle W à la loi, cherché librement (facteur {{W.facteur_effectif|.2f}}), coïncide avec Σηₜ² / Σ(ηₜ^cos)² ({{facteurs_W.carres_min|.3f}} à {{facteurs_W.carres_max|.3f}}). Les contrôles de forme donnent le même classement à s* = 0,1 et 0,5.
- **Une lecture compatible, non testée ici** : une ligne rare se déplace à chaque passage d'un pas de taille ηₜ dans une direction peu corrélée aux précédentes ; le carré du déplacement s'additionne alors en Σ ηₜ² sur les passages, et le nombre de passages d'un token de fréquence f est f × tokens par pas. Le front, où ce déplacement atteint une fraction fixe de la norme initiale, suit alors f·tokens par pas·Σηₜ², soit f·D·⟨η²⟩. Rien dans l'étape 4 ne teste ce mécanisme ; il motive seulement la grandeur retenue.
- **Conséquence pour l'article** (préenregistrement, section 9) : D se lit à courbe connue, pas à η_pic seul ; pour un modèle public, il faut la courbe de taux publiée, pas seulement sa valeur de pic.

## 2. Ce qui a été entraîné

{{n_runs}} runs sur {{n_runs_plan}} prévus ; non faits : {{liste_runs_non_faits}}. Paramètres : {{parametres}}. Entraînement cumulé : {{duree_h|.2f}} h (limite 40 h), {{min_par_unite|.2f}} min par unité.

{{tableau_pertes}}

Perte d'évaluation, moyenne ± écart-type entre graines, en nats par token.

### Chaîne de mesure et santé

{{tableau_criteres}}

- Commits des runs : {{commits}}. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : {{lancements_sales}}. Runs repris : {{runs_repris}}. Écart maximal du plancher de V à Π(1 − ηₜλ) : {{ecart_plancher_V_max|.2e}}.

{{tableau_sante}}

Recettes malsaines : {{liste_malsaines}}.

## 3. La loi D·η² hors échantillon (H)

Front x_f(0,25) observé et prédit par la loi figée sur E et F (η_pic²·D ; H à b a le D·η² de E à 4b) :

{{tableau_H}}

Écart absolu médian sur H, budgets 1× à 4× (décision) : {{H.decision.mediane|.3f}} décade [IC 95 % {{H.decision.ic95.0|.3f}} ; {{H.decision.ic95.1|.3f}}], maximum {{H.decision.max|.3f}}, écart signé moyen {{H.decision.signe_moyen|+.3f}} ; seuil {{seuil|.2f}}. Sur les huit modèles, extrapolation à 8× comprise : {{H.tous.mediane|.3f}} [{{H.tous.ic95.0|.3f}} ; {{H.tous.ic95.1|.3f}}]. Contrôles de forme : {{H.controles.0\.1.mediane|.3f}} à s* = 0,1, {{H.controles.0\.5.mediane|.3f}} à s* = 0,5.

Composante « loi » : **{{issue_loi}}**.

## 4. Quelle grandeur de la courbe le front lit-il (W)

{{tableau_W}}

{{tableau_W_hyp}}

Composante « courbe » : **{{issue_courbe}}**. Facteur effectif de la courbe palier sur D·η² (exploratoire, décalage qui minimise l'écart médian) : {{W.facteur_effectif|.2f}}, à comparer aux facteurs exacts de la partie A : 1 (η_pic²·D), Σηₜ / Σηₜ^cos = {{facteurs_W.somme_max|.4f}} au carré (somme), Σηₜ² / Σ(ηₜ^cos)² = {{facteurs_W.carres_max|.4f}} (carres), à 16×.

![Front](figures/etape-4-front.png)

## 5. Estimateurs de D

Erreur |log₂(D̂/D)| non bornée : médiane [IC 95 %] / maximum ; ✓ survit (médiane ≤ 0,5, maximum < 2).

{{tableau_estimateurs}}

Lecture de D à η connu sur W : courbe connue {{lecture_W_courbe_connue}} ; η_pic seul {{lecture_W_eta_pic_seul}}.

## 6. P3 : le front contre la perte

{{tableau_p3}}

**Lecture** (texte ajouté le 22 novembre 2026 d'après la revue de l'étape 4, R5 ; `deviations.md`, E48). La colonne « complète » applique la règle fixée d'avance. Ce qu'elle montre est plus étroit : dans la combinaison, le front pèse {{part_front_combinaison|.1%}} des poids (inverses de l'erreur quadratique : {{poids_p3_front|.0f}} pour le front, mesuré sur son propre étalonnage, contre {{poids_p3_perte|.1f}} pour la perte) ; la combinaison est donc le front, à peu de chose près. Et la perte de comparaison est hors de son étalonnage sur H et W. Ce qui est montré : **à η connu (H) et à courbe connue (W), le front bat une perte étalonnée ailleurs**. « Complète la perte » veut dire ici « remplace une perte étalonnée ailleurs ».

## 7. V : la carte sous une autre forme de courbe

{{tableau_V}}

Composante « V » : **{{issue_V}}**.

Deux verdicts se lisent avec leur chiffre (texte écrit après les résultats, E45). La règle compte comme « casse » tout changement de verdict par rapport à r1, dans un sens ou dans l'autre.
- Comptage par les jetons : « tient » parce qu'il échoue comme sur r1, mais sa médiane ({{estimateurs.jetons:ref.V.mediane|.4f}}) est au seuil de 0,5, contre {{V.comptage.jetons:ref.ref_r1.mediane|.2f}} sur r1.
- Comptage par les fenêtres : « casse » parce qu'il survit sur V ({{estimateurs.fenetres:ref.V.mediane|.2f}}, maximum {{estimateurs.fenetres:ref.V.max|.2f}}) alors qu'il échouait sur r1 ({{V.comptage.fenetres:ref.ref_r1.mediane|.2f}}). C'est une amélioration, pas une dégradation.
- L'erreur signée des deux comptages monte avec le budget : jetons {{estimateurs.jetons:ref.V.signee_par_budget.1|+.2f}} à 1×, {{estimateurs.jetons:ref.V.signee_par_budget.16|+.2f}} à 16× ; fenêtres {{estimateurs.fenetres:ref.V.signee_par_budget.1|+.2f}} à 1×, {{estimateurs.fenetres:ref.V.signee_par_budget.16|+.2f}} à 16×.

Le comptage sur les poids à ρ = 1 dépend donc de la forme de la courbe ; la cause n'est pas établie ici. Les deux estimateurs figés de l'étape 2 cassent sous palier puis chute. La perte surestime D de {{estimateurs.perte.V.signee_moyenne|.2f}} doublement en moyenne : à D égal, la perte de V est plus basse que ce qu'attend l'étalonnage fait sur le cosinus. Le plancher, donc ρ̂, tient, avec une erreur plus faible que sur r1.

## 8. Exploratoire

- k = â / b̂ réestimé sur E, F et H : {{k_efh|.2f}} (pente b̂ = {{b_efh|.2f}}).

## 9. Limites

Texte écrit après les résultats (E45). S'ajoutent à la section 10 du préenregistrement (une taille de modèle, un corpus, AdamW, un lot de 16 × 256 ; le front non modélisé avec weight decay sur les embeddings ; le comptage, mécanisme de petit D) :

- **Une seule courbe alternative.** W départage trois grandeurs fixées d'avance, sur une forme (palier jusqu'à 80 % des pas, chute linéaire). Une autre fonctionnelle de la courbe qui donne aussi un facteur proche de {{W.facteur_effectif|.2f}} sur cette forme n'est pas exclue ; une seconde fraction de palier, ou une courbe à chute plus longue, la départagerait.
- **Lot fixe : le facteur « tokens par pas » n'est pas testé.** Toutes les recettes ont le même lot (16 × 256 tokens). Sur elles, tokens par pas × Σηₜ² et Σηₜ² seul ne diffèrent que d'une constante : l'étape 4 ne dit pas lequel des deux le front suit. Les modèles publics ont des lots bien plus grands ; il faudrait un contraste de taille de lot pour départager les deux.
- **Trois η_pic, une seule forme pour la loi.** La loi est figée sur deux η_pic et testée sur un troisième (1, 2 et 4·10⁻³), au cosinus seulement. Le front à s* = 0,1 sur H est moins bien prédit qu'à 0,25 : écart médian {{H.controles.0\.1.mediane|.3f}} [{{H.controles.0\.1.ic95.0|.3f}} ; {{H.controles.0\.1.ic95.1|.3f}}], de signe constant ({{H.controles.0\.1.signe_moyen|+.3f}}). Le bas de la courbe d'état ne se superpose donc pas tout à fait d'un η à l'autre ; la décision repose sur s* = 0,25, fixé d'avance.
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
