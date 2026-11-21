# Étape 4 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape4.py` à partir des fichiers bruts de `runs/`, de la loi figée (`configs/front_etape4.json`) et des prédictions de la partie A (`rapports/etape-4-a-valeurs.json`, `scripts/figer_front_etape4.py`) ; le texte est dans `rapports/etape-4.gabarit.md`. Tableaux complets : [etape-4-tableaux.md](etape-4-tableaux.md) et [etape-4-a-tableaux.md](etape-4-a-tableaux.md). Règles appliquées : `preenregistrement-etape-4.md`.

## 1. Issue

**{{issue_complete}}**

P3 pour le front : {{P3_front}}. Recette H effective : {{recette_H}} (repli : {{repli}}).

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

## 7. V : la carte sous une autre forme de courbe

{{tableau_V}}

Composante « V » : **{{issue_V}}**.

## 8. Exploratoire

- k = â / b̂ réestimé sur E, F et H : {{k_efh|.2f}} (pente b̂ = {{b_efh|.2f}}).

## 9. Limites

## 10. Écarts au préenregistrement

Détail dans `deviations.md`.

## 11. Régénérer ce rapport

```bash
uv run python scripts/figer_front_etape4.py      # partie A : relit les fichiers figés, s'arrête s'ils diffèrent
uv run python scripts/analyser_etape4.py         # partie B et ce rapport
uv run python scripts/generer_carte.py           # carte.md
```
