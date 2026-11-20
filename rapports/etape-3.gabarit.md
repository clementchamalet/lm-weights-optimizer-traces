# Étape 3 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape3.py` (partie B) à partir des fichiers bruts de `runs/`, et de `rapports/etape-3-a-valeurs.json` (partie A, `scripts/analyser_etape3_a.py`) ; le texte est dans `rapports/etape-3.gabarit.md`. Tableaux complets : [etape-3-tableaux.md](etape-3-tableaux.md) et [etape-3-a-tableaux.md](etape-3-a-tableaux.md). Règles appliquées : `preenregistrement-etape-3.md`.

## 1. Issue

**{{issue_complete}}**

P2 : {{P2}}. P3 pour les embeddings : {{P3_embeddings}}.

*(Interprétation : écrite après les résultats.)*

## 2. Partie A : les 88 modèles existants

### 2.1 ρ par les poids seuls

ρ̂ = ln(σ_init·√d / n̂₀). Erreur relative maximale à ρ ≥ 1 : {{A.rho.erreur_relative_max_rho_ge_1|.3f}} sur {{A.rho.n_rho_ge_1}} modèles ; à ρ < 1 : {{A.rho.erreur_relative_max_rho_lt_1|.3f}}. Critère « ρ se lit » (erreur relative ≤ 5 % à ρ ≥ 1) : grille {{A.rho.par_recette.grille.se_lit}}, A {{A.rho.par_recette.A.se_lit}}, B {{A.rho.par_recette.B.se_lit}}, C {{A.rho.par_recette.C.se_lit}}. Version exacte (lignes de compte nul) : erreur relative maximale {{A.rho.par_recette.grille.rel_max_exact|.3f}} (grille), {{A.rho.par_recette.B.rel_max_exact|.3f}} (B).

### 2.2 Comptage

Voir la section 4 (tableau réuni avec E, F, G) et `rapports/etape-3-a-tableaux.md`.

### 2.3 Grand D

Avec les fréquences de référence ({{A.grand_D.taille_reference_tokens.ref|.3g}} tokens), le nombre attendu de tokens jamais vus de fréquence de référence non nulle tombe sous 10 à D_sat = {{A.grand_D.jetons:ref.D_sat|.2g}} tokens ; {{A.grand_D.jetons:ref.tokens_frequence_nulle|.0f}} tokens du vocabulaire ({{A.grand_D.vocab|.0f}}) sont absents de la référence. Avec le quart de la référence : D_sat = {{A.grand_D.jetons:ref_q4.D_sat|.2g}} ; avec le seizième : {{A.grand_D.jetons:ref_q16.D_sat|.2g}}.

## 3. Partie B : ce qui a été entraîné

{{n_runs}} runs sur {{n_runs_plan}} prévus ; non faits : {{liste_runs_non_faits}}. Paramètres : E et F {{parametres.E|.0f}}, G {{parametres.G|.0f}}.

{{tableau_pertes}}

Perte d'évaluation, moyenne ± écart-type entre graines, en nats par token. Entraînement cumulé : {{duree_h|.2f}} h (limite 40 h), {{min_par_unite|.2f}} min par unité, débit moyen {{debit_moyen|.0f}} tokens/s.

### Chaîne de mesure et santé

{{tableau_criteres}}

- Commits des runs : {{commits}}. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : {{lancements_sales}}. Runs repris : {{runs_repris}}.

{{tableau_sante}}

Recettes malsaines : {{liste_malsaines}}.

## 4. Comptage des tokens jamais vus

Erreur |log₂(D̂/D)| non bornée, médiane / maximum ; ✓ survit (médiane ≤ 0,5, maximum < 2). Grille, A, B, C : partie A ; E, F, G : partie B. Dernière colonne : différence appariée F − E de log₂ D̂.

{{tableau_comptage}}

Composante « comptage » : **{{composante_comptage}}**.

Détection sur les poids seuls (moyennes par recette ; AUC parmi les tokens de fréquence de référence non nulle) :

{{tableau_detection}}

Erreur signée moyenne par budget :

{{tableau_signees}}

![Comptage](figures/etape-3-comptage.png)

*(Interprétation : écrite après les résultats.)*

## 5. Front de maturation

Régression x_f = c − b·log₁₀ D − a·log₁₀ η_pic sur E et F ; intervalles par rééchantillonnage des groupes de graine.

{{tableau_front}}

Front x_f(0,25) par modèle (log₁₀ de la fréquence de référence) :

{{tableau_front_modeles}}

Estimateur de D par le front (médiane / maximum) :

{{tableau_front_est}}

![Front](figures/etape-3-front.png)

Composante « front » : **{{composante_front}}**.

*(Interprétation : écrite après les résultats.)*

## 6. Embeddings liés (G)

Écart du rapport norme finale / norme initiale des lignes jamais vues à Π(1 − ηₜλ) : {{G.ecart_plancher.0|.3f}} à {{G.ecart_plancher.1|.3f}} (G1 « pas de plancher » : {{G.G1_pas_de_plancher}}). AUC maximales : norme {{G.auc_norme_max|.3f}}, Magikarp {{G.auc_magikarp_max|.3f}} (G2 « non détectables » : {{G.G2_non_detectables}}). Comptages décisifs : échouent sur G : {{G.G3_comptage_echoue}}. Composante « liés » : **{{composante_lies}}** ; ce qui reste : {{G.reste}}.

*(Interprétation : écrite après les résultats.)*

## 7. P3 : embeddings contre la perte

{{tableau_p3}}

Poids de la combinaison figés avant l'entraînement (`configs/estimateurs_etape3.json`). Perte : estimateur figé de l'étape 2.

*(Interprétation : écrite après les résultats.)*

## 8. Limites

*(Écrites après les résultats.)*

## 9. Écarts au préenregistrement

*(Écrits après les résultats ; détail dans `deviations.md`.)*

## 10. Régénérer ce rapport

```bash
uv run python scripts/compter_fenetres.py                      # comptes par fenêtre des corpus
uv run python scripts/extraire_stats.py --racine runs           # poids -> statistiques brutes (poids finaux nécessaires)
uv run python scripts/extraire_stats_replie.py --racine runs    # poids -> lignes centrées
uv run python scripts/analyser_etape3_a.py                      # partie A
uv run python scripts/analyser_etape3.py                        # partie B et ce rapport
uv run python scripts/generer_carte.py                          # carte.md
```
