# Étape 1 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape1.py` à partir des fichiers bruts de `runs/` ; le texte est dans `rapports/etape-1.gabarit.md`. Tableaux complets : [etape-1-tableaux.md](etape-1-tableaux.md). Valeurs nommées : `etape-1-valeurs.json`. Règles appliquées : `preenregistrement-etape-1.md`.

## 1. Décision

**{{decision}}.** P1 (version réécrite) : {{P1}}.

Règle : préenregistrement, section 6. Un estimateur qui n'utilise que les poids « survit » s'il estime D à recette non vue (étalonné sur deux niveaux de ρ, testé sur le troisième) avec une erreur médiane d'au plus 0,5 doublement dans chacune des trois rotations et une erreur maximale inférieure à 2.

- Estimateurs qui survivent : {{n_survivants}}, dont {{n_stats_survivent}} statistiques seules. Parmi eux, {{n_survivants_battent}} battent l'inversion de la perte et {{n_survivants_completent}} la complètent.
- Inversion de la perte, même protocole : erreur médiane {{est.perte.mediane|.3f}} doublement, maximale {{est.perte.max|.3f}}. Estimateur qui ne sait rien : {{est.ne_sait_rien.mediane|.3f}} et {{est.ne_sait_rien.max|.3f}}.
- Estimateur à plusieurs statistiques : médiane {{est.multi.mediane|.3f}}, maximum {{est.multi.max|.3f}}, survit : {{est.multi.survit}}.
- Estimateur composé (ρ̂ lu sur le plancher, λ̂ lu sur une statistique) : médiane {{est.compose_poids.mediane|.3f}}, maximum {{est.compose_poids.max|.3f}}, survit : {{est.compose_poids.survit}}.
- Classement des {{n_stats_retenues}} statistiques : {{n_classe.horloge de durée}} horloges de durée, {{n_classe.mesure de ρ}} mesures de ρ, {{n_classe.mesure de la recette}} mesures de la recette (λ), {{n_classe.mixte}} mixtes, {{n_classe.insensible}} insensibles.
- Chaîne de mesure cassée : {{chaine_cassee}}. Tous les niveaux sains : {{tous_niveaux_sains}}.

## 2. Ce qui a été entraîné

Grille de 5 budgets × {{n_niveaux}} niveaux de ρ, à η_pic = {{eta_pic|g}} ; λ est fixé par la cellule, de {{lam_min|.4g}} à {{lam_max|.4g}}. Échelles complètes analysées : {{n_echelles}}, soit {{n_modeles_grille}} modèles en {{n_groupes_graine}} groupes de graine. {{n_runs_etape1_dans_grille}} modèles ont été entraînés à cette étape ; {{n_runs_reutilises}} viennent de l'étape 0 (diagonale λ = 0,25), sans réentraînement.

{{tableau_grille}}

Perte : moyenne ± écart-type entre graines, en nats par token.

Entraînement cumulé de l'étape : {{duree_etape1_h|.2f}} h (limite {{limite_h|g}} h), débit moyen {{debit_moyen|.0f}} tokens/s. Runs repris après interruption : {{liste_runs_repris}}.

![Perte d'évaluation](figures/etape-1-perte.png)

## 3. Chaîne de mesure et santé des niveaux

{{tableau_criteres}}

- **Code.** Les runs ont été lancés aux commits {{liste_commits_des_runs}}. L'empreinte git de `src/`, de la recette et de `uv.lock` y est celle du commit `7d38e3f` de l'étape 0.
- **Tests.** {{tests.n_reussis_pour_ce_code}} passage(s) de la suite enregistré(s) pour ce code avant les entraînements : « {{tests.resume}} », au commit `{{tests.commit}}`, le {{tests.date}}. La suite ne modifie aucun fichier suivi : {{tests.ne_modifient_aucun_fichier_suivi}}.
- **Arbre git au lancement.** {{n_lancements}} lancements tracés. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : {{n_lancements_arbre_non_propre}} ({{liste_lancements_arbre_non_propre}}).

Santé des niveaux (préenregistrement, section 3), sur les échelles complètes :

{{tableau_sante}}

## 4. Effet de D à ρ fixe

Avec les seuils de l'étape 0 (monotone, d′ ≥ 3 sur les quatre paires de budgets adjacents), le nombre de statistiques qui séparent les budgets est de {{n_separent_par_niveau.r025}} au niveau ρ = 0,25, {{n_separent_par_niveau.r1}} au niveau ρ = 1 et {{n_separent_par_niveau.r4}} au niveau ρ = 4, sur {{n_stats_retenues}}. {{n_separent_trois_niveaux}} séparent dans les trois niveaux ; {{n_separent_aucun_niveau}} dans aucun.

Ce comptage ne dit pas ce que ces statistiques lisent : dans un niveau, λ varie comme 1/D. C'est l'objet de la section 5.

À budget égal, les différences appariées entre niveaux voisins dépassent trois écarts-types à chacun des cinq budgets pour {{n_effet_recette.r025-r1}} statistiques (ρ = 0,25 contre 1) et {{n_effet_recette.r1-r4}} (ρ = 1 contre 4) ; {{n_effet_recette_toutes_paires}} pour les deux paires.

## 5. Ce que lisent les statistiques

Cinq modèles sont ajustés à chaque statistique : constante, fonction de D seul, de ρ seul, de λ seul, et quadratique des deux variables. Chaque modèle de la grille est prédit sans sa cellule ni son groupe de graine. E est l'erreur de prédiction en écarts-types entre graines (1 = bruit de graine) ; R² est la part expliquée au-delà de ce bruit. Une statistique est classée sur une variable si R² ≥ 0,9, « pure » si de plus E ≤ 2.

{{tableau_classes}}

Statistiques exclues (valeur non finie pour au moins un modèle) : {{liste_stats_exclues}}.

{{tableau_lectures}}

Tableau complet : [etape-1-tableaux.md](etape-1-tableaux.md). Carte des R² : [figures/etape-1-lectures.png](figures/etape-1-lectures.png).

{{bloc_figures_vues}}

**Hors grille.** Les modèles de l'étape 0 aux budgets {{liste_hors_grille_budgets}} (λ = 0,25) ne sont pas dans la grille. Sur les {{n_classees_une_variable}} statistiques classées sur une variable, {{n_confirmees_hors_grille}} sont confirmées : le modèle retenu y a la plus petite erreur des trois. Ces points sont à des niveaux de D et de λ de la grille, pas de ρ : le test est plus dur pour le modèle « ρ seul », qui doit interpoler.

**Statistiques mixtes.** {{n_mixtes_M2_R2_090}} des {{n_classe.mixte}} sont décrites à R² ≥ 0,9 par le modèle quadratique à deux variables ; {{n_mixtes_M2_adequat}} le sont au bruit de graine près.

## 6. Estimer D à recette non vue

Étalonnage sur deux niveaux de ρ, test sur le troisième, trois rotations. Erreur : |log₂(D̂/D)|, en doublements. L'écart à la perte est la différence d'erreur absolue moyenne (négatif : mieux que la perte), avec un intervalle à 95 % par rééchantillonnage des {{n_groupes_graine}} groupes de graine.

{{tableau_estimateurs}}

Les huit dernières lignes sont les statistiques seules les plus précises parmi les {{n_stats_etalonnables}} étalonnables dans les trois rotations ; {{n_stats_mieux_que_rien}} statistiques font mieux en médiane que l'estimateur qui ne sait rien. Toutes les statistiques : [etape-1-tableaux.md](etape-1-tableaux.md).

![Erreurs à recette non vue](figures/etape-1-estimateurs.png)

Choix faits dans chaque rotation, sur les seuls niveaux d'étalonnage :

{{tableau_choix}}

Variantes et diagnostics, hors décision :

{{tableau_estimateurs_annexes}}

L'estimateur composé suppose connus η_pic, la forme de la courbe, la taille de lot et σ_init.

## 7. Erreurs des poids et erreurs de la perte

{{tableau_correlation}}

Sont listés : l'estimateur à plusieurs statistiques, l'estimateur composé, et au plus six statistiques seules parmi celles qui survivent.

La combinaison est la moyenne des deux log₂ D̂, à poids égaux.

![Erreurs signées](figures/etape-1-erreurs-croisees.png)

## 8. Limites

- **Échelle des modèles.** {{parametres_M|.1f}} M de paramètres, dont {{parametres_corps_M|.1f}} M dans le corps du réseau ; de {{tokens_par_parametre_min|.2f}} à {{tokens_par_parametre_max|.1f}} tokens par paramètre. Les modèles à poids ouverts notables de 2025 sont entraînés à environ 300 tokens par paramètre (`litterature.md`, E3). Rien ici n'établit que le classement des statistiques se transporte à cette échelle.
- **Les grands ρ sont atteints par un produit η·λ élevé, pas par un entraînement long.** Au budget 1× du niveau le plus haut, la fenêtre d'oubli au pic vaut {{fenetre_oubli_min_pas|.0f}} pas. Un ρ de 4 obtenu en un million de pas avec un λ usuel n'est pas testé.
- **« Recette non vue » est étroit.** Seul λ change d'une recette à l'autre. η, la forme de la courbe, la taille de lot, la taille du modèle et la recette d'embeddings sont fixes ; l'étalonnage et le test partagent tout le reste.
- **Trois niveaux de ρ.** Le modèle « ρ seul » est saturé (trois niveaux, trois moyennes) : il ne peut être mis en défaut que hors grille.
- **{{n_echelles}} graines par cellule, appariées entre niveaux.** s repose sur {{ddl_s}} degrés de liberté nominaux, non indépendants.
- **67 statistiques testées une à une.** Une statistique seule qui survit est à confirmer par des graines nouvelles.
- Le texte de référence a la distribution du corpus d'entraînement.
- L'inversion de la perte est celle d'une seule taille de modèle : la barre de P3 complète, perte(N, D), n'est pas testée.

## 9. Écarts au préenregistrement

Détail dans `deviations.md` (E12 à E16 et suivants).

## 10. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs      # poids -> statistiques (demande les poids finaux)
uv run python scripts/analyser_etape1.py                   # statistiques -> tableaux, figures, rapport
```
