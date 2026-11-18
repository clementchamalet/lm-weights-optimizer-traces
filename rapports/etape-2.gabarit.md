# Étape 2 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape2.py` à partir des fichiers bruts de `runs/`, de `configs/estimateurs_etape2.json` (estimateurs figés) et de `rapports/etape-2-a-valeurs.json` (partie A, `scripts/analyser_etape2_a.py`) ; le texte est dans `rapports/etape-2.gabarit.md`. Tableaux complets : [etape-2-tableaux.md](etape-2-tableaux.md) et [etape-2-a-tableaux.md](etape-2-a-tableaux.md). Règles appliquées : `preenregistrement-etape-2.md`.

## 1. Issue

**{{issue_complete}}.** P1 (version de l'étape 2) : {{P1}}.

{{PARTIE_B_RESUME}}

## 2. Partie A : le résultat de l'étape 1 rejoué sur le jeu replié

Analyse seule des modèles existants, faite avant le préenregistrement de l'étape 2 et avant tout entraînement ; postérieure aux résultats de l'étape 1, donc exploratoire. Règles des sections 5.2 et 5.3 de l'étape 1, inchangées (`scripts/grille.py`), appliquées à quatre jeux de statistiques (`preenregistrement-etape-2.md`, section 2). Le rejeu du jeu brut reproduit l'étape 1 : {{A.reproduit_etape1}}.

{{tableau_A_cote}}

Médianes et maximums en doublements, |log₂(D̂/D)|, à recette non vue (étalonnage sur deux niveaux de ρ, test sur le troisième). « Bornée » : estimation ramenée à [0,5× ; 32×] comme à l'étape 1. L'intervalle est celui de la médiane au test ρ = 4, par rééchantillonnage des 15 groupes de graine.

Ce que montre ce tableau :

- **Dès que les gains sont repliés, plus rien ne survit.** Avec les règles de l'étape 1, le jeu brut donne « {{A.jeux.brut.decision}} », le jeu replié et le jeu invariant total « {{A.jeux.replie.decision}} ». L'estimateur à plusieurs statistiques du jeu replié a une médiane de {{A.jeux.replie.est.multi.par_rotation.r4|.3f}} au test ρ = 4, au-dessus du seuil de 0,5 avec une probabilité de {{A.jeux.replie.bootstrap_multi.r4.p_sup_05|.2f}} par rééchantillonnage des groupes de graine ; il échoue aussi au test ρ = 1 ({{A.jeux.replie.est.multi.par_rotation.r1|.3f}}).
- **Les normes repliées de Q et de K mesurent la recette.** Une fois le gain replié, la norme de Q devient une « mesure de la recette », et son erreur médiane à recette non vue passe de {{A.jeux.brut.est.stat:q\.frobenius.mediane|.3f}} à {{A.jeux.replie.est.stat:q\.frobenius.mediane|.3f}} doublement. La forme bilinéaire QK, invariante à toutes les symétries exactes, fait de même ({{A.jeux.replie.est.stat:qk\.frobenius.mediane|.3f}}).
- **Une seule horloge de durée survit au repli** : {{A_horloges_repliees}}. Elle ne survit pas comme estimateur.
- **Les variables de jauge ne suffisent pas seules** : le meilleur estimateur qu'elles donnent, avec les règles de l'étape 1, a une médiane de {{A.jeux.jauge.est.multi.mediane|.3f}} et ne survit pas ({{A.jeux.jauge.est.multi.par_rotation.r4|.3f}} au test ρ = 4). C'est la combinaison du gain et de la projection, la norme brute, qui portait D.
- **Le maximum de l'étape 1 était un minorant.** Sans borne, l'erreur maximale de l'estimateur brut à plusieurs statistiques vaut {{A.jeux.brut.est.multi.non_borne.max|.3f}} doublement au lieu de {{A.jeux.brut.est.multi.max|.3f}} ; elle reste sous 2.

### Attaque à coût nul

Reparamétrisations exactes des 45 modèles de la grille, sans aucun ajustement (`scripts/attaque_jauge.py`). Perte sur les {{A_n_eval}} premières fenêtres du jeu d'évaluation, comparée fenêtre par fenêtre à la perte enregistrée en fin d'entraînement ; sans attaque, l'écart est nul au bit près.

{{tableau_A_perte}}

Déplacement de chaque estimateur de l'étape 1, même étalonnage que la section 5.3 (médiane / maximum de |û(attaqué) − û(original)|, en doublements, non borné) :

{{tableau_A_attaque}}

- Le repli des gains et γ × c ne changent la perte que par l'arrondi du calcul en float32 (au plus {{A.attaque.perte.repli.ecart_fenetre_max|.1e}} nats par fenêtre) et déplacent l'estimateur brut à plusieurs statistiques de l'étape 1 de {{A.attaque.estimateurs.brut.multi.gains_x2.mediane_abs|.2f}} doublement en médiane (γ × 2) et de {{A.attaque.estimateurs.brut.multi.repli.mediane_abs|.2f}} (repli) : **P4 se vérifie sans aucun ajustement**.
- Les estimateurs repliés ne bougent pas, à l'arrondi près : le plus grand déplacement de l'estimateur replié à plusieurs statistiques sous les attaques exactes vaut {{A.attaque.estimateurs.replie.multi.repli.max_abs|.1e}} doublement (repli ; statistiques repliées : écart maximal {{A_invariance_max|.1e}} sur l'échelle d'analyse).
- L'estimateur composé bouge sous le rééchelonnage du flux résiduel, même replié : son ρ̂ vient du plancher des embeddings, une norme, que S7 change.
- Le rééchelonnage du flux résiduel (S7) n'est pas exact : il change la perte de {{A.attaque.perte.residuel_x2.ecart_fenetre_max|.2g}} nats au plus par fenêtre.

## 3. Partie B : ce qui a été entraîné

Trois recettes hors de la famille de l'étape 1, graines nouvelles (préenregistrement, section 4). {{n_runs}} runs sur {{n_runs_plan}} prévus ; non faits : {{liste_runs_non_faits}}. Échelles complètes : A {{echelles_completes.A}}, B {{echelles_completes.B}}, C {{echelles_completes.C}}. Minimum pour analyser atteint : {{minimum_atteint}}.

{{tableau_pertes}}

Perte d'évaluation, moyenne ± écart-type entre graines, en nats par token. Entraînement cumulé : {{duree_h|.2f}} h (limite 40 h), {{min_par_unite|.2f}} min par unité, débit moyen {{debit_moyen|.0f}} tokens/s. Runs repris après interruption : {{runs_repris}}.

## 4. Chaîne de mesure et santé

{{tableau_criteres}}

- Commits des runs : {{commits}}. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : {{lancements_arbre_non_propre}}.

{{tableau_sante}}

Recettes malsaines : {{liste_malsaines}}.

## 5. Estimateurs figés sur les recettes nouvelles

Aucun réétalonnage : les estimateurs sont ceux de `configs/estimateurs_etape2.json`, étalonnés sur les 45 modèles de l'étape 1. Statistiques retenues par la procédure à plusieurs statistiques : brut, {{liste_multi.brut}} ; replié, {{liste_multi.replie}} ; invariant total, {{liste_multi.invariant}}.

{{tableau_estimateurs}}

Erreur |log₂(D̂/D)| non bornée par recette : médiane [IC 95 % par rééchantillonnage des groupes de graine] / maximum ; ✓ : survit sur la recette (médiane ≤ 0,5, maximum < 2). Dernière colonne : différence moyenne d'erreur absolue avec l'inversion de la perte sur les recettes saines réunies, et verdict « bat la perte ».

{{tableau_survie}}

Erreurs bornées à [0,5× ; 32×], pour comparaison avec l'étape 1 :

{{tableau_bornes}}

Erreur signée moyenne log₂(D̂/D) par recette et par budget :

{{tableau_signees}}

{{PARTIE_B_LECTURE}}

## 6. Analyses secondaires (hors décision)

**A contre B** (même groupe de graine, mêmes (D, λ), η divisé par deux) : différences appariées moyennes des statistiques des estimateurs figés, sur l'échelle d'analyse.

{{tableau_A_B}}

**C contre le niveau ρ = 1 de l'étape 1** (mêmes λ, gains sans weight decay dans C, graines différentes) : moyennes par budget, valeurs naturelles.

{{tableau_C_r1}}

**Estimateurs figés sous l'attaque de la partie A** (grille de l'étape 1, médiane / maximum de |Δû| en doublements) :

{{tableau_deplacement}}

## 7. Limites

{{PARTIE_B_LIMITES}}

## 8. Écarts au préenregistrement

Détail dans `deviations.md`.

{{PARTIE_B_ECARTS}}

## 9. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs           # poids -> statistiques brutes (poids finaux nécessaires)
uv run python scripts/extraire_stats_replie.py --racine runs    # poids -> jeu replié
uv run python scripts/attaque_jauge.py                          # partie A.3 (MPS)
uv run python scripts/analyser_etape2_a.py                      # partie A
uv run python scripts/analyser_etape2.py                        # partie B et ce rapport
```
