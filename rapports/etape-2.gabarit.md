# Étape 2 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape2.py` à partir des fichiers bruts de `runs/`, de `configs/estimateurs_etape2.json` (estimateurs figés) et de `rapports/etape-2-a-valeurs.json` (partie A, `scripts/analyser_etape2_a.py`) ; le texte est dans `rapports/etape-2.gabarit.md`. Tableaux complets : [etape-2-tableaux.md](etape-2-tableaux.md) et [etape-2-a-tableaux.md](etape-2-a-tableaux.md). Règles appliquées : `preenregistrement-etape-2.md`.

## 1. Issue

**{{issue_complete}}.** P1 (version de l'étape 2) : {{P1}}.

- **Ce qui survit.** Un seul estimateur décisif survit sur les trois recettes : celui à plusieurs statistiques du jeu replié (identique pour le jeu invariant total), qui combine {{liste_multi.replie}}. Erreur médiane non bornée : A {{est.multi_replie.par_recette.A.mediane|.2f}}, B {{est.multi_replie.par_recette.B.mediane|.2f}}, C {{est.multi_replie.par_recette.C.mediane|.2f}} doublement. Erreur maximale : {{est.multi_replie.par_recette.A.max|.2f}}, {{est.multi_replie.par_recette.B.max|.2f}}, {{est.multi_replie.par_recette.C.max|.2f}}.
- **Il ne bat pas la perte.** L'inversion de la perte fait mieux sur chaque recette : {{est.perte.par_recette.A.mediane|.2f}}, {{est.perte.par_recette.B.mediane|.2f}}, {{est.perte.par_recette.C.mediane|.2f}} doublement. Sur les trois recettes réunies, l'erreur de l'estimateur replié dépasse celle de la perte de {{est.multi_replie.bat.difference_moyenne|.2f}} doublement en moyenne [IC 95 % {{est.multi_replie.bat.ic95.0|.2f}} ; {{est.multi_replie.bat.ic95.1|.2f}}]. Il fait mieux que l'estimateur qui ne sait rien ({{est.ne_sait_rien.par_recette.A.mediane|.2f}}).
- **La survie est au seuil.** Pour chaque recette, la probabilité que la médiane dépasse 0,5 vaut {{est.multi_replie.par_recette.A.p_sup_05|.2f}} (A), {{est.multi_replie.par_recette.B.p_sup_05|.2f}} (B) et {{est.multi_replie.par_recette.C.p_sup_05|.2f}} (C), par rééchantillonnage des groupes de graine. La probabilité que la survie tienne sur les trois recettes à la fois vaut {{explo.p_survie.multi_replie.trois|.2f}} (exploratoire, section 5). Le verdict suit la règle préenregistrée, qui porte sur la médiane observée ; un autre tirage de graines l'aurait plus probablement renversé que confirmé.
- **L'estimateur de l'étape 1 ne survit pas hors de sa famille.** La norme brute de K survit sur A ({{est.multi_brut.par_recette.A.mediane|.2f}}), qui ne change que ρ, et échoue sur B ({{est.multi_brut.par_recette.B.mediane|.2f}}) et sur C ({{est.multi_brut.par_recette.C.mediane|.2f}}). Les normes brutes seules font de même. Ce qui portait D à l'étape 1 dépendait de η et du weight decay des gains.
- **Conséquence fixée d'avance** (préenregistrement, section 9). Les poids portent D hors de la famille de l'étape 1, par une statistique de la fonction, sans rien ajouter à la perte. Le papier devient la carte de l'identifiable, avec cette survie comme résultat ; « estimer D par les poids » n'est plus la thèse centrale.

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

Ce que montrent ces tableaux :

- **Normes brutes : elles suivent η.** Sur B, qui divise η par deux à (D, λ) égaux, l'estimateur brut sous-estime D de {{est.multi_brut.par_recette.B.signee.1|+.2f}} doublement à 1× et de {{est.multi_brut.par_recette.B.signee.16|+.2f}} à 16×. Les normes brutes de Q et de K baissent nettement de A à B (section 6, A contre B), alors que la perte change peu. Sur C, il sous-estime aussi ({{est.multi_brut.par_recette.C.signee.1|+.2f}} à 1×). Hors de la famille « λ seul varie », la norme brute lit une combinaison de η, λ et D, ainsi que le traitement des gains.
- **Normes repliées : elles suivent le weight decay des gains.** Elles survivent sur A et sur B et échouent sur C, où elles surestiment D de {{est.seule:replie:q\.frobenius.par_recette.C.signee.1|+.2f}} doublement à 1× et de {{est.seule:replie:q\.frobenius.par_recette.C.signee.16|+.2f}} à 16× (norme de Q). Sans weight decay, les gains grandissent (section 6, C contre ρ = 1), donc la norme repliée aussi. Elle est invariante aux symétries, mais la recette change la fonction apprise : c'est une mesure de la recette, comme dans la partie A.
- **L'estimateur replié à plusieurs statistiques : du bruit sur A et B, un biais sur C.** Sur A et B, ses erreurs signées changent de signe d'un budget à l'autre (A : {{est.multi_replie.par_recette.A.signee.1|+.2f}} à 1×, {{est.multi_replie.par_recette.A.signee.8|+.2f}} à 8×, {{est.multi_replie.par_recette.A.signee.16|+.2f}} à 16×). Sur C, elles sont positives à tous les budgets, de {{est.multi_replie.par_recette.C.signee.2|+.2f}} (2×) à {{est.multi_replie.par_recette.C.signee.1|+.2f}} (1×) : sans weight decay des gains, il surestime D. Son erreur médiane reste juste sous le seuil de 0,5 sur chaque recette (section 1). La kurtosis repliée de la matrice de sortie, seule, n'est pas étalonnable : ses moyennes par budget ne sont pas monotones. Elle ne porte D qu'en combinaison avec l'α de Hill.
- **L'inversion de la perte reste meilleure, même sur C, où elle se dégrade.** C a une perte plus basse à D égal, donc la perte surestime D ({{est.perte.par_recette.C.signee.1|+.2f}} doublement à 1×). Son erreur médiane sur C reste sous celle de tous les estimateurs par les poids.
- **L'invariance tient.** Sous l'attaque de la partie A, les estimateurs repliés figés ne bougent qu'à l'arrondi près ({{deplacement.multi_replie.repli.max_abs|.1e}} doublement au plus). L'estimateur brut bouge de {{deplacement.multi_brut.gains_x2.mediane_abs|.2f}} doublement sous γ × 2.

Probabilité de survie par rééchantillonnage des groupes de graine (budget, échelle), tirés ensemble pour les trois recettes, qui les partagent. Exploratoire, ajoutée après lecture des résultats (`deviations.md`, E27) ; la décision n'en dépend pas.

{{tableau_explo_survie}}

## 6. Analyses secondaires (hors décision)

**A contre B** (même groupe de graine, mêmes (D, λ), η divisé par deux) : différences appariées moyennes des statistiques des estimateurs figés, sur l'échelle d'analyse.

{{tableau_A_B}}

**C contre le niveau ρ = 1 de l'étape 1** (mêmes λ, gains sans weight decay dans C, graines différentes) : moyennes par budget, valeurs naturelles.

{{tableau_C_r1}}

**Estimateurs figés sous l'attaque de la partie A** (grille de l'étape 1, médiane / maximum de |Δû| en doublements) :

{{tableau_deplacement}}

## 7. Limites

- **Survie au seuil.** Le verdict « P1 réfutée » tient à une médiane observée sous 0,5 sur chaque recette. Par rééchantillonnage, il ne tient sur les trois recettes à la fois qu'avec une probabilité de {{explo.p_survie.multi_replie.trois|.2f}} (section 5). C'est un résultat faible, à confirmer avec plus de graines avant d'en faire un résultat de papier.
- **Interpolation en ρ.** Les recettes nouvelles ont ρ = 2 (A) ou ρ = 1 (B, C), à l'intérieur de l'intervalle d'étalonnage [0,25 ; 4]. Avec les règles de l'étape 1, le même jeu replié échouait en extrapolation (médiane {{A.jeux.replie.est.multi.par_rotation.r4|.2f}} au test ρ = 4, partie A). La survie hors de [0,25 ; 4] n'est pas testée.
- **Ce qui n'a pas varié.** Une seule architecture et une seule taille (embeddings non liés), un seul jeu de données, une seule courbe de taux (cosinus jusqu'à zéro), AdamW. η ne varie que d'un facteur 2, et un seul autre choix de weight decay a été testé, celui des gains.
- **Peu de graines.** Trois groupes de graine pour A, deux pour B et C (10 modèles chacune). Les intervalles de la section 5 sont larges ; celui de la médiane sur B va de {{est.multi_replie.par_recette.B.ic95.0|.2f}} à {{est.multi_replie.par_recette.B.ic95.1|.2f}}.
- **Même référence pour tous les estimateurs.** Les estimateurs par les poids et l'inversion de la perte sont étalonnés sur la même grille, même architecture et mêmes données. La comparaison ne dit rien du cas où la perte d'évaluation ne serait pas mesurable.
- **Partie A exploratoire.** Le jeu replié et ses conclusions ont été définis après les résultats de l'étape 1 ; seule la partie B est préenregistrée.
- **Revérification** (`verifications/revue-etape-2.md`, faite après les résultats : constats exploratoires ; ajout du 20 novembre 2026, `deviations.md`, E28). Elle reproduit les chiffres de ce rapport avec un code séparé. R1 : la survie tient à la paire retenue d'avance. Des quatre secondes statistiques suivantes du critère de sélection, ajustées chacune avec la kurtosis de sortie, {{revue_R1_n_suivantes_echouent}} échouent sur au moins une recette ({{revue_R1_suivantes}}). R3 : P3 n'était pas testée. Les erreurs signées des poids et de la perte sont décorrélées (r = {{revue.p3.A.corr_erreurs_signees|.2f}} sur A, {{revue.p3.B.corr_erreurs_signees|.2f}} sur B, {{revue.p3.C.corr_erreurs_signees|.2f}} sur C), mais la moyenne simple des deux estimations fait moins bien que la perte seule (erreur médiane {{revue.p3.A.mediane_moyenne_des_deux|.2f}} contre {{revue.p3.A.mediane_perte|.2f}} sur A, {{revue.p3.B.mediane_moyenne_des_deux|.2f}} contre {{revue.p3.B.mediane_perte|.2f}} sur B, {{revue.p3.C.mediane_moyenne_des_deux|.2f}} contre {{revue.p3.C.mediane_perte|.2f}} sur C). Décision prise ensuite : aucune graine de plus n'est entraînée pour confirmer cette survie, présentée dans le papier comme un résultat faible (thèse, section 7 ; `deviations.md`, E29).

## 8. Écarts au préenregistrement

Détail dans `deviations.md`.

- **Avant l'entraînement** : E20 à E26 (ordre des étapes, corrections des rapports des étapes 0 et 1 et de la thèse, P1 réécrite, choix de la partie A, outillage).
- **Pendant l'entraînement** : aucun. {{n_runs}} runs sur {{n_runs_plan}}, sans interruption ni reprise, tous lancés depuis le commit {{commits}}, sans fichier suivi modifié. Durée cumulée de {{duree_h|.1f}} h, sous le garde-fou de 40 h. Le débit par run a varié de {{debit_min|.0f}} à {{debit_max|.0f}} tokens/s, plus bas pendant la journée du 19 novembre ; macOS n'a enregistré aucun bridage thermique, et la cause n'a pas été vérifiée.
- **Après les résultats (E27).** Le script d'analyse a été exécuté tel que commité avant l'entraînement ; il a donné l'issue et tous les tableaux. Ont été ajoutés ensuite : les textes d'interprétation (prévus, à écrire après les résultats), la probabilité de survie conjointe de la section 5 (exploratoire), le débit minimal et maximal par run, et la lecture des clés entières (budgets) dans le gabarit ; aucune valeur de la décision n'a changé. Dans la thèse, le verdict de P1 et l'issue de l'étape 2 ont été reportés, et les renvois à la section des issues du préenregistrement corrigés (section 9, et non 6).

## 9. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs           # poids -> statistiques brutes (poids finaux nécessaires)
uv run python scripts/extraire_stats_replie.py --racine runs    # poids -> jeu replié
uv run python scripts/attaque_jauge.py                          # partie A.3 (MPS)
uv run python scripts/analyser_etape2_a.py                      # partie A
uv run python scripts/analyser_etape2.py                        # partie B et ce rapport
```
