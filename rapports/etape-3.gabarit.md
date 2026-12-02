# Étape 3 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape3.py` (partie B) à partir des fichiers bruts de `runs/`, et de `rapports/etape-3-a-valeurs.json` (partie A, `scripts/analyser_etape3_a.py`) ; le texte est dans `rapports/etape-3.gabarit.md`. Tableaux complets : [etape-3-tableaux.md](etape-3-tableaux.md) et [etape-3-a-tableaux.md](etape-3-a-tableaux.md). Règles appliquées : `preenregistrement-etape-3.md`.

## 1. Issue

**{{issue_complete}}**

P2 : {{P2}}. P3 pour les embeddings : {{P3_embeddings}}.

Lecture des quatre composantes.

- **ρ** : par les poids seuls, ρ ne se lit à 5 % près que sur la recette A ; l'erreur vient de l'estimation de n̂₀ (version exacte : {{A.rho.par_recette.grille.rel_max_exact|.3f}} sur la grille), donc de la même lecture des poids que le comptage.
- **Comptage** : le nombre de tokens jamais vus détermine D par le modèle de tirage ; les poids ne livrent l'ensemble de ces tokens que de façon imparfaite (revue, R2, ci-dessous). Avec la détection exacte, les quatre comptages survivent sur les sept recettes (erreur médiane de {{comptage.exact:train:oracle.E.mediane|.2f}} à {{comptage.jetons:ref:oracle.E.mediane|.2f}} doublement sur E). Sur les poids seuls, aucun comptage décisif ne survit sur E, F ou G : la détection |s| < 0,15 est le verrou.
- **Front** : il existe sur E et F, recule vers les tokens rares quand D croît, et sa position ne dépend de η que par D·η² (â = {{front.0\.25.a|.2f}}, b̂ = {{front.0\.25.b|.2f}}, â / b̂ proche de 2 : revue, R1 ; loi confirmée hors échantillon à l'étape 4, `rapports/etape-4.md`) ; sa pente en log D diffère entre E et F : la forme préenregistrée ne tient pas.
- **Liés** : pas de plancher, mais les tokens jamais vus sont parfaitement détectables, par la règle inverse de celle des embeddings non liés (section 6).

Revérification (`verifications/revue-etape-3.md`, constats faits après les résultats, exploratoires) :
- **R1** : la position du front ne dépend de η que par D·η² : â / b̂ = {{revue.regression_front.k=a/b|.2f}} [{{revue.regression_front.k_ic95.0|.2f}} ; {{revue.regression_front.k_ic95.1|.2f}}]. Le classement « non résolu » vient de la pente en log D ({{front.0\.25.b|.2f}} au lieu de 1), pas de la dépendance à η (section 5).
- **R2** : la détection exacte compte les tokens de compte nul dans le journal d'entraînement ; elle valide le modèle de tirage, pas une lecture des poids. Sur les poids seuls, la détection compte trop de lignes (lignes détectées par ligne jamais vue : {{revue_R2}}), en partie par principe : un token vu une fois quand ηₜ est presque nul ne se distingue pas d'un token jamais vu.
- **R3** : ρ se lit à environ 15 % près au pire à ρ ≥ 1, pas « pas du tout » (erreur relative médiane / maximale à ρ ≥ 1 : {{revue_R3}}) ; l'erreur est un biais de n̂₀ dû aux faux positifs, plus fort à petit η.

P2 est réfutée sur ses trois branches. P3 pour les embeddings est « non réfutée » par la règle fixée d'avance, mais le contrôle de la section 7 montre que ce verdict ne tient qu'à une correction du biais de la perte : il ne montre pas que les embeddings ajoutent une information sur D.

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

Avec la détection exacte, l'erreur des comptages est la même sur E, F et G (mêmes graines, donc mêmes données vues dans le même ordre) : les comptes d'exposition ne dépendent que des données, et la différence F − E est nulle par construction. Ce n'est donc pas un test de l'indépendance à η du comptage : η n'agit que sur la lecture des poids. Le modèle de comptage, lui, tient : `exact:train` reste sous {{comptage.exact:train:oracle.E.max|.2f}} doublement ; `jetons:ref` dérive vers la surestimation au budget 16× ({{comptage.jetons:ref:oracle.E.signee_par_budget.16|+.2f}} en moyenne), à l'approche de D_sat.

Sur les poids seuls, E et F n'ont pas de weight decay sur les embeddings : une ligne jamais vue reste à l'initialisation, mais une ligne vue peu de fois, ou tard quand ηₜ est petit, en reste à moins de 0,15 en log. Sur {{detection.E.n_jamais_moyen|.0f}} lignes jamais vues, la détection en compte {{detection.E.n_det_moyen|.0f}} sur E et {{detection.F.n_det_moyen|.0f}} sur F : D̂ est sous-estimé de {{comptage.jetons:ref.E.signee_moyenne|.1f}} doublements en moyenne sur E et de {{comptage.jetons:ref.F.signee_moyenne|.1f}} sur F. Diviser η par deux augmente fortement les faux positifs (F − E décisive : {{diff_F_moins_E.jetons:ref.moyenne|+.2f}} doublement). Les erreurs diminuent quand D croît sur E et F, et augmentent sur G, où la règle de détection ne voit aucune ligne jamais vue.

## 5. Front de maturation

Régression x_f = c − b·log₁₀ D − a·log₁₀ η_pic sur E et F ; intervalles par rééchantillonnage des groupes de graine.

{{tableau_front}}

Front x_f(0,25) par modèle (log₁₀ de la fréquence de référence) :

{{tableau_front_modeles}}

Estimateur de D par le front (médiane / maximum) :

{{tableau_front_est}}

![Front](figures/etape-3-front.png)

Composante « front » : **{{composante_front}}**.

Le front se mesure sur les 20 modèles de E et F (aucun indéfini à s* = 0,25) et se déplace régulièrement avec D : pente de {{pente_front.E|.2f}} décade de fréquence par décade de D sur E, {{pente_front.F|.2f}} sur F. Mais il dépend de η : à D égal, le front de F est nettement plus haut (tableau ci-dessus), soit â = {{front.0\.25.a|.2f}} [{{front.0\.25.ic_a.0|.2f}} ; {{front.0\.25.ic_a.1|.2f}}], hors des trois classes. Comme les pentes en log D diffèrent entre E et F, la régression additive en log D et log η ne décrit pas ces données ; la valeur de â dépend du seuil s* ({{front.0\.1.a|.2f}} à 0,1, {{front.0\.5.a|.2f}} à 0,5). Avec deux valeurs de η seulement, â repose sur un seul contraste. Les courbes entières ne se superposent pas : leur plateau monte avec D et avec η (figure). La position du front, elle, ne dépend de η que par D·η² (revue, R1, exploratoire) : â / b̂ = {{revue.regression_front.k=a/b|.2f}} [{{revue.regression_front.k_ic95.0|.2f}} ; {{revue.regression_front.k_ic95.1|.2f}}], et F au budget b a le même front que E au budget b/4, à {{revue.test_D_eta_k.k=2.x_f_ecart_abs_median|.2f}} décade près en médiane, contre {{revue.test_D_eta_k.k=0.x_f_ecart_abs_median|.2f}} au même budget. La règle préenregistrée exigeait aussi une pente de 1 en log D ; elle est de {{front.0\.25.b|.2f}}, et la différence de pente entre E et F vient de la courbure de x_f en log(D·η²).

Étalonné sur E, le front donne D sur E à {{front_est.front.E.mediane|.2f}} doublement près (dans l'échantillon) et le sous-estime sur F (erreur signée moyenne {{front_est.front.F.signee_moyenne|+.2f}} doublements) ; même en corrigeant par η connu (`front_eta`), l'erreur médiane sur F reste {{front_est.front_eta.F.mediane|.2f}}. Le front ne lit pas D seul. La correction préenregistrée (f·D·η) ne suffit pas ; corrigé en D·η² à η connu (revue, R1, exploratoire), l'estimateur étalonné sur E a sur F une erreur médiane de {{revue.front_eta2_sur_F.mediane|.2f}} doublement (maximum {{revue.front_eta2_sur_F.max|.2f}}). Cette loi est testée hors échantillon à l'étape 4. Sur G, pas de front ({{pente_front.G_n_indefini}} fronts indéfinis sur 10) : la courbe de l'état ne franchit jamais le seuil par le bas.

## 6. Embeddings liés (G)

Écart du rapport norme finale / norme initiale des lignes jamais vues à Π(1 − ηₜλ) : {{G.ecart_plancher.0|.3f}} à {{G.ecart_plancher.1|.3f}} (G1 « pas de plancher » : {{G.G1_pas_de_plancher}}). AUC maximales : norme {{G.auc_norme_max|.3f}}, Magikarp {{G.auc_magikarp_max|.3f}} (G2 « non détectables » : {{G.G2_non_detectables}}). Comptages décisifs : échouent sur G : {{G.G3_comptage_echoue}}. Composante « liés » : **{{composante_lies}}** ; ce qui reste : {{G.reste}}.

Sans weight decay séparé, la matrice liée reçoit le gradient de la sortie sur chaque ligne à chaque pas : les lignes jamais vues sont poussées dans une direction commune et leur norme s'écarte du plancher (écart relatif de {{G.ecart_plancher.0|.0f}} à {{G.ecart_plancher.1|.0f}}). Elles ne sont pas près de n̂₀ : elles sont les plus éloignées. L'AUC de −|s| proche de 0 signifie que |s| les classe presque parfaitement, à l'envers de la règle préenregistrée ; le score à la Magikarp les sépare aussi ({{G.auc_magikarp_max|.4f}}). Le comptage échoue sur G parce que la règle |s| < 0,15 ne vise pas ces lignes, pas faute de signal. Une règle de détection propre aux embeddings liés n'a pas été préenregistrée ; elle n'est pas testée ici. C'est le cas des modèles publics liés (open-sci-ref, SmolLM3).

## 7. P3 : embeddings contre la perte

{{tableau_p3}}

Poids de la combinaison figés avant l'entraînement (`configs/estimateurs_etape3.json`). Perte : estimateur figé de l'étape 2.

La règle fixée d'avance donne « complète » pour les deux comptages décisifs ; aucun ne bat la perte seul. Le poids du comptage dans la combinaison est de {{p3.jetons:ref.controle_constant.part_du_poids|.1%}} (jetons) et {{p3.fenetres:ref.controle_constant.part_du_poids|.1%}} (fenêtres) : la combinaison est la perte décalée vers le bas d'une fraction de doublement, alors que la perte surestime D sur E, F et G (erreur signée moyenne {{perte_par_recette.E.signee_moyenne|+.2f}}, {{perte_par_recette.F.signee_moyenne|+.2f}}, {{perte_par_recette.G.signee_moyenne|+.2f}}).

Contrôle exploratoire, ajouté après les résultats (`deviations.md`, E36) : même combinaison, mêmes poids, avec à la place du comptage un estimateur sans aucune information sur D (log₂ D̂ constant, égal à la médiane des log₂ D̂ du comptage sur E, F, G). Il « complète » aussi la perte : écart moyen {{p3.jetons:ref.controle_constant.complete.diff_moyenne|+.3f}} [{{p3.jetons:ref.controle_constant.complete.ic95.0|+.3f}} ; {{p3.jetons:ref.controle_constant.complete.ic95.1|+.3f}}] (jetons), contre {{p3.jetons:ref.complete.diff_moyenne|+.3f}} pour la vraie combinaison. La vraie combinaison ne bat pas ce contrôle : écart {{p3.jetons:ref.controle_constant.reel_contre_constant.diff_moyenne|+.3f}} [{{p3.jetons:ref.controle_constant.reel_contre_constant.ic95.0|+.3f}} ; {{p3.jetons:ref.controle_constant.reel_contre_constant.ic95.1|+.3f}}] (jetons), {{p3.fenetres:ref.controle_constant.reel_contre_constant.diff_moyenne|+.3f}} [{{p3.fenetres:ref.controle_constant.reel_contre_constant.ic95.0|+.3f}} ; {{p3.fenetres:ref.controle_constant.reel_contre_constant.ic95.1|+.3f}}] (fenêtres). Le gain vient de la correction d'un biais de la perte propre à ces recettes, pas des embeddings. Le verdict préenregistré est rapporté tel quel ; il ne soutient pas l'idée que les embeddings complètent la perte.

## 8. Limites

- Une taille de modèle, un corpus, un tokenizer. D_sat ({{A.grand_D.jetons:ref.D_sat|.2g}} tokens) borne le comptage bien en dessous des modèles publics : à grand D, il ne reste que les tokens absents du corpus.
- E, F et G partagent leurs graines : les comptes d'exposition sont identiques entre recettes. L'indépendance du comptage à η n'est établie que pour le modèle de comptage, pas pour la lecture des poids, qui en dépend.
- Deux valeurs de η : la dépendance du front à η repose sur un contraste d'un facteur 2, avec 10 groupes de graine.
- Les poids de la combinaison de P3 viennent de A, B, C, où la perte a un autre biais que sur E, F, G ; sur G, la perte vient d'une autre architecture.
- Le front et la détection reposent sur des seuils fixés à l'étape 0 (0,15 ; 0,25) ; â change avec le seuil.
- Durées : {{min_par_unite|.2f}} min par unité, plus que l'estimation du préenregistrement ; la machine s'est mise en veille pendant des runs (débranchée, capot fermé ou batterie vide). Un run en veille est suspendu puis continue au même pas : aucun run n'a été repris d'un checkpoint, les résultats ne changent pas, seules les durées sont gonflées.

## 9. Écarts au préenregistrement

Détail dans `deviations.md`.

- **E35** : l'attente du secteur sous 40 % de batterie a été retirée du lanceur pendant la partie B ; les runs portent deux commits (`1e0734d`, `bac4890`), qui ne diffèrent que par `scripts/lancer.py`. Le critère 5 de la chaîne (code d'entraînement et recettes à leur empreinte) tient sur les 30 runs.
- **E36** : contrôle de la combinaison de P3 par un estimateur constant, ajouté après les résultats. Exploratoire, il ne change pas le verdict préenregistré mais en limite la portée (section 7).
- Aucune autre règle n'a été changée après les résultats : seuils, classes, estimateurs décisifs, poids de la combinaison et ensembles de décision sont ceux du préenregistrement.

## 10. Régénérer ce rapport

```bash
uv run python scripts/compter_fenetres.py                      # comptes par fenêtre des corpus
uv run python scripts/extraire_stats.py --racine runs           # poids -> statistiques brutes (poids finaux nécessaires)
uv run python scripts/extraire_stats_replie.py --racine runs    # poids -> lignes centrées
uv run python scripts/analyser_etape3_a.py                      # partie A
uv run python scripts/analyser_etape3.py                        # partie B et ce rapport
uv run python scripts/generer_carte.py                          # carte.md
```
