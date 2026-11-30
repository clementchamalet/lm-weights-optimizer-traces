# Étape 6 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape6.py` à partir des fichiers bruts de `runs/{N,S,K,L,E}_*`, des statistiques par ligne de l'embedding d'OLMo 7B April 2024 (`poids_publics/olmo7b-0424/`, `scripts/extraire_poids_etape6.py`) et des fichiers figés (`configs/etape6_fige.json`, `configs/front_etape4.json`, `configs/plan_etape6.yaml`) ; le texte est dans `rapports/etape-6.gabarit.md`. Tableaux complets : [etape-6-tableaux.md](etape-6-tableaux.md) et [etape-6-a-tableaux.md](etape-6-a-tableaux.md). Règles appliquées : `preenregistrement-etape-6.md`. Vérification indépendante : `verifications/revue-etape-6.md`.

## 1. Issues

- **A1, largeur (d = 512) : {{A.regles.N.issue}}** (prédiction de la marche aléatoire).
- **A2, échelle d'initialisation (σ_init = 0,04) : {{A.regles.S.issue}}** (prédiction de la marche aléatoire).
- **A3, lot : {{A.beta.issue}}**, β̂ = {{A.beta.beta|.3f}} [IC 95 % {{A.beta.ic95.0|.3f}} ; {{A.beta.ic95.1|.3f}}] sur {{A.beta.n}} runs (règle : IC inclus dans [0,75 ; 1,25]).
- **B, OLMo 7B April 2024 : {{B.issue}}** : erreur relative maximale {{B.rel_max|.3%}} sur les 10 checkpoints qui suivent `step0` (borne 15,5 %).

Aucune chaîne de mesure n'est cassée (A : {{A.chaine_cassee}} ; B : {{B.chaine_cassee}}). Les quatre recettes sont saines (N {{A.recettes_saines.N}}, S {{A.recettes_saines.S}}, K {{A.recettes_saines.K}}, L à 8× {{A.recettes_saines.L}}).

**Conséquences fixées d'avance** (préenregistrement, section 7). A1 et A2 : les deux prédictions de la marche aléatoire sont retenues ; le front devient une loi prédite, e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², indépendante de d ; la ligne du front de la carte devient « Q / σ_init², indépendant de d » ; l'article présente la prédiction (section 2) et la teste (section 5). A3 : le facteur du lot est établi de 2 048 à 8 192 tokens par pas, au sens de la tolérance préenregistrée (voir la lecture : β̂ est sous 1) ; le passage aux lots des modèles publics reste une extrapolation. B : le plancher garde ρ sur deux familles et deux codes (gpt-neox, OLMo).

**Lecture** (texte écrit après les résultats, `deviations.md`, E59).

- **A2. L'échelle d'initialisation déplace le front exactement comme le prédit Q / σ_init².** Avec toutes les matrices initialisées deux fois plus grandes, le front est là où la loi F le place pour Q / 4 : écart absolu médian {{A.regles.S.hypotheses.marche.0\.25.mediane|.3f}} décade [{{A.regles.S.hypotheses.marche.0\.25.ic95.0|.3f}} ; {{A.regles.S.hypotheses.marche.0\.25.ic95.1|.3f}}], au plus {{A.regles.S.hypotheses.marche.0\.25.max|.3f}}. Lu sur Q, le facteur qui recolle chaque run à la loi est compris entre {{X.facteur_Q_S.0|.3f}} et {{X.facteur_Q_S.1|.3f}}, à tous les budgets. Sans dépendance à σ_init, l'écart serait de {{A.regles.S.hypotheses.sans_sigma.0\.25.mediane|.2f}} décade. Inversé avec Q / σ_init², le front rend D à {{A.estimateurs.S.marche.mediane|.3f}} doublement près en médiane.
- **A1. La largeur ne change pas le front, à un écart près au plus petit budget.** Avec d = 512, le front est celui de E au même Q (pas par coordonnée) : écart médian {{A.regles.N.hypotheses.coordonnee.0\.25.mediane|.3f}} décade [{{A.regles.N.hypotheses.coordonnee.0\.25.ic95.0|.3f}} ; {{A.regles.N.hypotheses.coordonnee.0\.25.ic95.1|.3f}}]. Le pas par ligne (Q / 2) est à {{A.regles.N.hypotheses.ligne.0\.25.mediane|.3f}} décade. La borne haute de l'IC est près du seuil de 0,10 : l'écart vient surtout du budget 1× ({{X.ecart_par_budget.N_1|+.3f}} décade en moyenne, puis {{X.ecart_par_budget.N_2|+.3f}} à 2× et {{X.ecart_par_budget.N_4|+.3f}} à 4×), toujours du même signe (front moins avancé que prévu). Sur Q, le facteur vaut {{X.facteur_Q_N.1|.2f}}, {{X.facteur_Q_N.2|.2f}} et {{X.facteur_Q_N.4|.2f}}.
- **A3. Le front suit tokens par pas × Σηₜ² à grand budget, moins que proportionnellement au lot à petit budget.** β̂ = {{A.beta.beta|.3f}} est dans la tolérance préenregistrée, et l'issue est TOKENS PAR PAS × Σηₜ² RETENUE ; mais la borne haute de son IC, {{A.beta.ic95.1|.3f}}, est sous 1 : l'exposant n'est pas exactement 1. Budget par budget, β̂ vaut {{A.beta.par_budget.1|.2f}} à 1×, {{A.beta.par_budget.2|.2f}} à 2×, {{A.beta.par_budget.4|.2f}} à 4× et {{A.beta.par_budget.8|.2f}} à 8×. Sans loi interposée, à tokens égaux, le front est d'autant plus avancé que le lot est petit (et les pas nombreux), et l'écart se referme quand le budget croît : le facteur sur Q de L (lot de 2 048) passe de {{X.facteur_Q_tokens.L_1|.2f}} à 1× à {{X.facteur_Q_tokens.L_8|.2f}} à 8×, celui de K (lot de 8 192) de {{X.facteur_Q_tokens.K_1|.2f}} à {{X.facteur_Q_tokens.K_8|.2f}}. Hors décision, la règle de l'étape 5 appliquée à K seul donne {{A.regles.K.issue}} (tokens par pas × Σηₜ² : {{A.regles.K.hypotheses.tokens.0\.25.mediane|.3f}} [{{A.regles.K.hypotheses.tokens.0\.25.ic95.0|.3f}} ; {{A.regles.K.hypotheses.tokens.0\.25.ic95.1|.3f}}] ; Σηₜ² seul : {{A.regles.K.hypotheses.carres_seuls.0\.25.mediane|.3f}}), à cause des budgets 1× et 2× ; appliquée à L à 8× seul, elle donne {{A.regles.L.issue}} ({{A.regles.L.hypotheses.tokens.0\.25.mediane|.3f}} décade) : l'écart de L à 1× relevé à l'étape 5 s'est refermé. Inversé avec tokens par pas × Σηₜ², le front rend D à {{A.estimateurs.K.tokens.mediane|.2f}} doublement près en médiane sur K (au plus {{A.estimateurs.K.tokens.max|.2f}}), à {{A.estimateurs.L.tokens.mediane|.3f}} sur L à 8×.
- **B. Le plancher d'un second code public lit ρ.** Sur OLMo 7B April 2024, ρ̂ = −ln médiane(‖w_t‖/‖w_0‖) des lignes restées alignées sur `step0` suit λ·Σηₜ, calculé sur la courbe telle que codée, de ρ = {{X.B_rho.0|.4f}} à ρ = {{X.B_rho.1|.2f}} : erreur relative au plus {{B.rel_max|.3%}}, pente {{B.pente|.6f}}. Avec la description de la fiche (échauffement depuis 0), l'erreur monte à {{B.rel_max_a|.1%}} au pas 1 000 : comme pour Pythia, ρ ne se lit qu'avec la courbe exacte. La version poids seuls échoue ({{X.B_poids_seuls_fin|+.0%}} au pas 400 000) : les lignes jamais vues passent de {{X.B_detectes.0}} à {{X.B_detectes.1}}, sous les 252 qu'elle demande.

## 2. Partie A : ce qui a été entraîné

{{A.n_runs}} runs sur {{A.n_runs_plan}} prévus. Entraînement cumulé : {{A.duree_h|.2f}} h (garde-fou 15 h). Par recette : N {{A.par_recette.N.min_par_unite|.1f}} min par unité ({{A.par_recette.N.tokens_par_s|.0f}} tokens/s), S {{A.par_recette.S.min_par_unite|.1f}} ({{A.par_recette.S.tokens_par_s|.0f}}), K {{A.par_recette.K.min_par_unite|.1f}} ({{A.par_recette.K.tokens_par_s|.0f}}), L à 8× {{A.par_recette.L.min_par_unite|.1f}} ({{A.par_recette.L.tokens_par_s|.0f}}). Commit des runs : {{A.commits}} (préenregistrement : `{{A.commit_preenregistrement}}`). Lancements avec un fichier suivi modifié : {{A.lancements_sales}}. Runs repris à leur dernier checkpoint : {{A.runs_repris}}. La machine a hiberné pendant N_b04_g12 (batterie vide) ; le processus a repris en mémoire au réveil, sans redémarrage (`deviations.md`, E59).

{{tableau_chaine}}

{{tableau_sante}}

## 3. Parties A1 et A2 : largeur et échelle d'initialisation

Écart e = x_f observé − x_f prédit, à s* = 0,25 ; prédiction par la loi F figée (étape 4), sans paramètre ajusté.

{{tableau_runs}}

{{tableau_hypotheses}}

Règle (section 3.3 du préenregistrement) : une hypothèse est retenue si la borne haute de l'IC à 95 % de son écart médian est ≤ 0,10 décade et si l'IC de l'autre est entièrement au-dessus. Pour N et S, les contrôles de forme (s* = 0,1 et 0,5) donnent le même classement ; pour K, s* = 0,1 le donne aussi et s* = 0,5 met les deux hypothèses à égalité en médiane. À s* = 0,5, le front de S_b01 n'est pas défini (la courbe de s n'atteint pas 0,5 dans le domaine) : l'écart y est infini et l'IC non borné, sans effet sur la décision, prise à s* = 0,25.

![Front](figures/etape-6-front.png)

## 4. Partie A3 : l'exposant du lot

y = log₁₀ Q̂ − log₁₀ Σηₜ², Q̂ lu sur la loi F inversée ; β̂ est la pente commune de y contre log₁₀ B, une constante par budget. Si le front suit tokens par pas × Σηₜ², les points s'alignent sur la droite en tirets ; s'il suit Σηₜ² seul, sur l'horizontale en pointillés.

{{tableau_beta}}

![β](figures/etape-6-beta.png)

## 5. Partie B : le plancher d'OLMo 7B April 2024

Détection des lignes jamais vues : 1 − cos(w_t, w_0) ≤ δ = 3,07·10⁻⁸ (100 fois le pire arrondi float32 de la décroissance, simulé). Les 24 lignes de remplissage sont détectées à chaque checkpoint ; leur plus grand 1 − cos vaut {{X.B_uncos_max_remplissage|.2e}}, l'ordre de grandeur de l'arrondi simulé. `step0` : norme médiane {{B.norme_mediane_step0|.5f}} (0,98658 attendu pour la normale tronquée de σ = 1/√4096), plus grande valeur absolue {{B.valeur_max_abs_step0|.6f}} pour 3σ = {{B.trois_sigma|.6f}}. Transferts : {{X.B_go|.2f}} Go pour les 11 tenseurs lus.

{{tableau_B}}

![OLMo](figures/etape-6-olmo.png)

## 6. Exploratoire

Rien de cette section n'était préenregistré ; elle ne fixe aucune issue (`deviations.md`, E59).

**Ce qui n'explique pas l'écart du lot.** Première lecture envisagée après les résultats : quand un token revient avant qu'Adam ait oublié sa dernière occurrence (environ 1 / (1 − β₂) = 20 pas), les deux occurrences partagent leur normalisation et la ligne bouge moins qu'avec deux occurrences isolées ; un grand lot rapproche les occurrences. Cette lecture prédit que le facteur sur Q dépend du nombre moyen d'occurrences par pas d'un token du front, f·B. Elle ne tient pas :

{{tableau_exploratoire}}

L à 1× et E à 2× ont presque le même f·B ({{X.presence_front.L_1|.4f}} et {{X.presence_front.E_2|.4f}}) et des facteurs de {{X.facteur_Q_tokens.L_1|.2f}} et {{X.facteur_Q_tokens.E_2|.2f}} ; le facteur ne dépend pas non plus du seul nombre de pas (L à 1×, E à 2× et K à 4× ont 2 000 pas et des facteurs de {{X.facteur_Q_tokens.L_1|.2f}}, {{X.facteur_Q_tokens.E_2|.2f}} et {{X.facteur_Q_tokens.K_4|.2f}}). Ce qui ordonne les écarts est le lot relatif à E à budget égal, et ce qui les referme est le budget. N, qui a le lot et les pas de E, montre aussi un écart au budget 1× qui se referme ensuite ; S n'en montre pas. La cause de cet écart de petit budget n'est pas établie ici.

## 7. Limites

Texte écrit après les résultats (E59). S'ajoutent à la section 8 du préenregistrement :

- **A3 : « retenue » veut dire « dans la tolérance », pas β = 1.** La tolérance [0,75 ; 1,25] a été fixée large pour séparer deux hypothèses distantes d'une unité. β̂ = {{A.beta.beta|.2f}} les sépare sans ambiguïté, mais son IC exclut 1, et β̂ par budget monte de {{A.beta.par_budget.1|.2f}} à {{A.beta.par_budget.8|.2f}}. D se lit à lot connu avec une erreur qui dépend du budget (sur K, {{A.estimateurs.K.tokens.mediane|.2f}} doublement en médiane). Le prolongement de β à 8 192 tokens par pas vers les lots des modèles publics (environ 4 M) n'est pas testé.
- **A1 : la borne haute est à {{A.regles.N.hypotheses.coordonnee.0\.25.ic95.1|.3f}}**, juste sous le seuil, à cause du budget 1×. Une largeur de plus seulement.
- **A2 : σ_init multiplie toutes les matrices**, pas les seules lignes de l'embedding. Le résultat dit que le front suit l'échelle d'initialisation du réseau ; il ne sépare pas l'effet de la norme initiale des lignes de celui du reste du réseau.
- **Deux graines par point, un η_pic, le cosinus, des lots de 2 048 à 8 192 tokens.**
- **B : une famille de plus**, première phase seulement, λ et courbe publiés supposés exacts, lot de 1 024 séquences d'après la configuration corrigée. La version exacte demande `step0` publié.

## 8. Écarts au préenregistrement

Détail dans `deviations.md`, E59. Aucune règle de décision, aucun seuil ni aucun ensemble n'a changé ; l'analyse préenregistrée a tourné telle quelle. Écrits ou ajoutés après les résultats : le texte de lecture (section 1), la section exploratoire (section 6) et les limites (section 7) ; dans `scripts/analyser_etape6.py`, la fonction `exploratoire` (valeurs d'affichage et tableau de la section 6 ; les valeurs des parties A et B sont identiques avant et après son ajout). Incidents : hibernation pendant un run, extraction des poids d'OLMo achevée par une enveloppe non suivie aux réglages réseau reportés ensuite dans le script.

## 9. Régénérer ce rapport

```bash
DATE_FIGE=2026-11-30 uv run python scripts/figer_etape6.py   # relit les fichiers figés à leur date, s'arrête s'ils diffèrent
uv run python scripts/analyser_etape6.py           # parties A et B, tableaux, figures et ce rapport
uv run python verifications/revue_etape6.py        # recalcul indépendant
uv run python scripts/generer_carte.py             # carte.md
```

Dans un worktree qui emprunte l'environnement du dépôt principal, remplacer `uv run python` par l'interpréteur de ce dépôt avec `PYTHONPATH=src:scripts` (`deviations.md`, E57).
