# Étape 0 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape0.py` à partir des fichiers bruts de `runs/` ; le texte est dans `rapports/etape-0.gabarit.md`. Tableaux complets : [etape-0-tableaux.md](etape-0-tableaux.md). Valeurs nommées : `etape-0-valeurs.json`.

## 1. Décision

**{{decision}}.**

Règle appliquée : préenregistrement, section 6. Elle demande au moins une statistique des poids qui soit monotone en D, sépare les quatre paires de budgets adjacents (d′ ≥ 3) et donne une erreur médiane d'au plus 0,5 doublement.

- {{n_separent}} statistiques sur {{n_stats}} remplissent les trois conditions, dont {{n_separent_invariantes}} invariantes à l'échelle des matrices.
- La plus précise est « {{meilleure.nom}} » : erreur médiane {{meilleure.erreur_mediane|.3f}} doublement, erreur maximale {{meilleure.erreur_max|.3f}}, d′ minimal {{meilleure.dprime_min|.3g}}.
- La plus précise des statistiques invariantes est « {{meilleure_invariante.nom}} » : erreur médiane {{meilleure_invariante.erreur_mediane|.3f}}, erreur maximale {{meilleure_invariante.erreur_max|.3f}}, d′ minimal {{meilleure_invariante.dprime_min|.3g}}.
- Aucun critère de chaîne cassée n'est déclenché (section 3).

**Ce que cette décision ne dit pas.** À η et λ fixes, ρ est proportionnel à D : ici ρ = {{rho_1|.4f}} au budget 1× et {{rho_16|.4f}} au budget 16×. Une statistique qui lit ρ sépare donc les budgets sans rien savoir de D. La statistique la plus précise, le plancher des embeddings, est exactement dans ce cas. Savoir ce qui survit quand ρ est tenu constant est l'objet de l'étape 1.

## 2. Ce qui a été entraîné

{{n_runs}} modèles finis de {{parametres|d}} paramètres, chacun avec sa propre courbe (échauffement puis cosinus jusqu'à zéro), en passage unique sur OpenWebText. Recette : embeddings d'entrée non liés, η_pic = {{eta_pic|g}}, λ = {{lam|g}} sur tous les tenseurs. Configuration complète : `preenregistrement.md`, section 2. Code au commit `{{commit_court}}` pour tous les runs.

{{tableau_budgets}}

En plus des {{n_runs_echelle}} modèles de l'échelle : un doublon du budget 1× à graine égale, et un contrôle au budget 16× avec λ = {{controle.lam|g}}.

Entraînement cumulé : {{duree_totale_h|.2f}} h, débit moyen {{debit_moyen|.0f}} tokens/s.

![Perte d'évaluation](figures/etape-0-perte.png)

La perte baisse de {{perte.gains_par_doublement.0|.3f}}, {{perte.gains_par_doublement.1|.3f}}, {{perte.gains_par_doublement.2|.3f}} puis {{perte.gains_par_doublement.3|.3f}} nat par doublement. L'écart-type groupé entre graines est de {{perte.s_groupe|.3f}} nat.

## 3. La chaîne de mesure

{{tableau_criteres}}

Critère 8 : `uv run pytest` passe au commit des runs (vérification manuelle, voir section 9).

Le premier critère est le plus exigeant. Pour chaque modèle, les lignes d'embedding dont le compte d'entrée journalisé est nul ont été comparées à leur norme initiale : leur rapport vaut Π(1 − ηₜ·λ), calculé à partir des taux journalisés, à {{chaine_ecart_median_max|.1e}} près en médiane et {{chaine_ecart_max|.1e}} au pire, sur les {{n_runs}} modèles. Le weight decay est donc appliqué comme prévu, le journal des taux est exact, et les comptes d'exposition désignent bien les lignes sans gradient.

## 4. Quelles statistiques séparent les budgets

{{n_stats}} statistiques ont été testées : sept grandeurs sur neuf matrices ou types de matrices ({{n_primaires}}), plus cinq grandeurs d'embedding.

{{tableau_separent}}

Lecture : d′ est l'écart entre deux budgets adjacents rapporté à l'écart-type groupé entre graines ; le bruit en doublements est ce même écart-type divisé par la variation de la statistique sur un doublement ; l'erreur est |log₂(D̂/D)| quand D̂ est lu sur une courbe d'étalonnage construite sans le modèle testé.

Trois constats.

**Les normes ne sont pas monotones.** Sur {{n_normes}} normes (Frobenius et spectrale), {{n_normes_monotones}} sont monotones en D et {{n_normes_separent}} seule sépare les cinq budgets ({{liste_normes_separent}}). {{n_normes_maximum_interieur}} passent par un maximum à un budget intermédiaire puis redescendent : {{liste_normes_maximum}}. Une même valeur de norme correspond alors à deux budgets. {{n_paires_toutes_sans_monotonie}} statistiques distinguent les quatre paires adjacentes sans être monotones ; la règle préenregistrée ne les compte pas comme séparantes.

![Normes de Frobenius](figures/etape-0-frobenius-couches.png)

**Les statistiques de forme du spectre sont monotones.** Le rang effectif et l'α de Hill des matrices Q et K décroissent régulièrement avec le budget.

![α de Hill](figures/etape-0-alpha_hill-couches.png)

**Des statistiques des poids sont plus précises que la perte, dans cette recette.** L'inversion de la perte d'évaluation donne une erreur médiane de {{perte.erreur_mediane|.3f}} doublement (maximum {{perte.erreur_max|.3f}}). {{n_plus_precises_que_perte}} statistiques des poids font mieux en médiane. Cette comparaison est interne à une recette connue et étalonnée ; elle ne préjuge pas de P3, qui compare les estimateurs à recette inconnue.

Carte complète des d′ : [figures/etape-0-dprime.png](figures/etape-0-dprime.png).

## 5. D ou ρ, et ce qui sature

Dans cette étape les deux abscisses sont la même variable à un facteur près ; chaque figure porte les deux axes. Les figures par statistique sont dans `rapports/figures/` (`etape-0-<statistique>-couches.png` et `-uniques.png`).

Statistiques qui saturent à grand ρ selon la règle préenregistrée (séparation de 1×–2× mais pas de 8×–16×, ou variation finale inférieure au quart de la variation initiale) : {{liste_saturent}}.

Cette règle marque aussi des statistiques non monotones, pour lesquelles « saturer » n'a pas de sens clair. Parmi les {{n_separent}} statistiques qui séparent, le tableau de la section 4 indique celles qui saturent. Hors de ce tableau, les normes de Q plafonnent entre 8× et 16× (d′ = {{tabs.q\.frobenius.dprime.3|.3g}} pour Frobenius, {{tabs.q\.spectrale.dprime.3|.3g}} pour la norme spectrale).

Sensibilité médiane des statistiques primaires, par paire de budgets : d′ = {{dprime_par_paire_mediane.0|.3g}}, {{dprime_par_paire_mediane.1|.3g}}, {{dprime_par_paire_mediane.2|.3g}}, {{dprime_par_paire_mediane.3|.3g}}. Elle ne s'effondre pas au plus grand ρ : la part des statistiques qui séparent une paire donnée reste entre {{part_separee_par_paire.2|.0%}} et {{part_separee_par_paire.0|.0%}}.

## 6. Embeddings d'entrée

### 6.1 Le plancher donne ρ

{{tableau_plancher}}

Moyennes sur les graines. ρ̂ = ln(σ_init·√d / plancher), avec σ_init = {{sigma_init|g}} supposé connu.

- **Version exacte** (lignes de compte nul d'après le journal) : erreur maximale {{rho_exact_erreur_max|.4f}} sur ρ.
- **Version référence** (lignes absentes du texte de référence) : erreur maximale {{rho_ref_erreur_max|.4f}}.
- **Poids seuls** : erreur maximale {{rho_poids_erreur_max|.3f}}, atteinte au budget 1×. À ρ faible le plancher n'est pas séparé des lignes peu vues : au budget 1×, {{emb.1.plancher_faux_positifs|.0f}} des {{emb.1.n_plancher|.0f}} lignes comptées au plancher ont en réalité été vues. À ρ ≥ 2 son erreur relative maximale est de {{rho_poids_erreur_relative_max_rho_ge_2|.1%}} ; à ρ < 1 elle atteint {{rho_poids_erreur_relative_max_rho_lt_1|.0%}}.

![ρ estimé](figures/etape-0-rho.png)

Ce résultat confirme la première branche de P2. Liu et al. (2026) avaient vérifié la relation plancher = Π(1 − ηₜ·λ) à taux constant sur un modèle jouet, et en ordre de grandeur sur un modèle public fini (OLMoE-1B-7B) à partir de sa recette publiée (`litterature.md`, E4). Ici, la relation est vérifiée sur des modèles finis dont on connaît exactement la courbe (écart relatif médian au produit attendu d'au plus {{chaine_ecart_median_max|.1e}}, section 3), puis inversée pour estimer ρ (erreur maximale de la version exacte : {{rho_exact_erreur_max|.4f}}). Réserve : sans savoir quelles lignes n'ont jamais été vues, la lecture n'est fiable qu'à partir de ρ ≈ 1. Le résultat porte sur ρ, pas sur D, et suppose σ_init connu. *Phrase corrigée le 18 novembre 2026 (`deviations.md`, E23).*

### 6.2 La courbe norme–exposition ne se superpose pas en f·D

![Norme des lignes contre exposition](figures/etape-0-lignes.png)

{{tableau_front}}

Les courbes des cinq budgets ne coïncident pas une fois tracées en fonction du nombre d'expositions : à expositions égales, une ligne peu vue a une norme d'autant plus basse que le budget est grand. Le front de maturation passe de {{emb.1.front_exact|.3g}} à {{emb.16.front_exact|.3g}} expositions entre 1× et 16× ; ce déplacement tient en partie à sa définition, puisque le plancher descend avec ρ. L'absence de superposition est cohérente avec la thèse (4.3), qui ne l'attend que dans la recette sans weight decay sur les embeddings, testée à l'étape 3 (ordre des étapes révisé le 18 novembre 2026, `deviations.md`, E20). La cause n'est pas isolée ici.

Les versions exacte et référence du front diffèrent d'au plus {{front_desaccord_max|.0%}} selon le budget. Le texte de référence est ici de même distribution que l'entraînement.

### 6.3 Le comptage du plancher n'estime pas D directement

L'estimateur préenregistré cherche D̂ tel que le nombre attendu de tokens jamais vus, calculé avec les fréquences de référence, égale le nombre de lignes au plancher. Son erreur va de {{emb.1.log2_erreur_D_comptage|+.2f}} doublements au budget 1× à {{emb.16.log2_erreur_D_comptage|+.2f}} au budget 16× (dernière colonne du tableau 6.1). Il échoue aux petits ρ pour la raison donnée en 6.1 : le plancher y absorbe des lignes vues. Il figure parmi les statistiques « qui séparent » uniquement parce que, monotone, il se laisse étalonner.

![Comptage du plancher](figures/etape-0-comptage.png)

## 7. Plancher de bruit

**Entre graines.** L'écart-type groupé s de chaque statistique est dans `etape-0-tableaux.md`. Converti en doublements de budget, il vaut au pire {{tabs.emb\.plancher_poids.bruit_doublements.3|.2g}} pour le plancher, {{tabs.k\.alpha_hill.bruit_doublements.3|.2g}} pour l'α de Hill de K et {{bruit_perte_doublements_max|.2g}} pour la perte.

**Non-déterminisme de MPS.** Le budget 1× de l'échelle 0 a été lancé deux fois avec la même graine. Les deux runs ont vu exactement les mêmes données (comptes d'exposition identiques : {{doublon.expositions_identiques}}), mais leurs poids diffèrent. Les pertes s'écartent de {{doublon.ecart_perte|.4f}} nat. Sur les {{doublon.n_stats}} statistiques primaires, l'écart entre les deux runs vaut {{doublon.ecart_sur_s_mediane|.2g}} s en médiane et {{doublon.ecart_sur_s_max|.2g}} s au pire ({{doublon.stat_max_nom}}) ; il dépasse un demi-écart-type pour {{doublon.n_sup_demi_s}} d'entre elles. Le bruit entre graines domine donc le non-déterminisme pour presque toutes les statistiques. Mesure faite sur un seul doublon, au plus petit budget.

## 8. Ce que coûte le weight decay fort

Le contrôle au budget 16× avec λ = {{controle.lam|g}} (ρ = {{controle.rho|.2f}}), même graine que {{controle.jumeau}}, atteint une perte de {{controle.perte|.3f}} contre {{controle.perte_jumeau|.3f}} : la recette de l'échelle perd {{controle.ecart_apparie|.3f}} ± {{controle.ecart_apparie_erreur_type|.3f}} nat (différence appariée sur les mêmes fenêtres), soit {{controle.ecart_en_doublements|.2f}} doublement de budget. La recette n'est donc pas optimale en perte à ρ = {{rho_16|.0f}}, mais elle reste saine au sens du préenregistrement : la perte y baisse encore de {{perte.gains_par_doublement.3|.3f}} nat entre 8× et 16×.

Le contrôle montre aussi que les statistiques dépendent de λ à D égal : la norme de Frobenius de la matrice d'embeddings y vaut {{controle.frobenius_emb|.0f}} contre {{controle.frobenius_emb_jumeau|.0f}}. Un seul run, sans répétition.

## 9. Limites

- Une seule recette, une seule taille de modèle, un seul corpus. Le corps du réseau ne compte que {{parametres_corps_M|.1f}} M de paramètres sur {{parametres_M|.1f}} M ; les budgets vont de {{tokens_par_parametre_min|.2f}} à {{tokens_par_parametre_max|.1f}} tokens par paramètre.
- Le ρ maximal ({{rho_16|.2f}}) est obtenu par un produit η·λ élevé (fenêtre d'oubli de {{fenetre_oubli_pas|.0f}} pas au pic), pas par un entraînement long.
- Les erreurs d'estimation sont internes à la recette : elles supposent connus η, λ, la courbe et la taille de lot.
- {{graines_min}} graines par budget : s repose sur {{ddl}} degrés de liberté.
- Le texte de référence a la même distribution que l'entraînement. La sensibilité à une référence différente n'est pas mesurée.
- L'α par KS est instable sur certaines matrices : son écart-type entre graines atteint {{tabs.attn_proj\.alpha_ks.s_groupe|.2g}} sur la projection d'attention, contre {{tabs.attn_proj\.alpha_hill.s_groupe|.2g}} pour l'α de Hill de la même matrice.
- Le doublon et le contrôle sont des runs uniques.
- Non vérifié par script : le passage de la suite de tests est constaté à la main (`uv run pytest`), pas enregistré dans les résultats.

## 10. Écarts au préenregistrement

Détail dans `deviations.md`. En bref : le dernier run a été interrompu puis repris depuis un checkpoint ; quelques choix d'analyse non fixés à l'avance ont dû être faits (extrapolation linéaire aux extrémités de la courbe d'étalonnage, front et comptage analysés en logarithme) ; le plancher et ρ̂ comptent pour deux statistiques alors qu'ils portent la même information.

## 11. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs --refaire   # poids -> statistiques (demande les poids finaux)
uv run python scripts/analyser_etape0.py                          # statistiques -> tableaux, figures, rapport
```
