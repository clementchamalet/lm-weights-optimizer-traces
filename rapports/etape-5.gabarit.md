# Étape 5 — rapport

Analyse du {{date_analyse}}. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape5.py` à partir des fichiers bruts de `runs/L_*`, des statistiques par ligne des poids publics (`poids_publics/`, `scripts/extraire_poids_publics.py`), des comptes de fréquences d'OLMo-mix-1124 (`frequences/olmo/`) et des fichiers figés (`configs/etape5_fige.json`, `configs/front_etape4.json`) ; le texte est dans `rapports/etape-5.gabarit.md`. Tableaux complets : [etape-5-tableaux.md](etape-5-tableaux.md) et [etape-5-a-tableaux.md](etape-5-a-tableaux.md). Règles appliquées : `preenregistrement-etape-5.md`.

## 1. Issues

- **A, contraste de lot : {{A.issue}}.**
- **B, Pythia : {{B.issue}}.**
- **C, OLMo 2 1B : {{C.issue}}.**

Aucune chaîne de mesure n'est cassée (A : {{A.chaine_cassee}} ; B : {{B.chaine_cassee}} ; C : {{X.C_chaine_cassee}}). La recette L est saine : {{A.sante.sain}}.

**Lecture** (texte écrit après les résultats, `deviations.md`, E52 et E53).

- **A. Σηₜ² seul est rejetée ; tokens par pas × Σηₜ² colle en médiane, mais la règle ne la retient pas.** Avec un lot divisé par deux à tokens égaux, le front est là où le prédit tokens par pas × Σηₜ², à {{A.hypotheses.tokens.0\.25.mediane|.3f}} décade près en médiane. Σηₜ² seul prédit un front plus rare que l'observé de {{A.hypotheses.carres_seuls.0\.25.mediane|.2f}} décade, sur chacun des six runs. La borne haute de l'intervalle de tokens par pas × Σηₜ² vaut {{A.hypotheses.tokens.0\.25.ic95.1|.3f}}, au-dessus du seuil de 0,10 de {{X.depassement_seuil_tokens|.3f}} décade. L'issue préenregistrée est donc AUCUNE DES DEUX, et la réserve du lot reste dans la carte. L'écart vient des deux runs à 1× ({{X.ecart_tokens_par_budget.1|+.3f}} décade en moyenne, contre {{X.ecart_tokens_par_budget.2|+.3f}} à 2× et {{X.ecart_tokens_par_budget.4|+.3f}} à 4×). Il ne tient pas à la loi : sans loi, le front de L est en dessous de celui de E au même budget de {{X.L_moins_E_par_budget.1|+.3f}} décade à 1×, {{X.L_moins_E_par_budget.2|+.3f}} à 2× et {{X.L_moins_E_par_budget.4|+.3f}} à 4×. La différence entre lots diminue donc avec le budget ; sa cause n'est pas établie ici. Inversé avec tokens par pas × Σηₜ², le front donne D à {{A.estimateurs.tokens.mediane|.2f}} doublement près en médiane (maximum {{A.estimateurs.tokens.max|.2f}}).
- **B. Le plancher lit ρ d'un modèle public.** Sur Pythia 70M, 160M et 410M, ρ̂ = −ln médiane(‖w_t‖/‖w_0‖) des lignes restées alignées sur `step0` suit λ·Σηₜ calculé sur la courbe publiée : erreur relative au plus {{X.B_rel_max_tous|.1%}} sur {{X.B_n_checkpoints}} checkpoints, ρ de {{X.B_rho_pub.0|.3f}} à {{X.B_rho_pub.1|.2f}}, pente {{X.B_pentes.0|.4f}}. La forme de la décroissance est l'exponentielle de λ·Σηₜ, sans autre paramètre. **La contradiction C3 est tranchée** : Pythia applique le weight decay découplé aux lignes jamais vues, comme le dit son code. L'interprétation de Magikarp (un weight decay limité aux lignes de la passe avant) ne tient pas sur ces poids. La version poids seuls échoue ({{X.B_rel_poids_seuls_fin.0|.0%}} à {{X.B_rel_poids_seuls_fin.1|.0%}} au dernier checkpoint) : elle demande plus de lignes jamais vues que les {{X.B_detectes.0}} à {{X.B_detectes.1}} que compte Pythia. La version exacte détecte ces lignes par leur alignement sur `step0` ; sans `step0` publié, le plancher de Pythia ne se lirait pas.
- **C. Le front n'est pas testable sur ce début d'entraînement.** Sur les {{X.C_n_checkpoints}} checkpoints, aucun front x_f(0,25) n'est défini dans le domaine fiable (log₁₀ f de {{X.C_domaine.log10f_min|.2f}} à {{X.C_domaine.log10f_max|.2f}}). La courbe de s y est presque plate en fréquence et monte d'un bloc avec l'entraînement : sous 0,25 partout jusqu'au pas 4 000, au-dessus partout ensuite (section 5). Dans tout le domaine, les lignes bougent donc presque au même rythme, quelle que soit la fréquence du token, y compris pour les tokens rares, qui n'apparaissent pas à chaque pas ({{X.C_tokens_par_pas|.3g}} tokens par pas). La transition qui définit le front, si elle existe sur cette trajectoire, est à des fréquences plus basses que le domaine, hors de portée d'un échantillon de {{X.C_tokens_echantillon|.3g}} tokens. Lecture possible, non testée : le moment d'Adam (β₁ = 0,9) continue de déplacer une ligne pendant les pas où son token est absent. C'est un résultat sur la portée de la méthode : avec un grand lot, le front ne se lit qu'à des fréquences qu'on ne sait pas estimer.

## 2. Partie A : ce qui a été entraîné

{{A.n_runs}} runs sur {{A.n_runs_plan}} prévus. Entraînement cumulé : {{A.duree_h|.2f}} h (garde-fou 6 h), {{A.min_par_unite|.2f}} min par unité, {{A.tokens_par_s|.0f}} tokens/s en moyenne. Commit des runs : {{A.commits}}. Lancements avec un fichier suivi modifié : {{A.lancements_sales}}. Runs repris à leur dernier checkpoint : {{A.runs_repris}} (redémarrage du système pendant le run ; `deviations.md`, E52).

Perte d'évaluation moyenne par budget (1×, 2×, 4×) : {{A.sante.moyennes.0|.3f}}, {{A.sante.moyennes.1|.3f}}, {{A.sante.moyennes.2|.3f}} nats par token. Santé : S1 {{A.sante.S1_sous_entropie_unigramme}}, S2 {{A.sante.S2_decroissance_stricte}}, S3 {{A.sante.S3_bruit_sous_ecart}}, S4 {{A.sante.S4_aucune_perte_non_finie}}.

{{tableaux.A_chaine}}

## 3. Partie A : quelle grandeur le front suit

{{tableaux.A_runs}}

{{tableaux.A_hyp}}

Règle (section 3 du préenregistrement) : une hypothèse est retenue si la borne haute de l'IC à 95 % de son écart médian est ≤ 0,10 décade et si l'IC de l'autre est entièrement au-dessus. Contrôles de forme (s* = 0,1 et 0,5) hors décision : même classement ; à s* = 0,5, tokens par pas × Σηₜ² s'écarte davantage ({{A.hypotheses.tokens.0\.5.mediane|.3f}}).

![Lot](figures/etape-5-lot.png)

## 4. Partie B : le plancher de Pythia

Détection des lignes jamais vues : 1 − cos(w_t, w_0) ≤ δ = {{X.B_delta|.2e}} (100 fois le pire arrondi en float16). Les {{X.B_n_remplissage}} lignes de remplissage, qui ne peuvent pas être vues, sont détectées à chaque checkpoint. Norme médiane à `step0` : {{B.modeles.pythia-70m.norme_mediane_step0|.4f}}, {{B.modeles.pythia-160m.norme_mediane_step0|.4f}} et {{B.modeles.pythia-410m.norme_mediane_step0|.4f}} (√0,4 = 0,6325 attendu). Erreur relative au dernier checkpoint (143 000 pas) : 70M {{X.B_rel_fin.pythia-70m|+.3%}}, 160M {{X.B_rel_fin.pythia-160m|+.3%}}, 410M {{X.B_rel_fin.pythia-410m|+.3%}} ; borne 15,5 %.

{{tableaux.B}}

![Pythia](figures/etape-5-pythia.png)

## 5. Partie C : le front d'OLMo 2 1B

Norme médiane à `step0` : {{C.norme_mediane_step0|.4f}} (0,8925 attendu). Les {{X.C_n_remplissage}} lignes de remplissage sont égales au bit près à `step0` à chaque checkpoint : pas de weight decay sur les embeddings, ce que dit la recette. Lignes jamais vues (égales au bit près à `step0`) : {{X.C_jamais_vus.0}} au pas 1 000, {{X.C_jamais_vus.1}} au pas {{X.C_pas_dernier|d}}. Variable : tokens par pas × Σηₜ² (clé `{{C.hypothese}}`) : A n'a retenu aucune grandeur, et le préenregistrement prévoit alors celle-ci, sans effet sur la décision.

{{tableaux.C}}

![OLMo 2](figures/etape-5-olmo.png)

## 6. Exploratoire

Rien de cette section n'était préenregistré ; elle ne fixe aucune issue (`deviations.md`, E53).

**Le niveau commun de s suit Σηₜ² sur OLMo 2.** Si chaque coordonnée d'une ligne fait un pas de a·ηₜ de signe peu corrélé d'un pas à l'autre, n² = n₀² + d·a²·Σηₜ², donc (e^{2s} − 1) / Σηₜ² est constant et vaut d·a²/n₀². Avec s la médiane des médianes de classe du domaine :

{{tableaux.C_exploratoire}}

Du pas 2 000 au pas {{X.C_pas_dernier|d}}, alors que Σηₜ² est multiplié par {{X.C_plateau_resume.facteur_somme|.0f}}, le rapport reste entre {{X.C_plateau_resume.min|.0f}} et {{X.C_plateau_resume.max|.0f}} ({{X.C_plateau_resume.dispersion_rel|.0%}} d'écart relatif) ; au pas 1 000, où s est au niveau du bruit, il vaut {{X.C_plateau_resume.rapport_1000|.0f}}. Le pas d'Adam implicite est de {{X.C_plateau_resume.a_min|.2f}} à {{X.C_plateau_resume.a_max|.2f}}·η par coordonnée, proche de η, ce qu'on attend d'Adam quand le gradient d'une ligne est présent à la plupart des pas, ou entretenu par le moment. C'est la lecture « marche aléatoire » de l'étape 4 (section 1), observée ici sur un modèle public de 1,2 G de paramètres, mais dans le régime saturé (tous les tokens mesurables bougent), pas sur le front. Le niveau n'est pas tout à fait plat en fréquence (min et max des classes dans le tableau) : le profil est en bosse, les classes les plus fréquentes et les plus rares du domaine restent en dessous du milieu. Un test confirmatoire demanderait une règle fixée d'avance ; il n'est pas fait.

## 7. Limites

Texte écrit après les résultats (E52). S'ajoutent à la section 9 du préenregistrement :

- **A tient à deux runs.** L'issue AUCUNE DES DEUX vient du budget 1×, où L et E diffèrent d'environ 0,1 décade sans loi interposée. À cette taille d'écart, deux graines par point ne disent pas si c'est un effet du lot à petit nombre de pas ou une fluctuation : la revue de l'étape 4 (R1) donne 0,125 décade comme plus grand écart entre graines de H à budget égal. Σηₜ² seul est rejetée sans ambiguïté.
- **B, une famille.** Trois tailles de Pythia, un seul code (gpt-neox, FusedAdam), λ et courbe publiés supposés exacts ; les pas sautés en fp16 ne sont pas comptés et l'erreur est pourtant de quelques dixièmes de pour cent. La version exacte demande `step0` publié ; sans lui, la version poids seuls échoue faute de lignes jamais vues.
- **C, une trajectoire régénérée, et le début seulement.** Le domaine de fréquences vient d'un échantillon de 2,8 Go compressés, pas des données vues ; la recette de la régénération des checkpoints n'est pas vérifiée. L'issue dit que le front est hors de portée ici, pas qu'il serait absent.
- **Non vérifié indépendamment.** Les chiffres viennent du code d'analyse préenregistré, essayé sur de fausses données avant les résultats ; ils n'ont pas été recalculés par un code séparé.
- **Statistiques des poids publics extraites deux fois.** La première extraction a été effacée avec le dossier temporaire où elle se trouvait ; la seconde redonne les mêmes issues (E52).

## 8. Écarts au préenregistrement

Détail dans `deviations.md`, E52 et E53. Aucune règle de décision, aucun seuil ni aucun ensemble n'a changé ; l'analyse préenregistrée a tourné telle quelle. Écrits ou ajoutés après les résultats :
- le texte de lecture (section 1), la section exploratoire (section 6) et les limites (section 7) ;
- dans `scripts/analyser_etape5.py`, la fonction `exploratoire_et_carte` (valeurs d'affichage, rapport exploratoire de C, lignes de carte) : les valeurs des parties A, B et C sont identiques avant et après son ajout ;
- la reprise d'un run après le redémarrage du système et une seconde extraction des poids publics (transferts de l'étape : environ 27,6 Go au lieu de 20).

## 9. Régénérer ce rapport

```bash
DATE_FIGE=2026-11-22 uv run python scripts/figer_etape5.py   # relit les fichiers figés à leur date, s'arrête s'ils diffèrent
uv run python scripts/analyser_etape5.py           # parties A, B, C et ce rapport
uv run python scripts/generer_carte.py             # carte.md
```
