# Registre des vérifications de littérature

Les vérifications des sections A à D datent du **14 novembre 2026** ; la section E, du **15 novembre 2026**, reprend les points laissés ouverts et corrige les sections précédentes là où elle le dit. Chaque source a été lue dans son texte complet (PDF arXiv ou actes converti en texte, page HTML d'origine, fichier de configuration ou code source), pas dans un résumé. Les numéros de page sont ceux du PDF arXiv.

Statuts : **confirmé**, **infirmé**, **précisé** (vrai mais incomplet au point de changer la lecture), **non vérifiable** (le texte ne permet pas de trancher).

## A. Points de la section 11 de la thèse

| # | Affirmation de la thèse | Source primaire | Endroit | Citation courte | Statut |
|---|---|---|---|---|---|
| L1 | AdamW = moyenne glissante, fenêtre ≈ 1/(ηλ) pas | Wang & Aitchison, ICML 2025, PMLR 267 ; arXiv 2405.13698v3 | p. 1 ; §3.1, éq. 4–7, p. 2–3 | « τiter = 1/(ηλ) » | confirmé |
| L2 | Échelle de temps optimale à peu près constante en époques | idem | résumé ; §4.1, éq. 10–11, p. 4 | « optimal τepoch should remain approximately fixed » | confirmé |
| L3 | (absent de la thèse) Leur règle de réglage | idem | §4.1, p. 4–5 ; p. 9 | « our recommendation to hold τepoch constant » | ajout : voir C1 |
| L4 | (absent) L'équivalence avec une EMA est approchée | idem | §3.1, p. 3 | « we can still use EMA as an approximation » | ajout |
| L5 | (absent) Amplitude des poids à l'équilibre | idem | §4.2, p. 7 ; annexe, p. 17 | « Wij scales with 1/λ » | ajout |
| L6 | Model Zoos prédit des propriétés d'entraînement depuis les poids ; petits CNN | Schürholt et al., arXiv 2209.14764 | Tableau 3, p. 8 ; protocole p. 5 | « 51 checkpoints per model training trajectory » | précisé : voir C4 |
| L7 | Références primaires HTSR | Martin & Mahoney, JMLR 22(165):1–73, 2021 ; arXiv 1810.01075 | notice jmlr.org/papers/v22/20-410 ; résumé p. 1 | « 5+1 Phases of Training » | confirmé, référence ajoutée |
| L8 | Référence primaire SETOL « de Martin & Mahoney » | Martin & Hinrichs, arXiv 2507.17912 | page de titre | « SETOL: A Semi-Empirical Theory of (Deep) Learning » | infirmé sur les auteurs : Martin & **Hinrichs** |
| L9 | (ajout) Référence primaire de la mesure de qualité sans données | Martin, Peng & Mahoney, arXiv 2002.06716 | notice arXiv | « To appear in Nature Communications » | confirmé (notice seulement, texte non relu) |
| L10 | OLMo 2 : embeddings non liés, sans weight decay sur les embeddings | arXiv 2501.00656v3 ; config.json de `allenai/OLMo-2-1124-7B` (rév. 7df9a825) et `OLMo-2-0425-1B` (a1847dff) | §3.4.2, p. 17 ; Tableau 1, p. 5 ; `tie_word_embeddings: false`, tenseurs `embed_tokens` et `lm_head` distincts | « we simply turn off weight decay for embeddings » | confirmé |
| L11 | Pythia : embeddings non liés | config.json de `EleutherAI/pythia-160m` (50f5173d), `pythia-1b` (f73d7dcc) ; `pythia-160m.yml` | `tie_word_embeddings: false` ; `no-weight-tying: true` | — | confirmé |
| L12 | Pythia : weight decay sur les embeddings ? | `pythia-160m.yml` (`weight-decay: 0.1`, Adam, lr 6e-4 → 6e-5 cosinus, 143 000 pas) ; gpt-neox `megatron/model/utils.py` (branche main) ; Fishing for Magikarp, arXiv 2405.05417v2, p. 6–7 | le code exclut du decay les biais et les normes, pas les embeddings ; Magikarp : indicateurs « not near zero » pour Pythia | « only weights that are used in the forward pass are affected » (Magikarp) | **contradictoire** : voir C3 |
| L13 | SmolLM3 : liés ou non ? | config.json de `HuggingFaceTB/SmolLM3-3B` (a07cc9a0) | `tie_word_embeddings: true`, un seul tenseur `embed_tokens` | — | **liés** : voir C2 |
| L14 | open-sci-ref : liés ou non ; grille ; disponibilité | billet LAION ; arXiv 2509.09009 (titre actuel : open-sci-ref-0.02) ; liste des 155 dépôts `open-sci/open-sci-ref-*` sur Hugging Face | §3.2, p. 4 ; p. 3 ; Tableau 5, p. 14 | « tied embedding weights across all model scales » | **liés ; grille incomplète** : voir C2 |
| L15 | Spectral Signatures : la signature se fige après 16 000 pas | Zhang et al., arXiv 2607.03377v1 (KDD '26) | annexe, p. 11 | « “locks in” after step 16,000 » | confirmé |
| L16 | Modèle de la figure d'évolution = Pythia | idem | Fig. 8 et son texte, p. 11 ; source HTML | chemin `figs/Pythia/layerwise_alpha_evolution.png` | **non vérifiable par le texte** : ni la légende ni le texte ne nomment le modèle ; seul le chemin du fichier dit Pythia. Repris en E1 |
| L17 | SmolLM3 : un checkpoint tous les 94,4 milliards de tokens | fiche `HuggingFaceTB/SmolLM3-3B-checkpoints` (d7fe5ce9) | section Pre-training | « every 40,000 steps, which equals 94.4B tokens » | confirmé |
| L18 | OLMo 2 1B early-training : tous les 1 000 pas sur 37 000 | fiche `allenai/OLMo-2-0425-1B-early-training` (c70db05b) | corps de la fiche | « saved every 1,000 steps for 37,000 steps » | confirmé ; la fiche précise que ces checkpoints ont été régénérés après coup et ne sont pas identiques à l'entraînement d'origine |

## B. Autres lignes du tableau de positionnement (section 10)

| # | Affirmation de la thèse | Source | Endroit | Citation courte | Statut |
|---|---|---|---|---|---|
| L19 | Ouyang et al. relient QiD et tokens vus, sur Pythia ; jamais utilisé comme estimateur sur modèles finis | arXiv 2411.17691v1 | résumé ; §3.1, p. 3 ; §4.2, p. 8 | « use QiD to measure an LLM’s training levels » | précisé : voir C5 |
| L20 | Magikarp détecte les tokens sous-entraînés par la norme d'embedding, ne remonte pas au total | Land & Bartolo, arXiv 2405.05417v2 | §2, p. 3 ; Fig. 2, p. 5 | « across ten orders of magnitude » | précisé : voir C6 |
| L21 | DSiRe : taille du jeu de fine-tuning LoRA, images | Salama et al., arXiv 2406.19395v1 | résumé, p. 1 | « number of images used to fine-tune a model » | confirmé |
| L22 | Morris et al. supposent le nombre de pas connu | arXiv 2506.15553v1 | §3, p. 3 | « optimization method used and number of training steps » | confirmé |
| L23 | Who Built This Model ? : lignée, pas de quantité d'entraînement | Chen et al., arXiv 2608.07786v1 (COLM 2026) | résumé ; recherche plein texte de « training steps/tokens/duration/budget/compute » : 0 occurrence | — | confirmé |
| L24 | Empreintes spectrales : idem | He et al., arXiv 2610.30626v1 | idem : 0 occurrence | — | confirmé |
| L25 | AlphaPruning | Lu et al., arXiv 2410.10912 | notice arXiv (NeurIPS 2024) | — | existence confirmée, texte non relu |

Non vérifié le 14 novembre : les sources de motivation de la section 3 (Epoch AI, rapport du JRC, Open Problems in Technical AI Governance). Vérifiées le 15 novembre : voir E3.

## C. Ce que les vérifications changent

**C1. Le régime « ρ constant » est le régime bien réglé (ajout).** Wang & Aitchison recommandent de tenir τ_epoch constant, donc λ ∝ 1/(taille du jeu de données) à taux d'apprentissage et lot fixes (§4.1, éq. 11). À nombre d'époques fixe, c'est exactement tenir ρ constant d'un budget à l'autre. Le bras « λ ∝ 1/pas » de l'étape 1 n'est donc pas un contrôle artificiel : c'est ce qu'un praticien qui suit cet article ferait. Leurs expériences sont toutes multi-époques (4 époques pour NanoGPT, 100 pour ImageNet) ; la transposition au passage unique est de nous.

**C2. Deux suites publiques ont des embeddings liés (correction).** open-sci-ref (toutes tailles) et SmolLM3 lient entrée et sortie. Selon P2, aucune des deux horloges d'embedding n'y existe. Elles ne peuvent servir qu'à P1. De plus, pour open-sci-ref :
- la grille n'est pas complète : quatre tailles à 300 milliards de tokens, extension à 1 000 milliards pour 1,7 milliard de paramètres seulement (« selected 1.7B-parameter extensions to 1T tokens », p. 3), et 50 milliards pour les runs de réglage à 1,3 milliard. Aucune taille n'a les trois budgets ; au mieux deux budgets par taille ;
- la thèse disait que taux d'apprentissage et lot varient avec le budget. C'est vrai pour les runs à 50 milliards, faux pour la paire 300 / 1 000 milliards de la recette principale : même η = 4·10⁻³, même lot de 4,12 M tokens, même λ = 0,05 (Tableau 5, p. 14). Seul le nombre de pas change ;
- la courbe est un palier suivi d'un refroidissement linéaire sur 20 % (WSD), pas un cosinus. Le texte de l'article ne dit pas où finit le refroidissement ; les commandes d'entraînement publiées donnent un taux final nul (E2) ;
- ρ calculé à partir du Tableau 5, sous ces hypothèses : 10,6 à 300 milliards et 41,1 à 1 000 milliards (`uv run python scripts/rho_publics.py`). La seule paire publique de modèles finis à recette fixe est donc en régime ρ ≫ 1, embeddings liés : le cas le plus défavorable de la thèse.

**C3. Pythia est peut-être une quatrième recette (contradiction ouverte).** La configuration et le code gpt-neox actuel placent les embeddings dans le groupe avec weight decay (λ = 0,1). Mais Magikarp observe que les embeddings des tokens non entraînés de Pythia ne sont pas proches de zéro et l'attribue à un weight decay qui ne touche que les poids utilisés dans la passe avant. Si c'est exact, les lignes jamais vues restent à leur valeur initiale et chaque ligne décroît en proportion de son nombre d'expositions : un odomètre différent des trois recettes du tableau 4.3. Non tranché ici (je n'ai pas vérifié le code de l'optimiseur réellement utilisé, apex ou DeepSpeed, ni la révision du dépôt à l'époque). À trancher par mesure directe sur les poids de Pythia à l'étape de validation. Sous l'hypothèse d'un decay appliqué à toutes les lignes, ρ ≈ 4,7 pour Pythia-160M.

**C4. Model Zoos prédit bien l'époque, et montre déjà la limite (précision).** Tableau 3 : R² de prédiction de l'époque par modèle linéaire sur des statistiques de poids = 97,8 % (MNIST, zoo à graines seules) à 99,9 % (ResNet-18), mais 14,3 à 18,9 % dès que les hyperparamètres varient (zoos Hyp-10-r). L'« époque » est l'indice d'un checkpoint dans un entraînement de longueur fixe (50 ou 60 époques). C'est donc la tâche que la section 6.1 de la thèse écarte (lire le pas le long d'une trajectoire), sur des CNN et ResNet-18 de vision, pas sur des modèles finis de budgets différents.

**C5. Ouyang et al. proposent explicitement QiD comme mesure du niveau d'entraînement (précision).** La thèse écrivait « jamais utilisé comme estimateur ». Plus exact : l'article le propose (résumé, §4.2), mais s'en sert pour dire si un modèle est « pleinement entraîné » et pour calculer le nombre de tokens *nécessaires* à une taille donnée ; il n'inverse pas la loi pour estimer les tokens *vus* par un modèle donné. Il travaille sur 20 checkpoints par taille de Pythia jusqu'à 98 000 pas (trajectoires, taux d'apprentissage non refroidi), et la mesure demande des données (GPTQ et 1 000 textes d'évaluation). C'est le travail publié le plus proche de la question ; à citer comme tel.

**C6. Magikarp montre déjà la courbe « indicateur d'embedding contre nombre d'expositions » (précision).** Fig. 2 : pour OLMo v1.7 7B, les indicateurs corrèlent avec le nombre exact d'occurrences de chaque token dans la première époque. Le mécanisme de P2 (lignes jamais vues qui tendent vers zéro sous weight decay, ou restent à l'initialisation sans) est décrit p. 3. L'article ne remonte pas à D et ne compare pas des budgets.

## D. Recherche de nouveauté du 14 novembre 2026

Méthode : 44 requêtes sur l'API arXiv (`export.arxiv.org`, champs résumé et titre, tri par date), 4 recherches web étendues. Résultats bruts (identifiants, titres, résumés) dans `litterature/arxiv_2026-11-14_{a,b}.json`, requêtes dans `scripts/recherche_arxiv_{a,b}.py` ; 56 articles distincts examinés sur titre et résumé, 3 ouverts en texte complet.

**Conclusion : aucun article trouvé n'estime le nombre de tokens vus ni la durée d'entraînement d'un modèle de langage fini à partir de ses seuls poids.** La question de recherche reste ouverte à cette date, dans la limite de ce que ces requêtes couvrent.

Travaux nouveaux à citer, absents de la thèse :

| Travail | Ce qu'il fait | Portée pour le projet | Lecture |
|---|---|---|---|
| Liu et al., *Near-Zero Token Embeddings Silently Stall Training in Gated Sequence Models*, arXiv 2611.04449v1 (3 nov. 2026) | Recense 291 dépôts : lignes d'entrée de norme < 10⁻⁶ dans 35,3 % des modèles non liés, 0 % des liés (chiffre confirmé et précisé en E4). Annexe, p. 11 : dans un Mamba à 4 couches, 3 000 pas à η constant, 500 lignes jamais vues décroissent selon (1 − ηλ)^3000 « to five significant digits » | **Le mécanisme du plancher de P2 est déjà vérifié expérimentalement.** L'entrée du 14 novembre disait « taux constant, pas de courbe, pas de modèle fini » : c'est incomplet, l'article compare aussi le plancher d'un modèle public fini à sa recette (E4). Il ne s'en sert pas pour estimer ρ ni une durée. La nouveauté de P2 se déplace : lecture de ρ comme estimateur, sur des modèles finis de budgets différents, lien à D, superposition en f·D | texte complet |
| Apte, *Scale Weight Decay and Train Better*, arXiv 2607.23777v1 | Analyse d'état stationnaire : sous decay découplé constant, la norme RMS des poids suit l'équilibre instantané fixé par ηₜ et diminue quand ηₜ baisse (Fig. 3, p. 11 ; Muon) | Pour P1 : la norme finale dépend de la fin de la courbe de taux, pas seulement de ρ | passages ciblés |
| *Weibull Weight-Scale Parameter Evolution under AdamW Training Dynamics*, arXiv 2606.19367 | Décompose l'évolution de la norme carrée sous AdamW en trois forces, sur Pythia-70M réentraîné | Mécanisme de P1 le long d'une trajectoire ; pas d'estimation de durée | résumé seulement |
| *A Hub of Short Rows Inflates Intrinsic Dimension Estimation of Token Embeddings*, arXiv 2608.29702v1 | Décrit l'amas de lignes courtes près de l'origine dans onze modèles, dont Pythia | Documente la population « plancher » ; pas de lien à la durée | résumé seulement |
| Wolanowsky et al., *Graph Metanetworks for Transformer Based Language Models*, arXiv 2610.18471v2 | Métaréseaux sur poids de modèles de langage ; tâches : corpus d'entraînement, détection de fine-tuning | Recherche plein texte : aucune tâche de durée, de pas ou de tokens | texte complet (recherche ciblée) |

Repéré mais non lu : un billet LessWrong, « What GPT-oss Leaks About OpenAI's Training Data », qui exploite les tokens de faible norme pour inférer le contenu des données. Source secondaire, à lire avant la rédaction.

Limites de cette recherche : arXiv seulement (pas OpenReview, pas les actes non déposés) ; requêtes en anglais ; un article qui poserait la question avec un autre vocabulaire a pu passer au travers.

## E. Reprise du 15 novembre 2026 (avant l'étape 1)

Sources lues dans leur texte complet : PDF arXiv convertis en texte, pages HTML d'origine, scripts d'entraînement publiés. Rien n'a été repris d'un résumé.

**E1. Spectral Signatures : le modèle de la figure d'évolution reste invérifiable (L16).** arXiv 2607.03377v1, seule version déposée (3 juillet 2026). Annexe 7.1, p. 11 : « the signature “locks in” after step 16,000 ». Ni ce texte ni la légende de la Fig. 8 ne nomment le modèle. La figure elle-même (image de la version HTML) ne le nomme pas non plus : elle montre 16 couches et dix courbes aux pas 0, 128, 512, 1 000, 2 000, 4 000, 8 000, 24 000, 64 000 et 128 000. Deux précisions :
- il n'y a **pas de courbe au pas 16 000** : le seuil du texte tombe entre deux courbes tracées (8 000 et 24 000) ;
- 16 couches et ces numéros de pas sont compatibles avec Pythia-1B (`num_hidden_layers: 16` dans son `config.json`), et le fichier s'appelle `figs/Pythia/layerwise_alpha_evolution.png`. C'est un indice, pas une affirmation des auteurs.

Statut : **non vérifiable**. La thèse n'attribue plus cette figure à aucun modèle.

**E2. open-sci-ref : le refroidissement finit à zéro d'après les commandes publiées, pas d'après le texte (L14, C2).** arXiv 2509.09009 (version « open-sci-ref-0.02 »), §3.1 p. 4, §3.3 p. 4, annexe A p. 12, Tableau 5 p. 14 : « a constant schedule with linear cooldown », « a cooldown lasting 20% of the total training duration ». Le taux final n'est écrit nulle part dans l'article. L'article renvoie au dépôt `LAION-AI/open-sci-ref-0.02`, qui renvoie pour l'entraînement à `ontocord/mixturevitae`, `train/README.md` (commit `7cf320f`). Ce fichier documente la commande `... LR_SCHEDULE_TYPE LR END_LR WARMUP_ITERS ...` et donne pour les runs à 50 et 300 milliards de tokens `WSD 4e-3 0 ...`, soit END_LR = 0. Le script `train/exp_scripts/megatron_exp_data-PARAM_machine-LEONARDO_modelscale-1.7b_dist_ckpt_dataIter.sh` passe cette valeur à `--min-lr`, avec `--lr-wsd-decay-style linear`, `COOLDOWN_FRACTION=1/5` et `--weight-decay 0.05`.

Statut : **précisé**. Taux final nul pour les runs à 50 et 300 milliards de tokens, d'après les commandes documentées. Aucune commande n'est donnée pour le run à 1 000 milliards : pour lui, le zéro final reste une hypothèse. L'hypothèse de `scripts/rho_publics.py` (ρ ≈ 10,6 à 300 milliards) est donc appuyée par le code ; ρ ≈ 41,1 à 1 000 milliards ne l'est que par analogie.

**E3. Sources de motivation de la section 3 de la thèse.**

| Affirmation de la thèse (version du 14 novembre) | Source | Endroit | Citation courte | Statut |
|---|---|---|---|---|
| Beaucoup de laboratoires ne publient ni le calcul ni les tokens de leurs modèles ouverts ; Epoch AI le signale | Somala & Edelman, « Training open-weight models is becoming more data intensive », epoch.ai, 2025 (page consultée le 15 nov. 2026) | sections Data et Assumptions | « Many do not disclose key details such as training compute » | **précisé** : la phrase d'Epoch porte sur les modèles **fermés**. Pour des modèles à poids ouverts « lacking reported dataset sizes », Epoch déduit les tokens du calcul estimé par C = 6ND |
| Epoch AI doit imputer certains budgets à partir de scores de benchmarks | Cottier, « Chinese language models have scaled up more slowly than their global counterparts », epoch.ai, 2025 (idem) | notes sur les données | « imputing from benchmark scores » | **confirmé**, pour 11 modèles, dont GPT-4o et Claude 3.5 Sonnet |
| Seuil de 10²⁵ FLOP de l'AI Act | Erben, Negele, Heim & Sevilla, *Training Compute Thresholds – Key Considerations for the EU AI Act*, JRC143255, 2025 | p. 9 et p. 18 du PDF | « greater than 10^25 » (citation de l'article 51(2)) | **confirmé** |
| Un développeur n'a aucun moyen de prouver le calcul dépensé | Reuel, Bucknall et al., *Open Problems in Technical AI Governance*, TMLR 04/2025 ; arXiv 2407.14981 | §5.2.2, p. 28–29 | « reliably verify their compute usage » | **trop fort, corrigé** : l'article range la vérification du calcul parmi les problèmes ouverts et décrit deux pistes (enclaves matérielles, grappe neutre de confiance) qui demandent encore du travail pour être praticables. Il ne dit pas qu'aucun moyen n'existe |

La thèse (section 3) est réécrite en conséquence. Repère utile pour les limites du projet, même page d'Epoch : le rapport tokens par paramètre des modèles à poids ouverts notables passe d'environ 10 en 2022 à environ 300 en 2025.

**E4. Liu et al., arXiv 2611.04449v1 : le chiffre de 35,3 % et une omission du registre.**
- Le résumé donne 52,6 % (20 sur 38) pour les seuls modèles **à portes ou hybrides** non liés. Le texte complet donne bien 35,3 % pour l'ensemble des non liés : « 67 of 190 untied checkpoints (35.3%) » (§2.1, p. 3 ; aussi p. 2). Détail : 47 Transformers non liés sur 152 (30,9 %), 20 modèles à portes sur 38 ; 0 des 101 dépôts liés. Le compte porte sur les lignes de norme < 10⁻⁶ **atteignables** par le tokenizer (test d'aller-retour). **Chiffre du registre confirmé**, dénominateurs ajoutés.
- **Omission corrigée.** L'article ne s'arrête pas au taux constant. §2.2 (p. 3) et annexe A (p. 11) : sur OLMoE-1B-7B, 250 lignes quasi nulles sur 251 forment un amas de norme 3,23 à 3,50·10⁻¹², soit une décroissance cumulée de 26,3 en logarithme, « consistent in order of magnitude » avec Σηₜλ ≈ 26–27 calculé sur la courbe publiée (cosinus, 1,22 M de pas, η_max = 4·10⁻⁴, λ = 0,1). C'est la relation plancher = exp(−ρ) sur un modèle public fini, avec une courbe de taux. L'article va de la recette au plancher ; il n'inverse pas la relation, ne propose pas d'estimateur de ρ ni de durée, et ne compare pas des budgets.
- Conséquence : la phrase du rapport de l'étape 0 (section 6.1), « là où Liu et al. l'avaient vérifiée à taux constant », est incomplète. Le rapport de l'étape 0 n'est pas modifié ; la correction est ici et dans `deviations.md` (E13).

**E5. Recherche de nouveauté du 15 novembre 2026.**

Méthode : les 44 requêtes arXiv du 14 novembre relancées à l'identique, 24 requêtes nouvelles tournées vers l'étape 1 (lire la recette dans les poids, équilibre de norme sous weight decay, identifiabilité de λ), 4 recherches web étendues. Scripts : `scripts/recherche_arxiv_{a,b,c}.py` ; résultats bruts : `litterature/arxiv_2026-11-15_{a,b,c}.json`. 150 articles distincts examinés sur titre et résumé ; les 44 requêtes relancées ne renvoient aucun article absent la veille. 4 articles ouverts en texte complet : un lu sur les passages qui comptent (Bergsma et al.), trois par recherche ciblée de mots-clés.

**Conclusion inchangée : aucun article trouvé n'estime le nombre de tokens vus ni la durée d'entraînement d'un modèle de langage fini à partir de ses seuls poids**, dans la limite de ce que ces requêtes couvrent (arXiv et web, en anglais).

Travaux à citer, absents jusque-là :

| Travail | Ce qu'il fait | Portée pour le projet | Lecture |
|---|---|---|---|
| Bergsma et al., *Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training*, arXiv 2505.13738v2 | Normalise l'échelle de temps d'AdamW en τ = B/(η·λ·D), la fraction de l'entraînement moyennée dans les poids finaux (§2.2, p. 3). Trouve que le τ optimal **décroît** en loi de puissance du rapport tokens par paramètre, τ_opt ≈ 1,08·(D/N)^−0,53, « in contrast to the prescription of Wang & Aitchison » (Finding 3, p. 5 ; Fig. 1) | **Corrige C1.** Avec un cosinus jusqu'à zéro, τ = 1/(2ρ) à 2/pas près : tenir τ constant, c'est tenir ρ constant. Selon cet article, la recette bien réglée n'est pas à ρ constant : son ρ croît à peu près comme (D/N)^0,53. Deux conséquences : le bras « ρ constant » n'est pas le seul régime réaliste ; et chez un praticien qui suit cette loi, ρ porte lui-même une information sur D/N. Modèles de type GPT-2, de 111 M à 3,3 G de paramètres ; passage unique | texte complet (§2, Finding 3) |
| Eilertsen et al., *Classifying the classifier: dissecting the weight space of neural networks*, arXiv 2002.05688 (2020) | Méta-classifieurs qui retrouvent des hyperparamètres d'entraînement (jeu de données, optimiseur, initialisation, augmentation, activation) à partir des poids de 16 000 CNN de classification | Précédent de « lire la recette dans les poids », en vision et en classification d'hyperparamètres discrets. Recherche plein texte : la durée d'entraînement n'est pas une cible | texte complet (recherche ciblée) |
| Kosson et al., *Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks*, arXiv 2305.17212v4 | Sous weight decay, la norme et la rotation des vecteurs de poids convergent vers un état stationnaire fixé par les hyperparamètres | Appui théorique de P1 : à l'équilibre, la norme lit la recette | résumé seulement |
| *Learnable Multipliers: Freeing the Scale of Language Model Matrix Layers*, arXiv 2601.04890v1 | Décrit la norme d'équilibre entre bruit de gradient et weight decay des matrices des modèles de langage, et la traite comme un artefact de la procédure | Idem | résumé seulement |
| *Hugging Carbon: Quantifying the Training Carbon Emissions of AI Models at Scale*, arXiv 2605.01549 | Estime le calcul et les émissions d'entraînement de modèles de Hugging Face à partir des métadonnées déclarées, avec imputation des valeurs manquantes | Motivation (budgets non déclarés). N'utilise pas les poids | passages ciblés |
| *A Night at the LLM Zoo*, arXiv 2611.07103v1 (4 nov. 2026) | Zoo de 300 GPT-2 (51 M à 355 M de paramètres) dont le mélange de données varie ; génération de poids conditionnée par le mélange | Zoo de modèles de langage le plus proche du nôtre. Recherche plein texte : la durée et le budget ne varient pas et ne sont pas prédits | texte complet (recherche ciblée) |

**C1 révisé.** L'affirmation « le régime ρ constant est le régime bien réglé » reposait sur Wang & Aitchison, dont les expériences sont multi-époques. Bergsma et al. la contredisent en passage unique pour des modèles de langage. La thèse (section 6.1) présente désormais chaque niveau de ρ comme la règle de Wang & Aitchison, sans dire qu'elle est optimale. À reprendre à la rédaction : la loi de Bergsma et al. donne une raison de s'intéresser à ρ pour lui-même.

Limites : arXiv et web seulement ; requêtes en anglais ; un article qui poserait la question avec un autre vocabulaire a pu passer au travers.
