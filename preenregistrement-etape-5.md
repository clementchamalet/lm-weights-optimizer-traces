# Préenregistrement de l'étape 5

Écrit le 2026-11-22, **avant tout entraînement de l'étape 5 et avant d'ouvrir un poids public**. Les préenregistrements précédents ne sont pas modifiés. Tout écart ultérieur va dans `deviations.md`, daté, avec sa raison. Ce document est produit par `uv run python scripts/figer_etape5.py` à partir de `preenregistrement-etape-5.gabarit.md` ; chaque chiffre y est injecté. C'est un fichier figé, comme `configs/etape5_fige.json` (prédictions, seuils, checkpoints, domaine de fréquences) : le script les relit et s'arrête s'ils diffèrent. Tableaux complets : `rapports/etape-5-a-tableaux.md`. Le plan de la partie A est dans `configs/plan_etape5.yaml` (`scripts/generer_plan_etape5.py`).

Ont été lus avant ce document : les fichiers de configuration et le code d'entraînement d'époque de Pythia et d'OLMo 2, le tokenizer de chacun, la liste des fichiers et des révisions sur Hugging Face, et un échantillon d'OLMo-mix-1124 dont seuls les comptes de tokens sont gardés. **Aucun tenseur de poids public n'a été lu**, ni aucun en-tête de fichier de poids. `scripts/extraire_poids_publics.py` refuse de tourner tant que ce document n'est pas commité.

## 1. Questions

- **A.** Le front de maturation suit-il le nombre de tokens par pas × Σηₜ², ou Σηₜ² seul ?
- **B.** Le plancher des lignes jamais vues de Pythia garde-t-il ρ = λ·Σηₜ ?
- **C.** Le front d'OLMo 2 1B se déplace-t-il d'un checkpoint à l'autre comme le prédit la loi de l'étape 4 ?

## 2. Ce qui est connu avant ce document

- **Étape 4** (`rapports/etape-4.md`) : la loi du front, figée sur E et F (`configs/front_etape4.json`), prédit H à 0,033 décade près en médiane ; sous palier puis chute (W), le front suit tokens par pas × Σηₜ² (D·⟨η²⟩), écart médian 0,013 décade. Le lot est le même partout (16 × 256) : tokens par pas × Σηₜ² et Σηₜ² seul ne sont pas départagés.
- **Revue de l'étape 4** (`verifications/revue-etape-4.md`) : la loi tient au niveau du bruit entre graines (R1 ; écart entre graines de H à budget égal : 0,049 décade en médiane, 0,125 au plus). Pour un modèle public, les deux lectures diffèrent d'un facteur égal au rapport des lots (R3). L'échelle du pas d'Adam peut changer hors de ce dispositif (R4) : sur un modèle public, on ne teste donc que les déplacements du front d'un checkpoint à l'autre.
- **Littérature** (`litterature.md`, section I, 22 novembre 2026) : aucun article trouvé n'estime D ou ρ d'un modèle public par le plancher ou par le front. Liu et al. (arXiv 2611.04449) vérifient seulement que le plancher d'OLMoE-1B-7B est cohérent avec Σηₜλ ≈ 26–27 de la recette publiée.
- **Recettes vérifiées dans le texte primaire** (sources et empreintes en section 4.1 et 5.1) : Pythia, AdamW découplé (FusedAdam d'apex, `adam_w_mode=True` par défaut), λ = 0,1 sur toute la matrice d'embedding, cosinus de gpt-neox jusqu'à 0,1·η ; OLMo 2 1B, `decay_embeddings: false`.

## 3. Partie A : contraste de lot

**Recette L.** Celle de E (`configs/etape3_sans_wd_emb.yaml` : cosinus, η_pic = 2·10⁻³, sans weight decay sur les embeddings) avec un lot de **8 × 256** au lieu de 16 × 256 et 2 000 pas par unité au lieu de 1 000 (`configs/etape5_lot8.yaml` ; seules différences : `budget.lot` et `budget.pas_unite`, test `tests/test_etape5.py`). Mêmes tokens à budget égal, deux fois plus de pas. Échauffement : 5 % des pas. λ des autres paramètres : celui de E divisé par deux ; le ρ qui en résulte est celui de E à 10⁻³ près (plan). Le code d'entraînement (`src/odometre`) n'est pas modifié : le lot et les pas par unité étaient déjà des paramètres de recette.

**Runs.** Budgets 1×, 2×, 4× ; graines 10000 + budget et 11000 + budget (échelles 10 et 11), jamais utilisées (vérifié par `scripts/generer_plan_etape5.py` contre tous les plans et tous les runs de `runs/` et `calibrage/`). 6 runs, 14 unités. Ordre : `l1` (L_b01_g10, sur lequel le débit est mesuré), puis `l` (échelle 10 puis 11, budgets croissants). **Garde-fou : 6 h d'entraînement cumulé** (`limite_h` du plan). Chaîne détachée du terminal (double fork, `os.setsid()`, `caffeinate -i -s`, journal, PID noté). Aucun fichier suivi n'est modifié pendant l'entraînement.

**Deux hypothèses**, chacune ramenée à D·η_pic² sur le cosinus de E au même budget (c'est là que la loi est étalonnée) :
- **tokens par pas × Σηₜ²** : Q_L = D·η_pic²·(8 · Σηₜ²(L)) / (16 · Σηₜ²(E)). Σηₜ² double avec le nombre de pas : Q est inchangé et L au budget b a le front de E au budget b ;
- **Σηₜ² seul** : Q_L = D·η_pic²·Σηₜ²(L) / Σηₜ²(E). Q double et le front se décale d'au moins la pente minimale de la loi × log₁₀ 2.

Prédictions de x_f(0,25), par la loi figée (`scripts/etape4_commun.py`, `predire`) :

| Run | D (tokens) | pas | lot | Σηₜ²(L) / Σηₜ²(E) | log₁₀ Q : tokens par pas × Σηₜ² / Σηₜ² | x_f(0,25) prédit : tokens par pas × Σηₜ² | Σηₜ² |
|---|---|---|---|---|---|---|---|
| L_b01_g10 | 4.1e+06 | 2000 | 8 × 256 | 1,9973 | 1,214 / 1,515 | -5,461 | -5,874 |
| L_b02_g10 | 8.19e+06 | 4000 | 8 × 256 | 1,9987 | 1,515 / 1,816 | -5,874 | -6,231 |
| L_b04_g10 | 1.64e+07 | 8000 | 8 × 256 | 1,9993 | 1,816 / 2,117 | -6,231 | -6,603 |
| L_b01_g11 | 4.1e+06 | 2000 | 8 × 256 | 1,9973 | 1,214 / 1,515 | -5,461 | -5,874 |
| L_b02_g11 | 8.19e+06 | 4000 | 8 × 256 | 1,9987 | 1,515 / 1,816 | -5,874 | -6,231 |
| L_b04_g11 | 1.64e+07 | 8000 | 8 × 256 | 1,9993 | 1,816 / 2,117 | -6,231 | -6,603 |

Séparation minimale des deux prédictions : 0,356 décade.

**Règles (celles de W, `preenregistrement-etape-4.md`, section 7.2).** Écart d'un run : e = x_f observé − x_f prédit, à s* = 0,25 ; un front indéfini a un écart infini. Pour chaque hypothèse : médiane de |e| sur les 6 modèles, IC à 95 % par rééchantillonnage des 6 groupes de graine (budget, échelle), 10 000 tirages, graine 20261122. Une hypothèse est **retenue** si la borne haute de son IC est ≤ **0,10 décade** et si la borne basse de l'IC de l'autre est au-dessus de cette borne haute (intervalles disjoints). **NON DÉPARTAGÉE** si les deux sont sous le seuil sans qu'une seule soit retenue ; **AUCUNE DES DEUX** si aucune n'est sous le seuil. Contrôles de forme à s* = 0,1 et 0,5, hors décision.

**Estimateurs de D sur L** (même critère de survie : médiane de |log₂(D̂/D)| ≤ 0,5 et maximum < 2) : D̂ = 10^{g⁻¹(x_f)} / (η_pic² · c_h), c_h le facteur de l'hypothèse h ci-dessus. Rapportés hors décision.

**Santé** (critères S1 à S4 de l'étape 1, `scripts/sante_etape1.py`, sur les budgets de L) après les 6 runs. Un contrôle échoué arrête l'enchaînement ; la décision revient à l'auteur. Une recette malsaine ne compte pour aucune issue.

**Conséquence pour C.** La grandeur retenue fixe la variable Q de la partie C. Si aucune n'est retenue, la partie C emploie tokens par pas × Σηₜ² (argument d'Adam de la revue de l'étape 4, R3) et le dit. Sur une trajectoire à lot fixe, les deux grandeurs diffèrent d'une constante, que le décalage libre c absorbe : **le test relatif de C ne dépend pas de l'issue de A**, seule la lecture de c en dépend.

## 4. Partie B : Pythia, plancher et ρ

### 4.1 Recette, vérifiée dans le texte primaire

- **Configurations** : dépôt `EleutherAI/pythia`, révision `a19eecb807ec2c79a39ebf18108816e6ffffc1d5`, `models/70M/pythia-70m.yml`, `models/160M/pythia-160m.yml`, `models/410M/pythia-410m.yml` : `"optimizer": {"type": "Adam", "params": {"lr": …, "betas": [0.9, 0.95], "eps": 1.0e-8}}`, `"weight-decay": 0.1`, `"lr-decay-style": "cosine"`, `"warmup": 0.01`, `"train-iters": 143000`, `"lr-decay-iters": 143000`, `"min_lr"` = lr / 10, `"init_method": "small_init"`, `"no-weight-tying": true`, fp16. Lot : 1 024 séquences de 2 048 tokens (README du dépôt : 2 097 152 tokens par pas).
- **Code** : gpt-neox, révision `72c80715c366cc4ad623050d6bcb984fe6638814` (27 février 2023, dernière avant la v2.0 du 9 mars 2023 ; les modèles actuels sont la version réentraînée annoncée le 3 avril 2023 ; la révision exacte de l'entraînement n'est pas publiée).
  - `megatron/training.py`, `get_optimizer` : le type « Adam » construit `apex.optimizers.FusedAdam` (à défaut, celui de DeepSpeed) avec `weight_decay=neox_args.weight_decay`. apex, `apex/optimizers/fused_adam.py` (révision `ad68a2f`, 31 janvier 2023) : `adam_w_mode=True` par défaut, donc **weight decay découplé**.
  - `megatron/model/utils.py`, `get_params_for_weight_decay_optimization` : seuls les paramètres des LayerNorm et les biais sont exclus ; **la matrice d'embedding est dans le groupe avec weight decay**. FusedAdam traite tout paramètre dont le gradient existe, toutes ses lignes comprises.
  - `megatron/learning_rates.py`, `AnnealingLR.get_lr` (transcrit dans `scripts/etape5_commun.py`, `lr_pythia`) : échauffement linéaire sur 1 430 pas, puis lr = η/2·(cos(π·(n − 1430)/143000) + 1) (la phase cosinus divise par 143 000, pas par 141 570), plancher min_lr. Le pas k est fait au taux lr(k − 1).
  - `megatron/model/init_functions.py`, `small_init_init_method` : σ = √(2 / (5d)), donc ‖w₀‖ ≈ σ·√d = √0,4 = 0,632 pour toutes les tailles.
  - Pas sautés : en fp16, un pas dont le gradient déborde n'applique ni mise à jour ni weight decay, et DeepSpeed (v0.8.0, `engine.py`, `_take_model_step`) n'avance alors pas le taux. Leur nombre n'est pas publié ; il ne change que le compte des pas, de l'ordre de 10⁻³ en relatif si l'échelle de perte se rétablit tous les 1 000 pas (`loss_scale_window`). Source d'erreur déclarée, non corrigée.
- **Conséquence attendue d'après ce code** : une ligne jamais vue garde sa direction et décroît en Π(1 − ηₜλ), soit exp(−ρ). C'est l'hypothèse que la mesure teste ; Magikarp (arXiv 2405.05417) affirme le contraire (`litterature.md`, C3).

### 4.2 Mesures

- **Modèles et checkpoints** : `pythia-70m`, `pythia-160m`, `pythia-410m` (η_max = 10⁻³, 6·10⁻⁴, 3·10⁻⁴), révisions `step0`, `step1000`, `step2000`, `step4000`, `step8000`, `step16000`, `step32000`, `step64000`, `step143000`. Seul le tenseur `gpt_neox.embed_in.weight` est lu (50 304 lignes stockées).
- **ρ publié** : ρ_pub(t) = λ · Σ_{k=1..t} lr(k − 1), λ = 0,1 :

| Modèle | η_max / min_lr | ρ publié : 1k / 2k / 4k / 8k / 16k / 32k / 64k / 143k |
|---|---|---|
| pythia-70m | 1e-03 / 1e-04 | 0,035 / 0,128 / 0,328 / 0,727 / 1,516 / 3,016 / 5,432 / 7,401 |
| pythia-160m | 6e-04 / 6e-05 | 0,021 / 0,077 / 0,197 / 0,436 / 0,910 / 1,810 / 3,259 / 4,441 |
| pythia-410m | 3e-04 / 3e-05 | 0,010 / 0,039 / 0,099 / 0,218 / 0,455 / 0,905 / 1,630 / 2,220 |

- **Lignes jamais vues, détectées sur les poids** : 1 − cos(w_t, w_0) ≤ **δ = 7,07e-05**, w_0 la même ligne à `step0`. δ vaut 100 fois le plus grand 1 − cos dû au seul arrondi en float16 (format d'export de Pythia ; les fichiers safetensors stockent ces valeurs en float32), simulé sur 20 000 lignes par modèle et par checkpoint, ligne initiale et ligne décrue de exp(−ρ_pub) arrondies séparément (7,07e-07 au pire). Une ligne vue une fois quand ηₜ est presque nul peut passer ce seuil : elle décroît alors comme une ligne jamais vue, ce qui ne biaise pas ρ̂.
- **Témoin** : les 27 lignes de remplissage, au-delà de la taille du tokenizer (5,03e+04 tokens, `tokenizer.json` de `EleutherAI/pythia-160m`, commit `50f5173d932e8e61f858120bcb800b97af589f46`), ne peuvent pas être vues : elles doivent toutes être détectées à chaque checkpoint.
- **Version exacte** : ρ̂(t) = −ln médiane(‖w_t‖ / ‖w_0‖) sur les lignes détectées. Erreur relative |ρ̂(t) / ρ_pub(t) − 1|.
- **Version poids seuls**, sans `step0` : estimateur de l'étape 3, ρ̂ = ln(σ_init·√d / n̂₀) avec σ_init·√d = √0,4 publié et n̂₀ = `plancher_poids` des normes brutes de toutes les lignes (`src/odometre/stats.py`). Sa condition de validité (plus de 0,5 % du vocabulaire jamais vu, soit 252 lignes) est rapportée avec le nombre de lignes détectées.
- **Forme de la décroissance** : ρ̂(t) contre ρ_pub(t) sur les 8 checkpoints ; pente de la droite par l'origine et écart relatif à chaque checkpoint. Exponentielle en Σηₛ (décroissance découplée) : pente 1. Un weight decay couplé (L2 dans Adam) ferait décroître une ligne sans gradient d'environ ηₜ par coordonnée et par pas, donc l'annulerait en quelques dizaines de pas.

### 4.3 Issues (par modèle, puis pour Pythia)

- **« Le plancher de Pythia garde ρ »** : erreur relative de ρ̂ au dernier checkpoint ≤ **0,155** (la borne de l'étape 3, `rapports/etape-3-a-valeurs.json`), sur chacun des trois modèles.
- **« Pythia ne décroît pas ses lignes jamais vues »** : |ρ̂(143000)| ≤ 0,01 (norme à 1 % de celle de `step0`) sur chacun des trois modèles. Le plancher dépend alors de l'implémentation du weight decay.
- **Autre forme** : tout autre cas, rapporté tel quel, avec la pente et l'écart par checkpoint.
- La version poids seuls est jugée avec la même borne et rapportée à part (« tient » ou « ne tient pas ») ; elle ne fixe pas l'issue.

## 5. Partie C : OLMo 2 1B, front

### 5.1 Recette, vérifiée dans le texte primaire

- **Configuration d'entraînement** : dépôt `allenai/OLMo`, `configs/official-0425/OLMo2-1B-stage1.yaml`, révision `600a8d096b8b77a3fdf126c8ad0f7c8e56b3ea91` : `learning_rate: 4.0e-4`, `weight_decay: 0.1`, `decay_embeddings: false`, `eps: 1e-8`, `betas: [0.9, 0.95]`, `scheduler: cosine_with_warmup`, `units: tokens`, `t_warmup: 8388608000`, `t_max: 5e12`, `alpha_f: 0.1`, `warmup_min_lr: 0.0`, `global_train_batch_size: 512`, `max_sequence_length: 4096`, `init_fn: normal`, `init_std: 0.02`, `init_cutoff_factor: 3`, `weight_tying: false`, `vocab_size: 100278`, `embedding_size: 100352`.
- **Code**, même révision : `olmo/optim.py`, `CosWithWarmup.get_lr` (transcrit dans `lr_olmo`) : échauffement linéaire de 0 à η sur 8,39·10⁹ tokens (4 000 pas), puis η_min + (η − η_min)·(1 + cos(π·(tokens − t_warmup)/(t_max − t_warmup)))/2 ; `build_param_groups` : une matrice `nn.Embedding` va dans le groupe sans weight decay quand `decay_embeddings` est faux ; `olmo/train.py` : le compteur de tokens est incrémenté avant le pas, donc le pas k est fait au taux lr(k·B), B = 2 097 152 tokens.
- **Fiche** de `allenai/OLMo-2-0425-1B-early-training` : checkpoints tous les 1 000 pas, régénérés après l'entraînement d'origine à partir de son `step0`, non identiques à lui. **Non vérifié** : que la régénération a employé exactement cette configuration (la fiche dit « same architecture and starting checkpoint »). `config.json` : `tie_word_embeddings: false`, `vocab_size: 100352`, float32.
- **Article** (arXiv 2501.00656v3, §3.4.2, `litterature.md`, L10) : « we simply turn off weight decay for embeddings ».
- Sur les 36 000 premiers pas, le cosinus n'a presque pas commencé (η ≥ 0,9996·η_max après l'échauffement) : Q(t) croît comme t³ pendant l'échauffement, puis presque linéairement.

### 5.2 Variable, checkpoints, prédiction absolue (informative)

Q(t) = κ · B · Σ_{k≤t} η_k², κ = 2,6811 (ramène Q à D·η² sur le cosinus de l'étape 3) ; ou Σηₜ² seul (B remplacé par 4 096) si la partie A le retient. D(t) = t·B. Checkpoints : `step0` (initialisation, lignes jamais vues) et 9 checkpoints répartis en log du nombre de pas, plus serrés pendant l'échauffement, où Q croît le plus vite :

| Pas | Révision | tokens | η du dernier pas | log₁₀ Q (tokens par pas × Σηₜ²) | log₁₀ D | x_f prédit si c = 0 | dans le domaine |
|---|---|---|---|---|---|---|---|
| 1000 | `stage1-step1000-tokens3B` | 2.1e+09 | 1,00e-04 | 1,273 | 9,322 | -5,54 | oui |
| 2000 | `stage1-step2000-tokens5B` | 4.19e+09 | 2,00e-04 | 2,176 | 9,623 | -6,67 | oui |
| 3000 | `stage1-step3000-tokens7B` | 6.29e+09 | 3,00e-04 | 2,704 | 9,799 | -7,32 | non |
| 4000 | `stage1-step4000-tokens9B` | 8.39e+09 | 4,00e-04 | 3,079 | 9,924 | -7,77 | non |
| 6000 | `stage1-step6000-tokens13B` | 1.26e+10 | 4,00e-04 | 3,477 | 10,100 | -8,25 | non |
| 9000 | `stage1-step9000-tokens19B` | 1.89e+10 | 4,00e-04 | 3,756 | 10,276 | -8,59 | non |
| 14000 | `stage1-step14000-tokens30B` | 2.94e+10 | 4,00e-04 | 4,008 | 10,468 | -8,90 | non |
| 22000 | `stage1-step22000-tokens47B` | 4.61e+10 | 4,00e-04 | 4,240 | 10,664 | -9,18 | non |
| 36000 | `stage1-step36000-tokens76B` | 7.55e+10 | 4,00e-04 | 4,477 | 10,878 | -9,47 | non |

« x_f prédit si c = 0 » applique la loi absolue de l'étape 4 ; ce n'est pas une prédiction décisive (R4). Avec c = 0, seuls les premiers checkpoints tomberaient dans le domaine : la plage de pas couvre 3,2 décades de Q pour que, quel que soit c, le plus de checkpoints possible y tombent.

### 5.3 Fréquences : échantillon et domaine, fixés avant les poids

- **Échantillon** : `scripts/frequences_olmo.py`, jeu `allenai/olmo-mix-1124` révision `99ee6aa`, 2,8e+09 octets transférés, 1,558e+09 tokens (dclm 1162 M ; arxiv 36 M ; pes2o 47 M ; starcoder 160 M ; algebraic-stack 71 M ; open-web-math 53 M ; wiki 29 M). Fichiers DCLM entiers tirés dans des sous-dossiers au hasard, préfixes des fichiers des autres sources ; comptes repondérés par la part de chaque source dans le mélange (fiche du jeu). Tokenizer d'OLMo 2 (`tokenizer.json`, révision `stage1-step0-tokens0B`), un token de fin par document. Moitiés A et B : documents pairs et impairs de chaque fichier.
- **Fiabilité** : par classe de 0,25 décade de f, médiane de |log₁₀(f_A / f_B)| sur les tokens de la classe (infinie si un token manque dans une moitié). Classe fiable : au moins 30 tokens et écart ≤ **0,10 décade**. **Domaine** : la plus longue suite contiguë de classes fiables, de la plus fréquente vers les rares (`etape5_commun.domaine`) : log₁₀ f de **-7,00 à -2,75** (centres de classe -6,875 à -2,875). Tableau par classe : `rapports/etape-5-a-tableaux.md` ; figure : `rapports/figures/etape-5-domaine.png`.

### 5.4 Mesures

- Seul le tenseur `model.embed_tokens.weight` (100 352 × 2 048, float32) est lu. Lignes centrées (w − moyenne(w)·1), comme à l'étape 3.
- **Lignes jamais vues** au pas t : lignes égales au bit près à leur valeur de `step0` (sans weight decay et sans gradient, AdamW ne les change pas). **n̂₀(t)** = médiane de leurs normes centrées. **Témoin** : les 74 lignes de remplissage (100 278 à 100 351) doivent être égales au bit près à `step0` à chaque checkpoint.
- **Front** x_f(t) aux seuils 0,1, 0,25 et 0,5 : définitions de l'étape 3 (s = ln(n/n̂₀), classes de 0,25 décade de f, 30 tokens au moins, premier franchissement montant depuis la classe la plus rare), **sur les seules classes du domaine** (`etape5_commun.front_domaine`). Décision à s* = 0,25.

### 5.5 Test relatif, décisif

- **Étalonnage** : c est estimé sur un seul checkpoint, désigné par la règle : le plus précoce (dans l'ordre des pas) dont le front x_f(0,25) est défini. c = g⁻¹(x_f(t_cal)) − log₁₀ Q(t_cal), g la loi figée à s* = 0,25.
- **Prédiction** : x̂_f(t) = g(log₁₀ Q(t) + c) pour chaque autre checkpoint. Un checkpoint entre dans la décision si x̂_f(t) est dans le domaine (entre les centres de ses classes extrêmes) ; un front observé indéfini y a un écart infini. Les autres sont rapportés.
- **Domaine trop étroit** : si moins de **4** checkpoints entrent dans la décision, la partie C s'arrête sur ce constat (portée de la méthode).
- **La loi tient** si l'écart absolu médian est ≤ **0,10 décade** et le maximum ≤ **0,25 décade** (deux fois le plus grand écart entre graines de H à budget égal, 0,125 ; revue de l'étape 4, R1).
- **Concurrente fixée d'avance**, pente de 1 en log D (f·D) : x̂_f(t) = x_f(t_cal) − (log₁₀ D(t) − log₁₀ D(t_cal)), même étalonnage, mêmes checkpoints, même critère. Elle doit être **rejetée** (critère non atteint).
- **Inversion** : à courbe connue et c connu, log₁₀ Q̂ = g⁻¹(x_f(t)) − c, puis t̂ tel que log₁₀ Q(t̂) = log₁₀ Q̂ (Q prolongée au-delà de 36 000 pas à η constant), D̂ = t̂·B. **Survit** si la médiane de |log₂(D̂/D)| est ≤ 0,5 doublement et le maximum < 2, sur les checkpoints de la décision.
- **Issues de C** : **LA LOI TIENT ET LA CONCURRENTE EST REJETÉE** ; **NON DÉPARTAGÉ** (les deux tiennent) ; **LA LOI NE TIENT PAS** (la loi échoue ; la concurrente est rapportée) ; **DOMAINE TROP ÉTROIT** ; **CONDITION MANQUANTE** (lignes de remplissage modifiées, donc weight decay ou gradient sur des lignes qui ne peuvent pas être vues).
- **Rapporté, hors décision** : la valeur de c, c'est-à-dire l'écart de la loi absolue sur un modèle de 1,2 G de paramètres (lecture possible : R4, gradient d'une occurrence près de ε) ; les contrôles à s* = 0,1 et 0,5 ; le front calculé avec les fréquences de chaque moitié ; n̂₀ comparé à la médiane des normes centrées de toutes les lignes à `step0`.

## 6. Chaîne de mesure cassée

Aucun résultat n'est interprété avant correction si :

**Partie A** (critères de l'étape 4, section 6, appliqués à L) : une ligne de compte d'entrée nul diffère de son initialisation au bit près, ou les normes de l'initialisation reconstruite diffèrent de `normes_init.npy` ; la somme des comptes d'entrée diffère de pas × lot × contexte, avec lot = 8 ; le ρ journalisé s'écarte de λ·Σηₜ du plan de plus de 10⁻⁹ en relatif, ou `taux.npy` diffère au bit près de la courbe exacte (2 000·b pas, échauffement de 5 %) ; η_pic, λ, `wd_emb`, `lie`, `lot` et `pas_unite` de `config.json` ne sont pas ceux du plan ; le code d'entraînement du commit du run (`CHEMINS_ENTRAINEMENT` de `scripts/enregistrer_tests.py`, qui gagne `configs/etape5_lot8.yaml`) diffère de son empreinte au commit qui introduit ce document, ou aucun passage réussi de la suite de tests n'est enregistré pour ces empreintes ; le run n'a pas de trace de lancement.

**Parties B et C** (poids publics), pour chaque fichier lu (`poids_publics/manifeste.json`) :
1. révision résolue en commit, nom du fichier, empreinte LFS du fichier et empreinte SHA-256 des octets lus enregistrées ; l'en-tête donne pour le tenseur une taille égale au produit de sa forme par la taille du type ;
2. forme : (50 304, d) pour Pythia, d = 512, 768, 1 024 ; (100 352, 2 048) pour OLMo 2 ; type float32 ou float16 ;
3. Pythia : toutes les valeurs sont exactement représentables en float16 (format d'export) ; toutes les lignes de remplissage sont détectées (1 − cos ≤ δ) à chaque checkpoint ;
4. OLMo 2 : les 74 lignes de remplissage sont égales au bit près à `step0` à chaque checkpoint (sinon : issue CONDITION MANQUANTE) ;
5. `step0` de chaque modèle : rapport des normes à lui-même égal à 1 ; normes brutes de Pythia à `step0` de médiane √0,4 à 2 % près, d'OLMo 2 à 0,02·√2048·√0,9733 = 0,8925 à 2 % près (normale tronquée à 3σ) : sinon l'initialisation publiée n'est pas celle des fichiers.

## 7. Intervalles

Partie A : erreurs non bornées ; médianes, IC à 95 % par rééchantillonnage des groupes de graine (budget, échelle), 10 000 tirages, graine 20261122. Parties B et C : un seul modèle par point, pas d'intervalle par rééchantillonnage ; les erreurs sont rapportées checkpoint par checkpoint.

## 8. Issues et conséquences, fixées d'avance

| Partie | Issue | Thèse (P2, section 7) | Carte | Article |
|---|---|---|---|---|
| A | tokens par pas × Σηₜ² retenue | branche front : D·⟨η²⟩ confirmée comme f·D·⟨η²⟩ en tokens, le lot compris | la ligne du front nomme « tokens par pas × Σηₜ² (D·⟨η²⟩) », lot testé (×2) | D se lit à courbe et lot connus ; un modèle public se lit avec son lot publié |
| A | Σηₜ² seul retenue | la variable est le nombre de pas pondéré, pas les tokens | la ligne nomme « Σηₜ² » ; D demande le lot | le front lit les pas, pas les tokens : D = pas × lot, lot publié |
| A | NON DÉPARTAGÉE ou AUCUNE | le facteur « tokens par pas » reste ouvert | la ligne garde la réserve du lot | le front ne se lit pas en absolu sur un modèle public |
| B | garde ρ | branche plancher : vaut sur un modèle public, à λ et courbe publiés | ligne « ρ sur un modèle public (Pythia) » avec son erreur | le plancher lit ρ d'un modèle public ; C3 tranchée |
| B | ne décroît pas | le plancher dépend de l'implémentation du weight decay | ligne « Pythia : pas de plancher » | résultat de portée : le code d'export ou d'optimiseur décide |
| B | autre forme | rapportée telle quelle | ligne avec la forme mesurée | idem |
| C | la loi tient, concurrente rejetée | le front suit la loi sur une trajectoire publique à 1,2 G de paramètres | ligne « front, trajectoire publique (OLMo 2 1B) » avec l'écart et c | déplacements du front lisibles sur un modèle public ; position absolue rapportée (c) |
| C | NON DÉPARTAGÉ | le test ne sépare pas la loi de f·D sur cette plage | ligne avec la réserve | pas de conclusion sur la forme de la loi hors de notre modèle |
| C | la loi ne tient pas | la loi ne transfère pas telle quelle | ligne « ne transfère pas » avec l'écart | limite de portée |
| C | DOMAINE TROP ÉTROIT ou CONDITION MANQUANTE | — | ligne « non testable » et pourquoi | résultat sur la portée de la méthode |

Une chaîne cassée suspend l'issue de la partie concernée.

## 9. Ce que l'étape 5 ne corrige pas

- Partie A : un seul rapport de lots (×2), une taille de modèle, un η_pic, le cosinus.
- Partie B : λ et la courbe publiés sont supposés exacts ; les pas sautés en fp16 ne sont pas comptés.
- Partie C : une trajectoire régénérée, pas un modèle fini ; l'échauffement et le début du palier seulement ; des fréquences estimées sur 2,8 Go compressés de corpus, pas sur les données vues ; la recette de la régénération n'est pas vérifiée.
- Aucune des parties ne compare à la perte (P3 n'est pas testée à l'étape 5).
