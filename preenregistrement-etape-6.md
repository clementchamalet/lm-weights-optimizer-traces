# Préenregistrement de l'étape 6

Écrit le 2026-11-30, **avant tout entraînement de l'étape 6 et avant d'ouvrir un poids public**. Les préenregistrements précédents ne sont pas modifiés. Tout écart ultérieur va dans `deviations.md`, daté, avec sa raison. Ce document est produit par `DATE_FIGE=2026-11-30 uv run python scripts/figer_etape6.py` à partir de `preenregistrement-etape-6.gabarit.md` ; chaque chiffre y est injecté. C'est un fichier figé, comme `configs/etape6_fige.json` (prédictions, runs de β, checkpoints, ρ publiés, seuils) : le script les relit et s'arrête s'ils diffèrent. Tableaux complets : `rapports/etape-6-a-tableaux.md`. Le plan de la partie A est dans `configs/plan_etape6.yaml` (`scripts/generer_plan_etape6.py`). Consigne : `consignes/etape-6.md`.

Ont été lus avant ce document : les configurations et le code d'entraînement d'OLMo (dépôt `allenai/OLMo`) pour OLMo 7B (février 2024) et OLMo 7B April 2024, la fiche, la configuration et le tokenizer d'`allenai/OLMo-7B-0424-hf`, la liste des révisions et des fichiers d'`allenai/OLMo-7B`, `allenai/OLMo-7B-0424-hf`, `allenai/OLMo-7B-0724-hf`, `allenai/OLMo-1B-0724-hf` et d'`IFM/Amber` (anciennement `LLM360/Amber`), avec leurs tailles. **Aucun tenseur de poids public n'a été lu**, ni aucun en-tête de fichier de poids, ni l'index des fichiers de poids. `scripts/extraire_poids_etape6.py` refuse de tourner tant que ce document n'est pas commité.

## 1. Questions

La lecture « marche aléatoire » du front (rapport de l'étape 4, section 1 ; article, section 2) : une ligne de norme initiale n₀² ≈ d·σ_init² fait, à chaque pas où son token est présent, un pas d'environ a·ηₜ par coordonnée (a ≈ 1 sous Adam) ; ces pas sont peu corrélés ; donc e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², B les tokens par pas. Le front dépend alors de Q / σ_init², et pas de la largeur d. Trois prédictions sans paramètre libre, chacune contre une concurrente fixée ici :

- **A1, largeur.** Avec d = 512, le front est-il celui de E au même Q (pas par coordonnée), ou celui de Q / 2 (pas par ligne : le déplacement d'une ligne ne croît pas avec d) ?
- **A2, échelle d'initialisation.** Avec σ_init = 0,04, le front est-il celui de Q / 4 (marche aléatoire), ou celui de Q (pas de dépendance à σ_init) ?
- **A3, lot.** Quel exposant β donne Q = B^β·Σηₜ², sur trois lots (2 048, 4 096 et 8 192 tokens par pas) ? β = 1 : tokens par pas × Σηₜ² ; β = 0 : Σηₜ² seul.
- **B.** Le plancher des lignes jamais vues d'une seconde famille publique, d'un autre code que Pythia, garde-t-il ρ = λ·Σηₜ ?

## 2. Ce qui est connu avant ce document

- **Étape 4** : la loi F du front (`configs/front_etape4.json`), figée sur E et F, prédit H (η × 2) à 0,033 décade près en médiane ; sous palier puis chute (W), le front suit tokens par pas × Σηₜ² (0,013 décade).
- **Étape 5** : avec le lot divisé par deux (L), Σηₜ² seul est rejetée (0,32 décade) ; tokens par pas × Σηₜ² colle en médiane (0,034) mais la borne haute de son IC vaut 0,106 : AUCUNE DES DEUX. Lu sur Q (revue de l'étape 5, R1), le facteur qui recolle L à la loi vaut 1,20 à 1×, 1,07 à 2× et 1,03 à 4×. Pythia : le plancher garde ρ à 0,3 % près sur 24 checkpoints, avec la courbe telle que codée ; les transcriptions usuelles donnent 6,6 % et 5,8 % (R2).
- **Exploratoire, étape 5** : (e^{2s} − 1) / Σηₜ² est constant à 9 % près sur OLMo 2 1B ; sur nos 44 modèles sans weight decay sur les embeddings, pente 0,96 du niveau des tokens fréquents contre Σηₜ² (R4). La marche aléatoire n'a jamais été testée par une règle fixée d'avance.
- **Littérature** (`litterature.md`, section K, 2026-11-30) : aucun article trouvé n'estime la durée ou les tokens d'entraînement à partir des poids, ne donne une loi de la dynamique des embeddings rares sous Adam en Σηₜ², σ_init ou d, ni n'inverse le plancher des lignes jamais vues.

## 3. Partie A : mécanisme et portée du front

### 3.1 Recettes et runs

Toutes partent de E (`configs/etape3_sans_wd_emb.yaml` : cosinus, η_pic = 2·10⁻³, 5 % d'échauffement, sans weight decay sur les embeddings). λ des autres paramètres : celui de E au même budget, multiplié par le rapport des nombres de pas (× 2 pour K, × ½ pour L), pour garder le ρ de E (écrit dans le plan, à 3·10⁻³ près).

- **N (A1)** : d = 512, mêmes couches (6) et têtes (4, donc 128 dimensions par tête), MLP de 4·d, σ_init inchangé (`configs/etape6_largeur.yaml`). Budgets 1×, 2×, 4×.
- **S (A2)** : σ_init = 0,04, d = 256 (`configs/etape6_sigma.yaml`). Le code applique σ_init à tout le réseau (projections résiduelles divisées par √(2·couches), gains de LayerNorm à 1) : toutes les matrices sont initialisées deux fois plus grandes, pas seulement les embeddings. Ce n'est pas corrigé ; c'est dit dans l'article. Budgets 1×, 2×, 4×.
- **K (A3)** : lot de 32 × 256 tokens, obtenu par accumulation de deux micro-lots de 16 × 256 (`budget.micro_lots`, `configs/etape6_accumulation.yaml`, `deviations.md`, E57) ; 500 pas par unité : mêmes tokens que E à budget égal, deux fois moins de pas. La machine swappe au-delà de 16 × 256 par micro-lot. Budgets 1×, 2×, 4×, 8×.
- **L à 8× (A3)** : la recette L de l'étape 5 (`configs/etape5_lot8.yaml`, lot de 8 × 256) au budget 8×, deux graines neuves, pour voir si l'écart de L à 1× se résorbe. Décidé avant le lancement, comme le budget 8× de K.

**Graines** : 12000 + budget et 13000 + budget (échelles 12 et 13) : 12001, 12002, 12004, 12008, 13001, 13002, 13004, 13008, jamais utilisées (vérifié par `scripts/generer_plan_etape6.py` contre tous les plans et tous les runs de `runs/` et `calibrage/`). Un groupe de graine est partagé par les quatre recettes : K au budget b voit exactement les fenêtres qu'un run de E de même graine verrait, deux pas de E par pas de K ; S a exactement deux fois l'initialisation qu'aurait E de même graine (test). **22 runs, 74 unités.** Ordre : `n1` (N_b01_g12, sur lequel le débit de la recette la plus lente est mesuré), puis l'échelle 12 (N, S, K, L, budgets croissants), puis l'échelle 13. **Garde-fou : 15 h d'entraînement cumulé** (`limite_h` du plan). Chaîne détachée du terminal (double fork, `os.setsid()`, `caffeinate -i -s`, journal, PID noté). Aucun fichier suivi n'est modifié pendant l'entraînement.

### 3.2 Prédictions, par la loi F figée

Chaque hypothèse est ramenée à D·η_pic² sur le cosinus de E au même budget, là où F est étalonnée : log₁₀ Q = log₁₀(D·η_pic²) + log₁₀(B·Σηₜ² / (4 096·Σηₜ²(E))) pour tokens par pas × Σηₜ², sans le facteur B / 4 096 pour Σηₜ² seul ; N et S ont la courbe et le lot de E. Puis x_f = F(log₁₀ Q + décalage) :

| Recette | prédiction de la marche aléatoire | concurrente fixée d'avance | séparation minimale de x_f(0,25) |
|---|---|---|---|
| N (d = 512) | pas par coordonnée : x_f = F(log₁₀ Q) | pas par ligne : F(log₁₀ Q − log₁₀ 2) | 0,356 décade |
| S (σ_init × 2) | x_f = F(log₁₀ Q − 2·log₁₀ 2) | sans σ_init : F(log₁₀ Q) | 0,769 décade |
| K (lot × 2) | tokens par pas × Σηₜ² | Σηₜ² seul | 0,356 décade |
| L à 8× (lot ÷ 2) | tokens par pas × Σηₜ² | Σηₜ² seul | 0,366 décade |

Toutes les prédictions sont dans l'étendue de F (log₁₀ Q de 0,612 à 2,419 ; aucune extrapolation) ; celles de N et S tombent sur ses niveaux, celles de K et L à 2·10⁻³ décade près (échauffement arrondi au pas). Par run :

| Run | recette | D (tokens) | pas | lot (micro-lots) | d | σ_init | log₁₀ Q : hypothèses | x_f(0,25) prédit | séparation |
|---|---|---|---|---|---|---|---|---|---|
| N_b01_g12 | N | 4.1e+06 | 1000 | 16 × 256 (1) | 512 | 0.02 | pas par coordonnée (marche aléatoire) 1,214 / pas par ligne 0,913 | -5,462 / -4,987 | 0,474 |
| N_b02_g12 | N | 8.19e+06 | 2000 | 16 × 256 (1) | 512 | 0.02 | pas par coordonnée (marche aléatoire) 1,515 / pas par ligne 1,214 | -5,875 / -5,462 | 0,413 |
| N_b04_g12 | N | 1.64e+07 | 4000 | 16 × 256 (1) | 512 | 0.02 | pas par coordonnée (marche aléatoire) 1,816 / pas par ligne 1,515 | -6,231 / -5,875 | 0,356 |
| S_b01_g12 | S | 4.1e+06 | 1000 | 16 × 256 (1) | 256 | 0.04 | marche aléatoire (Q / σ_init²) 0,612 / sans dépendance à σ_init 1,214 | -4,300 / -5,462 | 1,162 |
| S_b02_g12 | S | 8.19e+06 | 2000 | 16 × 256 (1) | 256 | 0.04 | marche aléatoire (Q / σ_init²) 0,913 / sans dépendance à σ_init 1,515 | -4,987 / -5,875 | 0,887 |
| S_b04_g12 | S | 1.64e+07 | 4000 | 16 × 256 (1) | 256 | 0.04 | marche aléatoire (Q / σ_init²) 1,214 / sans dépendance à σ_init 1,816 | -5,462 / -6,231 | 0,769 |
| K_b01_g12 | K | 4.1e+06 | 500 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 1,216 / Σηₜ² seul 0,915 | -5,463 / -4,989 | 0,474 |
| K_b02_g12 | K | 8.19e+06 | 1000 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 1,516 / Σηₜ² seul 1,215 | -5,875 / -5,463 | 0,413 |
| K_b04_g12 | K | 1.64e+07 | 2000 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 1,817 / Σηₜ² seul 1,516 | -6,232 / -5,875 | 0,356 |
| K_b08_g12 | K | 3.28e+07 | 4000 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 2,118 / Σηₜ² seul 1,817 | -6,603 / -6,231 | 0,372 |
| L_b08_g12 | L | 3.28e+07 | 16000 | 8 × 256 (1) | 256 | 0.02 | tokens par pas × Σηₜ² 2,117 / Σηₜ² seul 2,418 | -6,603 / -6,969 | 0,366 |
| N_b01_g13 | N | 4.1e+06 | 1000 | 16 × 256 (1) | 512 | 0.02 | pas par coordonnée (marche aléatoire) 1,214 / pas par ligne 0,913 | -5,462 / -4,987 | 0,474 |
| N_b02_g13 | N | 8.19e+06 | 2000 | 16 × 256 (1) | 512 | 0.02 | pas par coordonnée (marche aléatoire) 1,515 / pas par ligne 1,214 | -5,875 / -5,462 | 0,413 |
| N_b04_g13 | N | 1.64e+07 | 4000 | 16 × 256 (1) | 512 | 0.02 | pas par coordonnée (marche aléatoire) 1,816 / pas par ligne 1,515 | -6,231 / -5,875 | 0,356 |
| S_b01_g13 | S | 4.1e+06 | 1000 | 16 × 256 (1) | 256 | 0.04 | marche aléatoire (Q / σ_init²) 0,612 / sans dépendance à σ_init 1,214 | -4,300 / -5,462 | 1,162 |
| S_b02_g13 | S | 8.19e+06 | 2000 | 16 × 256 (1) | 256 | 0.04 | marche aléatoire (Q / σ_init²) 0,913 / sans dépendance à σ_init 1,515 | -4,987 / -5,875 | 0,887 |
| S_b04_g13 | S | 1.64e+07 | 4000 | 16 × 256 (1) | 256 | 0.04 | marche aléatoire (Q / σ_init²) 1,214 / sans dépendance à σ_init 1,816 | -5,462 / -6,231 | 0,769 |
| K_b01_g13 | K | 4.1e+06 | 500 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 1,216 / Σηₜ² seul 0,915 | -5,463 / -4,989 | 0,474 |
| K_b02_g13 | K | 8.19e+06 | 1000 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 1,516 / Σηₜ² seul 1,215 | -5,875 / -5,463 | 0,413 |
| K_b04_g13 | K | 1.64e+07 | 2000 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 1,817 / Σηₜ² seul 1,516 | -6,232 / -5,875 | 0,356 |
| K_b08_g13 | K | 3.28e+07 | 4000 | 32 × 256 (2) | 256 | 0.02 | tokens par pas × Σηₜ² 2,118 / Σηₜ² seul 1,817 | -6,603 / -6,231 | 0,372 |
| L_b08_g13 | L | 3.28e+07 | 16000 | 8 × 256 (1) | 256 | 0.02 | tokens par pas × Σηₜ² 2,117 / Σηₜ² seul 2,418 | -6,603 / -6,969 | 0,366 |

### 3.3 Règles de A1 et A2 (celles de W, `preenregistrement-etape-4.md`, section 7.2)

Écart d'un run : e = x_f observé − x_f prédit, à s* = 0,25 ; un front indéfini a un écart infini. Pour chaque hypothèse d'une recette : médiane de |e| sur ses 6 modèles, IC à 95 % par rééchantillonnage des 6 groupes de graine (budget, échelle), 10 000 tirages, graine 20261130. Une hypothèse est **retenue** si la borne haute de son IC est ≤ **0,10 décade** et si la borne basse de l'IC de l'autre est au-dessus de cette borne haute. **NON DÉPARTAGÉE** si les deux sont sous le seuil sans qu'une seule soit retenue ; **AUCUNE DES DEUX** si aucune n'est sous le seuil. Contrôles de forme à s* = 0,1 et 0,5, hors décision.

Issues : N : **PAS PAR COORDONNÉE RETENU** (prédiction de la marche aléatoire), **PAS PAR LIGNE RETENU**, NON DÉPARTAGÉE, AUCUNE DES DEUX ; S : **MARCHE ALÉATOIRE (Q / σ_init²) RETENUE**, **SANS DÉPENDANCE À σ_init RETENUE**, NON DÉPARTAGÉE, AUCUNE DES DEUX.

### 3.4 Règle de A3 : l'exposant β

- **Runs** (24) : L (B = 2 048 tokens par pas ; budgets 1×, 2×, 4× de l'étape 5, graines 10 et 11, et 8× de l'étape 6, graines 12 et 13), E (B = 4 096 ; budgets 1× à 8×, graines 6 et 7, étape 3) et K (B = 8 192 ; budgets 1× à 8×, graines 12 et 13). Liste : `rapports/etape-6-a-tableaux.md`.
- **Mesure** : pour chaque run, log₁₀ Q̂ = F⁻¹(x_f(0,25)) (la loi F lue dans l'autre sens, `etape4_commun.inverser`), et y = log₁₀ Q̂ − log₁₀ Σηₜ² (courbe du run).
- **Estimateur** : β̂ = pente commune de y contre log₁₀ B, avec une constante propre à chaque budget (moindres carrés intra-budget : la comparaison se fait budget par budget, et le résidu de la loi propre à un budget s'annule). Si Q = c·B^β·Σηₜ², y = log₁₀ c + β·log₁₀ B. Contrôle : avec les fronts prédits par chaque hypothèse, l'estimateur rend β = 1,000 (tokens par pas × Σηₜ²) et β = 0,000 (Σηₜ² seul).
- **IC à 95 %** : rééchantillonnage, avec remise, des runs dans chacune des 12 cellules (recette, budget), 10 000 tirages, graine 20261130.
- **Issues** : **TOKENS PAR PAS × Σηₜ² RETENUE** si l'IC de β est inclus dans **[0,75 ; 1,25]** (il exclut alors 0) ; **Σηₜ² SEUL RETENUE** si l'IC est inclus dans **[−0,25 ; 0,25]** ; sinon **NON DÉPARTAGÉ**. Un front indéfini (pas d'inversion possible) rend l'issue NON DÉPARTAGÉ et il est rapporté.
- **Rapportés, hors décision** : β̂ budget par budget (moindres carrés sur les 6 runs du budget) ; la règle de l'étape 5 appliquée à K seul (8 modèles, groupes (budget, échelle), mêmes seuils et rééchantillonnage) et à L à 8× seul ; l'écart de L à 8× à la prédiction tokens par pas × Σηₜ² et au front de E à 8× sans loi, à comparer à ceux de L à 1×, 2× et 4× ; le facteur sur Q qui recolle K et L à la loi, par budget (revue de l'étape 5, R1).

### 3.5 Estimateurs de D et santé

- **D̂** sur N, S, K et L à 8× : D̂ = 10^{F⁻¹(x_f)} / (η_pic²·c_h), c_h = Q_h / (D·η_pic²) de l'hypothèse h ; survie si la médiane de |log₂(D̂/D)| est ≤ 0,5 doublement et le maximum < 2. Rapportés hors décision.
- **Santé** (critères S1 à S4 de l'étape 1, `scripts/sante_etape1.py`) sur N, S et K, échelles 12 et 13, après tous les runs. L à 8× n'a qu'un budget : S1 (perte sous l'entropie unigramme), S4 (pertes finies), et perte moyenne sous celle de L à 4× (étape 5), écart-type entre graines sous cet écart. Un contrôle échoué arrête l'enchaînement ; la décision revient à l'auteur. Une recette malsaine ne compte pour aucune issue.

## 4. Partie B : ρ sur une seconde famille publique

### 4.1 Candidats et conditions

Quatre conditions (consigne) : embeddings d'entrée non liés ; weight decay découplé appliqué à toute la matrice d'embedding ; checkpoint d'initialisation publié ; code de la courbe de taux disponible. Vérifiées dans le texte primaire (configuration d'entraînement et code ; sources et empreintes SHA-256 dans `litterature.md`, section K) :

| Candidat | Non liés | Weight decay sur toute la matrice d'embedding | Initialisation publiée | Code de la courbe | Retenu |
|---|---|---|---|---|---|
| OLMo 7B (février 2024), `allenai/OLMo-7B` | oui (`weight_tying: false`) | **indécidable** : la configuration officielle gelée le 5 février 2024 (commit `15af668`) ne fixe pas `decay_embeddings`, dont la valeur par défaut dans ce code est `false` ; avant le 12 octobre 2023 (commit `236bcb1`), une recette avec `no_decay_norm_and_bias: false` décroissait tous les paramètres, embeddings compris. La recette réellement appliquée n'est pas établie par le code. | oui (`step0-tokens0B`) | oui | non |
| **OLMo 7B April 2024 (OLMo 1.7), `allenai/OLMo-7B-0424-hf`** | **oui** (`weight_tying: false` ; `tie_word_embeddings: false` dans `config.json`) | **oui** : `decay_embeddings: true`, `weight_decay: 0.1`, AdamW de torch (découplé) | **oui** (`step0-tokens0B`) | **oui** (`olmo/optim.py`, révision `2130338`) | **oui** |
| Amber (LLM360), `IFM/Amber` | oui (architecture LLaMA) | non vérifié | **non** : premier checkpoint `ckpt_000`, aucune initialisation publiée | — | non |
| CrystalCoder (LLM360) | — | — | aucune révision listée sous `IFM/CrystalCoder` | — | non |

### 4.2 Recette d'OLMo 7B April 2024, vérifiée dans le texte primaire

- **Configuration** : `allenai/OLMo`, `configs/official/OLMo-1.7-7B.yaml`, commit `21303384748479f86a598b10f379ea6de8e73853` (17 avril 2024, ajout de la configuration ; renommée `OLMo-7B-0424.yaml` le 31 juillet 2024) : `weight_tying: false`, `vocab_size: 50280`, `embedding_size: 50304`, `init_fn: mitchell`, `optimizer: adamw`, `learning_rate: 3.0e-4`, `weight_decay: 0.1`, `decay_norm_and_bias: true`, `decay_embeddings: true`, `betas: [0.9, 0.95]`, `scheduler: cosine_with_warmup`, `units: tokens`, `t_warmup: 10485760000`, `t_max: 3e12`, `alpha_f: 0.1`, `max_sequence_length: 4096`, `precision: amp_bf16`, `fsdp.precision: mixed`. Le lot y est écrit `global_train_batch_size: 512` ; il est corrigé en 1 024 le 16 août 2024 (commit `809d2f1`, « Change OLMo April/July global batch size to 1024 »), ce que confirment la fiche (« ~4M » tokens par pas) et les noms des révisions (pas 477 000 = 2 000 G tokens) : **B = 4194304 tokens par pas**.
- **Code**, même révision :
  - `olmo/optim.py`, `get_param_groups` : une matrice `nn.Embedding` va dans le groupe avec weight decay quand `decay_embeddings` est vrai ; `AdamW` est `torch.optim.AdamW` (weight decay découplé : w ← w·(1 − ηₜλ), puis le pas d'Adam, nul pour une ligne de gradient nul).
  - `CosWithWarmup.get_lr` et `Scheduler._linear_warmup` (transcrits dans `scripts/etape6_commun.py`, `lr_0424`) : échauffement linéaire de 0,1·η à η sur t_warmup tokens (`warmup_min_lr` absent de la recette, donc `initial_lr * 0.10` ; la forme était la même avant l'option `warmup_min_lr`, ajoutée le 12 avril 2024, commit `d2afcaa`), puis η_min + (η − η_min)·(1 + cos(π·(t − t_w)/(t_max − t_w)))/2, η_min = 0,1·η.
  - `olmo/train.py`, `fit` : `global_train_tokens_seen` est incrémenté avant `train_step`, donc le pas k est fait au taux lr(k·B).
  - `olmo/initialization.py`, `init_weights` (« mitchell ») : normale tronquée à ±3σ, σ = 1/√d ; donc ‖w₀‖ ≈ √d·σ·√0,9733 = 0,9866.
  - `olmo/config.py`, `fsdp_precision` : en précision « mixed », FSDP calcule en bf16 sur des poids maîtres float32 ; l'optimiseur met à jour les poids float32.
- **Fiche** (`README.md` d'`allenai/OLMo-7B-0424-hf`) : première phase en cosinus, échauffement de 2 500 pas, pic 3·10⁻⁴, décroissance prévue vers 3·10⁻⁵ à 3T tokens, coupée après 2T tokens ; seconde phase de 50 G tokens à taux décroissant linéairement vers 0. **Seuls des checkpoints de la première phase sont lus** (pas ≤ 400 000, soit 1,68T tokens), là où la courbe est celle du code.
- `config.json` (révision `step0-tokens0B`) : embeddings liés (`tie_word_embeddings`) : non, `vocab_size: 50304`, `hidden_size: 4096`, `torch_dtype: float32`. Tokenizer (`tokenizer.json`, même révision) : 50280 tokens, donc **24 lignes de remplissage** (50 280 à 50 303), qui ne peuvent pas être vues.
- **Conséquence attendue d'après ce code** : une ligne jamais vue garde sa direction et décroît en Π(1 − ηₜλ), soit exp(−ρ), ρ = λ·Σₖ lr(k·B), λ = 0,1.

### 4.3 Mesures

- **Checkpoints** : `step0-tokens0B` et 10 révisions de la première phase, du pas 1 000 au pas 400 000, facteur 2 (plus 400 000) ; seul le tenseur `model.embed_tokens.weight` (50304 × 4096, float32) est lu, par requêtes partielles (9,07 Go en tout, un tenseur à la fois en mémoire ; seules les statistiques par ligne sont gardées, dans `data/` puis `poids_publics/olmo7b-0424/`).
- **ρ publié**, sur la courbe telle que codée, et sur deux transcriptions usuelles en contrôle (revue de l'étape 5, R2) : **usuelle a**, la description de la fiche (échauffement depuis 0, même cosinus) ; **usuelle b**, échauffement depuis 0 et cosinus sur la progression t / t_max. Écart relatif maximal des transcriptions au code sur ces checkpoints : a 0,285, b 0,285 (surtout aux premiers checkpoints, où l'échauffement compte).

| Pas | Révision | commit | tokens | η du dernier pas | ρ publié (code) | usuelle a | usuelle b | −ln Π(1 − ηₖλ) | 1 − cos simulé (arrondi float32) |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | `step1000-tokens4B` | `a2a514275c` | 4.19e+09 | 1,380e-04 | 0,0084 | 0,0060 | 0,0060 | 0,0084 | 2.37e-12 |
| 2000 | `step2000-tokens8B` | `97f15c45f9` | 8.39e+09 | 2,460e-04 | 0,0276 | 0,0240 | 0,0240 | 0,0276 | 3.29e-12 |
| 4000 | `step4000-tokens16B` | `1031240123` | 1.68e+10 | 3,000e-04 | 0,0863 | 0,0825 | 0,0825 | 0,0863 | 3.99e-12 |
| 8000 | `step8000-tokens33B` | `cf87d38521` | 3.36e+10 | 3,000e-04 | 0,2063 | 0,2025 | 0,2025 | 0,2063 | 4.20e-12 |
| 16000 | `step16000-tokens67B` | `273ab87ce8` | 6.71e+10 | 2,998e-04 | 0,4462 | 0,4424 | 0,4423 | 0,4462 | 4.07e-12 |
| 32000 | `step32000-tokens134B` | `d90463228a` | 1.34e+11 | 2,989e-04 | 0,9251 | 0,9214 | 0,9211 | 0,9252 | 4.34e-12 |
| 64000 | `step64000-tokens268B` | `5179975efc` | 2.68e+11 | 2,951e-04 | 1,8761 | 1,8724 | 1,8712 | 1,8762 | 6.09e-12 |
| 128000 | `step128000-tokens536B` | `db864c64e1` | 5.37e+11 | 2,799e-04 | 3,7212 | 3,7174 | 3,7129 | 3,7212 | 1.26e-11 |
| 256000 | `step256000-tokens1073B` | `36167ef153` | 1.07e+12 | 2,241e-04 | 6,9773 | 6,9736 | 6,9589 | 6,9774 | 5.83e-11 |
| 400000 | `step400000-tokens1677B` | `17c202a2bf` | 1.68e+12 | 1,407e-04 | 9,6127 | 9,6089 | 9,5830 | 9,6128 | 3.07e-10 |

- **Lignes jamais vues, détectées sur les poids** : 1 − cos(w_t, w_0) ≤ **δ = 3,07e-08**, w_0 la même ligne à `step0`. Le format stocké est float32, sans arrondi d'export : δ vaut 100 fois le plus grand 1 − cos produit par l'arrondi float32 de la décroissance elle-même (w ← w·float32(1 − ηₖλ) à chaque pas), simulé sur 64 lignes initialisées comme `mitchell`, sur la courbe codée, jusqu'au pas 400 000 (3,07e-10 au pire). Une ligne vue une fois au début de l'entraînement s'écarte de sa direction d'environ ηₜ/σ_init par coordonnée, bien au-delà de δ.
- **Témoin** : les 24 lignes de remplissage doivent toutes être détectées à chaque checkpoint.
- **Version exacte** : ρ̂(t) = −ln médiane(‖w_t‖ / ‖w_0‖) sur les lignes détectées ; erreur relative |ρ̂(t) / ρ_pub(t) − 1|, ρ_pub sur la courbe codée ; à côté, les erreurs contre les deux transcriptions usuelles et contre −ln Π(1 − ηₖλ).
- **Version poids seuls**, sans `step0` : ρ̂ = ln(σ_init·√d·√0,9733 / n̂₀), n̂₀ = `plancher_poids` des normes brutes de toutes les lignes (`src/odometre/stats.py`), avec sa condition de validité (plus de 0,5 % du vocabulaire jamais vu, 252 lignes) et le nombre de lignes détectées.
- **Forme de la décroissance** : pente de ρ̂ contre ρ_pub par l'origine, écart par checkpoint.

### 4.4 Issues de B

- **« LE PLANCHER D'OLMo 0424 GARDE ρ »** : erreur relative maximale de ρ̂, sur les 10 checkpoints, ≤ **0,155** (la borne de l'étape 3, `rapports/etape-3-a-valeurs.json`), contre la courbe codée.
- **« OLMo 0424 NE DÉCROÎT PAS SES LIGNES JAMAIS VUES »** : |ρ̂| ≤ 0,01 au dernier checkpoint (par exemple des poids maîtres qui ne seraient pas en float32 : 1 − 3·10⁻⁵ s'arrondit à 1 en bf16).
- **AUTRE FORME** : tout autre cas, rapporté tel quel, avec la pente et l'écart par checkpoint.
- La version poids seuls est jugée avec la même borne et rapportée à part (« tient » ou « ne tient pas ») ; elle ne fixe pas l'issue.

## 5. Chaîne de mesure cassée

Aucun résultat n'est interprété avant correction si :

**Partie A** (critères de l'étape 5, appliqués à N, S, K et L à 8×, et deux de plus) :
1. une ligne de compte d'entrée nul diffère de son initialisation reconstruite au bit près (même graine, même recette), ou les normes de l'initialisation reconstruite diffèrent de `normes_init.npy` ;
2. la somme des comptes d'entrée diffère de pas × lot × contexte (lot de 16 pour N et S, 32 pour K, 8 pour L) ;
3. le ρ journalisé s'écarte de λ·Σηₜ du plan de plus de 10⁻⁹ en relatif, ou `taux.npy` diffère au bit près de la courbe exacte ;
4. η_pic, λ, `wd_emb`, `lie`, `d`, `sigma_init`, `lot`, `micro_lots` et `pas_unite` de `config.json` ne sont pas ceux du plan ;
5. le code d'entraînement du commit du run (`CHEMINS_ENTRAINEMENT` de `scripts/enregistrer_tests.py`, qui gagne les trois recettes de l'étape 6) diffère de son empreinte au commit qui introduit ce document, ou aucun passage réussi de la suite de tests n'est enregistré pour ces empreintes ;
6. le run n'a pas de trace de lancement ;
7. **accumulation** (K) : `resultat.json` ne porte pas `micro_lots: 2`, ou les comptes d'exposition recalculés à partir de l'ordre des fenêtres (lot de 32, même graine) diffèrent au bit près de `expositions.npz`, ou le passage de tests enregistré ne contient pas les tests de `tests/test_etape6.py` (gradient accumulé égal à celui du lot entier, même pas d'AdamW, comptes exacts, recettes existantes identiques au bit près au code de `6949d8e`) ;
8. **code importé** : le commit écrit par le run dans `config.json` et `resultat.json` diffère de celui de `lancement.json` (le module `odometre` importé doit être celui du dépôt du run ; l'environnement Python est celui du dépôt principal, E54).

**Partie B**, pour chaque fichier lu (`poids_publics/olmo7b-0424/manifeste.json`) :
1. révision résolue en commit, égal à celui du fichier figé ; nom du fichier, empreinte LFS du fichier et empreinte SHA-256 des octets lus enregistrées ; l'en-tête donne pour le tenseur une taille égale au produit de sa forme par la taille du type ;
2. forme (50304, 4096), type float32 ;
3. toutes les lignes de remplissage détectées (1 − cos ≤ δ) à chaque checkpoint ;
4. `step0` : normes brutes de médiane 0,9866 à 2 % près, et aucune valeur hors de ±3σ (normale tronquée) : sinon l'initialisation publiée n'est pas celle de la recette.

## 6. Intervalles

Partie A : erreurs non bornées ; médianes, IC à 95 % par rééchantillonnage, 10 000 tirages, graine 20261130 (groupes de graine pour N, S, K et L ; cellules (recette, budget) pour β). Partie B : un seul modèle, pas d'intervalle ; les erreurs sont rapportées checkpoint par checkpoint.

## 7. Issues et conséquences, fixées d'avance

| Partie | Issue | Thèse (P2, branche front ; C3) | Carte | Article |
|---|---|---|---|---|
| A1 et A2 | les deux prédictions de la marche aléatoire retenues | le front est une loi prédite : e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², indépendante de d | la ligne du front devient « Q / σ_init², indépendant de d » | la section 2 présente la prédiction ; la section 5 la teste |
| A1 ou A2 | au moins une prédiction de la marche aléatoire non retenue | la loi reste empirique ; ce qui la met en défaut est dit | la ligne du front garde « loi empirique », avec la dépendance mesurée | la section 5 dit que la loi est empirique et ce qui l'a mise en défaut |
| A3 | TOKENS PAR PAS × Σηₜ² RETENUE | le facteur du lot est établi, de 2 048 à 8 192 tokens par pas | la réserve du lot est levée sur cette plage | D se lit à courbe et lot connus ; le passage aux grands lots publics reste une extrapolation, dite comme telle |
| A3 | Σηₜ² SEUL RETENUE | le front lit les pas pondérés, pas les tokens | la ligne nomme « Σηₜ² » ; D demande le lot | le front lit les pas ; D = pas × lot |
| A3 | NON DÉPARTAGÉ | le facteur reste ouvert | la réserve du lot est gardée, avec β̂ et son IC | le front ne se transpose pas aux lots des modèles publics |
| B | garde ρ | branche plancher : vaut sur deux familles et deux codes (gpt-neox, OLMo) | ligne « ρ sur un modèle public » : Pythia et OLMo 0424 | ρ validé sur deux familles |
| B | ne décroît pas | le plancher dépend de l'implémentation (précision des poids maîtres, code) | ligne « OLMo 0424 : pas de plancher » | résultat de portée |
| B | autre forme | rapportée telle quelle | ligne avec la forme mesurée | idem |
| B | aucun candidat (sans objet ici) | — | — | résultat de portée |

Une chaîne cassée suspend l'issue de la partie concernée.

## 8. Ce que l'étape 6 ne corrige pas

- Partie A : une seule largeur de plus (d = 512) et une seule échelle d'initialisation de plus, appliquée à tout le réseau ; trois lots, tous petits devant ceux des modèles publics (2 à 4 M tokens) ; un η_pic, le cosinus ; deux graines par point.
- Partie B : une seconde famille ; λ et la courbe publiés supposés exacts, y compris le lot de 1 024 séquences (corrigé dans la configuration après coup) ; les pas éventuellement refaits après une reprise ne sont pas connus ; première phase seulement.
- Aucune des parties ne compare à la perte.
