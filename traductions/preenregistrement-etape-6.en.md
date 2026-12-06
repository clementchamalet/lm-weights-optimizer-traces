<!--
English translation of `preenregistrement-etape-6.md`. The original is in French and prevails in case of doubt.
Original committed in a3c22b4 on 30 November 2026 (00:10 +0100), with `configs/etape6_fige.json`. The only later change
(523b300, 2 December 2026) replaced one commit identifier in Section 5, item 7 (6949d8e → 634cb64) after a rewrite of
the history; the translation follows the current file. Translated on 6 December 2026.
Names used in the article: E = base, N = width ×2, S = init ×2, K = batch ×2, L = batch/2. "Doublement" = doubling
(error unit |log2(D̂/D)|), "décade" = decade of log10 frequency, "IC" = confidence interval.
-->

# Pre-registration of step 6

Written on 2026-11-30, **before any training of step 6 and before opening any public weight**. Earlier pre-registrations are not modified. Any later deviation goes into `deviations.md`, dated, with its reason. This document is produced by `DATE_FIGE=2026-11-30 uv run python scripts/figer_etape6.py` from `preenregistrement-etape-6.gabarit.md`; every number in it is injected. It is a frozen file, like `configs/etape6_fige.json` (predictions, β runs, checkpoints, published ρ, thresholds): the script reads them back and stops if they differ. Full tables: `rapports/etape-6-a-tableaux.md`. The plan of part A is in `configs/plan_etape6.yaml` (`scripts/generer_plan_etape6.py`). Instructions: `consignes/etape-6.md`.

Read before this document: the configurations and the training code of OLMo (repository `allenai/OLMo`) for OLMo 7B (February 2024) and OLMo 7B April 2024, the model card, configuration and tokenizer of `allenai/OLMo-7B-0424-hf`, the list of revisions and files of `allenai/OLMo-7B`, `allenai/OLMo-7B-0424-hf`, `allenai/OLMo-7B-0724-hf`, `allenai/OLMo-1B-0724-hf` and `IFM/Amber` (formerly `LLM360/Amber`), with their sizes. **No public weight tensor has been read**, nor any header of a weight file, nor the index of the weight files. `scripts/extraire_poids_etape6.py` refuses to run as long as this document is not committed.

## 1. Questions

The "random walk" reading of the front (report of step 4, Section 1; article, Section 2): a row of initial norm n₀² ≈ d·σ_init² takes, at each step where its token is present, a step of about a·ηₜ per coordinate (a ≈ 1 under Adam); these steps are weakly correlated; hence e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², B the tokens per step. The front then depends on Q / σ_init², and not on the width d. Three predictions without a free parameter, each against a competitor fixed here:

- **A1, width.** With d = 512, is the front that of E at the same Q (step per coordinate), or that of Q / 2 (step per row: the displacement of a row does not grow with d)?
- **A2, initialization scale.** With σ_init = 0.04, is the front that of Q / 4 (random walk), or that of Q (no dependence on σ_init)?
- **A3, batch.** Which exponent β gives Q = B^β·Σηₜ², over three batch sizes (2,048, 4,096 and 8,192 tokens per step)? β = 1: tokens per step × Σηₜ²; β = 0: Σηₜ² alone.
- **B.** Does the floor of the never-seen rows of a second public family, from a different code base than Pythia, keep ρ = λ·Σηₜ?

## 2. What is known before this document

- **Step 4**: the law F of the front (`configs/front_etape4.json`), frozen on E and F, predicts H (η × 2) to within 0.033 decade in median; under plateau then decay (W), the front follows tokens per step × Σηₜ² (0.013 decade).
- **Step 5**: with the batch halved (L), Σηₜ² alone is rejected (0.32 decade); tokens per step × Σηₜ² fits in median (0.034) but the upper bound of its CI is 0.106: NEITHER. Read on Q (review of step 5, R1), the factor that brings L back onto the law is 1.20 at 1×, 1.07 at 2× and 1.03 at 4×. Pythia: the floor keeps ρ to within 0.3 % on 24 checkpoints, with the schedule as coded; the usual transcriptions give 6.6 % and 5.8 % (R2).
- **Exploratory, step 5**: (e^{2s} − 1) / Σηₜ² is constant to within 9 % on OLMo 2 1B; on our 44 models without weight decay on the embeddings, slope 0.96 of the level of frequent tokens against Σηₜ² (R4). The random walk has never been tested by a rule fixed in advance.
- **Literature** (`litterature.md`, Section K, 2026-11-30): no article found estimates the duration or tokens of training from the weights, gives a law for the dynamics of rare embeddings under Adam in Σηₜ², σ_init or d, or inverts the floor of never-seen rows.

## 3. Part A: mechanism and scope of the front

### 3.1 Recipes and runs

All start from E (`configs/etape3_sans_wd_emb.yaml`: cosine, η_peak = 2·10⁻³, 5 % warm-up, no weight decay on the embeddings). λ of the other parameters: that of E at the same budget, multiplied by the ratio of the numbers of steps (× 2 for K, × ½ for L), to keep the ρ of E (written in the plan, to within 3·10⁻³).

- **N (A1)**: d = 512, same layers (6) and heads (4, hence 128 dimensions per head), MLP of 4·d, σ_init unchanged (`configs/etape6_largeur.yaml`). Budgets 1×, 2×, 4×.
- **S (A2)**: σ_init = 0.04, d = 256 (`configs/etape6_sigma.yaml`). The code applies σ_init to the whole network (residual projections divided by √(2·layers), LayerNorm gains at 1): all matrices are initialized twice as large, not only the embeddings. This is not corrected; the article says so. Budgets 1×, 2×, 4×.
- **K (A3)**: batch of 32 × 256 tokens, obtained by accumulating two micro-batches of 16 × 256 (`budget.micro_lots`, `configs/etape6_accumulation.yaml`, `deviations.md`, E57); 500 steps per unit: same tokens as E at equal budget, half as many steps. The machine swaps beyond 16 × 256 per micro-batch. Budgets 1×, 2×, 4×, 8×.
- **L at 8× (A3)**: recipe L of step 5 (`configs/etape5_lot8.yaml`, batch of 8 × 256) at budget 8×, two new seeds, to see whether the gap of L at 1× closes. Decided before the launch, like the 8× budget of K.

**Seeds**: 12000 + budget and 13000 + budget (scales 12 and 13): 12001, 12002, 12004, 12008, 13001, 13002, 13004, 13008, never used (checked by `scripts/generer_plan_etape6.py` against all plans and all runs of `runs/` and `calibrage/`). A seed group is shared by the four recipes: K at budget b sees exactly the windows that a run of E with the same seed would see, two steps of E per step of K; S has exactly twice the initialization that E with the same seed would have (test). **22 runs, 74 units.** Order: `n1` (N_b01_g12, on which the throughput of the slowest recipe is measured), then scale 12 (N, S, K, L, increasing budgets), then scale 13. **Safeguard: 15 h of cumulative training** (`limite_h` of the plan). Chain detached from the terminal (double fork, `os.setsid()`, `caffeinate -i -s`, log, PID recorded). No tracked file is modified during training.

### 3.2 Predictions, by the frozen law F

Each hypothesis is brought back to D·η_peak² on the cosine of E at the same budget, where F is calibrated: log₁₀ Q = log₁₀(D·η_peak²) + log₁₀(B·Σηₜ² / (4,096·Σηₜ²(E))) for tokens per step × Σηₜ², without the factor B / 4,096 for Σηₜ² alone; N and S have the schedule and batch of E. Then x_f = F(log₁₀ Q + shift):

| Recipe | random-walk prediction | competitor fixed in advance | minimum separation of x_f(0.25) |
|---|---|---|---|
| N (d = 512) | step per coordinate: x_f = F(log₁₀ Q) | step per row: F(log₁₀ Q − log₁₀ 2) | 0.356 decade |
| S (σ_init × 2) | x_f = F(log₁₀ Q − 2·log₁₀ 2) | no σ_init: F(log₁₀ Q) | 0.769 decade |
| K (batch × 2) | tokens per step × Σηₜ² | Σηₜ² alone | 0.356 decade |
| L at 8× (batch ÷ 2) | tokens per step × Σηₜ² | Σηₜ² alone | 0.366 decade |

All predictions lie within the range of F (log₁₀ Q from 0.612 to 2.419; no extrapolation); those of N and S fall on its levels, those of K and L to within 2·10⁻³ decade (warm-up rounded to the step). Per run:

| Run | recipe | D (tokens) | steps | batch (micro-batches) | d | σ_init | log₁₀ Q: hypotheses | predicted x_f(0.25) | separation |
|---|---|---|---|---|---|---|---|---|---|
| N_b01_g12 | N | 4.1e+06 | 1000 | 16 × 256 (1) | 512 | 0.02 | step per coordinate (random walk) 1.214 / step per row 0.913 | -5.462 / -4.987 | 0.474 |
| N_b02_g12 | N | 8.19e+06 | 2000 | 16 × 256 (1) | 512 | 0.02 | step per coordinate (random walk) 1.515 / step per row 1.214 | -5.875 / -5.462 | 0.413 |
| N_b04_g12 | N | 1.64e+07 | 4000 | 16 × 256 (1) | 512 | 0.02 | step per coordinate (random walk) 1.816 / step per row 1.515 | -6.231 / -5.875 | 0.356 |
| S_b01_g12 | S | 4.1e+06 | 1000 | 16 × 256 (1) | 256 | 0.04 | random walk (Q / σ_init²) 0.612 / no dependence on σ_init 1.214 | -4.300 / -5.462 | 1.162 |
| S_b02_g12 | S | 8.19e+06 | 2000 | 16 × 256 (1) | 256 | 0.04 | random walk (Q / σ_init²) 0.913 / no dependence on σ_init 1.515 | -4.987 / -5.875 | 0.887 |
| S_b04_g12 | S | 1.64e+07 | 4000 | 16 × 256 (1) | 256 | 0.04 | random walk (Q / σ_init²) 1.214 / no dependence on σ_init 1.816 | -5.462 / -6.231 | 0.769 |
| K_b01_g12 | K | 4.1e+06 | 500 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 1.216 / Σηₜ² alone 0.915 | -5.463 / -4.989 | 0.474 |
| K_b02_g12 | K | 8.19e+06 | 1000 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 1.516 / Σηₜ² alone 1.215 | -5.875 / -5.463 | 0.413 |
| K_b04_g12 | K | 1.64e+07 | 2000 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 1.817 / Σηₜ² alone 1.516 | -6.232 / -5.875 | 0.356 |
| K_b08_g12 | K | 3.28e+07 | 4000 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 2.118 / Σηₜ² alone 1.817 | -6.603 / -6.231 | 0.372 |
| L_b08_g12 | L | 3.28e+07 | 16000 | 8 × 256 (1) | 256 | 0.02 | tokens per step × Σηₜ² 2.117 / Σηₜ² alone 2.418 | -6.603 / -6.969 | 0.366 |
| N_b01_g13 | N | 4.1e+06 | 1000 | 16 × 256 (1) | 512 | 0.02 | step per coordinate (random walk) 1.214 / step per row 0.913 | -5.462 / -4.987 | 0.474 |
| N_b02_g13 | N | 8.19e+06 | 2000 | 16 × 256 (1) | 512 | 0.02 | step per coordinate (random walk) 1.515 / step per row 1.214 | -5.875 / -5.462 | 0.413 |
| N_b04_g13 | N | 1.64e+07 | 4000 | 16 × 256 (1) | 512 | 0.02 | step per coordinate (random walk) 1.816 / step per row 1.515 | -6.231 / -5.875 | 0.356 |
| S_b01_g13 | S | 4.1e+06 | 1000 | 16 × 256 (1) | 256 | 0.04 | random walk (Q / σ_init²) 0.612 / no dependence on σ_init 1.214 | -4.300 / -5.462 | 1.162 |
| S_b02_g13 | S | 8.19e+06 | 2000 | 16 × 256 (1) | 256 | 0.04 | random walk (Q / σ_init²) 0.913 / no dependence on σ_init 1.515 | -4.987 / -5.875 | 0.887 |
| S_b04_g13 | S | 1.64e+07 | 4000 | 16 × 256 (1) | 256 | 0.04 | random walk (Q / σ_init²) 1.214 / no dependence on σ_init 1.816 | -5.462 / -6.231 | 0.769 |
| K_b01_g13 | K | 4.1e+06 | 500 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 1.216 / Σηₜ² alone 0.915 | -5.463 / -4.989 | 0.474 |
| K_b02_g13 | K | 8.19e+06 | 1000 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 1.516 / Σηₜ² alone 1.215 | -5.875 / -5.463 | 0.413 |
| K_b04_g13 | K | 1.64e+07 | 2000 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 1.817 / Σηₜ² alone 1.516 | -6.232 / -5.875 | 0.356 |
| K_b08_g13 | K | 3.28e+07 | 4000 | 32 × 256 (2) | 256 | 0.02 | tokens per step × Σηₜ² 2.118 / Σηₜ² alone 1.817 | -6.603 / -6.231 | 0.372 |
| L_b08_g13 | L | 3.28e+07 | 16000 | 8 × 256 (1) | 256 | 0.02 | tokens per step × Σηₜ² 2.117 / Σηₜ² alone 2.418 | -6.603 / -6.969 | 0.366 |

### 3.3 Rules of A1 and A2 (those of W, `preenregistrement-etape-4.md`, Section 7.2)

Deviation of a run: e = observed x_f − predicted x_f, at s* = 0.25; an undefined front has an infinite deviation. For each hypothesis of a recipe: median of |e| over its 6 models, 95 % CI by resampling the 6 seed groups (budget, scale), 10,000 draws, seed 20261130. A hypothesis is **retained** if the upper bound of its CI is ≤ **0.10 decade** and if the lower bound of the CI of the other is above that upper bound. **NOT SEPARATED** if both are below the threshold without a single one being retained; **NEITHER** if none is below the threshold. Shape checks at s* = 0.1 and 0.5, outside the decision.

Outcomes: N: **STEP PER COORDINATE RETAINED** (random-walk prediction), **STEP PER ROW RETAINED**, NOT SEPARATED, NEITHER; S: **RANDOM WALK (Q / σ_init²) RETAINED**, **NO DEPENDENCE ON σ_init RETAINED**, NOT SEPARATED, NEITHER.

### 3.4 Rule of A3: the exponent β

- **Runs** (24): L (B = 2,048 tokens per step; budgets 1×, 2×, 4× of step 5, seeds 10 and 11, and 8× of step 6, seeds 12 and 13), E (B = 4,096; budgets 1× to 8×, seeds 6 and 7, step 3) and K (B = 8,192; budgets 1× to 8×, seeds 12 and 13). List: `rapports/etape-6-a-tableaux.md`.
- **Measure**: for each run, log₁₀ Q̂ = F⁻¹(x_f(0.25)) (the law F read the other way, `etape4_commun.inverser`), and y = log₁₀ Q̂ − log₁₀ Σηₜ² (schedule of the run).
- **Estimator**: β̂ = common slope of y against log₁₀ B, with a constant specific to each budget (within-budget least squares: the comparison is made budget by budget, and the residual of the law specific to a budget cancels out). If Q = c·B^β·Σηₜ², y = log₁₀ c + β·log₁₀ B. Check: with the fronts predicted by each hypothesis, the estimator returns β = 1.000 (tokens per step × Σηₜ²) and β = 0.000 (Σηₜ² alone).
- **95 % CI**: resampling, with replacement, of the runs within each of the 12 cells (recipe, budget), 10,000 draws, seed 20261130.
- **Outcomes**: **TOKENS PER STEP × Σηₜ² RETAINED** if the CI of β is included in **[0.75; 1.25]** (it then excludes 0); **Σηₜ² ALONE RETAINED** if the CI is included in **[−0.25; 0.25]**; otherwise **NOT SEPARATED**. An undefined front (no inversion possible) makes the outcome NOT SEPARATED and is reported.
- **Reported, outside the decision**: β̂ budget by budget (least squares on the 6 runs of the budget); the rule of step 5 applied to K alone (8 models, groups (budget, scale), same thresholds and resampling) and to L at 8× alone; the gap of L at 8× to the tokens per step × Σηₜ² prediction and to the front of E at 8× without the law, to be compared with those of L at 1×, 2× and 4×; the factor on Q that brings K and L back onto the law, per budget (review of step 5, R1).

### 3.5 Estimators of D and health

- **D̂** on N, S, K and L at 8×: D̂ = 10^{F⁻¹(x_f)} / (η_peak²·c_h), c_h = Q_h / (D·η_peak²) of hypothesis h; survival if the median of |log₂(D̂/D)| is ≤ 0.5 doubling and the maximum < 2. Reported outside the decision.
- **Health** (criteria S1 to S4 of step 1, `scripts/sante_etape1.py`) on N, S and K, scales 12 and 13, after all runs. L at 8× has only one budget: S1 (loss below the unigram entropy), S4 (finite losses), and mean loss below that of L at 4× (step 5), standard deviation between seeds below that gap. A failed check stops the chain; the decision goes back to the author. An unhealthy recipe counts for no outcome.

## 4. Part B: ρ on a second public family

### 4.1 Candidates and conditions

Four conditions (instructions): untied input embeddings; decoupled weight decay applied to the whole embedding matrix; initialization checkpoint published; code of the learning-rate schedule available. Checked in the primary text (training configuration and code; sources and SHA-256 hashes in `litterature.md`, Section K):

| Candidate | Untied | Weight decay on the whole embedding matrix | Initialization published | Schedule code | Retained |
|---|---|---|---|---|---|
| OLMo 7B (February 2024), `allenai/OLMo-7B` | yes (`weight_tying: false`) | **undecidable**: the official configuration frozen on 5 February 2024 (commit `15af668`) does not set `decay_embeddings`, whose default value in this code is `false`; before 12 October 2023 (commit `236bcb1`), a recipe with `no_decay_norm_and_bias: false` decayed all parameters, embeddings included. The recipe actually applied is not established by the code. | yes (`step0-tokens0B`) | yes | no |
| **OLMo 7B April 2024 (OLMo 1.7), `allenai/OLMo-7B-0424-hf`** | **yes** (`weight_tying: false`; `tie_word_embeddings: false` in `config.json`) | **yes**: `decay_embeddings: true`, `weight_decay: 0.1`, torch AdamW (decoupled) | **yes** (`step0-tokens0B`) | **yes** (`olmo/optim.py`, revision `2130338`) | **yes** |
| Amber (LLM360), `IFM/Amber` | yes (LLaMA architecture) | not checked | **no**: first checkpoint `ckpt_000`, no initialization published | — | no |
| CrystalCoder (LLM360) | — | — | no revision listed under `IFM/CrystalCoder` | — | no |

### 4.2 Recipe of OLMo 7B April 2024, checked in the primary text

- **Configuration**: `allenai/OLMo`, `configs/official/OLMo-1.7-7B.yaml`, commit `21303384748479f86a598b10f379ea6de8e73853` (17 April 2024, addition of the configuration; renamed `OLMo-7B-0424.yaml` on 31 July 2024): `weight_tying: false`, `vocab_size: 50280`, `embedding_size: 50304`, `init_fn: mitchell`, `optimizer: adamw`, `learning_rate: 3.0e-4`, `weight_decay: 0.1`, `decay_norm_and_bias: true`, `decay_embeddings: true`, `betas: [0.9, 0.95]`, `scheduler: cosine_with_warmup`, `units: tokens`, `t_warmup: 10485760000`, `t_max: 3e12`, `alpha_f: 0.1`, `max_sequence_length: 4096`, `precision: amp_bf16`, `fsdp.precision: mixed`. The batch is written there as `global_train_batch_size: 512`; it is corrected to 1,024 on 16 August 2024 (commit `809d2f1`, "Change OLMo April/July global batch size to 1024"), which the model card ("~4M" tokens per step) and the revision names (step 477,000 = 2,000 G tokens) confirm: **B = 4194304 tokens per step**.
- **Code**, same revision:
  - `olmo/optim.py`, `get_param_groups`: an `nn.Embedding` matrix goes into the group with weight decay when `decay_embeddings` is true; `AdamW` is `torch.optim.AdamW` (decoupled weight decay: w ← w·(1 − ηₜλ), then Adam's step, zero for a row with zero gradient).
  - `CosWithWarmup.get_lr` and `Scheduler._linear_warmup` (transcribed in `scripts/etape6_commun.py`, `lr_0424`): linear warm-up from 0.1·η to η over t_warmup tokens (`warmup_min_lr` absent from the recipe, hence `initial_lr * 0.10`; the form was the same before the `warmup_min_lr` option, added on 12 April 2024, commit `d2afcaa`), then η_min + (η − η_min)·(1 + cos(π·(t − t_w)/(t_max − t_w)))/2, η_min = 0.1·η.
  - `olmo/train.py`, `fit`: `global_train_tokens_seen` is incremented before `train_step`, so step k is taken at rate lr(k·B).
  - `olmo/initialization.py`, `init_weights` ("mitchell"): normal truncated at ±3σ, σ = 1/√d; hence ‖w₀‖ ≈ √d·σ·√0.9733 = 0.9866.
  - `olmo/config.py`, `fsdp_precision`: in "mixed" precision, FSDP computes in bf16 on float32 master weights; the optimizer updates the float32 weights.
- **Model card** (`README.md` of `allenai/OLMo-7B-0424-hf`): first phase in cosine, warm-up of 2,500 steps, peak 3·10⁻⁴, decay planned toward 3·10⁻⁵ at 3T tokens, cut after 2T tokens; second phase of 50 G tokens at a rate decreasing linearly to 0. **Only checkpoints of the first phase are read** (steps ≤ 400,000, i.e. 1.68T tokens), where the schedule is that of the code.
- `config.json` (revision `step0-tokens0B`): tied embeddings (`tie_word_embeddings`): no, `vocab_size: 50304`, `hidden_size: 4096`, `torch_dtype: float32`. Tokenizer (`tokenizer.json`, same revision): 50280 tokens, hence **24 padding rows** (50,280 to 50,303), which cannot be seen.
- **Consequence expected from this code**: a never-seen row keeps its direction and decays as Π(1 − ηₜλ), i.e. exp(−ρ), ρ = λ·Σₖ lr(k·B), λ = 0.1.

### 4.3 Measures

- **Checkpoints**: `step0-tokens0B` and 10 revisions of the first phase, from step 1,000 to step 400,000, factor 2 (plus 400,000); only the tensor `model.embed_tokens.weight` (50304 × 4096, float32) is read, by partial requests (9.07 GB in all, one tensor at a time in memory; only per-row statistics are kept, in `data/` then `poids_publics/olmo7b-0424/`).
- **Published ρ**, on the schedule as coded, and on two usual transcriptions as a control (review of step 5, R2): **usual a**, the description of the model card (warm-up from 0, same cosine); **usual b**, warm-up from 0 and cosine on the progress t / t_max. Maximum relative gap of the transcriptions to the code on these checkpoints: a 0.285, b 0.285 (mostly at the first checkpoints, where the warm-up matters).

| Step | Revision | commit | tokens | η of the last step | published ρ (code) | usual a | usual b | −ln Π(1 − ηₖλ) | simulated 1 − cos (float32 rounding) |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | `step1000-tokens4B` | `a2a514275c` | 4.19e+09 | 1.380e-04 | 0.0084 | 0.0060 | 0.0060 | 0.0084 | 2.37e-12 |
| 2000 | `step2000-tokens8B` | `97f15c45f9` | 8.39e+09 | 2.460e-04 | 0.0276 | 0.0240 | 0.0240 | 0.0276 | 3.29e-12 |
| 4000 | `step4000-tokens16B` | `1031240123` | 1.68e+10 | 3.000e-04 | 0.0863 | 0.0825 | 0.0825 | 0.0863 | 3.99e-12 |
| 8000 | `step8000-tokens33B` | `cf87d38521` | 3.36e+10 | 3.000e-04 | 0.2063 | 0.2025 | 0.2025 | 0.2063 | 4.20e-12 |
| 16000 | `step16000-tokens67B` | `273ab87ce8` | 6.71e+10 | 2.998e-04 | 0.4462 | 0.4424 | 0.4423 | 0.4462 | 4.07e-12 |
| 32000 | `step32000-tokens134B` | `d90463228a` | 1.34e+11 | 2.989e-04 | 0.9251 | 0.9214 | 0.9211 | 0.9252 | 4.34e-12 |
| 64000 | `step64000-tokens268B` | `5179975efc` | 2.68e+11 | 2.951e-04 | 1.8761 | 1.8724 | 1.8712 | 1.8762 | 6.09e-12 |
| 128000 | `step128000-tokens536B` | `db864c64e1` | 5.37e+11 | 2.799e-04 | 3.7212 | 3.7174 | 3.7129 | 3.7212 | 1.26e-11 |
| 256000 | `step256000-tokens1073B` | `36167ef153` | 1.07e+12 | 2.241e-04 | 6.9773 | 6.9736 | 6.9589 | 6.9774 | 5.83e-11 |
| 400000 | `step400000-tokens1677B` | `17c202a2bf` | 1.68e+12 | 1.407e-04 | 9.6127 | 9.6089 | 9.5830 | 9.6128 | 3.07e-10 |

- **Never-seen rows, detected on the weights**: 1 − cos(w_t, w_0) ≤ **δ = 3.07e-08**, w_0 the same row at `step0`. The stored format is float32, without export rounding: δ is 100 times the largest 1 − cos produced by the float32 rounding of the decay itself (w ← w·float32(1 − ηₖλ) at each step), simulated on 64 rows initialized as `mitchell`, on the coded schedule, up to step 400,000 (3.07e-10 at worst). A row seen once at the start of training departs from its direction by about ηₜ/σ_init per coordinate, far beyond δ.
- **Control**: the 24 padding rows must all be detected at every checkpoint.
- **Exact version**: ρ̂(t) = −ln median(‖w_t‖ / ‖w_0‖) over the detected rows; relative error |ρ̂(t) / ρ_pub(t) − 1|, ρ_pub on the coded schedule; alongside, the errors against the two usual transcriptions and against −ln Π(1 − ηₖλ).
- **Weights-only version**, without `step0`: ρ̂ = ln(σ_init·√d·√0.9733 / n̂₀), n̂₀ = `plancher_poids` of the raw norms of all rows (`src/odometre/stats.py`), with its validity condition (more than 0.5 % of the vocabulary never seen, 252 rows) and the number of rows detected.
- **Shape of the decay**: slope of ρ̂ against ρ_pub through the origin, gap per checkpoint.

### 4.4 Outcomes of B

- **"THE FLOOR OF OLMo 0424 KEEPS ρ"**: maximum relative error of ρ̂, over the 10 checkpoints, ≤ **0.155** (the bound of step 3, `rapports/etape-3-a-valeurs.json`), against the coded schedule.
- **"OLMo 0424 DOES NOT DECAY ITS NEVER-SEEN ROWS"**: |ρ̂| ≤ 0.01 at the last checkpoint (for instance master weights that would not be in float32: 1 − 3·10⁻⁵ rounds to 1 in bf16).
- **OTHER SHAPE**: any other case, reported as is, with the slope and the gap per checkpoint.
- The weights-only version is judged with the same bound and reported separately ("holds" or "does not hold"); it does not set the outcome.

## 5. Broken measurement chain

No result is interpreted before correction if:

**Part A** (criteria of step 5, applied to N, S, K and L at 8×, plus two more):
1. a row with an input count of zero differs from its rebuilt initialization bit for bit (same seed, same recipe), or the norms of the rebuilt initialization differ from `normes_init.npy`;
2. the sum of the input counts differs from steps × batch × context (batch of 16 for N and S, 32 for K, 8 for L);
3. the logged ρ departs from λ·Σηₜ of the plan by more than 10⁻⁹ in relative terms, or `taux.npy` differs bit for bit from the exact schedule;
4. η_peak, λ, `wd_emb`, `lie`, `d`, `sigma_init`, `lot`, `micro_lots` and `pas_unite` in `config.json` are not those of the plan;
5. the training code of the run's commit (`CHEMINS_ENTRAINEMENT` of `scripts/enregistrer_tests.py`, which gains the three recipes of step 6) differs from its hash at the commit that introduces this document, or no successful pass of the test suite is recorded for these hashes;
6. the run has no launch record;
7. **accumulation** (K): `resultat.json` does not carry `micro_lots: 2`, or the exposure counts recomputed from the order of the windows (batch of 32, same seed) differ bit for bit from `expositions.npz`, or the recorded test pass does not contain the tests of `tests/test_etape6.py` (accumulated gradient equal to that of the whole batch, same AdamW step, exact counts, existing recipes bit-identical to the code of `634cb64`);
8. **imported code**: the commit written by the run in `config.json` and `resultat.json` differs from that of `lancement.json` (the imported `odometre` module must be that of the run's repository; the Python environment is that of the main repository, E54).

**Part B**, for every file read (`poids_publics/olmo7b-0424/manifeste.json`):
1. revision resolved to a commit, equal to that of the frozen file; file name, LFS hash of the file and SHA-256 hash of the bytes read recorded; the header gives for the tensor a size equal to the product of its shape by the size of the type;
2. shape (50304, 4096), type float32;
3. all padding rows detected (1 − cos ≤ δ) at every checkpoint;
4. `step0`: raw norms with median 0.9866 to within 2 %, and no value outside ±3σ (truncated normal): otherwise the published initialization is not that of the recipe.

## 6. Intervals

Part A: unbounded errors; medians, 95 % CIs by resampling, 10,000 draws, seed 20261130 (seed groups for N, S, K and L; cells (recipe, budget) for β). Part B: a single model, no interval; errors are reported checkpoint by checkpoint.

## 7. Outcomes and consequences, fixed in advance

| Part | Outcome | Thesis (P2, front branch; C3) | Map | Article |
|---|---|---|---|---|
| A1 and A2 | both random-walk predictions retained | the front is a predicted law: e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², independent of d | the front line becomes "Q / σ_init², independent of d" | Section 2 presents the prediction; Section 5 tests it |
| A1 or A2 | at least one random-walk prediction not retained | the law remains empirical; what breaks it is stated | the front line keeps "empirical law", with the measured dependence | Section 5 says that the law is empirical and what broke it |
| A3 | TOKENS PER STEP × Σηₜ² RETAINED | the batch factor is established, from 2,048 to 8,192 tokens per step | the batch caveat is lifted over this range | D can be read with schedule and batch known; moving to the large batches of public models remains an extrapolation, stated as such |
| A3 | Σηₜ² ALONE RETAINED | the front reads weighted steps, not tokens | the line names "Σηₜ²"; D requires the batch | the front reads steps; D = steps × batch |
| A3 | NOT SEPARATED | the factor remains open | the batch caveat is kept, with β̂ and its CI | the front does not transfer to the batch sizes of public models |
| B | keeps ρ | floor branch: holds on two families and two code bases (gpt-neox, OLMo) | line "ρ on a public model": Pythia and OLMo 0424 | ρ validated on two families |
| B | does not decay | the floor depends on the implementation (precision of master weights, code) | line "OLMo 0424: no floor" | scope result |
| B | other shape | reported as is | line with the measured shape | same |
| B | no candidate (not applicable here) | — | — | scope result |

A broken chain suspends the outcome of the part concerned.

## 8. What step 6 does not correct

- Part A: a single additional width (d = 512) and a single additional initialization scale, applied to the whole network; three batch sizes, all small compared with those of public models (2 to 4 M tokens); one η_peak, the cosine; two seeds per point.
- Part B: a second family; published λ and schedule assumed exact, including the batch of 1,024 sequences (corrected in the configuration afterwards); steps possibly redone after a restart are not known; first phase only.
- None of the parts compares with the loss.
