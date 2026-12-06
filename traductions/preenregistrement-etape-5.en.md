<!--
English translation of `preenregistrement-etape-5.md`. The original is in French and prevails in case of doubt.
Original committed in 7c5a597 on 22 November 2026 (22:05 UTC), with `configs/etape5_fige.json`; it has not been modified
since. Translated on 6 December 2026.
Names used in the article: E = base, L = batch/2, "palier puis chute" = WSD. "Doublement" = doubling (error unit
|log2(D̂/D)|), "décade" = decade of log10 frequency, "IC" = confidence interval.
-->

# Pre-registration of step 5

Written on 2026-11-22, **before any training of step 5 and before opening any public weight**. Earlier pre-registrations are not modified. Any later deviation goes into `deviations.md`, dated, with its reason. This document is produced by `uv run python scripts/figer_etape5.py` from `preenregistrement-etape-5.gabarit.md`; every number in it is injected. It is a frozen file, like `configs/etape5_fige.json` (predictions, thresholds, checkpoints, frequency domain): the script reads them back and stops if they differ. Full tables: `rapports/etape-5-a-tableaux.md`. The plan of part A is in `configs/plan_etape5.yaml` (`scripts/generer_plan_etape5.py`).

Read before this document: the configuration files and the training code of the time for Pythia and OLMo 2, the tokenizer of each, the list of files and revisions on Hugging Face, and a sample of OLMo-mix-1124 of which only the token counts are kept. **No public weight tensor has been read**, nor any header of a weight file. `scripts/extraire_poids_publics.py` refuses to run as long as this document is not committed.

## 1. Questions

- **A.** Does the maturation front follow the number of tokens per step × Σηₜ², or Σηₜ² alone?
- **B.** Does the floor of Pythia's never-seen rows keep ρ = λ·Σηₜ?
- **C.** Does the front of OLMo 2 1B move from one checkpoint to the next as the law of step 4 predicts?

## 2. What is known before this document

- **Step 4** (`rapports/etape-4.md`): the law of the front, frozen on E and F (`configs/front_etape4.json`), predicts H to within 0.033 decade in median; under plateau then decay (W), the front follows tokens per step × Σηₜ² (D·⟨η²⟩), median deviation 0.013 decade. The batch is the same everywhere (16 × 256): tokens per step × Σηₜ² and Σηₜ² alone are not separated.
- **Review of step 4** (`verifications/revue-etape-4.md`): the law holds at the level of the noise between seeds (R1; gap between seeds of H at equal budget: 0.049 decade in median, 0.125 at most). For a public model, the two readings differ by a factor equal to the ratio of batch sizes (R3). The scale of Adam's step can change outside this setting (R4): on a public model, only the displacements of the front from one checkpoint to the next are therefore tested.
- **Literature** (`litterature.md`, Section I, 22 November 2026): no article found estimates D or ρ of a public model from the floor or from the front. Liu et al. (arXiv 2611.04449) only check that the floor of OLMoE-1B-7B is consistent with the Σηₜλ ≈ 26–27 of the published recipe.
- **Recipes checked in the primary text** (sources and hashes in Sections 4.1 and 5.1): Pythia, decoupled AdamW (apex FusedAdam, `adam_w_mode=True` by default), λ = 0.1 on the whole embedding matrix, gpt-neox cosine down to 0.1·η; OLMo 2 1B, `decay_embeddings: false`.

## 3. Part A: batch contrast

**Recipe L.** That of E (`configs/etape3_sans_wd_emb.yaml`: cosine, η_peak = 2·10⁻³, no weight decay on the embeddings) with a batch of **8 × 256** instead of 16 × 256 and 2,000 steps per unit instead of 1,000 (`configs/etape5_lot8.yaml`; only differences: `budget.lot` and `budget.pas_unite`, test `tests/test_etape5.py`). Same tokens at equal budget, twice as many steps. Warm-up: 5 % of the steps. λ of the other parameters: that of E divided by two; the resulting ρ is that of E to within 10⁻³ (plan). The training code (`src/odometre`) is not modified: the batch and the steps per unit were already recipe parameters.

**Runs.** Budgets 1×, 2×, 4×; seeds 10000 + budget and 11000 + budget (scales 10 and 11), never used (checked by `scripts/generer_plan_etape5.py` against all plans and all runs of `runs/` and `calibrage/`). 6 runs, 14 units. Order: `l1` (L_b01_g10, on which throughput is measured), then `l` (scale 10 then 11, increasing budgets). **Safeguard: 6 h of cumulative training** (`limite_h` of the plan). Chain detached from the terminal (double fork, `os.setsid()`, `caffeinate -i -s`, log, PID recorded). No tracked file is modified during training.

**Two hypotheses**, each brought back to D·η_peak² on the cosine of E at the same budget (this is where the law is calibrated):
- **tokens per step × Σηₜ²**: Q_L = D·η_peak²·(8 · Σηₜ²(L)) / (16 · Σηₜ²(E)). Σηₜ² doubles with the number of steps: Q is unchanged and L at budget b has the front of E at budget b;
- **Σηₜ² alone**: Q_L = D·η_peak²·Σηₜ²(L) / Σηₜ²(E). Q doubles and the front shifts by at least the minimum slope of the law × log₁₀ 2.

Predictions of x_f(0.25), by the frozen law (`scripts/etape4_commun.py`, `predire`):

| Run | D (tokens) | steps | batch | Σηₜ²(L) / Σηₜ²(E) | log₁₀ Q: tokens per step × Σηₜ² / Σηₜ² | predicted x_f(0.25): tokens per step × Σηₜ² | Σηₜ² |
|---|---|---|---|---|---|---|---|
| L_b01_g10 | 4.1e+06 | 2000 | 8 × 256 | 1.9973 | 1.214 / 1.515 | -5.461 | -5.874 |
| L_b02_g10 | 8.19e+06 | 4000 | 8 × 256 | 1.9987 | 1.515 / 1.816 | -5.874 | -6.231 |
| L_b04_g10 | 1.64e+07 | 8000 | 8 × 256 | 1.9993 | 1.816 / 2.117 | -6.231 | -6.603 |
| L_b01_g11 | 4.1e+06 | 2000 | 8 × 256 | 1.9973 | 1.214 / 1.515 | -5.461 | -5.874 |
| L_b02_g11 | 8.19e+06 | 4000 | 8 × 256 | 1.9987 | 1.515 / 1.816 | -5.874 | -6.231 |
| L_b04_g11 | 1.64e+07 | 8000 | 8 × 256 | 1.9993 | 1.816 / 2.117 | -6.231 | -6.603 |

Minimum separation of the two predictions: 0.356 decade.

**Rules (those of W, `preenregistrement-etape-4.md`, Section 7.2).** Deviation of a run: e = observed x_f − predicted x_f, at s* = 0.25; an undefined front has an infinite deviation. For each hypothesis: median of |e| over the 6 models, 95 % CI by resampling the 6 seed groups (budget, scale), 10,000 draws, seed 20261122. A hypothesis is **retained** if the upper bound of its CI is ≤ **0.10 decade** and if the lower bound of the CI of the other is above that upper bound (disjoint intervals). **NOT SEPARATED** if both are below the threshold without a single one being retained; **NEITHER** if none is below the threshold. Shape checks at s* = 0.1 and 0.5, outside the decision.

**Estimators of D on L** (same survival criterion: median of |log₂(D̂/D)| ≤ 0.5 and maximum < 2): D̂ = 10^{g⁻¹(x_f)} / (η_peak² · c_h), c_h the factor of hypothesis h above. Reported outside the decision.

**Health** (criteria S1 to S4 of step 1, `scripts/sante_etape1.py`, on the budgets of L) after the 6 runs. A failed check stops the chain; the decision goes back to the author. An unhealthy recipe counts for no outcome.

**Consequence for C.** The retained quantity sets the variable Q of part C. If none is retained, part C uses tokens per step × Σηₜ² (Adam argument of the review of step 4, R3) and says so. On a trajectory at fixed batch, the two quantities differ by a constant, which the free shift c absorbs: **the relative test of C does not depend on the outcome of A**, only the reading of c does.

## 4. Part B: Pythia, floor and ρ

### 4.1 Recipe, checked in the primary text

- **Configurations**: repository `EleutherAI/pythia`, revision `a19eecb807ec2c79a39ebf18108816e6ffffc1d5`, `models/70M/pythia-70m.yml`, `models/160M/pythia-160m.yml`, `models/410M/pythia-410m.yml`: `"optimizer": {"type": "Adam", "params": {"lr": …, "betas": [0.9, 0.95], "eps": 1.0e-8}}`, `"weight-decay": 0.1`, `"lr-decay-style": "cosine"`, `"warmup": 0.01`, `"train-iters": 143000`, `"lr-decay-iters": 143000`, `"min_lr"` = lr / 10, `"init_method": "small_init"`, `"no-weight-tying": true`, fp16. Batch: 1,024 sequences of 2,048 tokens (repository README: 2,097,152 tokens per step).
- **Code**: gpt-neox, revision `72c80715c366cc4ad623050d6bcb984fe6638814` (27 February 2023, the last before v2.0 of 9 March 2023; the current models are the retrained version announced on 3 April 2023; the exact revision used for training is not published).
  - `megatron/training.py`, `get_optimizer`: the "Adam" type builds `apex.optimizers.FusedAdam` (failing that, DeepSpeed's) with `weight_decay=neox_args.weight_decay`. apex, `apex/optimizers/fused_adam.py` (revision `ad68a2f`, 31 January 2023): `adam_w_mode=True` by default, hence **decoupled weight decay**.
  - `megatron/model/utils.py`, `get_params_for_weight_decay_optimization`: only LayerNorm parameters and biases are excluded; **the embedding matrix is in the group with weight decay**. FusedAdam processes every parameter whose gradient exists, all its rows included.
  - `megatron/learning_rates.py`, `AnnealingLR.get_lr` (transcribed in `scripts/etape5_commun.py`, `lr_pythia`): linear warm-up over 1,430 steps, then lr = η/2·(cos(π·(n − 1430)/143000) + 1) (the cosine phase divides by 143,000, not by 141,570), floor min_lr. Step k is taken at rate lr(k − 1).
  - `megatron/model/init_functions.py`, `small_init_init_method`: σ = √(2 / (5d)), hence ‖w₀‖ ≈ σ·√d = √0.4 = 0.632 for all sizes.
  - Skipped steps: in fp16, a step whose gradient overflows applies neither the update nor weight decay, and DeepSpeed (v0.8.0, `engine.py`, `_take_model_step`) then does not advance the rate. Their number is not published; it only changes the count of steps, of the order of 10⁻³ in relative terms if the loss scale recovers every 1,000 steps (`loss_scale_window`). Declared source of error, not corrected.
- **Consequence expected from this code**: a never-seen row keeps its direction and decays as Π(1 − ηₜλ), i.e. exp(−ρ). This is the hypothesis that the measurement tests; Magikarp (arXiv 2405.05417) states the opposite (`litterature.md`, C3).

### 4.2 Measures

- **Models and checkpoints**: `pythia-70m`, `pythia-160m`, `pythia-410m` (η_max = 10⁻³, 6·10⁻⁴, 3·10⁻⁴), revisions `step0`, `step1000`, `step2000`, `step4000`, `step8000`, `step16000`, `step32000`, `step64000`, `step143000`. Only the tensor `gpt_neox.embed_in.weight` is read (50,304 stored rows).
- **Published ρ**: ρ_pub(t) = λ · Σ_{k=1..t} lr(k − 1), λ = 0.1:

| Model | η_max / min_lr | published ρ: 1k / 2k / 4k / 8k / 16k / 32k / 64k / 143k |
|---|---|---|
| pythia-70m | 1e-03 / 1e-04 | 0.035 / 0.128 / 0.328 / 0.727 / 1.516 / 3.016 / 5.432 / 7.401 |
| pythia-160m | 6e-04 / 6e-05 | 0.021 / 0.077 / 0.197 / 0.436 / 0.910 / 1.810 / 3.259 / 4.441 |
| pythia-410m | 3e-04 / 3e-05 | 0.010 / 0.039 / 0.099 / 0.218 / 0.455 / 0.905 / 1.630 / 2.220 |

- **Never-seen rows, detected on the weights**: 1 − cos(w_t, w_0) ≤ **δ = 7.07e-05**, w_0 the same row at `step0`. δ is 100 times the largest 1 − cos due to float16 rounding alone (Pythia's export format; the safetensors files store these values in float32), simulated on 20,000 rows per model and per checkpoint, initial row and row decayed by exp(−ρ_pub) rounded separately (7.07e-07 at worst). A row seen once when ηₜ is almost zero can pass this threshold: it then decays like a never-seen row, which does not bias ρ̂.
- **Control**: the 27 padding rows, beyond the size of the tokenizer (5.03e+04 tokens, `tokenizer.json` of `EleutherAI/pythia-160m`, commit `50f5173d932e8e61f858120bcb800b97af589f46`), cannot be seen: they must all be detected at every checkpoint.
- **Exact version**: ρ̂(t) = −ln median(‖w_t‖ / ‖w_0‖) over the detected rows. Relative error |ρ̂(t) / ρ_pub(t) − 1|.
- **Weights-only version**, without `step0`: estimator of step 3, ρ̂ = ln(σ_init·√d / n̂₀) with the published σ_init·√d = √0.4 and n̂₀ = `plancher_poids` of the raw norms of all rows (`src/odometre/stats.py`). Its validity condition (more than 0.5 % of the vocabulary never seen, i.e. 252 rows) is reported with the number of rows detected.
- **Shape of the decay**: ρ̂(t) against ρ_pub(t) over the 8 checkpoints; slope of the line through the origin and relative gap at each checkpoint. Exponential in Σηₛ (decoupled decay): slope 1. A coupled weight decay (L2 inside Adam) would shrink a row without gradient by about ηₜ per coordinate and per step, hence cancel it within a few tens of steps.

### 4.3 Outcomes (per model, then for Pythia)

- **"Pythia's floor keeps ρ"**: relative error of ρ̂ at the last checkpoint ≤ **0.155** (the bound of step 3, `rapports/etape-3-a-valeurs.json`), on each of the three models.
- **"Pythia does not decay its never-seen rows"**: |ρ̂(143000)| ≤ 0.01 (norm within 1 % of that of `step0`) on each of the three models. The floor then depends on the implementation of weight decay.
- **Other shape**: any other case, reported as is, with the slope and the gap per checkpoint.
- The weights-only version is judged with the same bound and reported separately ("holds" or "does not hold"); it does not set the outcome.

## 5. Part C: OLMo 2 1B, front

### 5.1 Recipe, checked in the primary text

- **Training configuration**: repository `allenai/OLMo`, `configs/official-0425/OLMo2-1B-stage1.yaml`, revision `600a8d096b8b77a3fdf126c8ad0f7c8e56b3ea91`: `learning_rate: 4.0e-4`, `weight_decay: 0.1`, `decay_embeddings: false`, `eps: 1e-8`, `betas: [0.9, 0.95]`, `scheduler: cosine_with_warmup`, `units: tokens`, `t_warmup: 8388608000`, `t_max: 5e12`, `alpha_f: 0.1`, `warmup_min_lr: 0.0`, `global_train_batch_size: 512`, `max_sequence_length: 4096`, `init_fn: normal`, `init_std: 0.02`, `init_cutoff_factor: 3`, `weight_tying: false`, `vocab_size: 100278`, `embedding_size: 100352`.
- **Code**, same revision: `olmo/optim.py`, `CosWithWarmup.get_lr` (transcribed in `lr_olmo`): linear warm-up from 0 to η over 8.39·10⁹ tokens (4,000 steps), then η_min + (η − η_min)·(1 + cos(π·(tokens − t_warmup)/(t_max − t_warmup)))/2; `build_param_groups`: an `nn.Embedding` matrix goes into the group without weight decay when `decay_embeddings` is false; `olmo/train.py`: the token counter is incremented before the step, so step k is taken at rate lr(k·B), B = 2,097,152 tokens.
- **Model card** of `allenai/OLMo-2-0425-1B-early-training`: checkpoints every 1,000 steps, regenerated after the original training from its `step0`, not identical to it. **Not checked**: that the regeneration used exactly this configuration (the card says "same architecture and starting checkpoint"). `config.json`: `tie_word_embeddings: false`, `vocab_size: 100352`, float32.
- **Paper** (arXiv 2501.00656v3, §3.4.2, `litterature.md`, L10): "we simply turn off weight decay for embeddings".
- Over the first 36,000 steps, the cosine has barely started (η ≥ 0.9996·η_max after the warm-up): Q(t) grows as t³ during the warm-up, then almost linearly.

### 5.2 Variable, checkpoints, absolute prediction (informative)

Q(t) = κ · B · Σ_{k≤t} η_k², κ = 2.6811 (brings Q back to D·η² on the cosine of step 3); or Σηₜ² alone (B replaced by 4,096) if part A retains it. D(t) = t·B. Checkpoints: `step0` (initialization, never-seen rows) and 9 checkpoints spread in log of the number of steps, denser during the warm-up, where Q grows fastest:

| Step | Revision | tokens | η of the last step | log₁₀ Q (tokens per step × Σηₜ²) | log₁₀ D | predicted x_f if c = 0 | in the domain |
|---|---|---|---|---|---|---|---|
| 1000 | `stage1-step1000-tokens3B` | 2.1e+09 | 1.00e-04 | 1.273 | 9.322 | -5.54 | yes |
| 2000 | `stage1-step2000-tokens5B` | 4.19e+09 | 2.00e-04 | 2.176 | 9.623 | -6.67 | yes |
| 3000 | `stage1-step3000-tokens7B` | 6.29e+09 | 3.00e-04 | 2.704 | 9.799 | -7.32 | no |
| 4000 | `stage1-step4000-tokens9B` | 8.39e+09 | 4.00e-04 | 3.079 | 9.924 | -7.77 | no |
| 6000 | `stage1-step6000-tokens13B` | 1.26e+10 | 4.00e-04 | 3.477 | 10.100 | -8.25 | no |
| 9000 | `stage1-step9000-tokens19B` | 1.89e+10 | 4.00e-04 | 3.756 | 10.276 | -8.59 | no |
| 14000 | `stage1-step14000-tokens30B` | 2.94e+10 | 4.00e-04 | 4.008 | 10.468 | -8.90 | no |
| 22000 | `stage1-step22000-tokens47B` | 4.61e+10 | 4.00e-04 | 4.240 | 10.664 | -9.18 | no |
| 36000 | `stage1-step36000-tokens76B` | 7.55e+10 | 4.00e-04 | 4.477 | 10.878 | -9.47 | no |

"Predicted x_f if c = 0" applies the absolute law of step 4; it is not a decisive prediction (R4). With c = 0, only the first checkpoints would fall in the domain: the range of steps covers 3.2 decades of Q so that, whatever c, as many checkpoints as possible fall in it.

### 5.3 Frequencies: sample and domain, fixed before the weights

- **Sample**: `scripts/frequences_olmo.py`, dataset `allenai/olmo-mix-1124` revision `99ee6aa`, 2.8e+09 bytes transferred, 1.558e+09 tokens (dclm 1162 M; arxiv 36 M; pes2o 47 M; starcoder 160 M; algebraic-stack 71 M; open-web-math 53 M; wiki 29 M). Whole DCLM files drawn from random subfolders, prefixes of the files of the other sources; counts reweighted by the share of each source in the mixture (dataset card). OLMo 2 tokenizer (`tokenizer.json`, revision `stage1-step0-tokens0B`), one end token per document. Halves A and B: even and odd documents of each file.
- **Reliability**: per bin of 0.25 decade of f, median of |log₁₀(f_A / f_B)| over the tokens of the bin (infinite if a token is missing from one half). Reliable bin: at least 30 tokens and gap ≤ **0.10 decade**. **Domain**: the longest contiguous run of reliable bins, from the most frequent toward the rare ones (`etape5_commun.domaine`): log₁₀ f from **-7.00 to -2.75** (bin centres -6.875 to -2.875). Table per bin: `rapports/etape-5-a-tableaux.md`; figure: `rapports/figures/etape-5-domaine.png`.

### 5.4 Measures

- Only the tensor `model.embed_tokens.weight` (100,352 × 2,048, float32) is read. Centred rows (w − mean(w)·1), as in step 3.
- **Never-seen rows** at step t: rows bit-identical to their value at `step0` (without weight decay and without gradient, AdamW does not change them). **n̂₀(t)** = median of their centred norms. **Control**: the 74 padding rows (100,278 to 100,351) must be bit-identical to `step0` at every checkpoint.
- **Front** x_f(t) at thresholds 0.1, 0.25 and 0.5: definitions of step 3 (s = ln(n/n̂₀), bins of 0.25 decade of f, at least 30 tokens, first upward crossing from the rarest bin), **on the bins of the domain only** (`etape5_commun.front_domaine`). Decision at s* = 0.25.

### 5.5 Relative test, decisive

- **Calibration**: c is estimated on a single checkpoint, designated by the rule: the earliest (in order of steps) whose front x_f(0.25) is defined. c = g⁻¹(x_f(t_cal)) − log₁₀ Q(t_cal), g the frozen law at s* = 0.25.
- **Prediction**: x̂_f(t) = g(log₁₀ Q(t) + c) for every other checkpoint. A checkpoint enters the decision if x̂_f(t) is in the domain (between the centres of its extreme bins); an undefined observed front has an infinite deviation there. The others are reported.
- **Domain too narrow**: if fewer than **4** checkpoints enter the decision, part C stops on that finding (scope of the method).
- **The law holds** if the median absolute deviation is ≤ **0.10 decade** and the maximum ≤ **0.25 decade** (twice the largest gap between seeds of H at equal budget, 0.125; review of step 4, R1).
- **Competitor fixed in advance**, slope 1 in log D (f·D): x̂_f(t) = x_f(t_cal) − (log₁₀ D(t) − log₁₀ D(t_cal)), same calibration, same checkpoints, same criterion. It must be **rejected** (criterion not met).
- **Inversion**: with the schedule known and c known, log₁₀ Q̂ = g⁻¹(x_f(t)) − c, then t̂ such that log₁₀ Q(t̂) = log₁₀ Q̂ (Q extended beyond 36,000 steps at constant η), D̂ = t̂·B. **Survives** if the median of |log₂(D̂/D)| is ≤ 0.5 doubling and the maximum < 2, on the checkpoints of the decision.
- **Outcomes of C**: **THE LAW HOLDS AND THE COMPETITOR IS REJECTED**; **NOT SEPARATED** (both hold); **THE LAW DOES NOT HOLD** (the law fails; the competitor is reported); **DOMAIN TOO NARROW**; **MISSING CONDITION** (padding rows modified, hence weight decay or gradient on rows that cannot be seen).
- **Reported, outside the decision**: the value of c, i.e. the gap of the absolute law on a model of 1.2 B parameters (possible reading: R4, gradient of one occurrence near ε); the checks at s* = 0.1 and 0.5; the front computed with the frequencies of each half; n̂₀ compared with the median of the centred norms of all rows at `step0`.

## 6. Broken measurement chain

No result is interpreted before correction if:

**Part A** (criteria of step 4, Section 6, applied to L): a row with an input count of zero differs from its initialization bit for bit, or the norms of the rebuilt initialization differ from `normes_init.npy`; the sum of the input counts differs from steps × batch × context, with batch = 8; the logged ρ departs from λ·Σηₜ of the plan by more than 10⁻⁹ in relative terms, or `taux.npy` differs bit for bit from the exact schedule (2,000·b steps, warm-up of 5 %); η_peak, λ, `wd_emb`, `lie`, `lot` and `pas_unite` in `config.json` are not those of the plan; the training code of the run's commit (`CHEMINS_ENTRAINEMENT` of `scripts/enregistrer_tests.py`, which gains `configs/etape5_lot8.yaml`) differs from its hash at the commit that introduces this document, or no successful pass of the test suite is recorded for these hashes; the run has no launch record.

**Parts B and C** (public weights), for every file read (`poids_publics/manifeste.json`):
1. revision resolved to a commit, file name, LFS hash of the file and SHA-256 hash of the bytes read recorded; the header gives for the tensor a size equal to the product of its shape by the size of the type;
2. shape: (50,304, d) for Pythia, d = 512, 768, 1,024; (100,352, 2,048) for OLMo 2; type float32 or float16;
3. Pythia: all values are exactly representable in float16 (export format); all padding rows are detected (1 − cos ≤ δ) at every checkpoint;
4. OLMo 2: the 74 padding rows are bit-identical to `step0` at every checkpoint (otherwise: outcome MISSING CONDITION);
5. `step0` of each model: ratio of norms to itself equal to 1; raw norms of Pythia at `step0` with median √0.4 to within 2 %, of OLMo 2 at 0.02·√2048·√0.9733 = 0.8925 to within 2 % (normal truncated at 3σ): otherwise the published initialization is not that of the files.

## 7. Intervals

Part A: unbounded errors; medians, 95 % CIs by resampling seed groups (budget, scale), 10,000 draws, seed 20261122. Parts B and C: a single model per point, no interval by resampling; errors are reported checkpoint by checkpoint.

## 8. Outcomes and consequences, fixed in advance

| Part | Outcome | Thesis (P2, Section 7) | Map | Article |
|---|---|---|---|---|
| A | tokens per step × Σηₜ² retained | front branch: D·⟨η²⟩ confirmed as f·D·⟨η²⟩ in tokens, batch included | the front line names "tokens per step × Σηₜ² (D·⟨η²⟩)", batch tested (×2) | D can be read with schedule and batch known; a public model is read with its published batch |
| A | Σηₜ² alone retained | the variable is the weighted number of steps, not tokens | the line names "Σηₜ²"; D requires the batch | the front reads steps, not tokens: D = steps × batch, published batch |
| A | NOT SEPARATED or NEITHER | the "tokens per step" factor remains open | the line keeps the batch caveat | the front cannot be read in absolute terms on a public model |
| B | keeps ρ | floor branch: holds on a public model, with published λ and schedule | line "ρ on a public model (Pythia)" with its error | the floor reads ρ of a public model; C3 settled |
| B | does not decay | the floor depends on the implementation of weight decay | line "Pythia: no floor" | scope result: the export or optimizer code decides |
| B | other shape | reported as is | line with the measured shape | same |
| C | the law holds, competitor rejected | the front follows the law on a public trajectory at 1.2 B parameters | line "front, public trajectory (OLMo 2 1B)" with the gap and c | displacements of the front readable on a public model; absolute position reported (c) |
| C | NOT SEPARATED | the test does not separate the law from f·D over this range | line with the caveat | no conclusion on the form of the law outside our model |
| C | the law does not hold | the law does not transfer as is | line "does not transfer" with the gap | scope limitation |
| C | DOMAIN TOO NARROW or MISSING CONDITION | — | line "not testable" and why | result on the scope of the method |

A broken chain suspends the outcome of the part concerned.

## 9. What step 5 does not correct

- Part A: a single ratio of batch sizes (×2), one model size, one η_peak, the cosine.
- Part B: the published λ and schedule are assumed exact; skipped steps in fp16 are not counted.
- Part C: a regenerated trajectory, not a finished model; the warm-up and the start of the plateau only; frequencies estimated on 2.8 GB of compressed corpus, not on the data seen; the recipe of the regeneration is not checked.
- None of the parts compares with the loss (P3 is not tested in step 5).
