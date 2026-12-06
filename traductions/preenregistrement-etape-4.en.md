<!--
English translation of `preenregistrement-etape-4.md`. The original is in French and prevails in case of doubt.
Original committed in 6cd37b0 on 21 November 2026 (23:55 UTC), with `configs/front_etape4.json`; the first run of recipe W
was launched on 22 November 2026 (runs/W_b01_g8/lancement.json). A later commit (523b300, 2 December 2026) changed only
one commit identifier cited in Section 6, after a rewrite of the repository history. Translated on 6 December 2026.
Names used in the article: E = base, F = lr/2, H = lr×2, W = WSD ("palier puis chute", plateau then decay), V = wd-WSD.
Hypotheses: `pic` = η_peak²·D, `somme` = (Σηₜ)², `carres` = tokens per step × Σηₜ² (B·Σηₜ² in the article).
"Doublement" = doubling (error unit |log2(D̂/D)|), "décade" = decade of log10 frequency, "IC" = confidence interval.
-->

# Pre-registration of step 4

Written on 21 November 2026, **before any training of step 4**. Earlier pre-registrations are not modified. Any later deviation goes into `deviations.md`, dated, with its reason. This document is produced by `uv run python scripts/figer_front_etape4.py` from `preenregistrement-etape-4.gabarit.md`: every number in it is injected from part A. It is a frozen file: the script reads it back and stops if it differs. The law, its thresholds and the weights of P3 are in `configs/front_etape4.json` (frozen the same way); the λ and the seeds in `configs/plan_etape4.yaml` (`scripts/generer_plan_etape4.py`).

## 1. Question

Is the position of the maturation front a function of D·η² outside the sample where this law was found? When the shape of the learning-rate schedule changes, which quantity replaces it: η_peak²·D, (Σηₜ)² or tokens per step × Σηₜ²? Does what the map says about ρ and the frozen estimators hold under another schedule shape?

## 2. What is known before this document

- **Step 3** (`rapports/etape-3.md`, Section 5): without weight decay on the embeddings, the front x_f(0.25) exists on the 20 models of E (η_peak = 2·10⁻³) and F (1·10⁻³). The pre-registered regression classified it as "unresolved".
- **Review of step 3, R1** (`verifications/revue-etape-3.md`, exploratory): â / b̂ = 1.96 [1.82; 2.16]; F at budget b and E at budget b/4 have the same front to within 0.03 decade in median. The D·η² law was therefore **found on E and F**; it is not tested there. It rests on a contrast of a factor 2 in η.
- **On these 20 models** (part A below): at the three levels of D·η² that E and F share, their mean fronts differ by at most 0.043 decade. The slope dx_f / d log₁₀(D·η²) goes from −2.28 at the lowest level to −1.21 at the highest: the law is curved at small D·η² and almost straight over its last three segments (−1.18, −1.24, −1.21).
- **Literature** (`litterature.md`, Section H, 21 November 2026): no article found establishes this law or estimates D from the front.
- Nothing has been trained or measured for H, W and V before this document.

## 3. Frozen law of the front (part A)

**Variable.** Q = D·η_peak² on the cosine (D in tokens, η_peak dimensionless). On E and F, the three hypotheses of Section 4 give exactly this variable (checked by the script).

**Form.** x_f(0.25) = g(log₁₀ Q), g piecewise linear between the means of x_f per distinct level of log₁₀ Q (rounded to 10⁻³ decade), extended linearly by the end segment; g⁻¹ is the same polyline read the other way. This is the form of the `perte` estimator of steps 2 and 3 (`scripts/grille.py`, `lire_courbe`). Justification, without new data: (1) the law has 7 levels of Q for 20 models, with 2 to 4 models per level; an interpolation assumes no functional form, whereas the curvature at small Q (Section 2) rules out a straight line; (2) it is the rule already used for the loss, hence not a choice made for this step; (3) the predictions of H at 1×, 2× and 4× fall exactly on levels of the law (Q of E at 4×, 8× and 16×), without interpolation. A non-monotonic law could not be calibrated; it can be at all three thresholds.

| log₁₀(D·η²) | x_f(0.10) (n) | x_f(0.25) (n) | x_f(0.50) (n) |
|---|---|---|---|
| 0.612 | -5.140 (2) | -4.299 (2) | — (0) |
| 0.913 | -5.492 (2) | -4.987 (2) | -3.609 (2) |
| 1.214 | -5.846 (4) | -5.461 (4) | -4.783 (4) |
| 1.515 | -6.162 (4) | -5.874 (4) | -5.399 (4) |
| 1.816 | -6.523 (4) | -6.231 (4) | -5.863 (4) |
| 2.118 | -6.924 (2) | -6.604 (2) | -6.247 (2) |
| 2.419 | -7.270 (2) | -6.969 (2) | -6.602 (2) |

Check thresholds 0.1 and 0.5: same construction (columns of the table; at 0.5, the two F models at 1× have no front and the lowest level is missing).

**In sample** (E and F): median absolute residual 0.012 decade, maximum 0.028.

**Inverse estimator, η known.** D̂ = 10^{g⁻¹(x_f)} / η_peak² (`front_pic`). In sample: error |log₂(D̂/D)| median 0.033, maximum 0.078 doubling. Variants with the schedule known (Section 4): D̂ = 10^{g⁻¹(x_f)} / (η_peak²·c_h), c_h the factor of hypothesis h computed on the exact schedule of the run (`front_somme`, `front_carres`).

## 4. Three hypotheses for the learning-rate schedule, and predictions

Each hypothesis replaces η_peak² in Q by a functional of the schedule, normalized to give exactly D·η_peak² on the cosine at the same number of steps (this is where the law is calibrated):

| Hypothesis | Q | Meaning |
|---|---|---|
| `pic` | η_peak²·D | only the peak matters |
| `somme` | D·η_peak²·(Σηₜ / Σηₜ^cos)²: (Σηₜ)², brought back to D·⟨η⟩² | drift: steps add up, the schedule enters through its area |
| `carres` | D·η_peak²·Σηₜ² / Σ(ηₜ^cos)²: tokens per step × Σηₜ² | random walk: a token of frequency f receives about f·(tokens per step) exposures per step, each of size ηₜ |

Sums computed on the exact schedule of each run (`scripts/etape4_commun.py`, `variables`). On W, by computation: Σηₜ / Σηₜ^cos goes from 1.7485 to 1.7499 and Σηₜ² / Σ(ηₜ^cos)² from 2.2313 to 2.2344 depending on the budget (instructions: about 1.75 and 2.2). On H (cosine), the three hypotheses predict the same front. On W, the predictions are separated by at least 0.162 decade (somme against carres) and 0.416 (pic against carres). V has weight decay on the embeddings: the law does not apply there and no prediction is made.

**Predictions** of x_f(0.25), per run (\*: extrapolation beyond the largest Q of E and F; the law is extended by its last segment):

| Run | D (tokens) | η_peak | shape | Σηₜ / Σηₜ^cos | Σηₜ² / Σ(ηₜ^cos)² | log₁₀ Q: pic / somme / carres | predicted x_f: pic | somme | carres |
|---|---|---|---|---|---|---|---|---|---|
| H_b01_g8 | 4.1e+06 | 4e-03 | cosine | 1.0000 | 1.0000 | 1.816 / 1.816 / 1.816 | -6.23 | -6.23 | -6.23 |
| H_b02_g8 | 8.19e+06 | 4e-03 | cosine | 1.0000 | 1.0000 | 2.118 / 2.118 / 2.118 | -6.60 | -6.60 | -6.60 |
| H_b04_g8 | 1.64e+07 | 4e-03 | cosine | 1.0000 | 1.0000 | 2.419 / 2.419 / 2.419 | -6.97 | -6.97 | -6.97 |
| H_b08_g8 | 3.28e+07 | 4e-03 | cosine | 1.0000 | 1.0000 | 2.720 / 2.720 / 2.720 | -7.33\* | -7.33\* | -7.33\* |
| H_b01_g9 | 4.1e+06 | 4e-03 | cosine | 1.0000 | 1.0000 | 1.816 / 1.816 / 1.816 | -6.23 | -6.23 | -6.23 |
| H_b02_g9 | 8.19e+06 | 4e-03 | cosine | 1.0000 | 1.0000 | 2.118 / 2.118 / 2.118 | -6.60 | -6.60 | -6.60 |
| H_b04_g9 | 1.64e+07 | 4e-03 | cosine | 1.0000 | 1.0000 | 2.419 / 2.419 / 2.419 | -6.97 | -6.97 | -6.97 |
| H_b08_g9 | 3.28e+07 | 4e-03 | cosine | 1.0000 | 1.0000 | 2.720 / 2.720 / 2.720 | -7.33\* | -7.33\* | -7.33\* |
| W_b01_g8 | 4.1e+06 | 2e-03 | plateau | 1.7485 | 2.2313 | 1.214 / 1.700 / 1.563 | -5.46 | -6.09 | -5.93 |
| W_b02_g8 | 8.19e+06 | 2e-03 | plateau | 1.7493 | 2.2330 | 1.515 / 2.001 / 1.864 | -5.87 | -6.46 | -6.29 |
| W_b04_g8 | 1.64e+07 | 2e-03 | plateau | 1.7496 | 2.2338 | 1.816 / 2.302 / 2.166 | -6.23 | -6.83 | -6.66 |
| W_b08_g8 | 3.28e+07 | 2e-03 | plateau | 1.7498 | 2.2342 | 2.118 / 2.603 / 2.467 | -6.60 | -7.19\* | -7.03\* |
| W_b16_g8 | 6.55e+07 | 2e-03 | plateau | 1.7499 | 2.2344 | 2.419 / 2.905 / 2.768 | -6.97 | -7.56\* | -7.39\* |
| W_b01_g9 | 4.1e+06 | 2e-03 | plateau | 1.7485 | 2.2313 | 1.214 / 1.700 / 1.563 | -5.46 | -6.09 | -5.93 |
| W_b02_g9 | 8.19e+06 | 2e-03 | plateau | 1.7493 | 2.2330 | 1.515 / 2.001 / 1.864 | -5.87 | -6.46 | -6.29 |
| W_b04_g9 | 1.64e+07 | 2e-03 | plateau | 1.7496 | 2.2338 | 1.816 / 2.302 / 2.166 | -6.23 | -6.83 | -6.66 |
| W_b08_g9 | 3.28e+07 | 2e-03 | plateau | 1.7498 | 2.2342 | 2.118 / 2.603 / 2.467 | -6.60 | -7.19\* | -7.03\* |
| W_b16_g9 | 6.55e+07 | 2e-03 | plateau | 1.7499 | 2.2344 | 2.419 / 2.905 / 2.768 | -6.97 | -7.56\* | -7.39\* |

If the fallback rule for H applies (Section 5), H is replaced by H3 (η_peak = 3·10⁻³), with these predictions:

| Run | log₁₀ Q | predicted x_f |
|---|---|---|
| H3_b01_g8 | 1.567 | -5.94 |
| H3_b02_g8 | 1.868 | -6.29 |
| H3_b04_g8 | 2.169 | -6.67 |
| H3_b08_g8 | 2.470 | -7.03\* |
| H3_b01_g9 | 1.567 | -5.94 |
| H3_b02_g9 | 1.868 | -6.29 |
| H3_b04_g9 | 2.169 | -6.67 |
| H3_b08_g9 | 2.470 | -7.03\* |

## 5. Part B: recipes, seeds, cost

| Recipe | Schedule | η_peak | Input embeddings | λ | Budgets | File |
|---|---|---|---|---|---|---|
| H | cosine | 4·10⁻³ | untied, no weight decay | that of E at equal budget (ρ = 2.0 on the rest) | 1×, 2×, 4×, 8× | `configs/etape3_sans_wd_emb.yaml` |
| W | plateau then decay | 2·10⁻³ | untied, no weight decay | that of E at equal budget (ρ ≈ 1.75) | 1× to 16× | `configs/etape4_palier_sans_wd_emb.yaml` |
| V | plateau then decay | 2·10⁻³ | untied, **with** weight decay | 1 / Σηₜ (ρ = 1) | 1× to 16× | `configs/etape4_palier.yaml` |

"Plateau then decay": linear warm-up over 5 % of the steps, plateau at η_peak up to step 0.8·steps excluded, then η_peak·(steps − t)/(steps − 0.8·steps), which would reach zero at step `steps` (`src/odometre/courbe.py`, shape `palier`). Each new recipe file differs from its base (`configs/etape3_sans_wd_emb.yaml` for W, `configs/etape0.yaml` for V) only by `forme` and `frac_palier` (test `tests/test_etape4.py`). The rest is the recipe of step 3: model of 30.5 M parameters, batch of 16 × 256, AdamW, gains with weight decay.

**Seeds.** 8000 + budget and 9000 + budget (scales 8 and 9), never used: checked by `scripts/generer_plan_etape4.py` against all plans and all existing runs (`runs/`, `calibrage/`). At equal budget and scale, H, W and V form a seed group: same data order, same initialization.

**Order.** `h1`: H_b01_g8 alone. Then `h`: the rest of H (scale 8, then 9, increasing budgets). Then `e8`: W and V at scale 8, increasing budgets, W then V. Then `e9`: same at scale 9. Cost: 2 × (15 + 31 + 31) = 154 units, about 20 h at the throughput of step 3 (7.9 min per unit). **Limit: 40 h of cumulative training** (`scripts/lancer.py`).

**Fallback rule for H.** If H_b01_g8 has a non-finite loss (`ECHEC` file) or an evaluation loss above the unigram entropy of the evaluation set, H moves to η_peak = 3·10⁻³ for all its runs: recipe H3 (`h3`, same seeds, same λ, H3_b01_g8 included) replaces H in the whole analysis, with the H3 predictions of Section 4. Applied by `scripts/enchainer_etape4.py`, recomputed by `scripts/analyser_etape4.py`.

**Health** (criteria S1 to S4 of step 3, by recipe, on its own budgets: `scripts/sante_etape1.py`). Check 1 after H (or H3), scales 8 and 9: S1 to S4. Check 2 after `e8`: W and V, S1, S2, S4. Check 3 after `e9`: W and V, S1 to S4. A failed check stops the chain; the decision goes back to the author. An unhealthy recipe is reported with and without it; no outcome counts it as a recipe where a law or an estimator holds.

## 6. Broken measurement chain

No result of part B is interpreted before correction if, for a run:

1. **H and W**: a row with an input count of zero differs from its initialization bit for bit (initialization rebuilt on CPU from the seed); **V**: the median, over rows with zero count, of the ratio final norm / initial norm departs from Π(1 − ηₜλ) by more than 10⁻³ in relative terms; **all**: the norms of the rebuilt initialization differ from `normes_init.npy` bit for bit;
2. the sum of the input counts differs from steps × batch × context;
3. the logged ρ departs from λ·Σηₜ of the plan (`rho_par_budget`) by more than 10⁻⁹ in relative terms, or `taux.npy` differs bit for bit from the exact schedule of the recipe (shape, warm-up, plateau);
4. **pairing**: within a seed group, the exposure counts or `normes_init.npy` differ between H, W and V; or η_peak, λ, `wd_emb`, `forme` and `lie` in `config.json` are not those of the plan;
5. the training code of the run's commit (`src`, `configs/etape0.yaml`, `uv.lock`, `pyproject.toml` and the four recipe files of steps 2 to 4: `CHEMINS_ENTRAINEMENT` of `scripts/enregistrer_tests.py`) differs from its hash at the commit that introduces this document; or no successful pass of the test suite is recorded for these hashes. **Adapted from step 3**: the reference is no longer `08b0b76`, since `src/odometre` changes (plateau schedule, `deviations.md`, E43); with `forme: cosinus`, the learning rates are bit-identical to those of `08b0b76` (test);
6. the run has no launch record (`runs/<name>/lancement.json`).

## 7. Measures and decision rules

Everything is read on the final weights with the definitions of step 3 (`preenregistrement-etape-3.md`, Section 3; centred rows, n̂₀ by `plancher_poids`), without recalibration: the law, its thresholds and all estimators are frozen before the first training run. Deviation of a run: e = observed x_f − predicted x_f (decades), at s* = 0.25; an undefined front has an infinite deviation. Threshold: **0.10 decade**. Reason: on E and F, two recipes with different η have the same front to within 0.043 decade at worst at the same D·η², and the law has a maximum residual of 0.028 there; at the other end, the closest competing hypothesis (f·D·η, k = 1) would place H at a Q twice smaller, i.e. a front shifted by at least 0.356 decade (minimum slope of the law × log₁₀ 2); on W, the three hypotheses are separated by at least 0.162 decade: if one is true with a deviation of the order of the residual, the other two have a deviation above the threshold.

### 7.1 H: the D·η² law out of sample

- **Deviation**: median of |e| over the 6 models of H at 1×, 2× and 4× (predictions on levels of the law), 95 % CI by resampling the 6 seed groups. *Below the threshold* if the upper bound of the CI is ≤ 0.10; *above* if the lower bound is > 0.10. The two models at 8× (extrapolation) are reported separately and together with the other six, outside the decision.
- **Estimator** `front_pic` (η_peak known) on the 8 models of H: *survives* if the unbounded median error is ≤ 0.5 doubling and the maximum < 2.
- **"Law" component**:
  - **D·η² LAW CONFIRMED**: deviation below the threshold and `front_pic` survives on H;
  - **LAW REFUTED**: `front_pic` does not survive on H, or more than 2 of the 8 fronts of H are undefined;
  - **LAW PARTIAL**: otherwise (the estimator survives, but the deviation is not below the threshold): the law gives D to within half a doubling, without predicting the front to 0.10 decade.

### 7.2 W: which quantity of the schedule

- For each hypothesis h: median of |e_h| over the 10 models of W, 95 % CI by resampling the 10 seed groups.
- **h is retained** if the upper bound of its CI is ≤ 0.10 and if the lower bound of the CI of each of the other two is above that upper bound (disjoint intervals). **NOT SEPARATED** if at least one hypothesis is below the threshold without a single one being retained; **NONE OF THE THREE** if none is below the threshold.
- Estimators of D on W, same survival criterion: `front_pic` (η_peak known, shape ignored), `front_somme` and `front_carres` (schedule known). "D can be read with the schedule known on W" if the estimator of the retained hypothesis survives; "D can be read from η_peak alone" if `front_pic` survives.
- The "schedule" component is meaningful only if the law is not refuted on H; otherwise it is reported without consequence.

### 7.3 P3: the front against the loss

Loss: the frozen `perte` estimator of step 2 (`configs/estimateurs_etape2.json`), without recalibration; on H and W, it is outside its calibration (η, weight decay of the embeddings or schedule shape change). Sets: `front_pic` on H; `front_pic` on W; the estimator of the retained hypothesis on W, if different.
- **Beats the loss**: definition of step 2 (lower median and 95 % CI of the mean difference in absolute error, per seed group, entirely negative).
- **Complements the loss**: the combination (weighted mean of log₂ D̂, weights inverse to the squared error: front 620, measured on E and F, its calibration, hence optimistic; loss 22.8, from `configs/estimateurs_etape3.json`) beats the loss **and** beats the same combination where the front is replaced by a constant log₂ D̂ (median of its estimates over the set). This second condition takes up check E36 of step 3, here fixed in advance.
- **P3 for the front**: refuted if, on no set, the front beats the loss or complements it.

### 7.4 V: the map under another schedule shape

Comparable cosine reference: the 15 grid models at ρ = 1 (level r1, η_peak = 2·10⁻³, weight decay everywhere; values from `rapports/etape-3-a-valeurs.json`).
- **ρ̂ from the weights alone** (two-stage estimator, raw rows, σ_init = 0.02 assumed known): relative error |ρ̂/ρ − 1|, median and maximum; **holds** if the maximum is ≤ the maximum error of step 3 at ρ ≥ 1 (0.155, read from `rapports/etape-3-a-valeurs.json`). Exact version reported (chain criterion 1).
- **Counting on the weights** (`jetons:ref`, `fenetres:ref`, detection |s| < 0.15, without calibration): **holds** if its survival verdict on V is that of the r1 reference.
- **Frozen estimators of step 2** (`perte`, `multi_replie`, without recalibration): **holds** if the estimator survives on V, as it survived on A, B and C.
- **"V" component**: the list of what holds and what breaks.

### 7.5 Reported, outside the decision

Shape checks (s* = 0.1 and 0.5) for H and W; k = â / b̂ re-estimated on E, F and H; effective factor of the plateau schedule (shift of log₁₀ Q that minimizes the median deviation on W); counts on H and W; figure of the fronts against log₁₀ Q.

## 8. Intervals

Unbounded errors. Medians, 95 % CIs and probabilities by resampling seed groups (budget, scale), 10,000 draws, seed 20261121.

## 9. Outcomes and consequences, fixed in advance

| Component | Outcome | P2 (branch 2 rewritten: "the position of the front follows D·η²") | P3 | Thesis, Section 7, and map |
|---|---|---|---|---|
| law | CONFIRMED | confirmed out of sample, on a third η | verdict of 7.3 | the map gains a line: **D with η known, from the front, without weight decay on the embeddings**, with the error of `front_pic` on H. The article presents the same confound as recipe B of step 2 (η and D mixed), but with an explicit scaling law; η is often published |
| law | PARTIAL | confirmed in order of magnitude, not at the set precision | same | line "D with η known, approximate" with its error; the form of the law is a limitation |
| law | REFUTED | refuted: R1 was an accident of a two-point contrast | — | the map keeps "no reading through the front" |
| schedule | `pic` retained | — | — | D can be read with η_peak known, whatever the schedule (on the two shapes tested) |
| schedule | `somme` or `carres` retained | — | — | D can be read with the schedule known; the line of the map names the quantity; for a public model, the published schedule is needed, not only η_peak |
| schedule | NOT SEPARATED or NONE | — | — | the reading with η known is limited to the cosine; the map says so |
| V | what holds | — | — | the corresponding line of the map holds for two schedule shapes |
| V | what breaks | — | — | the line is restricted to the cosine, with the error under plateau then decay |

A broken chain suspends every outcome. An unhealthy recipe counts for no positive outcome.

## 10. What step 4 does not correct

- One model size, one vocabulary, one corpus, AdamW, a batch of 16 × 256.
- At most three values of η_peak for the law (1, 2 and 4·10⁻³); two schedule shapes; a single plateau fraction (80 %).
- The law is measured without weight decay on the embeddings; with weight decay (V), the front is not modelled.
- The comparison loss remains calibrated on the same data; it is outside its calibration in η, in weight decay of the embeddings and in schedule shape.
- Counting remains a small-D mechanism (review of step 3, R4).
