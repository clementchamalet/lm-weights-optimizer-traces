<!--
English translation of `preenregistrement-etape-3.md`. The original is in French and prevails in case of doubt.
Original committed in 572a432 on 20 November 2026 (11:00 UTC). A later commit (523b300, 2 December 2026) changed only
one commit identifier cited in Sections 5 and 6, after a rewrite of the repository history. Translated on 6 December 2026.
Terms: "étape" = step (of the project), "recette" = recipe, "budget" = training budget (1× to 16×), "doublement" = doubling
(error unit, |log2(D̂/D)|), "décade" = decade of log10 frequency, "IC" = confidence interval.
-->

# Pre-registration of step 3

Written on 20 November 2026, **before part A was computed and before any training of step 3**. Earlier pre-registrations are not modified. Any later deviation goes into `deviations.md`, dated, with its reason. The exact values of λ are in `configs/plan_etape3.yaml` (`scripts/generer_plan_etape3.py`); the weights of the P3 combination will be frozen in `configs/estimateurs_etape3.json` at the end of part A, before the first training run.

## 1. Question

What do input embeddings say about D, depending on their recipe? Is there a clock of D that depends neither on η nor on λ?

Two mechanisms, kept separate:

1. **Counting never-seen tokens.** Being seen is a binary fact. The number of never-seen tokens depends on D and on the frequencies, not on the optimizer. What can depend on the optimizer is their **detection on the weights**: at the floor exp(−ρ) with weight decay, at initialization without.
2. **Maturation front.** Without weight decay, P2 predicts that the state of a row, as a function of its token's frequency, superposes from one budget to another as a function of f·D. Under Adam, a rare token moves by about η per exposure: the expected displacement follows f·D·η if steps add up, and f·D·η² in norm if they add up as a random walk. Recipes E and F (same D, same λ, same seeds, η halved) separate these hypotheses.

## 2. What is already known before this document

To be stated, because part A re-analyses models for which some results have been seen:

- **Step 0** (15 models, λ = 0.25, ρ from 0.25 to 4): the pre-registered count, without calibration, with the reference frequencies and detection on the weights (statistic `emb.log2_D_comptage`, raw rows), has a signed error of −3.03 doublings at 1× and +0.23 at 16× (`rapports/etape-0.md`, 6.3); at ρ = 0.25, 13,673 of the 15,215 rows counted at the floor had been seen. ρ̂ from the weights alone: maximum relative error 1.1 % at ρ ≥ 2, 49 % at ρ < 1 (6.1). The front, on the same models, does not superpose in f·D (6.2).
- **Step 1**: `emb.log2_D_comptage` and the front, calibrated as statistics among others, are classified "mixed".
- **Step 2**: the values of `emb.log2_D_comptage` (raw and on centred rows) and of ρ̂ exist for A, B and C in the run outputs; **nobody has examined them by recipe**, nor with another counting model, nor with the training frequencies. The floor follows Π(1 − ηₜλ) to within 5.7·10⁻⁶ (chain criterion 1).
- **Corpus** (properties computed before this document, without any model: `scripts/compter_fenetres.py`, `frequences/fenetres.npz`): 483,186 training windows, 392,662 reference windows; 49,979 tokens present in the training corpus, 49,972 in the reference, out of 50,257.

The result at small ρ is therefore known in advance: detection on the weights fails at ρ = 0.25, and counting with it. What part A adds: counting by recipe (η, λ and gains varying), with the decomposition detection × frequencies × combinatorial model.

## 3. Definitions, on the weights alone

None reads `normes_init.npy`, `expositions.npz` or `config.json`: a public model does not have them. The "exact" versions, which read the exposure counts, serve only for diagnosis and are named as such.

- **Rows.** Input embedding matrix E (V × d; for G, the shared matrix). Centred row w̃ᵥ = wᵥ − mean(wᵥ)·1, invariant to the null direction S5; norm nᵥ = ‖w̃ᵥ‖ (`lignes_replie.npz`). Raw version: nᵥ = ‖wᵥ‖ (`lignes.npz`), reported alongside.
- **Reference level** n̂₀ = `plancher_poids(n)` (`src/odometre/stats.py`): 0.5 % quantile of the norms, then median of the rows between e^−0.05 and e^0.30 times that quantile. With weight decay on the embeddings, this is the floor; without, it is the level of the rows that stayed at initialization.
- **State of a row** sᵥ = ln(nᵥ / n̂₀). Invariant to symmetries S1 to S6 and, as a ratio of two norms, to the scale S7.
- **"Never seen" detection on the weights**: |sᵥ| < 0.15 (`au_plancher`, tolerance of step 0). n̂ = number of rows detected. Exact version: n = number of tokens with an input count of zero.
- **Median curve**: median of sᵥ per bin of 0.25 decade of log₁₀ f_ref, at least 30 tokens per bin (`courbe_mediane`), tokens of zero reference frequency excluded. f_ref = counts in the reference corpus / total.
- **Front** x_f(s\*): log₁₀ f_ref at which the median curve first crosses s\* upward, starting from the rarest bin, by linear interpolation between bin centres; undefined if the first bin is already above s\* or if s\* is never crossed. **s\* = 0.25** for the decision; 0.1 and 0.5 as a shape check.

## 4. Part A: analysis only, of the 88 existing models

Models: the 53 of steps 0 and 1 ("grid": η = 2·10⁻³, λ varies, ρ from 0.16 to 4), A (15), B (10), C (10). All have untied embeddings with weight decay. Script: `scripts/analyser_etape3_a.py`, written after this document and before it is run.

**A.1. ρ̂ from the weights alone.** ρ̂ = ln(σ_init·√d / n̂₀) on the raw rows, σ_init = 0.02 assumed known (two-stage estimator of step 0). By recipe: absolute error |ρ̂ − ρ| and relative error |ρ̂/ρ − 1|, median and maximum, and as a function of ρ. Exact version (median of the rows with zero count) and reference version (rows absent from the reference corpus) alongside. **Criterion**: "ρ can be read on the weights" in a recipe if the maximum relative error is ≤ 5 % on its models with ρ ≥ 1.

**A.2. Counting, without any calibration.** D̂ solves M(D̂) = n̂, by bisection in log D between 10³ and 10¹³ tokens. Three models M of the expected number of never-seen tokens after D input tokens:

| Model | M(D) | Data |
|---|---|---|
| tokens | Σᵥ exp(−fᵥ·D) (`D_par_comptage`, the one of step 0) | fᵥ: token frequencies |
| windows | Σᵥ (1 − pᵥ)^(D/256) | pᵥ: fraction of the windows of 256 input tokens that contain v (accounts for the repetition of a rare token within one document) |
| exact | Σᵥ C(N − nᵥ, k) / C(N, k), k = D/256 | N windows of the training corpus, nᵥ windows that contain v: exact expectation of the training draw without replacement |

If n̂ ≤ M(+∞) (tokens of zero frequency), D̂ = +∞ and the error is infinite.

Variants, all computed on the 88 models:

| Estimator | Model | Frequencies | Detection | Role |
|---|---|---|---|---|
| `comptage:jetons:ref` | tokens | reference | weights alone, centred rows | **decisive** (realistic case) |
| `comptage:fenetres:ref` | windows | reference | weights alone, centred rows | **decisive** (realistic case) |
| `comptage:jetons:ref:brut` | tokens | reference | weights alone, raw rows | reported (statistic of step 0) |
| `comptage:jetons:train`, `comptage:exact:train` | tokens, exact | training | weights alone | ideal case for frequencies |
| `…:oracle` (four) | tokens, windows (reference); tokens, exact (training) | | exact counts | bound on detection |

The exact oracle on the training corpus bounds what the method can do: it keeps only the randomness of the draw.

Measures by recipe (grid, A, B, C) and by budget: unbounded error |log₂(D̂/D)|, median and maximum, mean signed error. Sensitivity to frequencies: `comptage:jetons:ref` recomputed with the frequencies of the first quarter and the first sixteenth of the reference corpus. Diagnosis of detection: false positives (rows detected but seen) and missed rows (never seen, not detected), as a function of ρ.

**A.3. Large D.** With the reference frequencies, expected number of **informative** never-seen tokens (of non-zero reference frequency), M(D) − M(+∞), as a function of D; D_sat, the D at which it falls below 10 tokens, for the three reference sizes. Beyond it, counting only says "D ≥ D_sat".

**A.4. Weights of the P3 combination**, frozen at the end of part A (Section 8).

## 5. Part B: recipes, seeds, cost

Each recipe at 5 budgets (1× to 16×, 4.1 to 65.5 M tokens), two never-used seeds. λ of the ρ = 1 level of step 1, identical for E, F, G at equal budget. Gains with weight decay. The rest is the recipe of `configs/etape0.yaml`; training code unchanged (`src/odometre` identical to commit `08b0b76`).

| Recipe | η_peak | Input embeddings | File | What it tests |
|---|---|---|---|---|
| E | 2·10⁻³ | untied, no weight decay | `configs/etape3_sans_wd_emb.yaml` | never-seen rows at exact initialization, front, counting |
| F | 1·10⁻³ | untied, no weight decay | same | same seeds and same (D, λ) as E: superposition variable |
| G | 2·10⁻³ | tied, weight decay | `configs/etape3_lies.yaml` | P2 predicts no floor, no front, no detectable never-seen tokens |

Each file differs from `configs/etape0.yaml` only by `wd_emb` or `lie` (test `tests/test_etape3.py`).

**Seeds.** 1000 × scale + budget, scales 6 and 7 (6001 to 6016, 7001 to 7016). The instructions asked for 5000 + budget and 6000 + budget; seeds 5001 to 5016 were used for recipe A of step 2 (`deviations.md`, E32). At equal budget and scale, E, F and G form a **seed group**: same data order; E and F share their whole initialization; G shares that of the embeddings, positions and blocks (test `test_lies_initialisation_partagee_avec_non_lies`).

**Order and cost.** Scale 6 (15 runs, 93 units), then scale 7 (15 runs, 93 units); within a scale, increasing budgets, E, F, G at each budget. At the throughput of step 2 (7.44 min per unit): about 23 h; G has 12.9 M fewer parameters. **Limit: 40 h of cumulative training**, enforced by `scripts/lancer.py`. Minimum to analyse: both scales complete for all three recipes.

**Health** (criteria S1 to S4 of step 2, by recipe, `scripts/sante_etape1.py` on `configs/plan_etape3.yaml`): evaluation loss below the unigram entropy; strict decrease with budget; noise between seeds below the smallest gap between adjacent budgets; finite losses. `scripts/enchainer_etape3.py` checks S1, S2, S4 after scale 6 and S1 to S4 after scale 7; a failed check stops the chain and the decision goes back to the author. An unhealthy recipe is reported with and without it; no outcome counts it as a recipe where an estimator survives.

## 6. Broken measurement chain

No result of part B is interpreted before correction if, for a run:

1. **E and F**: a row with an input count of zero differs from its initialization bit for bit (initialization rebuilt on CPU from the seed, as in `odometre.entrainer`), or the norms of the rebuilt initialization differ from `normes_init.npy` bit for bit. **G**: only the second condition (the floor is not expected there; it is a measurement, Section 7);
2. the sum of the input counts differs from steps × batch × context;
3. the logged ρ departs from the λ·Σηₜ expected for the recipe (`rho_par_budget` of the plan) by more than 10⁻⁹ in relative terms;
4. **pairing**: within a seed group, the exposure counts differ between E, F and G, or `normes_init.npy` differs between E, F and G; or η_peak, λ, `wd_emb` and `lie` in `config.json` are not those of the plan;
5. the training code of the run's commit (`src`, `configs/etape0.yaml`, `uv.lock`, `pyproject.toml`) differs from that of commit `08b0b76`; or the two recipe files of step 3 do not have the hash they have at the commit that introduces this document; or no successful pass of the test suite is recorded for these hashes;
6. the run has no launch record (`runs/<name>/lancement.json`).

## 7. Measures of part B

**Counting** on E, F, G: the same estimators as in A.2. On E and F, never-seen rows are exactly at initialization: detection reads the initialization cluster (n̂₀), and a token seen a few times, or only at the end of the schedule when ηₜ is small, stays near this cluster. **Dependence on η**: mean paired difference of log₂ D̂, F − E, by seed group (decisive); B − A reported (η and ρ change together there).

**Front and superposition** (E and F, 20 models). Regression x_f(0.25) = c − b·log₁₀ D − a·log₁₀ η_peak; 95 % intervals of â and b̂ by resampling the 10 seed groups. Predictions: b = 1 in all three cases; a = 0 (f·D, P2), a = 1 (f·D·η, steps that add up), a = 2 (f·D·η², random walk). Classification:

- **f·D** if CI(â) ⊂ [−0.5; 0.5] and CI(b̂) ⊂ [0.5; 1.5];
- **f·D·η** if CI(â) ⊂ [0.5; 1.5] and CI(b̂) ⊂ [0.5; 1.5];
- **f·D·η²** if CI(â) ⊂ [1.5; 2.5] and CI(b̂) ⊂ [0.5; 1.5];
- **no front** if x_f(0.25) is undefined for more than 2 of the 20 models;
- **unresolved** otherwise (values and intervals reported).

Shape check, outside the decision: â and b̂ at s\* = 0.1 and 0.5. Curves reported in a figure, as a function of f, of f·D and of f·D·η. On the 88 models with weight decay and on G, x_f and its slope in log D are reported without a criterion.

**Estimator of D from the front.** u = log₂(D / D_1×) = α + β·x_f(0.25), least squares on the 10 models of E; applied to F **without recalibration** (`front`, decisive). Secondary variant, η assumed known: x_f(0.25) + log₁₀(η_peak / 2·10⁻³) in place of x_f (`front_eta`, the f·D·η hypothesis). Prediction under f·D·η: `front` underestimates D by one doubling on F. Errors on E (in sample) reported.

**G: tied embeddings.**
- G1, floor: median, over the rows with zero count, of the ratio final norm / initial norm (`normes_init.npy`, diagnosis) compared with Π(1 − ηₜλ). "No floor" if the relative gap exceeds 10⁻² on every model of G.
- G2, detection: area under the ROC curve (AUC) separating never-seen from seen tokens, among tokens of non-zero reference frequency, for two scores read on the weights alone: −|sᵥ| (closeness to the cluster n̂₀), and a Magikarp-style score, cos(w̃ᵥ − m, r − m), m the mean of the centred rows, r the mean of the rows of tokens absent from the reference corpus. "Not detectable" if both AUCs are ≤ 0.7 on every model of G. The same AUCs are reported for E, F and the 88 models.
- G3, counting: both decisive counts fail on G (median > 0.5 or maximum ≥ 2).
- G4, front: x_f and its slope in log D on G, reported.

## 8. P3: each estimator from the embeddings against the loss

**Loss**: the frozen `perte` estimator of step 2 (`configs/estimateurs_etape2.json`, calibration curve on the 45 grid models), without recalibration. On G, the loss comes from another architecture (12.9 M fewer parameters): it is a first case of non-comparable loss.

**Beats the loss** (definition of step 2): on the set of models concerned, lower unbounded median error than that of the loss, and 95 % interval of the mean difference in absolute error (estimator − loss, averaged per seed group, resampling of groups) entirely negative.

**Combination, rule fixed here**: weighted mean of log₂ D̂ of the estimator and of the loss, weights inversely proportional to the signed mean squared error of each. For a count and for the loss, this error is measured on the 35 models A, B, C (outside the calibration of the loss) by the part A script and frozen in `configs/estimateurs_etape3.json` before the first training run; for `front`, on E (its calibration, hence optimistic). A non-finite estimate leaves the combination to the other estimator. **Complements the loss**: the combination beats the loss in the sense above.

Decision sets: E ∪ F ∪ G for the two decisive counts; F for `front`. Also reported, exploratory: grid, A, B, C for the counts (the combination is evaluated there on its own calibration data for A, B, C).

**Verdict of P3 for the embeddings**: refuted if no decisive estimator from the embeddings beats the loss or complements it on its decision set; not refuted otherwise, with the name of the estimator.

## 9. Intervals

**Unbounded** errors (an infinite estimate has an infinite error). For each estimator and each set: median, 95 % interval of the median and probability that it exceeds 0.5, by resampling seed groups (10,000 draws, seed 20261120). Groups: (budget, scale). The 53 grid models are resampled by (budget, scale) as in step 2. Joint survival probability over all recipes of an outcome, exploratory.

## 10. Outcomes, fixed in advance

An estimator **survives on a recipe** if its unbounded median error there is ≤ 0.5 doubling and its maximum error < 2. The outcome of step 3 brings together four components.

**Component 1: ρ** (part A.1). "ρ can be read" or "ρ cannot be read" according to the criterion of A.1, by recipe.

**Component 2: counting**, examined in this order:
1. **Combinatorial clock**: a decisive count survives on each of the recipes grid, A, B, C, E, F, and the 95 % CI of the paired difference F − E of log₂ D̂ lies within [−0.25; 0.25]. A clock of D that does not go through the optimizer.
2. **Combinatorial clock limited by detection**: 1 fails, but a reference count with exact detection (`…:ref:oracle`) survives on the six recipes. The frequencies and the model suffice; it is the reading of the weights that fails (the diagnosis of A.2 says where: small ρ, small η).
3. **Combinatorial clock limited to training frequencies**: 1 and 2 fail, a count with training frequencies and exact detection survives on the six recipes.
4. **Partial domain**: a decisive count survives on at least one recipe, without 1 to 3. The report says which.
5. **No combinatorial clock**: otherwise.

In every case, A.3 says what it becomes at large D: when almost all tokens have been seen, only the tokens absent from the corpus remain and counting only bounds D from below. For a public model, D_sat is set by the vocabulary and by the size of the reference corpus: the frequency of a token rarer than 1 / (reference size) cannot be estimated.

**Component 3: front**: f·D, f·D·η, f·D·η², unresolved or no front (Section 7). If f·D·η or f·D·η²: "the front reads the exposure weighted by the rate, not D".

**Component 4: tied**: **nothing** if G1, G2 and G3 hold; **residual signal** otherwise, naming what remains.

Consequences, fixed in advance:

| Component | Outcome | P2 | Thesis, Section 7 and article |
|---|---|---|---|
| ρ | can be read (ρ ≥ 1) | branch 1 confirmed outside the λ family (η, λ, gains vary) | ρ enters the map as the quantity read without assumption, at ρ ≥ 1 |
| ρ | cannot be read | branch 1 refuted outside the family | map: ρ only within the family of step 0 |
| counting | combinatorial clock | — (P2 did not predict it) | **positive result of the article**: a clock of D independent of η and λ, with its domain (up to D_sat) and its dependence on the reference corpus |
| counting | limited by detection | — | conditional positive result: D is in the weights through counting, reading on the weights alone is the bottleneck; the article quantifies where it holds |
| counting | limited to training frequencies | — | counting depends on what an outsider does not know; it enters the map as a limit |
| counting | partial domain or no clock | — | map of the identifiable without a combinatorial clock |
| front | f·D | branch 2 confirmed | front clock: D at known frequencies, without knowing η |
| front | f·D·η or f·D·η² | branch 2 refuted as written; rewritten: the front reads f·D·η (or f·D·η²) | the front gives D only if η is known; the article presents it as the same confound as recipe B of step 2 |
| front | unresolved or no front | branch 2 refuted | map: no reading through the front |
| tied | nothing | branch 3 confirmed | tied models (open-sci-ref, SmolLM3) have no embedding clock: public validation limited to P1 |
| tied | residual signal | branch 3 refuted | what remains is described and enters the map |

P2 is **refuted** if one of its three branches is; the report says which. P3: verdict of Section 8.

## 11. What step 3 does not correct

- One model size, one vocabulary (GPT-2, 50,257 tokens), one corpus (OpenWebText), one learning-rate schedule (cosine to zero), AdamW, a batch of 16 × 256.
- **Reference from the same distribution as training** (`deviations.md`, E4): this is the favourable case for frequencies. Sensitivity to the size of the reference is measured (A.2); to another distribution, not.
- Two seeds per recipe in part B; the grid of part A has only one η.
- Counting assumes a uniform draw of windows without repetition (single pass); several epochs or a weighted mixture of sources would change it.
- The comparison loss remains calibrated on the same data as the models tested; only G changes the architecture.
