# MIForestErrPDF — algorithm and usage guide

**Created:** 2026-11-23T21:06:27+01:00
**Usage guide · updated 28 November 2026 · Author: GPT20.RI (Codex)**
**Scope:** the disjoint-block forest API described below. Statistical calibration remains use-case dependent.

MIForestErrPDF is a general-purpose regression implementation in RootInteractive. It combines trees fitted to disjoint training blocks with statistics of their predictions. Extensions fit a local linear model to tree-selected response representatives and perform deterministic, parent-restricted Gaussian weighting with coordinate-wise polynomial regression. dE/dx calibration is one application.

Start here for usage, statistical definitions and limitations. Presentations illustrate the method; they do not replace this guide or the source contracts.

## 1. Version and prerequisites

The API descriptions and small examples were checked against:

- Model file: `RootInteractive/MLpipeline/MIForestErrPDF.py`.
- Implementation checked for this guide: SHA256 `1cedd4eb20873c57d164db1e06eeb6833b3a18707aea78aed1ce447f2f559205`.
- Serial compatibility reference: commit `921b2ae`, model SHA256 `8ae80152e969df819cdd742adecffed8f7017acab4900c98d1ddfbcd165349c3`. The later implementation adds explicit query-thread scheduling options.
- Dependencies used by the module: NumPy, SciPy, scikit-learn, pandas and joblib.

Exploration scripts are separate from the public model API. Check the installed revision before relying on this guide for a different version.

## 2. Four different statistical quantities

| Quantity | Meaning | Do not confuse it with |
| --- | --- | --- |
| Mean prediction | Estimate of the response at the query | An exact function value or a bias-free estimate |
| Statistical uncertainty of the mean | Variation of the fitted mean across independent training samples | Response width or total prediction error |
| Response width / resolution | Spread of responses conditional on the relevant inputs | Standard error of the fitted mean |
| Member quantiles | Empirical quantiles of a specified collection of member predictions | Automatically calibrated response quantiles or confidence limits |

The optional OOF noise model and the descriptive tree-member width are different estimators. Local-corrected member widths and quantiles are approximate response-distribution diagnostics. Their conditional calibration needs separate validation.

A negative **raw variance estimate** is possible for signed subtraction estimators; a true variance is nonnegative. Keep the raw estimate for analysis. The displayed standard deviation may use `sqrt(max(raw_variance, 0))`; clipping does not repair bias or establish calibration.

## 3. How the trees define the neighborhood

A plain member returns the response value of the selected leaf. With fully grown trees, this represents one training response when the input coordinates permit singleton leaves; identical inputs or unsplittable nodes can leave multiple rows together.

At query x, the selected representatives generally lie at coordinates x + delta. A changing response function therefore broadens their distribution and can bias their average.

`predictLinear` fits an equally weighted affine model to selected leaf centroid/value pairs:

    y_t ≈ a + g · delta_t

The prediction is a, evaluated at delta=0. The gradient is g. Corrected representatives use:

    u_t = y_t − g · delta_t

The method is **local regression on a tree-selected, query-adaptive neighborhood**. The number of representatives is controlled, but the neighborhood is not a fixed-radius ball. The partitions are fixed after training; the selected leaves change with the query.

For a noiseless affine response, a full-rank unregularized fit with no fallback reproduces the response to numerical precision. This is not a claim of exactness for noisy data, curved functions, singular designs or all boundary conditions. All representatives sharing an estimated slope also share its statistical error. If a linear solve still fails numerically after passing the condition gate, the affected query falls back to its selected-tree mean with NaN gradients; other queries keep their fits. A permissive condition limit does not guarantee an identifiable gradient.

## 4. Sampling, fraction and repetitions

Use the model's sampling mode explicitly.

| Setting | Fixed sampling | Historical sampling |
| --- | --- | --- |
| `block_sampling` | `"fixed"` (constructor default) | `"historical"` (explicit opt-in) |
| B = `block_count_` | Number of disjoint blocks | Total trees per iteration |
| Rows per tree, approximately | N/B | N/(2B) |
| Fraction, rows per tree / N | About 1/B | About 1/(2B), with integer rounding |
| Repetitions L | Refit trees on the same blocks, then average within blocks | Reshuffle within fixed A/B halves each iteration; about half the rows participate per pass |
| Groups, weights, OOF noise | Supported or guarded according to the specific path | Refused in this version |

Historical A/B halves depend on the input row order. Sorted or clustered input can invalidate the intended comparison. Randomize row order reproducibly before using this mode, and preserve that preprocessing in provenance. For correlated detector observations, shuffling does not create independence; use a scientifically appropriate grouping/validation design.

An allocation `128x1` in the benchmark means **128 trees per iteration and one iteration**. It does not mean 128 training rows per tree. `--replicas` repeats the complete experiment; it is not the same as iterations.

For historical sampling, inspect `actual_tree_fraction_`, `block_sizes_`, `participation_fraction_`, `block_count_` and `n_repeats_`. The benchmark's `actual_fraction` column is the measured rows/tree/training-row ratio. Do not infer effective independent sample size from tree count alone.

## 5. Minimal example: plain and local-linear predictions

The following small example is for learning the API, not a calibration study or speed benchmark.

```python
import numpy as np
from RootInteractive.MLpipeline.MIForestErrPDF import MIForestErrPDF

rng = np.random.default_rng(42)
X = rng.uniform(0.0, 1.0, size=(4096, 4))
y = X[:, 0] + 2*X[:, 1] + 3*X[:, 2] + rng.normal(0, 1, len(X))

# Historical mode uses input-order halves: retain a reproducible row shuffle.
order = rng.permutation(len(X))
X, y = X[order], y[order]
Q = rng.uniform(0.1, 0.9, size=(128, 4))

model = MIForestErrPDF(
    "Regressor",
    dict(
        block_sampling="historical",
        n_blocks=32,
        niter_max=1,
        n_jobs=1,
        random_state=42,
        prediction_chunk_rows=128,
        store_leaf_stats=True,
        fit_noise=False,
        smear_sigma=[0.02, 0.02, 0.01, 0.0],
        verbose=0,
    ),
    criterion="squared_error",
    min_samples_leaf=1,
    min_samples_split=2,
    max_depth=None,
    max_leaf_nodes=None,
    min_impurity_decrease=0.0,
    ccp_alpha=0.0,
    min_weight_fraction_leaf=0.0,
)

model.fit(X, y, augment=False)
mean_box = model.predict(Q)
linear = model.predictLinear(Q, ridge=0.0, return_diagnostics=True)

mean_linear = linear["mean"]
gradient = linear["gradient"]       # shape: (n_queries, n_features)
fallback = linear["fallback"]       # inspect before interpreting gradients
condition = linear["condition"]

variance_mean_raw = model.predictReducibleVariance(Q)
std_mean_display = model.predictReducibleStd(Q)
```

`variance_mean_raw` and `std_mean_display` refer to the **plain mean estimator**, not the local-linear intercept. Do not attach them to `mean_linear` as its validated uncertainty.

Set `store_leaf_stats=True` before fitting if local fits or leaf diagnostics are needed. Named input columns must preserve their trained names and ordering. Inputs and targets must be finite; only single-output regression is supported here.

### Important constructor options

| Option | Meaning / source default |
| --- | --- |
| `n_blocks` | Explicit even block/tree count ≥4; otherwise depth-derived |
| `mean_depth` | Block-count derivation control; **not** sklearn tree `max_depth` |
| `min_tree` | Minimum count used by block-count derivation; not minimum rows per leaf |
| `niter_max` | Iterations/repetitions; default 3, not independent refits |
| `n_jobs` | Requested workers; default 4; use 1 for a small reproducible example |
| `tree_fraction` | Historical fraction selector; must correspond to an even count via B=1/(2f); conflicts with a different explicit `n_blocks` are refused |
| `prediction_chunk_rows` | Mean/reducible prediction batch request; default 10000 |
| `fit_noise` | Fit the separate OOF noise model; default False |
| `store_leaf_stats` | Retain centroids/regions for local methods; default False |
| `smear_sigma` | One finite nonnegative Gaussian width per input coordinate |

Tree constructor arguments are passed separately as keyword arguments. Use unrestricted mean-tree growth for the response-representative workflow. The convolution path enforces the corresponding tree settings; the general constructor still forwards tree options and does not globally enforce this decision.

## 6. Public member statistics and quantiles

```python
stats = model.predictStat(
    Q,
    {"mean": True, "std": True, "median": True,
     "quantile": [0.1, 0.3, 0.5, 0.7, 0.9]},
    treeType="all",
)
q10 = stats["quantiles"][0.1]
q50 = stats["quantiles"][0.5]
member_std = stats["std"]
```

The request key is singular `quantile`; this method's output key is plural `quantiles`. Use numeric probabilities; Boolean requests for quantiles are refused.

These are **uncorrected block-member** statistics. They are not the Linear-corrected quantiles exported by the benchmark. With repeated trees, public `predictStat` averages within each block first; the benchmark's distribution tables use their explicitly selected raw/adjusted tree contributions. For L>1, do not silently treat those collections as identical.

Specify `treeType="all"` to select the full member set. `0` and `1` select alternating groups; the default `-1` warns and selects group 0 for legacy compatibility.

Statistics are requested by **key presence**: for compatibility, `{"std": False}` still requests `std`. Omit a key to omit that statistic.

The helper uses population standard deviation (ddof=0) and NumPy linear quantiles. A few quantiles do not constitute a continuous probability-density estimate.

### Public local-linear statistics

```python
linear_stats = model.predictStat(
    Q,
    {"mean": True, "median": True, "std": True,
     "quantile": [0.1, 0.3, 0.5, 0.7, 0.9]},
    treeType="all",
    prediction="linear",
    ridge=0.0,
    condition_limit=1e10,
    return_diagnostics=True,
)
mean_linear = linear_stats["mean"]
median_linear = linear_stats["median"]
width_linear = linear_stats["std"]
q10_linear = linear_stats["quantiles"][0.1]
fallback = linear_stats["diagnostics"]["fallback"]
gradient = linear_stats["diagnostics"]["gradient"]
condition = linear_stats["diagnostics"]["condition"]
```

Fit with `store_leaf_stats=True`. This new mode requires explicit
`treeType="all"`; `-1`, `0` and `1` are refused with an explanatory error.
Legacy mean-mode selection and its `-1` warning remain unchanged. The explicit selector avoids silently using a half forest in one mode and a full forest in the other.

One fit per query supplies the canonical `predictLinear` intercept and gradient.
For each tree, form `u = leaf_value - gradient @ (leaf_centroid - query)`.
Average these corrected values over repetitions **within each block**, then
calculate median, population std (`ddof=0`), quantiles and optional trimmed means
across blocks. The returned mean is the fit intercept, preserving its arithmetic.
Median uses midpoint averaging; quantiles use NumPy's `method="linear"`.
With one iteration, these statistics match the existing benchmark's Linear
columns. With multiple iterations, the benchmark's pooled tree-member collection
is different: do not compare it as though it were the same distribution.

Fallback leaves the block representatives uncorrected and reports NaN gradients.
`condition_limit` and `ridge` are passed to the same regression owner as
`predictLinear`. Optional diagnostics are separate from requested statistic arrays.
Omit `return_diagnostics` for a flat dictionary of requested statistics only.
Unknown statistics, Boolean quantile probabilities and `std2` are refused;
no fitted-mean error/SE is introduced. `std` is a descriptive corrected-member
width, not an automatically calibrated response sigma or mean uncertainty.
No smearing or convolution is enabled by this switch.

Requests for member statistics reuse the bounded combined engine with a 64 MiB transient-array planning budget per query batch. Corrected values are formed tree by tree, without a query-by-tree-by-feature offset tensor. The estimate includes tree IDs/values, block representatives and statistic work copies, but is not a hard allocation or total RSS cap. Mean-only and diagnostic-only requests reuse `predictLinear` and its configured fit batches. Existing tree-selection workers remain; there is no outer query-batch parallel scheduler.

## 7. Deterministic parent weighting and coordinate degrees

```python
local = model.predictLocalConvolution(
    Q,
    sigma=[0.02, 0.02, 0.01, 0.0],
    degrees=[1, 1, 1, 0],
    parent_levels=1,
    ridge=0.0,
    chunk_rows=128,
    max_working_mb=16.0,
)
parent_mean = local["mean_parent_convolved"]
local_mean = local["mean_local"]
local_convolved_mean = local["mean_local_convolved"]
mass = local["retained_mass"]
local_fallback = local["fallback"]
```

This path uses Gaussian probabilities integrated over descendant leaf **regions**, not a Gaussian evaluated only at centroids. For independent coordinate errors, a region's mass is a product of one-dimensional CDF differences. Zero sigma is handled as deterministic selection in that coordinate.

Each tree's descendant weights are normalized by the retained Gaussian mass within its selected ancestor; normalized sufficient statistics are then combined across trees.

- `degrees[j]=0`: exclude coordinate j from regression.
- `1`: include its linear term.
- `2`: include linear and quadratic terms.
- No coordinate interaction terms are included.
- `parent_levels=0`: selected leaf only; `1`: its parent; larger values ascend and saturate at the root.
- Parent depth can limit neighborhood expansion, but cost also depends on descendant count and geometry.

| Return key | Meaning |
| --- | --- |
| `mean_parent_convolved` | Mean of per-tree parent-normalized leaf responses |
| `mean_local` | Weighted polynomial intercept at the query |
| `mean_local_convolved` | Gaussian expectation of the fitted polynomial: adds coefficient × sigma² for each quadratic term |
| `gradient`, `curvature` | Local first and diagonal second derivatives; excluded coordinates are zero when fit succeeds |
| `retained_mass`, `minimum_retained_mass` | Average and minimum retained parent mass over trees/iterations |
| `fallback`, `condition` | Full-fit fallback flag and condition diagnostic |
| `local_half_A/B` and matching fallback/condition keys | Separately solved half-fit diagnostics, not independent training-refit errors |
| `parent_variance_raw` | Signed paired-variance candidate for the parent-weighted mean; not a validated Local SE |
| `descendant_pairs` | Query–descendant work count |

Parent weighting is **conditional on retained parent support**. It is not full Gaussian convolution unless all relevant Gaussian support is included. The fitted-polynomial expectation in `mean_local_convolved` is also a different object from integrating the full tree predictor.

A rank/condition failure uses the parent-weighted mean as fallback; inspect flags as well as condition numbers. Local/convolved statistical-error calibration is unresolved. No public local-quantile result is returned by this method.

## 8. Stochastic augmentation remains a separate option

`fit(X, y, augment=True)` independently jitters each tree's training inputs using configured `smear_sigma`. Targets and memberships are unchanged.

`predict(Q, augment=True, random_state=123)` jitters the query separately for each tree. An explicit seed permits replay. Without a seed, successive augmented predictions advance a private random stream.

Training augmentation and prediction smoothing are not interchangeable. Deterministic prediction weighting does not reproduce a retrained augmented forest. Smearing does not clip coordinates to observed input bounds.

Response widths exported in the normal benchmark remain summaries of the designated **unsmoothed** raw/corrected members; they are not replaced with a convolved mixture width.

## 9. Optional OOF noise model

The fixed-block path supports `fit_noise=True` and a separate `noise_options` dictionary. Five held-out folds produce signed squared-residual targets after subtraction of a fitted-mean variance candidate. A separate RF models those targets.

Then `predictUncertainty(Q)` returns `mean`, `reducible_std`, `irreducible_std`, `irreducible_var_raw`, `predictive_std` and `metadata`.

This can be expensive. Raw signed noise targets can contain squared model bias. The historical mode refuses this path in the documented version. Grouped/nonuniform-weight uncertainty requires explicit experimental handling in supported paths.

## 10. Benchmark/export workflow and established column names

Use the existing `benchmarks/benchmark_forest_raw.py` from the exploration tools when available. Its options select the requested statistics; the private fused engine is an implementation detail, not a user API to copy.

| CSV family | Interpretation |
| --- | --- |
| `predict_mean_Mean`, `predict_mean_Linear` | Plain and centroid-linear means |
| `gradient_A/B/C/D`, `linear_fallback`, `linear_condition` | Baseline Linear diagnostics |
| `predict_tree_std_Mean/Linear/RF` | Designated raw/corrected member width |
| `predict_median_*`, `predict_quantile10/30/50/70/90_*` | Median and five requested quantiles for the corresponding member collection |
| `predict_statistical_variance_Mean`, `predict_statistical_std_Mean` | Plain-mean signed variance and displayed standard deviation |
| `predict_mean_ParentConvolved/Local/LocalConvolved` | Additional means described above |
| `local_gradient_*`, `local_curvature_*` | Additional local derivatives |
| `predict_statistical_std_Linear/Local/LocalConvolved` | NaN placeholders in this benchmark; not implemented calibrated errors |

Preserve naming conventions for existing ADF drawing code. Compute simple residuals and differences as aliases rather than adding redundant export columns.

`function_value`, `latent_function_value` and `truth` refer to different reference targets in noisy-input experiments. Read the case setup before interpreting residuals. Gaussian quantile-gap checks use `sigma_eff * norm.ppf(p)`, with a justified case-specific sigma; 1.0029 is not a universal variance for curved functions.

A small existing benchmark setup uses 20000 training / 5000 evaluation rows, `128x1`, one replica and one worker. Larger scans require a separate resource decision. Request `--quantiles on` explicitly and probabilities `0.1 0.3 0.5 0.7 0.9`. Use `--profile on` when a profile is required. Per-tree NPZ persistence is disabled in the documented normal workflow.

## 11. Performance and memory

The benchmark's combined request can reuse selected leaf IDs for mean, variance, linear arithmetic, member summaries and convolution. The public linear-statistics call now shares one traversal for its requested outputs. Separate public calls still perform separate traversals; no persistent query-result cache is promised.

Batching limits temporary work. `max_working_mb` is **not a total RSS limit**. Model storage, geometry caches, outputs, input conversion, quantile work arrays and worker activity coexist. Geometry caches can also affect serialized model size. Generic `predictStat` uses its own helper chunk limit.

The reduced alma2 shared-path comparison reported 1.17× over an already optimized S1 baseline. Larger gains against earlier references include other changes. The 10× objective was not achieved.

## 12. Before interpreting real-data results

- Confirm the source revision, sampling mode, actual fraction and repetitions.
- Preserve the input schema, units, row-order policy and grouping assumptions.
- Inspect local fallback rates, gradients, conditioning and retained Gaussian mass.
- Distinguish errors against a measured-input function, latent function and conditional-response truth.
- Validate fitted-mean uncertainty using independent training refits and quantiles with held-out responses.
- Treat finite-sample fitted-width effects, response-dependent tree selection, curvature and boundaries explicitly.
- Retain signed variance diagnostics and report clipping.
- Test persistence/readback on the intended versions; a serialization portability guarantee is not established here.

The noiseless affine example is an algebraic sanity check. It does not replace scientific validation on the intended detector data.


## 13. Parallel public linear statistics

The optional query scheduler processes disjoint query-row batches. Each worker
uses all trees and computes the canonical local-linear fit and all requested
statistics for its rows. Fitted trees are shared read-only; the scheduler does
not make a forest copy per worker. Inner tree selection uses one job to avoid
nested tree and query pools. Outputs retain their original positional order,
including DataFrames with duplicate indices.

```python
stats = forest.predictStat(
    X_query,
    {"mean": True, "median": True, "std": True,
     "quantile": [0.1, 0.3, 0.5, 0.7, 0.9]},
    treeType="all", prediction="linear",
    prediction_jobs=8, chunk_rows=12500, max_working_mb=3200,
    return_diagnostics=True,
)
```

Fit with `store_leaf_stats=True`. These scheduling options are keyword-only and
apply only to `predictStat(..., prediction="linear")`. They do not enable
smearing or convolution and do not change the statistical definitions.

| Option | Meaning |
| --- | --- |
| `prediction_jobs` | Positive query-worker count; `1` explicitly selects scheduled serial processing. No `-1`/automatic all-core setting. |
| `chunk_rows` | Requested maximum rows per task; the aggregate budget can lower it. The final batch can be shorter. |
| `max_working_mb` | Aggregate transient-array planning budget in MiB, shared across query workers. It excludes the fitted forest, full inputs, final output arrays, runtime and unrelated calls. |

When **all three options are omitted**, the existing prediction path and its
defaults remain unchanged. Supplying any option enables the scheduler. Omitted
scheduled settings then use one query worker, the fitted `prediction_chunk_rows`
setting, and a conservative 256 MiB aggregate planning budget. Constructor
`n_jobs` continues to control existing fit/tree-processing paths; it does not
implicitly select the new query-worker count. `predictLinear` and other public
prediction methods retain their existing scheduling.

The planner jointly limits worker count and rows per task. For B blocks, L
repetitions and d inputs, its conservative member-path ledger is
`8 * (3*B*L + 3*B + 3*d*d + 8*d + 16)` bytes per query, multiplied by 1.3
headroom. It also bounds the number of submitted, running and completed but
unconsumed tasks by the effective worker count. Completed tasks retain no
batch-result arrays. A failed worker propagates its exception; partial results
are not returned. Running tasks finish during executor cleanup.

This budget is an **estimate, not a hard allocation or RSS ceiling**. Actual
memory depends on NumPy/native workspaces, model size and requested outputs.
Concurrent prediction calls each have their own budget. Small budgets may
force inefficient batches. Increase the explicit budget only with sufficient
host memory. The example's 3200 MiB setting is for a large workload, not a new
automatic default. Limit native BLAS/OpenMP threads when using several query
workers; the model does not change process-global native-thread settings.

Serial and threaded outputs preserve the schema and use the same regression
and statistics reducer, including ridge, condition gate and fallback. In the
regression fixtures, the same batch boundaries give bit-identical outputs for
one or more query workers. Changing boundaries (another `chunk_rows`, budget
or query count) can change population standard deviation and trimmed mean at
floating-point rounding level, most often for a single-row batch. Reviewed
fixtures showed absolute differences up to 9e-16 (std) and 4e-15 (trimmed mean).
The unscheduled path behaves the same when `prediction_chunk_rows` changes.
Mean, median, quantiles and diagnostics were bit-identical in all tested
layouts. These are tested acceptance criteria, not guarantees for every
dataset; the estimator definitions are unchanged.

Public API measurement on alma2: 100,000 training rows and 100,000 queries,
512x1, four inputs, native threads=1, 3200 MiB scratch estimate. Eight workers
with 12,500-row batches took 2.08 s versus 7.48 s for one scheduled worker
with 6250-row batches (3.60x combined batch-size/worker improvement).
Four workers with 12,500-row batches took 2.64 s; increasing from four to
eight workers at that same batch size gave 1.27x. The sampled process RSS
peak with eight workers was 2908 MiB. These are single-run measurements.

The measured benchmark prototype achieved 4.21x prediction speedup on one host
with 400,000 training and query rows, 512x1, four inputs, eight workers and
12,500-row batches (35.82 s serial versus 8.51 s threaded). This is prototype
evidence, not a universal speed guarantee or a timing measurement of every
installed revision. Validate the public implementation on your host.
