# Prior-Art Ledger — CFEDemands (`cfe`)

> Standing repo ledger (per the `prior-art-ledger` skill): the machinery,
> definitions, and invariants already in force, so a task neither reinvents what
> exists nor contradicts a local definition. Living + git-tracked — edit in place;
> the commit history is the journal. `§N` are the citations used in code comments
> and verification ("OK, anchored on §N"). For a specific task, restate it and its
> reuse decisions at the top of §1/§5.

**Search tier used:** ripgrep over the Org source of truth (`Empirics/*.org`) + the tangled `cfe/*.py`.

## §1 Repo, restated
Current task (2026-12-13, branch `feature/sdf-and-lambda-from-w`). New
`Regression` fits use joint household and item effects. The earlier
common-intercept fit remains available with `w_estimator='legacy'`.
See the agent project's `ledgers/2026-12-13-joint-default.org` for the
adoption decision and tests. Earlier simulation results here concern
the common-intercept fit.

Previous task (2026-12-09, branch `feature/sdf-and-lambda-from-w`): from the
estimated `w` and `pi`, deliver each household's real SDF `exp(-k*dw)`, its
nominal SDF `exp(-k*dw - dpi)` and `lambda` in levels, each with the antilog
that suits its use and a sampling variance that is exact for the pipeline given
`beta`. Of what existed, three things change value, all by Ethan's decision of
2026-12-09: `Regression.pi_se`, which since `13a2aca` is the square root of
`pi_var()` (see §4), and `predicted_lambda()` called with no estimator, which
since `e70f0ef` is the unbiased estimate and no longer `exp(-w + v/2)` with the
HC0 variance (that number is `np.exp(-r.w + r.w_se(cov='hc0')**2/2)`), and
`Regression.w_se()` called with no `cov`, which since `c5700c0` is the per-good
estimate (`'good'`) and no longer HC0 with a DeprecationWarning; the function
`w_var` follows since `9b641f2`, and raises a ValueError naming `cov='hc2'` for
residuals without `t` and `m` on their index, which `'good'` needs.
`Regression.w`, `pi` and the default solver are as they were. The charter, the
Monte Carlo record and the reviews are in the agent project
(`CFEDemands_agent`: `charters/2026-12-08-sdf-and-lambda-from-w.org`,
`scratch/2026-12-08-sdf/`, `handoffs/2026-12-09-status.org`). 93 tests pass at
`9b641f2` (70 at `master` `b482b85`); line numbers in the rows added to §2 are
as of `0862bc4`, except those of `cfe.bootstrap`, which are as of `d0021d5`. Checked on Python 3.12 / pandas 3.0.0 /
NumPy 2.4.1; pandas 3 differences are listed in issue #14.

Added to that task on 2026-12-09 (`d0021d5`): `cfe.bootstrap`, a bootstrap of
the whole estimator, for standard errors that include the estimation of `beta`
(issue #18). It is a module beside `Regression`, not a method of it, by Ethan's
decision; `Regression` gained two slots (`draws`, `draw_counts`) and `get_pi()`
leaves a `pi_se` alone when `attrs['pi_se'] == 'bootstrap'`. Nothing an existing
call returns has changed. 103 tests pass; `test_bootstrap.py` also under
pandas 2.3.3 / NumPy 1.26.4.

Earlier task (2026-09-16, branch `feature/prepare-data-scoring`): repair
`prepare_data`'s ineffective early support filter and irreversible household
deletion, expose preparation exclusions, and score additional households using
the fitted CFE parameters without refitting. Preserve the existing `get_w`
estimator, normalization, and the complete-covariance goods-selection heuristic.
Design context: `../LSMS_Library/SkunkWorks/cfe_aggregation.org`, especially
"Preparation and scoring in CFEDemands". Baseline after tangling: 42 tests pass.
Implemented and reviewed on 2026-09-16: 67 tests pass (25 new), with the same
pre-existing divide-by-zero log warning in `test_artificial_data`. Reproduce:

```sh
(cd Empirics; ../tangle.sh regression.org)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="$PWD" .venv/bin/python -m pytest cfe/test/ -q
```

Checked on Python 3.11 / pandas 3.0.0 / NumPy 2.4.1. A separate probe exercised
the legacy pandas `stack` fallback; this was not a full older-pandas suite.

CFEDemands (import `cfe`, pypi `CFEDemands`) estimates the **Constant Frisch
Elasticity (CFE)** demand system: from consumption-expenditure panels it recovers
household **marginal utility of expenditure λ** (welfare `w = -log λ`) and
good-specific **Frisch elasticities β**. It is the engine nearly every research repo
calls. Lower-level demand/curvature math is delegated to **`consumerdemands`** (the
`Demands` repo). Literate: the Org is the source of truth; `cfe/*.py` are gitignored
tangled artifacts.

## §2 Existing machinery — REUSE these, don't reinvent
Locations cite the Org source of truth (R.org = `Empirics/regression.org`,
E.org = `Empirics/cfe_estimation.org`); the tangled `cfe/*.py` mirror them.

| symbol | where | what it does | tested? |
|--------|-------|--------------|---------|
| `cfe.regression.Regression` | R.org:1285 | estimation object (construct from `y`,`d`; runs `prepare_data` in `__init__`) | `cfe/test/test_regression.py` |
| `Regression.get_beta()` | R.org:1404 | Frisch elasticities β (+ bootstrap SE) | test_regression |
| `Regression.get_w()` | R.org:1538 | welfare `w = -log λ` | test_regression |
| `Regression.demand_parameters()` | R.org:3765 | Calibrate at `reference_prices`, defaulting to the geometric price proxy. Hold alpha fixed when changing evaluation prices `p`. | `test_demand_parameters.py` |
| `Regression.relative_risk_aversion()` | R.org:3928 | **R_λ(x) curvature**, returns a callable delegated to `consumerdemands.demands.relative_risk_aversion` | `test_demand_calibration_at_unit_prices` compares to the numerical derivative of fitted outlays |
| `Regression.indirect_utility()` | R.org:3878 | indirect utility via `consumerdemands` | `test_fitted_basket_with_price_and_item_effects` |
| `Regression.predicted_expenditures()` | R.org:1822 | predicted expenditures | test_regression |
| `Regression.graph_beta()` | R.org:1925 | canonical β plot | — |
| `w_var(e,beta,cov=...)` · `w_cov(e,beta)` | R.org:698 · 901 | welfare-uncertainty inference; `cov='hc2'` is leverage-corrected (HC0 biased low); `w_cov` → factored `WCov` for generated-regressor propagation | `cfe/test/test_w_var.py` |
| `cfe.read_pickle(fn)` · `Regression.to_pickle(fn)` | R.org:2144 · 1359 | (de)serialize a fitted result, including preparation diagnostics/settings; on-disk artifacts are **`.rgsn`** | `test_preparation_scoring.py`, including legacy dictionaries |
| `cfe.dgp` (`prices`,`expenditures`,`geometric_brownian`) | E.org | synthetic test-data generator (pandas; post-xarray) | `cfe/stochastic_test/` |
| `_prepare_inputs`, `prepare_data` | R.org:1030,1070 / `code:data_preparation` | normalizes input, sums duplicate expenditures stably in log space, matches characteristics, filters rows/goods, reports exclusions | `test_regression`, `test_preparation_scoring.py` |
| `drop_columns_wo_covariance` | E.org:278 | greedy complete-covariance support filter; admits marginal counts **equal** to `min_obs` | `test_drop_columns_wo_cov.py` |
| `Md_generator`, `Ed`, `Regression.get_gamma_d` | R.org:229,354,1511 | linear controls use fitting-sample centering and an overwritten `Constant` column; `gamma` retains coefficients | `test_regression`, frozen-control tests in `test_preparation_scoring.py` |
| `Regression.get_w`, `cfe.joint.JointW` | R.org:2985,7112 | joint least squares on observed reports, conditional on controls and loadings | `test_joint.py` |
| `Mpi`, `estimate_w` | R.org:582,669 | legacy common-intercept fit on market-demeaned reports | `test_sdf.py` |
| `_JointMap`, `JointWCov`, `cfe.sdf.SDF` | R.org:7272,7415,4136 | report weights for welfare, prices, real, nominal and within ratios | `test_joint_sdf_dense`, `test_joint_sdf_coverage` |
| `Regression.score_w` | R.org:3035 | scores additional households with fitted controls and market-item offsets, using the original item-count cutoff by default | `test_preparation_scoring.py`, `test_joint_default_and_saved_estimators` |
| `predict_y`, `Regression.get_predicted_log_expenditures` | R.org:999,1695 | predicts expenditures for fitted welfare; does not infer welfare for additional households | `test_regression` |
| `dgp.welfare_panel`, `price_panel`, `implied_indices`, `frisch_panel` | E.org:2592–2640 | panels of log expenditures with known `beta`, `w`, `pi`, `A` and prices; errors normal, persistent, heavy-tailed, contaminated, or supplied (`e=`) | `cfe/test/test_dgp.py` |
| `estimate_w(..., solver='closed_form')`, `Regression(w_solver=)` | R.org:582,669 | choice of numerical solver for legacy fits only | `test_sdf.py::test_closed_form_matches_lsqr` |
| `_WStage`, `w_acov`, `level_var` | R.org:1277,1489,1580 | the w-stage as a linear map of the errors: variance of `w` and of its change over `lag` periods, with the intercept's (shared) error, its covariance with the household's own, and the centering by good | `test_sdf.py::test_variances_exact` (equal to `L Sigma L'` to 1e-8), `::test_variances_match_simulation` |
| `pi_var`, `Regression.pi_var` | R.org:1526,3220 | sampling variance of `pi`; `Regression.pi_se` is its square root at the defaults (see §4) | `test_sdf.py` (exact, simulation, least-squares special case) |
| `log_sdf`, `sdf_var`, `sdf_mean_var`, `Regression.sdf` | R.org:1616,1655,1754,3297 | log SDF (real or nominal) between `lag` periods earlier and now, its variance by part (`own`, `common`, `cross`, `centering`), the variance of its market-period mean, and the antilog | `test_sdf.py` |
| `antilog`, `Regression.predicted_lambda(estimator=)` | R.org:2009,3227 | `exp` of an estimated log: `'unbiased'` `exp(x - v/2)` (the default, of `sdf` too), `'posterior'` (normal prior within market-period, leave-one-out, shared error corrected), `'naive'`, `'flat'` | `test_sdf.py::test_antilog`, `::test_regression_methods` |
| `split_goods_check`, `cross_good_autocov`, `goods_scatter_var` | R.org:1797,2125,1937 | diagnostics from the data alone: a placebo for the variance and the antilog from random halves of each household's goods; autocovariances of `w` free of sampling error; a goods-scatter benchmark for market-period means | `test_sdf.py` |
| `cfe.bootstrap.bootstrap`, `Draws` (`get`, `point`, `se`, `cov`, `attach`), `combine`, `from_regression` | R.org:4326,4441,4549,4541 | resamples `r.y` and `r.d`, refits a `Regression` on each sample with the settings in `r.attrs`, records `beta`, `pi` and a caller's `statistic(r, origin)`; draw `k` is a function of the data, the seed and `k`; `attach` puts `beta_se`, `beta_V`, `pi_se`, the draws and the counts into the `Regression` | `cfe/test/test_bootstrap.py` (mechanics); coverage in §4 |
| `cfe.bootstrap.Resampler`, `panel`, `repeated_cross_sections`, `resample` | R.org:3992,4587 | a sample design for resampling: units drawn whole within strata; a sample is the data with each unit repeated by its count, and the stored counts rebuild it | `test_bootstrap.py` |
| `estimate_beta(return_se=True)`, `Regression.get_beta(compute_se=True)` | R.org:458 | Legacy bootstrap of residual rows within `(t,m)`, with first stage held fixed. Since `5f1eb66`, divide IQR by 1.3489795 to estimate Gaussian dispersion. Covariance uses draws directly. The stopping rule still often gives about 31 unseeded draws (issue 16). For reproducible panel inference use `cfe.bootstrap`. | `test_legacy_beta_se_on_fixed_draws` |
| `validate`, `Regression.validate` | R.org:2369,2993 | per-good regression of `y` on the four fitted components; a diagnostic of orthogonality, all ones when every good is observed, the only characteristic is a constant and there are three market-periods or more; NaN (with a warning) for a coefficient it does not identify | `cfe/test/test_validate.py` |

Curvature / prudence / RRA and all demand evaluation **live in `consumerdemands`**
(`../Demands/consumerdemands/{_core,frischian,marshallian}.py`); `cfe` wraps them.
Do **not** hand-roll R_λ / CV² / share-weighted curvature from primitives.

## §3 Definitions & conventions in force
- **λ** = marginal utility of expenditure; **w = -log λ** (welfare; bigger = better / less scarce).
- **β_j are FRISCH elasticities, NOT income elasticities.** Identified up to scale; a single β_j above/below 1 is **not** meaningful in isolation — only the **dispersion** across goods is interpretable.
- **Indices:** i households · t periods · m markets · j goods · k characteristics; cell `c=(i,t,m)`.
- **Demand calibration (issue 19):** With zero translation and positive beta, match the fitted reference log outlay `a = gd + mean(pi + Ar)` at lambda one. Use `log(alpha) = (a - (1 - beta)*log(p0))/beta` for reference prices p0. The geometric proxy `p0 = exp(mean(pi + Ar))` is a normalization. ConsumerDemands takes evaluation prices, which must not enter that calibration. See `ledgers/2026-12-14-demand-calibration.org` in the agent project.
- **Results are `.rgsn` files, read with `cfe.read_pickle`, never raw `pickle.load`.** Don't give a results file a `.pickle` extension.
- **Literate:** edit the `.org`, then `make tangle`; `cfe/*.py` and `cfe/test/*.py` are gitignored build artifacts — editing them directly is wrong (`make clean` deletes them).
- Decomposition `y = pi_tm + A(r)_tmj + beta_j w_itm + gamma d + e`, with **A(r) ⊥ beta by construction** (welfare already orthogonal to relative prices).
- **`w` is real; `pi` carries the price level.** With known prices the wave mean of `k*w` moves one for one with real welfare and minus one for one with the price level, and `pi` moves with the price level. Real log SDF `-k*dw`; nominal `-k*dw - dpi`. An SDF is dated at the later period. `k` is the user's: curvature times whatever scale `beta` carries.
- **Which antilog.** `'unbiased'` when the result is averaged or is a dependent variable (Euler-equation moments); `'posterior'` when it is a household-level prediction or a regressor. Never `exp(-w)`: it overstates `lambda` by `exp(v/2)` on average (5 to 6% on designs with five goods a cell; 14 to 18% for the SDF at `k=1.2`).
- **`estimator='posterior'` is no better than its normal prior** (kept by Ethan's decision of 2026-12-09, with the limits documented in `889b57b`). With log `lambda` skewed to the left by 0.7 within market-periods, about what the Taimaka fit shows, predictions in the top tenth run 11% above the truth and the slope of truth on prediction is 0.88; skewed to the right by 1.4 it is worse than the naive antilog. As a regressor beside other covariates its prior should condition on them (`antilog(..., groups=)`). A prior that follows the shape (a normal mixture) was considered and not built (agent project, `scratch/2026-12-09-interface/`).
- **New variance functions default to `cov='good'`** (per-good covariances pooled over households, with their own persistence). `'hc2'` remains available and undercovers there (0.84 to 0.89 for nominal 0.95). Since `c5700c0` it is the default of `Regression.w_se()` too, and since `9b641f2` of the function `w_var` (Ethan, 2026-12-09). Inverse-variance weights from `'hc0'` or `'hc2'` standard errors are dominated by cells whose residuals happen to be small (an effective 70 to 80 of 5,856 cells on the Taimaka fit, against 5,154 with `'good'`).
- Households are the labels `i`; where a label appears in two markets in one period, a household is the pair `(i,m)`.
- **Where a standard error came from is recorded in `attrs`.** `attrs['pi_se']` is `'pi_var'` (beta known) or `'bootstrap'`; `attrs['beta_se'] == 'bootstrap'` and the recipe in `attrs['bootstrap']` (seed, resampler, settings, samples drawn again) when `Draws.attach` set them. The variances computed on request (`pi_var`, `sdf_mean_var`, `w_se`) take `beta` as known whatever is attached.
- **A bootstrap sample relabels households.** Each copy of a household has a new label `i`, since `prepare_data` adds the expenditures of rows that share `(i,t,m,j)`; `origin` maps the new labels back. Draw `k` uses `numpy.random.default_rng([seed, k])`.
- Default branch **`master`**; `gh` Projects-classic GraphQL is broken → use `gh api` REST.

## §4 Invariants & assumptions — the landmines
- **Estimate λ from FOOD ITEMS ONLY** (non-food has different recall/error variance — matters for the factor-analytic inference). Estimate **one** demand system across panels so λ's are commensurable.
- **`prepare_data` inclusion:** the early marginal filter and covariance helper both admit `count() >= min_obs` (30). Keep households with items `> min_prop_items * n_goods` (0.1), reconsidering the original matched rows whenever retained goods change. `alltm` defaults `True` in `__init__`, `False` in bare `prepare_data`. Entirely unavailable rows remain in diagnostics but cannot introduce a required market. Group categorical indices with `observed=True`; unused categories must not expand the sample. A finite zero log remains observed; non-finite logs are unavailable.
- **`estimate_w` coefficient extraction:** its joint design concatenates `(t,m)` and `(i,t,m)` columns. Pandas can truncate the mixed labels, so extract household coefficients from the solver array by position and attach `B.columns`. The estimator is unchanged and LSQR is still the default; `solver='closed_form'` (2026-12) computes the same estimates and is kept as an option by Ethan's decision. A multiple-market test recovers known scores directly, and a test holds the two solvers equal.
- **`Regression.pi_se` is `sqrt(pi_var())` since `13a2aca`; what `estimate_pi` returns is not a standard error of `pi`.** The old `pi_se`, still the second value `estimate_pi` returns, is the standard error of a mean of residuals and ignores that `w` was estimated from the same data: the Monte Carlo sd of `pi` is 3.2 to 4.5 times it, and its 95% interval covers 0.33 to 0.47 (issue #13). `get_pi` now sets `pi_se` from `pi_var()` and records `attrs['pi_se'] = 'pi_var'`. A fit pickled earlier holds the old value until `get_pi()` is called on it; read straight off the loaded object it is stale. Like `pi_var` it takes `beta` as known (next item).
- **The variance of a change in `w` is not the sum of two level variances** when a household-good's errors persist: at an autocorrelation of 0.5 the sum overstates it by 22%. Use `w_acov(lag=)` / `sdf_var`.
- **The new variances are conditional on `beta`.** For a household they survive `beta` being re-estimated (coverage 0.94). For market-period quantities (`pi`, wave means of the log SDF) they do not where `beta` is noisy: on the Taimaka-calibrated design coverage falls to 0.62–0.70, from a bias (noise in `beta` attenuates the wave mean of `w` and moves `pi` the other way), not from the spread. Also assumed: errors independent across goods (with the estimated cross-good correlation, wave-mean coverage 0.92–0.94) and, for the antilog corrections, normal errors (with resampled residuals 0.14% of bias remains in `lambda` and 0.7% in the SDF at `k=1.2`; outliers dominate SDF moments at that `k`, which `split_goods_check` shows from the data).
- **`cfe.bootstrap` gives the spread, not the centre.** With households redrawn in each of 100 replications and 40 draws in each (design calibrated to the Taimaka fit, nine goods), the spread of `pi` over samples was 0.98 (goods unreported at random) and 1.03 (as in that fit) times the bootstrap standard error and intervals about the mean of the estimator covered 0.943 and 0.934 (0.943 is the most 40 draws allow); `pi_var` was short by 4% and 11%. Where the goods a household reports are related to its `w`, `beta` is off the same way in every sample (issue #17) and no resampling of the data shows it. It is not a standard error for one household's `w`: the sd of a household's `w` over the draws it is in is about an eighth of its standard error.
- **The bootstrap holds the goods fixed by drawing again**, and says how often (`recipe['redraws']`, `recipe['lost']`; a warning past one sample in ten). On the fit that calibrates the simulations a third of household samples lose one good, whose pair with another sits two joint observations above `min_obs`; those draws are of samples in which the pair survives.
- **The bootstrap needs the right resampler and has no default.** `'panel'` draws labels `i`; `'repeated_cross_sections'` draws cells within `(t,m)` and leaves no household with a path, so nothing that follows a household can be computed from its samples. It refuses a fit it cannot reproduce from the object's own `y`, `d` and `attrs` (K-means controls; `get_beta(heteroskedastic=True)`).
- **`validate` reports; do not rescale estimates by its coefficients without reading the review.** Rescaling `beta` by the coefficient on `beta*w` lowers the residual sum of squares and, where error variances differ across goods, moves `beta` away from the truth (10.4 to 13.5 degrees in one step on the review's designs); repeated, the scale of `beta` does not converge. Review: agent project, `scratch/2026-12-09-rectify-review/review.org`. **`validate(rectify=True)` was removed in `8a47fd1`** (Ethan, 2026-12-09); it raises, and the constructor's `rectify` argument warns and stores nothing. Do not re-add it: a rewrite that re-derived `w` and the residuals was drafted and reviewed, and among three must-fix defects rescaling the constants in `gamma` made the rectified `w` depend on the units of expenditure (agent project, `scratch/2026-12-09-review2/report.md`). It is the per-good generalisation of the global-scale rectification below.
- **pandas 2 and 3:** Drop empty cells explicitly after stacking wide reports and linear residuals. Keep fitted predictions wherever controls exist. An unidentified record keeps its missing ID, and a singleton residual has zero variance under empirical resampling. See `test_missing_reports_on_stacked_input`, `test_closed_form_matches_lsqr`, `test_missing_id_stays_missing` and `test_singleton_residual_has_zero_variance`.
- **Scoring is conditional on a fitted model.** Preserve the beta scale, training control means and fitted offsets. Joint fits subtract `pi + Ar` for each reported item. Legacy fits recover the common offset from the training mean of `y - gamma_d - beta*w` by `(t,m)` and leave the post-fit `Ar` out.
- Joint levels require connected support and varying nonzero loadings. Normalize item effects against a constant and beta using reporter counts. For missing goods the common part of a score error varies across households. Apply the full joint map before the within projection. Legacy within still requires complete baskets.
- The estimator tag is stored in `r.attrs` and on joint `e3` residuals. Use the regression methods when possible. Untagged historical fits and raw residual arrays retain the common-intercept convention.
- **Scoring inherits the fitting cutoff.** `prepare_data` keeps households with `count > min_prop_items*len(goods)`, so the equivalent count is `floor(min_prop_items*J)+1`; `score_w` defaults `min_goods` to exactly that, computed from the same floating-point product, and raises if the fit does not record `min_prop_items`. Scores below that cutoff are conditional point estimates with no precision attached: on Uganda, sd(w) is 0.70 in the fitting sample against 1.11/1.44/2.15 at three/two/one good. Do not restore `min_goods=1` as the default (issue #11); a per-cell scoring variance is the outstanding piece.
- **Initial scoring scope:** linear numeric demographic controls, existing fitted goods and market-periods. Unsupported control methods must fail explicitly, and unsupported observations must have reported reasons. The scoring data must not estimate or recenter any common parameter. Conditional support diagnostics do not claim to include parameter-estimation or partition-selection uncertainty.
- **Do NOT re-add global-scale "rectification" (freeing `delta != 1`).** Investigated and rejected (issue #5 / PR #8): `estimate_pi` imposes `delta=1`; freeing it is a generated-regressor problem whose attenuation bias exceeds the effect.
- **Validating an SE for an estimated (generated) regressor needs a coverage Monte Carlo**, not a delta-method width check — correct first-order spread can coexist with ~0% coverage. This sank the delta-rectification prototype.

## §5 Reuse decision (standing guidance)
- **Extend** `prepare_data`: shared input normalization, inclusive support boundary, monotone removal of goods with households reconsidered from the original matched input, optional structured diagnostics. Preserve the default two-value return.
- **Reuse** `drop_columns_wo_covariance`: no replacement maximum-clique or welfare-optimal search in this task. Its heuristic remains a statistical-policy choice.
- Use `Regression.score_w` to score additional households against the fixed model with the offset for the recorded estimator.
- **Reuse** existing `w_var` / `w_cov` for their documented fitted-model inference; the first scoring interface reports point estimates and support/exclusion diagnostics. Broader scoring uncertainty belongs to the statistical evaluation work.
- Curvature / RRA / prudence / indirect utility → `Regression.relative_risk_aversion()` · `.indirect_utility()` (→ `consumerdemands`). **Never** hand-rolled.
- Read/write fitted results → `cfe.read_pickle` · `to_pickle` (`.rgsn`).
- Demand evaluation → `consumerdemands` via `cfe.demands`.
- Welfare-uncertainty / generated-regressor SEs → `Regression.w_se()` / `w_var(cov='good')` · `w_cov` (`cov='hc2'` where robustness to household-specific variances matters more than the noise of a variance built on a cell's own few residuals).
- For SDFs and lambda, use `cfe.sdf.SDF` or the regression methods. Reuse `_WStage` for the roster, reporting mask, lag pairs and pooled error estimates. Propagate the fitted effects with `_JointMap` on joint fits. The scalar `V22` formulas apply to legacy fits only. Analytic propagation conditions on beta. Use `cfe.bootstrap` for refits with estimated beta.
- Before trusting a variance or an antilog correction on new data, run `split_goods_check` on the fit.
- Standard errors that include the estimation of `beta`, for `pi`, `beta` and anything averaged over households → `cfe.bootstrap.bootstrap(r, resampler, statistic=...)`. **New**: nothing in the repository resampled the data and refitted; the older bootstraps resample residuals with the first stage fixed. It **reuses** `Regression` as it is (constructor, `prepare_data`, `get_pi`, the closed-form solver) and `to_pickle` / `read_pickle` for persistence, and adds no estimator. Do not write another loop around `Regression`; pass a `statistic` or a `Resampler`.

Verification: **OK (anchored on §2, §4, §5)**. Preparation reuses the greedy
covariance helper; scoring uses the existing fitted normalization and control
centering without refitting common parameters. No existing out-of-sample scoring
implementation was found in the formula/identifier search. Tests cover household
restoration, inclusive support, finite zero logs, stable duplicate sums, empty
input axes, training-score agreement, batch invariance, missing controls,
intercept-only controls, and `.rgsn` persistence. Synthetic scoring uses seed 451;
training agreement is checked at rtol=1e-8, atol=1e-9. No new uncertainty estimator
or coverage claim is introduced.

## §6 Open questions / known debt
- The semantic-curation proposal is at
  `../LSMS_Library/SkunkWorks/semantic_curation_proposal.org`.
  Selecting a statistically optimal fitting subset, generalized weighting,
  scoring unseen markets, and transferring categorical/K-means controls remain
  separate work; none are silently approximated by this scoring interface.
- **Uncertainty in `beta` for market-period quantities** (see §4): the spread is now available from `cfe.bootstrap`. Still open: the centre, that is the bias of `beta` where reported goods are related to `w` (issue #17), which the bootstrap reproduces in every draw; and `sdf_mean_var`, which still takes `beta` as known (a `statistic` passed to the bootstrap is the way round it).
- `cfe.bootstrap`: each draw's `get_pi()` computes a `pi_var` that is thrown away, about a fifth of a fit's time; K-means controls and `heteroskedastic=True` are refused; no stopping rule, by design.
- **Reporting and welfare:** Joint fits allow for item effects on the reported basket. This addresses the legacy common-intercept problem conditional on the fitted loadings. Evidence on selection into the pairwise covariances used to fit those loadings remains necessary (issue 17).
- `validate(GramSchmidt=True)` raises `TypeError` (`Md_generator` has no argument `Mp`), under pandas 2 as well.
- `goods_scatter_var` understates the sd of a wave mean by about a sixth when period-good effects are redrawn (ratio 1.20 to 1.25 in the diagnostics Monte Carlo); it is a benchmark, not a standard error.
- `_WStage` is rebuilt on every call of a `Regression` variance method; its `gamma()` is quadratic in the number of goods.
- Two `FIXME`s in `cfe_estimation.org` (dividing by a random variable; precision-weighted cross-market mean) — long-standing, not urgent.
- CI still on bitbucket-pipelines (rest of the ecosystem is on GitHub Actions).
