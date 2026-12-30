# Methods Card: Prophet Time Series Forecasting (`Prophet`)

> **Tier 2 Analysis Specification** — Documents the exact generative model, QML option dispatch, preprocessing, MAP and MCMC estimation algorithms, uncertainty intervals, simulated historical forecasts, plots, and quantified differences between `jasp-prophet` (`jaspProphetNeo`) and the reference R implementation (`jaspProphet` + `prophet 1.0`).

- **Analysis ID:** `Prophet`
- **Source:** `python/modules/jasp-prophet/src/jasp_prophet/_prophet_engine.py`, `prophet_analysis.py`, `plots.py`
- **Core Engine:** Pure-Python / `numpy` / `scipy` / `polars` exact implementation of Meta Prophet's `prophet.stan` (zero CmdStan, zero `prophet` PyPI, zero `pandas`, zero R runtime)
- **Reference R Implementation:** `jaspProphet` (`R/prophet.R`) + `prophet 1.0` (`stan/prophet.stan`, `rstan::optimizing`, `rstan::sampling`, `rstan::monitor`)

---

## 1. Statistical Model & Priors

Given sorted training timestamps $d_1 \le \dots \le d_T$ and observed responses $y_1, \dots, y_T$, Prophet rescales time to $t_i = (d_i - d_1) / t_{\mathrm{scale}} \in [0, 1]$ (where $t_{\mathrm{scale}} = d_T - d_1$ in seconds, or $1$ if zero) and rescales the response by $y_{\mathrm{scale}} = \max_i \lvert y_i - f_i \rvert$ (defaulting to $1$ if zero), with optional saturating minimum (floor) $f_i$ for logistic growth and $f_i = 0$ otherwise:

```math
\tilde{y}_i = \frac{y_i - f_i}{y_{\mathrm{scale}}},
\qquad
\tilde{C}_i = \frac{C_i - f_i}{y_{\mathrm{scale}}},
\qquad
\tilde{y}_i \sim \mathcal{N}\!\left(\mu_i,\, \sigma_{\mathrm{obs}}^2\right),
\tag{1.1}
```

where the mean structure decomposes into piecewise trend $g(t_i)$ plus additive and multiplicative Fourier seasonalities and external covariates in design matrix $X \in \mathbb{R}^{T \times K}$ with binary mode indicators $s_a, s_m \in \lbrace 0, 1 \rbrace^K$:

```math
\mu_i = g(t_i)\Bigl(1 + X_i (\beta \odot s_m)\Bigr) + X_i (\beta \odot s_a).
\tag{1.2}
```

Let $t_c = (t_{c,1}, \dots, t_{c,S})$ denote the $S$ trend changepoints and $A \in \lbrace 0, 1 \rbrace^{T \times S}$ be the changepoint indicator matrix with $A_{i,j} = \mathbb{I}(t_i \ge t_{c,j})$.

- **Piecewise linear trend (`growth = "linear"`):**
```math
g(t) = (k + A\delta) \odot t + \bigl(m + A(-t_c \odot \delta)\bigr) = k t + m + B\delta,
\qquad
B_{i,j} = A_{i,j}(t_i - t_{c,j}).
\tag{1.3}
```

- **Piecewise logistic trend (`growth = "logistic"`):** With segment rates $k_0 = k$, $k_s = k + \sum_{r=1}^{s} \delta_r$ and continuity offsets $m_0 = m$, $\gamma_s = (t_{c,s} - m_{s-1})(1 - k_{s-1}/k_s)$, $m_s = m_{s-1} + \gamma_s$:
```math
g(t_i) = \frac{\tilde{C}_i}{1 + \exp\!\bigl(-k_{s(i)}(t_i - m_{s(i)})\bigr)},
\qquad
s(i) = \sum_{j=1}^{S} A_{i,j}.
\tag{1.4}
```

- **Fourier seasonalities:** For a custom seasonality of period $P$ days and Fourier order $N$, columns are evaluated at $u_i = d_i / 86400$ (days since `1970-01-01 UTC`):
```math
\bigl[\sin(2\pi n u_i / P),\; \cos(2\pi n u_i / P)\bigr]_{n=1}^{N}.
\tag{1.5}
```

- **Priors (identical to `prophet.stan`):**
```math
\begin{aligned}
k &\sim \mathcal{N}(0, 5^2), &
m &\sim \mathcal{N}(0, 5^2), &
\delta_s &\sim \mathrm{Laplace}(0, \tau), \\
\sigma_{\mathrm{obs}} &\sim \mathcal{N}_+(0, 0.5^2), &
\beta_j &\sim \mathcal{N}(0, \sigma_j^2).
\end{aligned}
\tag{1.6}
```

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `dependent`, `time` | `dependent`, `time` | `""`, `""` | Scale response $y$ and date/datetime column (supports ISO strings, `pl.Date`, and `pl.Datetime`). |
| `changepoints`, `historyIndicator` | `changepoints`, `history_indicator` | `""`, `""` | Strict `0`/`1` indicators for manual changepoints and training-set inclusion mask. |
| `growth`, `carryingCapacity`, `minimum`, `logisticGrowth*` | `growth`, `carrying_capacity`, `minimum`, `logistic_growth_*` | `"linear"`, `""`, `""`, `0.0`, `0.0` | Linear Eq. `(1.3)` or logistic Eq. `(1.4)` with column or constant bounds enforcing $C_i > f_i$. |
| `maxChangepoints`, `changepointRange`, `changepointPriorScale` | `max_changepoints`, `changepoint_range`, `changepoint_prior_scale` | `25`, `0.8`, `0.05` | Places $S = \min(\text{max}, \lfloor T \cdot \text{range} \rfloor - 1)$ changepoints via `np.rint(np.linspace(1, hist_size, S+1)[1:]) - 1` with Laplace scale $\tau$. Setting $\tau = 0$ fixes $\delta = 0$. |
| `estimation`, `mcmcSamples`, `ciLevel` | `estimation`, `mcmc_samples`, `ci_level` | `"mcmc"`, `1000`, `0.95` | `"map"` runs exact split-variable L-BFGS-B; `"mcmc"` runs 4-chain adaptive NUTS (`warmup = iter // 2`, `keep = iter - warmup`) with equal-tailed CrIs. |
| `predictionIntervalLevel`, `predictionIntervalSamples` | `prediction_interval_level`, `prediction_interval_samples` | `0.80`, `1000` | Prediction ribbon width and Monte Carlo draws for MAP (1 draw per MCMC iteration in MCMC mode). |
| `covariates`, `assignedCovariates` | `covariates`, `assigned_covariates` | `[]`, `[]` | Extra regressors with prior SD $\sigma_j$, sample standardization (`ddof = 1`), and `"additive"` / `"multiplicative"` mode. |
| `seasonalities` | `seasonalities` | `[]` | Custom Fourier series (`period`, `unit`, `priorSigma`, `fourierOrder`, `mode`); units convert to days via `secs = 1/86400`, `mins = 1/1440`, `hours = 1/24`, `days = 1`, `weeks = 7`, `years = 365`. |
| `predictionType`, `periodicalPrediction*`, `nonperiodicalPrediction*` | `prediction_type`, `periodical_prediction_*`, `nonperiodical_prediction_*` | `"periodicalPrediction"`, `0`, `"days"` | Future forecast grid (`make_period_steps` or `make_range_sequence`); calendar-exact year increments for `"years"`. |
| `savePredictions`, `predictionsDatasetTitle` | `save_predictions`, `predictions_dataset_title` | `False`, `""` | Sandbox-safe NEO replacement for `FileSelector`; emits a live linked dataset via `report.output_dataset("predictions", ...)`. |
| `crossValidation*`, `performanceMetrics*` | `cross_validation*`, `performance_metrics*` | `False`, `"days"`, `3`, `1`, `9` | Simulated historical forecasts (`generate_cutoffs` + refit per cutoff) and rolling-window-0 `MSE`, `RMSE`, `MAPE`. |
| `changePointTable`, `historyPlot*`, `forecastPlot*`, `seasonalityPlots`, `covariatePlots`, `msePlot`, `rmsePlot`, `mapePlot`, `changepointPlot`, `posteriorPlot` | Matching snake-case fields | `False` / `[]` | Tables and 8 theme-free Vega-Lite v6 plot families. |

---

## 3. Estimation, Uncertainty & Caching Architecture

1. **Exact MAP Optimization (`_fit_map`):** Replaces $\lvert \delta_s \rvert$ with exact non-negative split variables $\delta_s = \delta_s^{+} - \delta_s^{-}$ ($\delta_s^{+}, \delta_s^{-} \ge 0$, $\lvert \delta_s \rvert = \delta_s^{+} + \delta_s^{-}$) and $\sigma_{\mathrm{obs}} \ge 10^{-7}$. The resulting box-constrained objective is $C^\infty$ smooth with exact $O(T + S)$ reverse-mode analytic gradients for both linear and piecewise logistic trends, solved by `scipy.optimize.minimize(..., method="L-BFGS-B")` without the log-Jacobian (matching `rstan::optimizing(..., jacobian = FALSE)`).
2. **Multi-Chain Adaptive NUTS (`_fit_mcmc`):** Runs 4 seeded chains of Betancourt multinomial NUTS in unconstrained coordinates $(k, m, \eta = \log \sigma_{\mathrm{obs}}, \beta, \delta)$ including the exact $+\eta$ Jacobian, initialized from MAP with local Gauss–Newton curvature preconditioning, Stan windowed Welford diagonal mass-matrix adaptation, and Hoffman–Gelman dual averaging (`target_accept = 0.80`, `max_treedepth = 8`). Convergence diagnostics compute exact Vehtari et al. (2021) rank-normalized split $\hat{R}$, Bulk ESS, and Tail ESS via FFT autocovariance and Geyer's initial monotone sequence.
3. **Posterior Predictive Uncertainty (`predict_prophet`):** For horizons $T_{\max} > 1$, draws $N_{\mathrm{new}} \sim \mathrm{Poisson}(S (T_{\max} - 1))$ future changepoints uniformly on $[1, T_{\max}]$ with jump sizes $\delta_{\mathrm{new}} \sim \mathrm{Laplace}(0, \hat{\lambda})$ where $\hat{\lambda} = S^{-1}\sum_s \lvert \delta_s \rvert + 10^{-8}$, plus observation noise $\varepsilon \sim \mathcal{N}(0, (\sigma_{\mathrm{obs}} y_{\mathrm{scale}})^2)$. All credible and prediction intervals use exact R Type-7 quantiles (`jasp_stats.r_quantile`).
4. **Content-Addressed Step Caching (`@jasp.step(cache="auto")`):** Splits execution into five independent cached units: `prepare_prophet_data_step`, `fit_prophet_step`, `predict_prophet_step`, per-seasonality `predict_seasonality_step` (looped outside the step), and `cross_validation_step`. Toggling tables, plots, CI levels, or plot ranges reuses the fitted model in milliseconds. Cooperative cancellation is checked inside optimization, NUTS iterations, and cross-validation folds via `jasp.check_cancelled()`.

---

## 4. Tables, Plots & Guardrails

- **Tables:** `model_summary` (MAP estimates or MCMC Posterior Summary with Mean, SD, equal-tailed CrI, $\hat{R}$, Bulk ESS, Tail ESS), `covariate_summary` (emitted whenever extra covariates are assigned, using decoded display labels), `changepoint_table`, and `evaluation_table` (horizon-indexed MSE, RMSE, MAPE; skips MAPE with a footnote if $\min \lvert y \rvert < 10^{-8}$).
- **Plots (Vega-Lite v6):** History Plot (`_row_id` selectable), Overall Forecast Plot (prediction ribbon, line, optional `_row_id` data points, cap/floor, changepoint rules, training-cutoff dashed rule), Trend Plot, per-Seasonality Plots (pretty date formatting and `%` y-axis for multiplicative mode), per-Covariate Plots (`_row_id` selectable), Performance Plots (MSE/RMSE/MAPE individual cutoff errors + mean curve), Changepoint Lollipop Plot, and MCMC Posterior Marginal Density Plots (FFT Gaussian KDE with `bw_nrd0` + equal-tailed CrI whisker bar).
- **Guardrails:** Rejects unparseable `Time` values, non-binary `changepoints` or `historyIndicator`, $C_i \le f_i$, invalid seasonality names, zero-variance training series or covariates, and missing future `cap`, `floor`, or covariate values over the prediction horizon. Zero D11 `_end` tokens leak into labels, node IDs, footnotes, exports, or output datasets.

---

## 5. Known Differences vs. `jaspProphet` R & `prophet 1.0`

| Area | `jaspProphet` R + `prophet 1.0` | `jasp-prophet` (`jaspProphetNeo`) |
|---|---|---|
| **MAP Optimization at Laplace Kink ($\delta = 0$)** | `prophet::fit.prophet` selects `rstan::optimizing(..., algorithm = "LBFGS")` whenever $T \ge 100$. On the nonsmooth $\lvert \delta_s \rvert$ corner at $\delta = 0$, Stan L-BFGS can stall prematurely (e.g., `prophetTest.csv` linear MAP stalls at $\log p = 64.835$ vs. true mode $65.727$; constant-cap logistic stalls at $58.406$ vs. $58.686$) or fall back to Newton during cross-validation. | Exact smooth split-variable reformulation ($\delta = \delta^{+} - \delta^{-}$, $\delta^{\pm} \ge 0$) with analytic L-BFGS-B eliminates the kink, achieves a strictly higher or equal log-posterior than Stan L-BFGS/BFGS/Newton across all benchmarks, matches Stan BFGS to $< 10^{-4}$, and runs 32-fold CV ~350x faster. |
| **Nonperiodical Prediction Guards** | `jaspProphet/R/prophet.R` checked `forecastPlotTrendStart`/`End` instead of `nonperiodicalPredictionStart`/`End` and referenced typo `nonPeriodicalPredictionUnit`. | Fixed: uses `nonperiodicalPredictionStart`, `nonperiodicalPredictionEnd`, and `nonperiodicalPredictionUnit` consistently. |
| **Residual Scale Label & Covariates Table** | Reported `sigma_obs` under the header `"Residual variance"` and omitted covariate coefficients from summary tables. | Reports the exact same `sigma_obs` parameter accurately labeled `"Residual SD (σ)"`, plus a dedicated `Covariate Estimates` / `Covariate Posterior Summary` table when covariates are assigned. |
| **Saving Predictions** | Wrote directly to host disk via `FileSelector` (`write.csv`). | Sandbox-safe NEO `CheckBox` (`savePredictions`) + optional `predictionsDatasetTitle` emitting a live analysis-linked dataset via `report.output_dataset("predictions", ...)`. |
| **Plotting Backend** | Static `ggplot2` / `jaspGraphs` PNGs. | Theme-free interactive Vega-Lite v6 specifications with `_row_id` brush/click selection and live Plot Editor support. |
