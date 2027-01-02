"""Comprehensive Layer 0–3 test suite for `jaspProphetNeo` (`jasp_prophet`).

Covers:
- Layer 0: `assert_valid_module(MODULE, check_qml_options=True) == []`, QML envelope unwrapping.
- Layer 1: Numerical parity against live R `prophet 1.0` oracle (`classic_prophet_oracle.json`)
  across linear, logistic (column & constant cap/floor), manual changepoints, multi-unit timestamps,
  additive & multiplicative seasonalities, standardized & unstandardized covariates, cross-validation
  MSE/RMSE/MAPE, analytic gradient finite-difference verification, and 4-chain NUTS MCMC.
- Layer 2: `@jasp.step(cache="auto")` `LocalDiskCas` hit assertions across fit, prediction,
  per-seasonality, and cross-validation boundaries.
- Layer 3: D11 `_end` encoded dataset (spaces, Unicode, native `pl.Date` / `pl.Datetime`, 0/1 flags),
  `assert_valid_document()`, `assert_no_leaked_tokens(..., check_ids=True)`, live `output_dataset`,
  all 8 Vega-Lite v6 plot families, and every input validation guard.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.cache import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_encoded_dataset,
)
from jasp_prophet import MODULE, ProphetOptions, prophet_analysis
from jasp_prophet._prophet_engine import (
    RegressorConfig,
    SeasonalityConfig,
    _logistic_backprop,
    _logistic_trend_and_adjoint,
    cross_validation,
    fit_prophet,
    make_period_steps,
    parse_single_timestamp,
    parse_timestamp_series,
    performance_metrics,
    piecewise_logistic,
    predict_prophet,
    summarize_mcmc_parameter,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads((FIXTURES / "classic_prophet_oracle.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def prophet_test_df() -> pl.DataFrame:
    return pl.read_csv(FIXTURES / "prophetTest.csv", infer_schema_length=1000)


@pytest.fixture(scope="module")
def visits_df() -> pl.DataFrame:
    return pl.read_csv(FIXTURES / "jasp_webpage_visits.csv", infer_schema_length=1000)


# ── Layer 0: Static Module, Manifest & QML Options Contract ──────────────────


def test_layer0_module_and_qml_options_contract() -> None:
    warnings = assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected QML/manifest warnings: {warnings}"
    assert MODULE.name == "jaspProphetNeo"
    assert "Prophet" in MODULE.analyses


def test_layer0_qml_envelope_unwrapping() -> None:
    opts = ProphetOptions.model_validate(
        {
            "dependent": {"types": ["scale"], "value": "visits"},
            "time": {"types": ["nominal"], "value": "date"},
            "covariates": {"types": ["scale"], "value": ["actions"]},
            "predictionIntervalLevel": 80,
            "ciLevel": 95,
            "estimation": {"value": "map", "optionKey": "estimation"},
            "seasonalities": [
                {
                    "name": ["Weekly"],
                    "period": [7],
                    "unit": ["days"],
                    "priorSigma": [10.0],
                    "fourierOrder": [3],
                    "mode": ["multiplicative"],
                }
            ],
            "seasonalityPlots": {"types": ["unknown"], "value": ["Weekly"]},
            "assignedCovariates": [
                {"variable": "actions", "priorSigma": [5.0], "standardize": [True], "mode": ["additive"]}
            ],
            "covariatePlots": [{"variable": "actions", "covariatePlotsType": ["both"]}],
        }
    )
    assert opts.dependent == "visits"
    assert opts.time == "date"
    assert opts.covariates == ["actions"]
    assert math.isclose(opts.prediction_interval_level, 0.80)
    assert math.isclose(opts.ci_level, 0.95)
    assert opts.estimation == "map"
    assert len(opts.seasonalities) == 1
    assert opts.seasonalities[0].name == "Weekly"
    assert opts.seasonalities[0].fourier_order == 3
    assert opts.seasonality_plots == ["Weekly"]
    assert opts.assigned_covariates[0].prior_sigma == 5.0
    assert opts.covariate_plots[0].plot_type == "both"


# ── Layer 1: Exact Engine Math & Live R `prophet 1.0` Oracle Parity ──────────


def test_layer1_logistic_analytic_gradient_matches_finite_diff() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 1.0, 40)
    cap = np.linspace(1.2, 2.0, 40)
    t_change = np.array([0.2, 0.5, 0.75])
    seg = np.searchsorted(t_change, t, side="right")
    weights = rng.standard_normal(40)
    k = 1.35
    m = 0.42
    deltas = np.array([0.4, -0.7, 0.25])

    g, p, k_safe, m_s, _ = _logistic_trend_and_adjoint(t, cap, deltas, k, m, t_change, seg)
    gk, gm, gd = _logistic_backprop(weights, t, cap, p, k_safe, m_s, t_change, seg)

    def loss(kv: float, mv: float, dv: np.ndarray) -> float:
        return float(np.dot(weights, piecewise_logistic(t, cap, dv, kv, mv, t_change)))

    eps = 1e-7
    fd_k = (loss(k + eps, m, deltas) - loss(k - eps, m, deltas)) / (2 * eps)
    fd_m = (loss(k, m + eps, deltas) - loss(k, m - eps, deltas)) / (2 * eps)
    fd_d = np.array(
        [
            (loss(k, m, deltas + eps * np.eye(3)[j]) - loss(k, m, deltas - eps * np.eye(3)[j])) / (2 * eps)
            for j in range(3)
        ]
    )
    assert math.isclose(gk, fd_k, rel_tol=1e-6, abs_tol=1e-8)
    assert math.isclose(gm, fd_m, rel_tol=1e-6, abs_tol=1e-8)
    np.testing.assert_allclose(gd, fd_d, rtol=1e-6, atol=1e-8)


def test_layer1_linear_map_parity_vs_oracle(prophet_test_df: pl.DataFrame, oracle: dict[str, Any]) -> None:
    ds = parse_timestamp_series(prophet_test_df["dateDay"])
    y = prophet_test_df["contNormal"].to_numpy().astype(float)

    m = fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="linear",
        n_changepoints=25,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        estimation="map",
        uncertainty_samples=0,
    )
    # Match Stan BFGS converged global MAP (where Stan LBFGS stalled prematurely on the Laplace kink)
    ref = oracle["linear_map_day_bfgs"]
    assert math.isclose(m.y_scale, oracle["linear_map_day"]["y_scale"], rel_tol=1e-12)
    assert math.isclose(m.t_scale, oracle["linear_map_day"]["t_scale"], rel_tol=1e-12)
    np.testing.assert_allclose(m.changepoints_t, oracle["linear_map_day"]["changepoints_t"], atol=1e-12)
    assert math.isclose(float(m.params_k[0]), ref["k"], abs_tol=1e-4)
    assert math.isclose(float(m.params_m[0]), ref["m"], abs_tol=1e-4)
    assert math.isclose(float(m.params_sigma_obs[0]), ref["sigma_obs"], abs_tol=1e-4)
    assert float(np.max(np.abs(m.params_delta[0]))) < 1e-6

    pred = predict_prophet(m, ds, compute_uncertainty=False)
    np.testing.assert_allclose(pred["yhat"], ref["pred_yhat"], atol=1e-4)


def test_layer1_manual_changepoints_and_multi_unit_parity(
    prophet_test_df: pl.DataFrame, oracle: dict[str, Any]
) -> None:
    ds = parse_timestamp_series(prophet_test_df["dateDay"])
    y = prophet_test_df["contNormal"].to_numpy().astype(float)
    cp_mask = prophet_test_df["isCpNum"].to_numpy().astype(bool)
    m_cp = fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="linear",
        manual_changepoints_ds=ds[cp_mask],
        changepoint_prior_scale=0.05,
        estimation="map",
        uncertainty_samples=0,
    )
    ref_cp = oracle["linear_map_manual_cp"]
    np.testing.assert_allclose(m_cp.changepoints_t, ref_cp["changepoints_t"], atol=1e-12)
    assert m_cp.n_changepoints == len(ref_cp["changepoints_t"])

    # Multi-unit time invariance (years, weeks, days, hours, mins, secs)
    unit_cols = {
        "years": "dateYear",
        "weeks": "dateWeek",
        "days": "dateDay",
        "hours": "timeHour",
        "mins": "timeMinute",
        "secs": "timeSecond",
    }
    for unit_key, col_name in unit_cols.items():
        dsu = parse_timestamp_series(prophet_test_df[col_name])
        mu = fit_prophet(
            ds_epochs=dsu,
            y=y,
            growth="linear",
            n_changepoints=3,
            changepoint_range=0.8,
            changepoint_prior_scale=0.05,
            estimation="map",
            uncertainty_samples=0,
        )
        ou = oracle["multi_unit_map"][unit_key]
        assert math.isclose(mu.t_scale, ou["t_scale"], rel_tol=1e-12)
        np.testing.assert_allclose(mu.changepoints_t, ou["changepoints_t"], atol=1e-12)


def test_layer1_logistic_col_and_const_parity_vs_oracle(
    prophet_test_df: pl.DataFrame, oracle: dict[str, Any]
) -> None:
    ds = parse_timestamp_series(prophet_test_df["dateDay"])
    y = prophet_test_df["contNormal"].to_numpy().astype(float)
    mask = prophet_test_df["histIdx"].to_numpy().astype(bool)
    cap = prophet_test_df["contGamma"].to_numpy().astype(float)
    fl = prophet_test_df["contNarrow"].to_numpy().astype(float)

    m_col = fit_prophet(
        ds_epochs=ds[mask],
        y=y[mask],
        growth="logistic",
        cap=cap[mask],
        floor=fl[mask],
        n_changepoints=25,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        estimation="map",
        uncertainty_samples=0,
    )
    o_col = oracle["logistic_map_col"]
    assert math.isclose(float(m_col.params_sigma_obs[0]), o_col["sigma_obs"], abs_tol=1e-4)
    p_col = predict_prophet(m_col, ds, cap=cap, floor=fl, compute_uncertainty=False)
    np.testing.assert_allclose(p_col["yhat"], o_col["pred_yhat"], atol=1e-3)

    m_const = fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="logistic",
        cap=np.full_like(y, 10.0),
        floor=np.full_like(y, 0.1),
        n_changepoints=5,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        estimation="map",
        uncertainty_samples=0,
    )
    o_const = oracle["logistic_map_const_bfgs"]
    assert math.isclose(float(m_const.params_sigma_obs[0]), o_const["sigma_obs"], abs_tol=1e-4)
    p_const = predict_prophet(
        m_const, ds, cap=np.full_like(y, 10.0), floor=np.full_like(y, 0.1), compute_uncertainty=False
    )
    np.testing.assert_allclose(p_const["yhat"], o_const["pred_yhat"], atol=1e-3)


def test_layer1_visits_weekly_mult_seasonality_and_cv_parity(
    visits_df: pl.DataFrame, oracle: dict[str, Any]
) -> None:
    ds = parse_timestamp_series(visits_df["date"])
    y = visits_df["visits"].to_numpy().astype(float)
    seas = [SeasonalityConfig("Weekly", 7.0, 3, 10.0, "multiplicative", 7.0, "days")]

    m = fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="linear",
        n_changepoints=2,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        seasonalities=seas,
        estimation="map",
        uncertainty_samples=500,
        seed=42,
    )
    o = oracle["visits_weekly_mult_map"]
    assert math.isclose(float(m.params_k[0]), o["k"], abs_tol=2e-4)
    assert math.isclose(float(m.params_m[0]), o["m"], abs_tol=2e-4)
    assert math.isclose(float(m.params_sigma_obs[0]), o["sigma_obs"], abs_tol=2e-4)
    np.testing.assert_allclose(m.params_delta[0], o["delta"], atol=5e-4)
    np.testing.assert_allclose(m.params_beta[0], o["beta"], atol=2e-4)

    fut = np.concatenate([m.history_ds, make_period_steps(m.history_ds[-1], 14, "days")])
    pred = predict_prophet(m, fut, seed=42)
    np.testing.assert_allclose(pred["yhat"], o["pred_yhat"], rtol=1e-4, atol=0.5)
    np.testing.assert_allclose(pred["trend"], o["pred_trend"], rtol=1e-4, atol=0.5)
    # Uncertainty intervals bracket yhat cleanly and widen into the future
    assert bool(np.all(pred["yhat_lower"] < pred["yhat_upper"]))
    hist_width = float(np.mean(pred["yhat_upper"][: len(y)] - pred["yhat_lower"][: len(y)]))
    fut_width = float(np.mean(pred["yhat_upper"][len(y) :] - pred["yhat_lower"][len(y) :]))
    assert fut_width >= hist_width

    # 1-cycle seasonality curve parity
    seas_ds = make_period_steps(parse_single_timestamp("2018-01-01 00:00:00"), 7, "days", include_start=True)
    p_seas = predict_prophet(m, seas_ds, compute_uncertainty=False)
    np.testing.assert_allclose(p_seas["Weekly"], o["weekly_seas_val"], atol=1e-4)

    # 32-fold cross-validation parity
    cv = cross_validation(m, horizon=14, unit="days", period=7, initial=42)
    assert len(cv["cutoffs_unique"]) == len(o["cv_cutoffs"])
    pm = performance_metrics(cv, unit="days", rolling_window=0.0)
    np.testing.assert_allclose(pm["horizon"], o["cv_horizon"], atol=1e-9)
    np.testing.assert_allclose(pm["rmse"], o["cv_rmse"], rtol=1e-3, atol=1.0)
    np.testing.assert_allclose(pm["mape"], o["cv_mape"], rtol=1e-3, atol=5e-4)


def test_layer1_visits_additive_and_covariates_parity(
    visits_df: pl.DataFrame, oracle: dict[str, Any]
) -> None:
    ds = parse_timestamp_series(visits_df["date"])
    y = visits_df["visits"].to_numpy().astype(float)
    actions = visits_df["actions"].to_numpy().astype(float)
    release = visits_df["release"].to_numpy().astype(float)

    seas = [SeasonalityConfig("Weekly", 7.0, 3, 10.0, "additive", 7.0, "days")]
    regs = [
        RegressorConfig("actions", 10.0, True, "additive"),
        RegressorConfig("release", 5.0, False, "multiplicative"),
    ]
    m = fit_prophet(
        ds_epochs=ds[:250],
        y=y[:250],
        growth="linear",
        n_changepoints=2,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        seasonalities=seas,
        regressors=regs,
        regressor_values={"actions": actions[:250], "release": release[:250]},
        estimation="map",
        uncertainty_samples=0,
    )
    o = oracle["visits_add_cov_map"]
    assert math.isclose(m.regressor_stats["actions"][0], o["actions_mu"], rel_tol=1e-12)
    assert math.isclose(m.regressor_stats["actions"][1], o["actions_std"], rel_tol=1e-12)
    assert math.isclose(float(m.params_k[0]), o["k"], abs_tol=5e-4)
    assert math.isclose(float(m.params_m[0]), o["m"], abs_tol=5e-4)
    assert math.isclose(float(m.params_sigma_obs[0]), o["sigma_obs"], abs_tol=2e-4)
    np.testing.assert_allclose(m.params_beta[0], o["beta"], atol=5e-4)

    pred = predict_prophet(m, ds, regressor_values={"actions": actions, "release": release}, compute_uncertainty=False)
    np.testing.assert_allclose(pred["yhat"], o["pred_yhat"], rtol=1e-3, atol=1.0)
    np.testing.assert_allclose(pred["extra_regressors_additive"], o["pred_extra_add"], rtol=1e-3, atol=1.0)
    np.testing.assert_allclose(pred["extra_regressors_multiplicative"], o["pred_extra_mult"], atol=5e-4)


def test_layer1_cv_prophet_test_parity(prophet_test_df: pl.DataFrame, oracle: dict[str, Any]) -> None:
    ds = parse_timestamp_series(prophet_test_df["dateDay"])
    y = prophet_test_df["contNormal"].to_numpy().astype(float)
    m = fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="linear",
        n_changepoints=25,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        estimation="map",
        uncertainty_samples=0,
    )
    cv = cross_validation(m, horizon=7, unit="days", period=3, initial=21)
    pm = performance_metrics(cv, unit="days", rolling_window=0.0)
    o = oracle["cv_prophet_test_map"]
    assert len(cv["cutoffs_unique"]) == len(o["cutoffs"])
    np.testing.assert_allclose(pm["horizon"], o["horizon"], atol=1e-9)
    np.testing.assert_allclose(pm["mse"], o["mse"], rtol=1e-2, atol=0.02)
    np.testing.assert_allclose(pm["rmse"], o["rmse"], rtol=1e-2, atol=0.01)
    np.testing.assert_allclose(pm["mape"], o["mape"], rtol=2e-2, atol=0.02)


def test_layer1_mcmc_nuts_parity_vs_stan_reference(visits_df: pl.DataFrame, oracle: dict[str, Any]) -> None:
    ds = parse_timestamp_series(visits_df["date"])
    y = visits_df["visits"].to_numpy().astype(float)
    seas = [SeasonalityConfig("Weekly", 7.0, 3, 10.0, "multiplicative", 7.0, "days")]

    m = fit_prophet(
        ds_epochs=ds,
        y=y,
        growth="linear",
        n_changepoints=2,
        changepoint_range=0.8,
        changepoint_prior_scale=0.05,
        seasonalities=seas,
        estimation="mcmc",
        mcmc_samples=400,
        seed=1,
    )
    ref = oracle["visits_weekly_mult_mcmc_ref"]
    sk = summarize_mcmc_parameter(m.chains_k, 0.95)
    sm = summarize_mcmc_parameter(m.chains_m, 0.95)
    ss = summarize_mcmc_parameter(m.chains_sigma_obs, 0.95)
    sd0 = summarize_mcmc_parameter(m.chains_delta[:, :, 0], 0.95)
    sd1 = summarize_mcmc_parameter(m.chains_delta[:, :, 1], 0.95)

    assert abs(sk["mean"] - ref["k_mean"]) < 0.03
    assert abs(sm["mean"] - ref["m_mean"]) < 0.01
    assert abs(ss["mean"] - ref["sigma_obs_mean"]) < 0.004
    assert abs(sd0["mean"] - ref["delta_mean"][0]) < 0.06
    assert abs(sd1["mean"] - ref["delta_mean"][1]) < 0.10
    assert sk["rhat"] < 1.08
    assert sm["rhat"] < 1.08
    assert ss["rhat"] < 1.08
    assert sk["bulk_ess"] >= 50
    assert ss["tail_ess"] >= 50


# ── Layer 2: Step DAG & LocalDiskCas Cache Hit Tests ─────────────────────────


def test_layer2_cas_hits_when_toggling_tables_plots_and_ranges(
    visits_df: pl.DataFrame, tmp_path: Path
) -> None:
    cas = LocalDiskCas(tmp_path / "cas")
    base_opts: dict[str, Any] = {
        "dependent": "visits",
        "time": "date",
        "growth": "linear",
        "estimation": "map",
        "maxChangepoints": 2,
        "predictionIntervalSamples": 200,
        "periodicalPredictionNumber": 14,
        "periodicalPredictionUnit": "days",
        "seasonalities": [
            {
                "name": "Weekly",
                "period": 7,
                "unit": "days",
                "priorSigma": 10.0,
                "fourierOrder": 3,
                "mode": "multiplicative",
            },
            {
                "name": "Monthly",
                "period": 30,
                "unit": "days",
                "priorSigma": 5.0,
                "fourierOrder": 2,
                "mode": "additive",
            },
        ],
        "seasonalityPlots": ["Weekly"],
        "crossValidation": True,
        "crossValidationUnit": "days",
        "crossValidationHorizon": 14,
        "crossValidationPeriod": 14,
        "crossValidationInitial": 60,
        "performanceMetrics": True,
        "performanceMetricsMse": True,
    }

    r1 = jasp.testing.run(
        prophet_analysis,
        visits_df,
        base_opts,
        tmp_path=tmp_path / "run1",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r1.stats.misses_persisted >= 5  # prepare, fit, predict, seasonality(Weekly), cv

    # Toggling display/plot/table/range/savePredictions + adding 2nd seasonality must hit CAS on fit, pred, Weekly, CV!
    opts2 = {
        **base_opts,
        "changePointTable": True,
        "historyPlot": True,
        "historyPlotType": "both",
        "forecastPlotOverall": True,
        "forecastPlotOverallDataPoints": True,
        "forecastPlotOverallChangepoints": True,
        "forecastPlotTrend": True,
        "forecastPlotTrendChangepoints": True,
        "seasonalityPlots": ["Weekly", "Monthly"],
        "performanceMetricsRmse": True,
        "performanceMetricsMape": True,
        "msePlot": True,
        "rmsePlot": True,
        "mapePlot": True,
        "changepointPlot": True,
        "savePredictions": True,
        "predictionsDatasetTitle": "Visits Forecast",
    }
    r2 = jasp.testing.run(
        prophet_analysis,
        visits_df,
        opts2,
        tmp_path=tmp_path / "run2",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    # prepare + fit + predict + Weekly seasonality + CV = 5 cache hits; ONLY Monthly seasonality is a miss!
    assert r2.stats.hits >= 5
    assert r2.stats.misses_persisted == 1
    assert r2.table("changepoint_table").rows is not None
    assert len(r2.table("changepoint_table").rows) == 2
    assert r2.table("evaluation_table").rows is not None
    assert len(r2.table("evaluation_table").rows) == 14
    pred_out = r2.output_dataset("predictions")
    assert pred_out.height == visits_df.height + 14
    assert {"ds", "trend", "yhat", "yhat_lower", "yhat_upper", "Weekly", "Monthly"}.issubset(set(pred_out.columns))


# ── Layer 3: Full E2E UI Matrix, D11 `_end` Safety, All Plots & Guardrails ──


def test_layer3_d11_encoded_native_date_and_all_plots(visits_df: pl.DataFrame, tmp_path: Path) -> None:
    """D11 `_end` encoded column names with spaces/Unicode + native `pl.Date` + covariates + all plots."""
    n = 120
    sub = visits_df.head(n)
    native_dates = [dt.date.fromisoformat(s) for s in sub["date"].to_list()]
    hist_ind = [1 if i < 100 else 0 for i in range(n)]
    cp_ind = [1 if i in (30, 65) else 0 for i in range(n)]

    df_rich = pl.DataFrame(
        {
            "Page Visits (★)": sub["visits"].cast(pl.Float64),
            "날짜 Date": pl.Series("날짜 Date", native_dates, dtype=pl.Date),
            "User Actions (A+B)": sub["actions"].cast(pl.Float64),
            "Train Mask (0/1)": pl.Series("Train Mask (0/1)", hist_ind, dtype=pl.Int64),
            "Manual CP (0/1)": pl.Series("Manual CP (0/1)", cp_ind, dtype=pl.Int64),
        }
    )

    ds, d2t = make_encoded_dataset(df_rich, tmp_path / "enc_ds")
    opts = {
        "dependent": d2t["Page Visits (★)"],
        "time": d2t["날짜 Date"],
        "covariates": [d2t["User Actions (A+B)"]],
        "assignedCovariates": [
            {
                "variable": d2t["User Actions (A+B)"],
                "priorSigma": 10.0,
                "standardize": True,
                "mode": "additive",
            }
        ],
        "historyIndicator": d2t["Train Mask (0/1)"],
        "changepoints": d2t["Manual CP (0/1)"],
        "estimation": "map",
        "predictionIntervalSamples": 100,
        "periodicalPredictionNumber": 10,
        "periodicalPredictionUnit": "days",
        "seasonalities": [
            {
                "name": "Weekly",
                "period": 7,
                "unit": "days",
                "priorSigma": 10.0,
                "fourierOrder": 3,
                "mode": "multiplicative",
            }
        ],
        "changePointTable": True,
        "historyPlot": True,
        "historyPlotType": "both",
        "historyPlotRange": True,
        "historyPlotStart": "2020-01-15",
        "historyPlotEnd": "2020-04-01",
        "forecastPlotOverall": True,
        "forecastPlotOverallDataPoints": True,
        "forecastPlotOverallChangepoints": True,
        "forecastPlotOverallRange": True,
        "forecastPlotOverallStart": "2020-01-10",
        "forecastPlotOverallEnd": "2020-04-20",
        "forecastPlotTrend": True,
        "forecastPlotTrendChangepoints": True,
        "forecastPlotTrendRange": True,
        "forecastPlotTrendStart": "2020-01-10",
        "forecastPlotTrendEnd": "2020-04-20",
        "seasonalityPlots": ["Weekly"],
        "covariatePlots": [
            {"variable": d2t["User Actions (A+B)"], "covariatePlotsType": "both"}
        ],
        "changepointPlot": True,
        "savePredictions": True,
        "predictionsDatasetTitle": "Encoded Forecast",
    }

    res = jasp.testing.run(prophet_analysis, ds, opts, tmp_path=tmp_path / "run_d11")
    assert_valid_document(res.document)
    assert_no_leaked_tokens(res.document, check_ids=True)
    assert res.table("covariate_summary").rows[0]["covariate"] == "User Actions (A+B)"
    pred_out = res.output_dataset("predictions")
    assert "User Actions (A+B)" in pred_out.columns
    assert all("jasp_enc_hex_" not in c for c in pred_out.columns)


def test_layer3_mcmc_full_plots_and_logistic_overlays(
    prophet_test_df: pl.DataFrame, tmp_path: Path
) -> None:
    """Exercise MCMC posterior density plots + logistic cap/floor overlays + nonperiodical prediction."""
    opts_mcmc = {
        "dependent": "contNormal",
        "time": "dateDay",
        "carryingCapacity": "contGamma",
        "minimum": "contNarrow",
        "historyIndicator": "histIdx",
        "growth": "logistic",
        "estimation": "mcmc",
        "mcmcSamples": 40,
        "maxChangepoints": 4,
        "changePointTable": True,
        "predictionType": "nonperiodicalPrediction",
        "nonperiodicalPredictionStart": "2018-01-01",
        "nonperiodicalPredictionEnd": "2018-04-10",
        "nonperiodicalPredictionUnit": "days",
        "forecastPlotOverall": True,
        "forecastPlotOverallDataPoints": True,
        "forecastPlotOverallCarryingCapacity": True,
        "forecastPlotOverallSaturatingMinimum": True,
        "forecastPlotOverallChangepoints": True,
        "forecastPlotTrend": True,
        "changepointPlot": True,
        "posteriorPlot": True,
        "seed": 1,
    }
    res = jasp.testing.run(prophet_analysis, prophet_test_df, opts_mcmc, tmp_path=tmp_path / "run_mcmc")
    assert_valid_document(res.document)
    rows = res.table("model_summary").rows
    assert rows is not None and len(rows) == 3
    assert [r["par"] for r in rows] == ["Growth rate (k)", "Offset (m)", "Residual SD (σ)"]
    assert res.plot("posterior_k") is not None
    assert res.plot("posterior_m") is not None
    assert res.plot("posterior_sigma_obs") is not None


def test_layer3_native_datetime_column_and_empty_readiness(tmp_path: Path) -> None:
    base = dt.datetime(2024, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
    dts = [base + dt.timedelta(hours=h) for h in range(48)]
    y = [10.0 + 0.2 * h + 2.0 * math.sin(2.0 * math.pi * h / 24.0) for h in range(48)]
    df = pl.DataFrame({"ts": pl.Series("ts", dts, dtype=pl.Datetime("us", "UTC")), "val": y})

    # Not-ready call returns clean empty summary table
    r_empty = jasp.testing.run(prophet_analysis, df, {"dependent": "", "time": ""}, tmp_path=tmp_path / "empty")
    assert_valid_document(r_empty.document)
    assert r_empty.table("model_summary").rows == []

    # Ready call with native Datetime + hourly seasonality
    r_dt = jasp.testing.run(
        prophet_analysis,
        df,
        {
            "dependent": "val",
            "time": "ts",
            "estimation": "map",
            "maxChangepoints": 3,
            "periodicalPredictionNumber": 6,
            "periodicalPredictionUnit": "hours",
            "seasonalities": [
                {"name": "Daily", "period": 24, "unit": "hours", "priorSigma": 10.0, "fourierOrder": 2, "mode": "additive"}
            ],
            "seasonalityPlots": ["Daily"],
            "historyPlot": True,
            "historyPlotType": "line",
            "forecastPlotOverall": True,
        },
        tmp_path=tmp_path / "dt_run",
    )
    assert_valid_document(r_dt.document)
    assert r_dt.plot("seasonality_0_Daily") is not None


def test_layer3_validation_guards(prophet_test_df: pl.DataFrame, tmp_path: Path) -> None:
    def _run_err(opts: dict[str, Any]) -> str:
        res = jasp.testing.run(
            prophet_analysis,
            prophet_test_df,
            opts,
            tmp_path=tmp_path / f"err_{abs(hash(str(opts))) % 100000}",
        )
        assert_valid_document(res.document)
        msgs = [
            n.content
            for n in res.document.nodes
            if getattr(n, "type", None) == "callout" and getattr(n, "level", None) == "error"
        ]
        assert msgs, f"Expected error callout for opts={opts}, got nodes={res.document.nodes}"
        return " ".join(msgs)

    assert "date-like" in _run_err({"dependent": "contNormal", "time": "debString", "estimation": "map"}).lower()
    assert "start" in _run_err(
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "estimation": "map",
            "predictionType": "nonperiodicalPrediction",
            "nonperiodicalPredictionStart": "xxxx",
            "nonperiodicalPredictionEnd": "2018-01-10",
        }
    ).lower()
    assert "logical" in _run_err(
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "changepoints": "contNormal",
            "estimation": "map",
        }
    ).lower()
    assert "carrying capacity" in _run_err(
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "growth": "logistic",
            "carryingCapacity": "contcor1",
            "minimum": "contNarrow",
            "estimation": "map",
        }
    ).lower()
    assert "constant carrying capacity" in _run_err(
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "growth": "logistic",
            "logisticGrowthCarryingCapacity": -1.0,
            "logisticGrowthSaturatingMin": 0.0,
            "estimation": "map",
        }
    ).lower()
    assert "seasonality names" in _run_err(
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "estimation": "map",
            "seasonalities": [
                {"name": "---", "period": 4, "unit": "days", "priorSigma": 10, "fourierOrder": 3, "mode": "additive"}
            ],
        }
    ).lower()
    assert "covariates" in _run_err(
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "covariates": ["contcor1"],
            "estimation": "map",
            "periodicalPredictionNumber": 5,
            "periodicalPredictionUnit": "days",
        }
    ).lower()


def test_p1_visual_parity_seasonality_performance_and_changepoints(
    prophet_test_df: pl.DataFrame, tmp_path: Path
) -> None:
    """Regression suite for Prophet P1 plot fixes (unique weekday ticks, padded RMSE ceiling, changepoints)."""
    res = jasp.testing.run(
        prophet_analysis,
        prophet_test_df,
        {
            "dependent": "contNormal",
            "time": "dateDay",
            "growth": "linear",
            "estimation": "map",
            "maxChangepoints": 6,
            "predictionIntervalSamples": 40,
            "periodicalPredictionNumber": 7,
            "periodicalPredictionUnit": "days",
            "seasonalities": [
                {
                    "name": "Weekly",
                    "period": 7,
                    "unit": "days",
                    "priorSigma": 10.0,
                    "fourierOrder": 3,
                    "mode": "additive",
                }
            ],
            "seasonalityPlots": ["Weekly"],
            "crossValidation": True,
            "crossValidationUnit": "days",
            "crossValidationHorizon": 7,
            "crossValidationPeriod": 5,
            "crossValidationInitial": 30,
            "rmsePlot": True,
            "changepointPlot": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "p1_prophet",
    )
    assert_valid_document(res.document)

    # 1. Weekly seasonality: exact 7 unique UTC weekday tick values, smooth curve (>= 50 pts), full pretty y-domain
    s_spec = res.plot("seasonality_0_Weekly").spec
    line_ly = next(
        ly for ly in s_spec["layer"]
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line"
    )
    x_enc = line_ly["encoding"]["x"]
    assert x_enc["scale"]["type"] == "utc"
    assert x_enc["axis"]["format"] == "%a"
    tick_vals = x_enc["axis"]["values"]
    assert len(tick_vals) == 7 and len(set(tick_vals)) == 7
    line_ds_name = (line_ly.get("data") or s_spec["data"])["name"]
    line_rows = s_spec["datasets"][line_ds_name]
    assert len(line_rows) >= 50
    s_y_field = line_ly["encoding"]["y"]["field"]
    y_dom = line_ly["encoding"]["y"]["scale"]["domain"]
    assert y_dom[0] <= min(r[s_y_field] for r in line_rows) + 1e-9
    assert y_dom[1] >= max(r[s_y_field] for r in line_rows) - 1e-9

    # 2. Performance RMSE plot: y-domain strictly exceeds max cutoff scatter error point & x-scale padded
    p_spec = res.plot("performance_plot_rmse").spec
    pt_ly = next(
        ly for ly in p_spec["layer"]
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) in ("point", "circle")
    )
    pt_ds_name = (pt_ly.get("data") or p_spec["data"])["name"]
    pt_rows = p_spec["datasets"][pt_ds_name]
    y_key = pt_ly["encoding"]["y"]["field"]
    max_err = max(r[y_key] for r in pt_rows)
    py_dom = pt_ly["encoding"]["y"]["scale"]["domain"]
    assert py_dom[1] > max_err
    assert pt_ly["encoding"]["x"]["scale"]["padding"] >= 8

    # 3. Changepoint plot: padded UTC x-axis with uniform date format & tickCount=6, padded y-domain covering [0, deltas]
    cp_spec = res.plot("changepoint_plot").spec
    cp_pt = next(
        ly for ly in cp_spec["layer"]
        if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "circle"
    )
    cp_x = cp_pt["encoding"]["x"]
    assert cp_x["scale"]["type"] == "utc" and cp_x["scale"]["padding"] >= 12
    assert cp_x["axis"]["tickCount"] == 6 and cp_x["axis"]["format"] in ("%H:%M", "%b %d", "%b %Y", "%Y")
    cp_ds_name = (cp_pt.get("data") or cp_spec["data"])["name"]
    cp_rows = cp_spec["datasets"][cp_ds_name]
    deltas = [r["delta"] for r in cp_rows]
    cp_y_dom = cp_pt["encoding"]["y"]["scale"]["domain"]
    assert cp_y_dom[0] <= min(0.0, min(deltas)) + 1e-9
    assert cp_y_dom[1] >= max(0.0, max(deltas)) - 1e-9
