"""NEO JASP Python NG `Prophet` analysis (`jaspProphetNeo`).

Full parity port of `jaspProphet` powered by our pure-Python/NumPy/SciPy exact
`prophet.stan` implementation (`_prophet_engine.py`) with:
- Granular `@jasp.step(cache="auto")` CAS DAG separating data preparation,
  model fitting (MAP / 4-chain NUTS MCMC), forecast prediction, per-seasonality
  prediction (looped outside the step), and cross-validation.
- Strict D11 `_end` column token safety (`data.display_name()`, `jasp.slug_node_id()`).
- Theme-free Altair / Vega-Lite v6 charts with `_row_id` brushing.
- Sandbox-safe live prediction dataset export (`report.output_dataset`).
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._prophet_engine import (
    UNIT_TO_DAYS,
    ProphetModel,
    RegressorConfig,
    SeasonalityConfig,
    cross_validation,
    fit_prophet,
    format_timestamps_display,
    make_period_steps,
    make_range_sequence,
    parse_single_timestamp,
    parse_timestamp_series,
    performance_metrics,
    predict_prophet,
    summarize_mcmc_parameter,
)
from .plots import (
    build_changepoint_plot,
    build_covariate_plot,
    build_forecast_plot,
    build_history_plot,
    build_performance_plot,
    build_posterior_density_plot,
    build_seasonality_plot,
)

_PROPHET_CITATION = (
    "Taylor, S. J. & Letham, B. (2018). Forecasting at scale. "
    "*The American Statistician, 72*(1), 37-45."
)

_R_VALID_NAME_RE = re.compile(r"^(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*$")


# ── QML Wire Unwrapping Helpers ──────────────────────────────────────────────


def _unwrap_jasp_float(val: Any) -> Any:
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        return {k: _unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_unwrap_jasp_float(x) for x in val]
    return val


def _unwrap_qml(val: Any) -> Any:
    v = _unwrap_jasp_float(val)
    if isinstance(v, dict) and "value" in v and ("types" in v or "optionKey" in v):
        return _unwrap_jasp_float(v["value"])
    return v


def _unwrap_scalar(val: Any) -> Any:
    v = _unwrap_qml(val)
    while isinstance(v, list) and len(v) == 1:
        v = _unwrap_qml(v[0])
    if isinstance(v, list) and len(v) == 0:
        return None
    return v


def _coerce_str(val: Any, default: str = "") -> str:
    v = _unwrap_scalar(val)
    if v is None:
        return default
    if isinstance(v, list):
        first = _unwrap_scalar(v[0]) if v else None
        return str(first) if first is not None else default
    return str(v)


def _coerce_str_list(val: Any) -> list[str]:
    v = _unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = _unwrap_scalar(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def _coerce_bool(val: Any, default: bool = False) -> bool:
    v = _unwrap_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def _coerce_float(val: Any, default: float = 0.0) -> float:
    v = _unwrap_scalar(val)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _coerce_int(val: Any, default: int = 0) -> int:
    v = _unwrap_scalar(val)
    if v is None or v == "":
        return default
    try:
        f = float(v)
        return int(round(f)) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _normalize_ci(val: Any, default: float = 0.95) -> float:
    f = _coerce_float(val, default)
    if not math.isfinite(f) or f <= 0.0:
        return default
    if 1.0 < f < 100.0:
        f = f / 100.0
    if f >= 1.0:
        return default
    return f


def _safe_slug(prefix: str, text: str, idx: int = 0) -> str:
    decoded = jasp.decode(jasp.slug_node_id(text))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", decoded).strip("_")
    return f"{prefix}_{idx}_{cleaned}" if cleaned else f"{prefix}_{idx}"


def _is_valid_seasonality_name(name: str) -> bool:
    """Validate seasonality name matching R `make.names(name, allow_ = TRUE) == name`."""
    if name == "":
        return True
    return bool(_R_VALID_NAME_RE.match(name))


def _col(key: str, label: str, col_type: str = "number", *, overtitle: str | None = None) -> jasp.TableColumn:
    return jasp.TableColumn(key=key, label=label, type=col_type, overtitle=overtitle)


def _fn(fn_id: str, text: str) -> jasp.Footnote:
    return jasp.Footnote(id=fn_id, text=text)


# ── Pydantic Options Models (1:1 Parity with Prophet.qml) ────────────────────


class AssignedCovariateItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variable: str = ""
    prior_sigma: float = Field(default=10.0, alias="priorSigma")
    standardize: bool = True
    mode: Literal["additive", "multiplicative"] = "additive"

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"variable": data}
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "variable" in out:
            out["variable"] = _coerce_str(out["variable"])
        elif "value" in out:
            out["variable"] = _coerce_str(out["value"])
        if "priorSigma" in out:
            out["priorSigma"] = _coerce_float(out["priorSigma"], 10.0)
        if "prior_sigma" in out:
            out["prior_sigma"] = _coerce_float(out["prior_sigma"], 10.0)
        if "standardize" in out:
            out["standardize"] = _coerce_bool(out["standardize"], True)
        if "mode" in out:
            m = _coerce_str(out["mode"], "additive").lower()
            out["mode"] = "multiplicative" if m == "multiplicative" else "additive"
        return out


class SeasonalityItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    name: str = ""
    period: float = 1.0
    unit: Literal["secs", "mins", "hours", "days", "weeks", "years"] = "secs"
    prior_sigma: float = Field(default=10.0, alias="priorSigma")
    fourier_order: int = Field(default=7, alias="fourierOrder")
    mode: Literal["additive", "multiplicative"] = "additive"

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "name" in out:
            out["name"] = _coerce_str(out["name"])
        if "period" in out:
            out["period"] = _coerce_float(out["period"], 1.0)
        if "unit" in out:
            u = _coerce_str(out["unit"], "secs")
            out["unit"] = u if u in UNIT_TO_DAYS else "days"
        if "priorSigma" in out:
            out["priorSigma"] = _coerce_float(out["priorSigma"], 10.0)
        if "prior_sigma" in out:
            out["prior_sigma"] = _coerce_float(out["prior_sigma"], 10.0)
        if "fourierOrder" in out:
            out["fourierOrder"] = max(1, _coerce_int(out["fourierOrder"], 7))
        if "fourier_order" in out:
            out["fourier_order"] = max(1, _coerce_int(out["fourier_order"], 7))
        if "mode" in out:
            m = _coerce_str(out["mode"], "additive").lower()
            out["mode"] = "multiplicative" if m == "multiplicative" else "additive"
        return out


class CovariatePlotItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variable: str = ""
    plot_type: Literal["points", "line", "both"] = Field(default="both", alias="covariatePlotsType")

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"variable": data, "covariatePlotsType": "both"}
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "variable" in out:
            out["variable"] = _coerce_str(out["variable"])
        elif "value" in out:
            out["variable"] = _coerce_str(out["value"])
        if "covariatePlotsType" in out:
            pt = _coerce_str(out["covariatePlotsType"], "both").lower()
            out["covariatePlotsType"] = pt if pt in ("points", "line", "both") else "both"
        if "plot_type" in out:
            pt = _coerce_str(out["plot_type"], "both").lower()
            out["plot_type"] = pt if pt in ("points", "line", "both") else "both"
        return out


class ProphetOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Variable assignments
    dependent: str = ""
    time: str = ""
    changepoints: str = ""
    carrying_capacity: str = Field(default="", alias="carryingCapacity")
    minimum: str = ""
    covariates: list[str] = Field(default_factory=list)
    history_indicator: str = Field(default="", alias="historyIndicator")

    # History plot
    history_plot: bool = Field(default=False, alias="historyPlot")
    history_plot_type: Literal["points", "line", "both"] = Field(default="points", alias="historyPlotType")
    history_plot_range: bool = Field(default=False, alias="historyPlotRange")
    history_plot_start: str = Field(default="", alias="historyPlotStart")
    history_plot_end: str = Field(default="", alias="historyPlotEnd")

    # Growth
    growth: Literal["linear", "logistic"] = "linear"
    logistic_growth_carrying_capacity: float = Field(default=0.0, alias="logisticGrowthCarryingCapacity")
    logistic_growth_saturating_min: float = Field(default=0.0, alias="logisticGrowthSaturatingMin")

    # Model: automatic changepoints, estimation, uncertainty
    max_changepoints: int = Field(default=25, ge=0, alias="maxChangepoints")
    changepoint_range: float = Field(default=0.8, ge=0.0, le=1.0, alias="changepointRange")
    changepoint_prior_scale: float = Field(default=0.05, ge=0.0, alias="changepointPriorScale")
    estimation: Literal["map", "mcmc"] = "mcmc"
    mcmc_samples: int = Field(default=1000, ge=1, alias="mcmcSamples")
    prediction_interval_level: float = Field(default=0.80, gt=0.0, lt=1.0, alias="predictionIntervalLevel")
    prediction_interval_samples: int = Field(default=1000, ge=0, alias="predictionIntervalSamples")
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="ciLevel")

    # Covariates & Seasonalities lists
    assigned_covariates: list[AssignedCovariateItem] = Field(default_factory=list, alias="assignedCovariates")
    seasonalities: list[SeasonalityItem] = Field(default_factory=list)

    # Prediction
    prediction_type: Literal["periodicalPrediction", "nonperiodicalPrediction"] = Field(
        default="periodicalPrediction", alias="predictionType"
    )
    periodical_prediction_number: int = Field(default=0, ge=0, alias="periodicalPredictionNumber")
    periodical_prediction_unit: Literal["secs", "mins", "hours", "days", "weeks", "years"] = Field(
        default="days", alias="periodicalPredictionUnit"
    )
    nonperiodical_prediction_start: str = Field(default="", alias="nonperiodicalPredictionStart")
    nonperiodical_prediction_end: str = Field(default="", alias="nonperiodicalPredictionEnd")
    nonperiodical_prediction_unit: Literal["secs", "mins", "hours", "days", "weeks", "years"] = Field(
        default="days", alias="nonperiodicalPredictionUnit"
    )
    save_predictions: bool = Field(default=False, alias="savePredictions")
    predictions_dataset_title: str = Field(default="", alias="predictionsDatasetTitle")
    prediction_save_path: str = Field(default="", alias="predictionSavePath")

    # Evaluation
    cross_validation: bool = Field(default=False, alias="crossValidation")
    cross_validation_unit: Literal["secs", "mins", "hours", "days", "weeks"] = Field(
        default="days", alias="crossValidationUnit"
    )
    cross_validation_horizon: int = Field(default=3, ge=1, alias="crossValidationHorizon")
    cross_validation_period: int = Field(default=1, ge=1, alias="crossValidationPeriod")
    cross_validation_initial: int = Field(default=9, ge=0, alias="crossValidationInitial")
    performance_metrics: bool = Field(default=False, alias="performanceMetrics")
    performance_metrics_mse: bool = Field(default=True, alias="performanceMetricsMse")
    performance_metrics_rmse: bool = Field(default=False, alias="performanceMetricsRmse")
    performance_metrics_mape: bool = Field(default=False, alias="performanceMetricsMape")
    change_point_table: bool = Field(default=False, alias="changePointTable")

    # Plots
    forecast_plot_overall: bool = Field(default=False, alias="forecastPlotOverall")
    forecast_plot_overall_data_points: bool = Field(default=False, alias="forecastPlotOverallDataPoints")
    forecast_plot_overall_carrying_capacity: bool = Field(
        default=False, alias="forecastPlotOverallCarryingCapacity"
    )
    forecast_plot_overall_changepoints: bool = Field(default=False, alias="forecastPlotOverallChangepoints")
    forecast_plot_overall_saturating_minimum: bool = Field(
        default=False, alias="forecastPlotOverallSaturatingMinimum"
    )
    forecast_plot_overall_range: bool = Field(default=False, alias="forecastPlotOverallRange")
    forecast_plot_overall_start: str = Field(default="", alias="forecastPlotOverallStart")
    forecast_plot_overall_end: str = Field(default="", alias="forecastPlotOverallEnd")

    forecast_plot_trend: bool = Field(default=False, alias="forecastPlotTrend")
    forecast_plot_trend_changepoints: bool = Field(default=False, alias="forecastPlotTrendChangepoints")
    forecast_plot_trend_range: bool = Field(default=False, alias="forecastPlotTrendRange")
    forecast_plot_trend_start: str = Field(default="", alias="forecastPlotTrendStart")
    forecast_plot_trend_end: str = Field(default="", alias="forecastPlotTrendEnd")

    seasonality_plots: list[str] = Field(default_factory=list, alias="seasonalityPlots")
    covariate_plots: list[CovariatePlotItem] = Field(default_factory=list, alias="covariatePlots")

    mse_plot: bool = Field(default=False, alias="msePlot")
    rmse_plot: bool = Field(default=False, alias="rmsePlot")
    mape_plot: bool = Field(default=False, alias="mapePlot")
    changepoint_plot: bool = Field(default=False, alias="changepointPlot")
    posterior_plot: bool = Field(default=False, alias="posteriorPlot")

    # Optional deterministic seed (for reproducible MCMC / prediction intervals)
    seed: int = 1

    # Child control placeholders inside QML rowComponents (for strict jasp-check --check-qml-options)
    row_prior_sigma: float = Field(default=10.0, alias="priorSigma")
    row_standardize: bool = Field(default=True, alias="standardize")
    row_mode: str = Field(default="additive", alias="mode")
    row_name: str = Field(default="", alias="name")
    row_period: float = Field(default=1.0, alias="period")
    row_unit: str = Field(default="secs", alias="unit")
    row_fourier_order: int = Field(default=7, alias="fourierOrder")
    row_cov_plot_type: str = Field(default="both", alias="covariatePlotsType")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_all(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        str_fields = (
            "dependent", "time", "changepoints", "carryingCapacity", "carrying_capacity",
            "minimum", "historyIndicator", "history_indicator",
            "historyPlotType", "history_plot_type", "historyPlotStart", "history_plot_start",
            "historyPlotEnd", "history_plot_end", "growth", "estimation",
            "predictionType", "prediction_type", "periodicalPredictionUnit", "periodical_prediction_unit",
            "nonperiodicalPredictionStart", "nonperiodical_prediction_start",
            "nonperiodicalPredictionEnd", "nonperiodical_prediction_end",
            "nonperiodicalPredictionUnit", "nonperiodical_prediction_unit",
            "predictionsDatasetTitle", "predictions_dataset_title",
            "predictionSavePath", "prediction_save_path",
            "crossValidationUnit", "cross_validation_unit",
            "forecastPlotOverallStart", "forecast_plot_overall_start",
            "forecastPlotOverallEnd", "forecast_plot_overall_end",
            "forecastPlotTrendStart", "forecast_plot_trend_start",
            "forecastPlotTrendEnd", "forecast_plot_trend_end",
        )
        for k in str_fields:
            if k in out:
                out[k] = _coerce_str(out[k])

        for k in ("covariates", "seasonalityPlots", "seasonality_plots"):
            if k in out:
                out[k] = _coerce_str_list(out[k])

        bool_fields = (
            "historyPlot", "history_plot", "historyPlotRange", "history_plot_range",
            "savePredictions", "save_predictions", "crossValidation", "cross_validation",
            "performanceMetrics", "performance_metrics",
            "performanceMetricsMse", "performance_metrics_mse",
            "performanceMetricsRmse", "performance_metrics_rmse",
            "performanceMetricsMape", "performance_metrics_mape",
            "changePointTable", "change_point_table",
            "forecastPlotOverall", "forecast_plot_overall",
            "forecastPlotOverallDataPoints", "forecast_plot_overall_data_points",
            "forecastPlotOverallCarryingCapacity", "forecast_plot_overall_carrying_capacity",
            "forecastPlotOverallChangepoints", "forecast_plot_overall_changepoints",
            "forecastPlotOverallSaturatingMinimum", "forecast_plot_overall_saturating_minimum",
            "forecastPlotOverallRange", "forecast_plot_overall_range",
            "forecastPlotTrend", "forecast_plot_trend",
            "forecastPlotTrendChangepoints", "forecast_plot_trend_changepoints",
            "forecastPlotTrendRange", "forecast_plot_trend_range",
            "msePlot", "mse_plot", "rmsePlot", "rmse_plot", "mapePlot", "mape_plot",
            "changepointPlot", "changepoint_plot", "posteriorPlot", "posterior_plot",
        )
        for k in bool_fields:
            if k in out:
                out[k] = _coerce_bool(out[k])

        for k in (
            "logisticGrowthCarryingCapacity", "logistic_growth_carrying_capacity",
            "logisticGrowthSaturatingMin", "logistic_growth_saturating_min",
            "changepointRange", "changepoint_range",
            "changepointPriorScale", "changepoint_prior_scale",
        ):
            if k in out:
                out[k] = _coerce_float(out[k])

        for k in (
            "maxChangepoints", "max_changepoints", "mcmcSamples", "mcmc_samples",
            "predictionIntervalSamples", "prediction_interval_samples",
            "periodicalPredictionNumber", "periodical_prediction_number",
            "crossValidationHorizon", "cross_validation_horizon",
            "crossValidationPeriod", "cross_validation_period",
            "crossValidationInitial", "cross_validation_initial",
            "seed",
        ):
            if k in out:
                out[k] = _coerce_int(out[k])

        for k, dflt in (
            ("predictionIntervalLevel", 0.80),
            ("prediction_interval_level", 0.80),
            ("ciLevel", 0.95),
            ("ci_level", 0.95),
        ):
            if k in out:
                out[k] = _normalize_ci(out[k], dflt)

        for k in ("assignedCovariates", "assigned_covariates", "seasonalities", "covariatePlots", "covariate_plots"):
            if k in out:
                u = _unwrap_qml(out[k])
                if u is None:
                    out[k] = []
                elif isinstance(u, dict):
                    out[k] = [u]
                elif isinstance(u, list):
                    out[k] = u
                else:
                    out[k] = []
        return out

    @field_validator("prediction_interval_level", mode="before")
    @classmethod
    def _v_pred_ci(cls, v: Any) -> float:
        return _normalize_ci(v, 0.80)

    @field_validator("ci_level", mode="before")
    @classmethod
    def _v_ci(cls, v: Any) -> float:
        return _normalize_ci(v, 0.95)


# ── Cached Computation Steps (`@jasp.step(cache="auto")`) ────────────────────


def _series_to_float_array(series: pl.Series) -> np.ndarray:
    casted = series.cast(pl.Float64, strict=False)
    return np.array([math.nan if v is None else float(v) for v in casted.to_list()], dtype=np.float64)


def _validate_binary_indicator(arr: np.ndarray, label: str) -> np.ndarray:
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"'{label}' must be a logical variable (e.g., 0/1) with no missing values.")
    uniq = set(np.unique(arr).tolist())
    if not uniq.issubset({0.0, 1.0}):
        raise ValueError(f"'{label}' must be a logical variable (e.g., 0/1).")
    return arr.astype(bool)


@jasp.step(cache="auto")
def prepare_prophet_data_step(
    view: jasp.DatasetView,
    dependent: str,
    time_col: str,
    changepoints_col: str,
    carrying_capacity_col: str,
    minimum_col: str,
    history_indicator_col: str,
    covariates: tuple[str, ...],
) -> dict[str, Any]:
    """Extract, parse, and validate all selected columns into aligned NumPy arrays."""
    df = view.to_polars(include_row_id=True)
    n = df.height
    if n == 0:
        raise ValueError("Dataset contains no rows.")

    y_all = _series_to_float_array(df.get_column(dependent))
    if np.any(np.isinf(y_all)):
        raise ValueError("Found infinity in Dependent Variable.")

    try:
        ds_all = parse_timestamp_series(df.get_column(time_col))
    except ValueError as exc:
        raise ValueError(
            f"'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss). ({exc})"
        ) from exc

    row_ids = [int(r) for r in df.get_column("__row_id").to_list()]

    if history_indicator_col:
        h_arr = _series_to_float_array(df.get_column(history_indicator_col))
        hist_mask = _validate_binary_indicator(h_arr, "Include in Training")
    else:
        hist_mask = np.ones(n, dtype=bool)

    if changepoints_col:
        cp_arr = _series_to_float_array(df.get_column(changepoints_col))
        cp_mask = _validate_binary_indicator(cp_arr, "Changepoints")
    else:
        cp_mask = None

    cap_all: np.ndarray | None = None
    if carrying_capacity_col:
        cap_all = _series_to_float_array(df.get_column(carrying_capacity_col))
        if np.any(~np.isfinite(cap_all)):
            raise ValueError("'Carrying Capacity' contains missing or infinite values.")

    floor_all: np.ndarray | None = None
    if minimum_col:
        floor_all = _series_to_float_array(df.get_column(minimum_col))
        if np.any(~np.isfinite(floor_all)):
            raise ValueError("'Saturating Minimum' contains missing or infinite values.")

    cov_arrays: dict[str, np.ndarray] = {}
    for c in covariates:
        c_arr = _series_to_float_array(df.get_column(c))
        if np.any(~np.isfinite(c_arr)):
            raise ValueError("Covariate contains missing or infinite values.")
        cov_arrays[c] = c_arr

    y_train = y_all[hist_mask]
    y_train_fin = y_train[np.isfinite(y_train)]
    if y_train_fin.size < 2:
        raise ValueError("Dependent variable must have at least 2 finite training observations.")
    if float(np.std(y_train_fin)) == 0.0:
        raise ValueError("Dependent variable has zero variance in training observations.")

    for arr in cov_arrays.values():
        if float(np.std(arr[hist_mask])) == 0.0:
            raise ValueError("Covariate has zero variance in training observations.")

    return {
        "y_all": y_all,
        "ds_all": ds_all,
        "row_ids": row_ids,
        "hist_mask": hist_mask,
        "cp_mask": cp_mask,
        "cap_all": cap_all,
        "floor_all": floor_all,
        "cov_arrays": cov_arrays,
    }


@jasp.step(cache="auto")
def fit_prophet_step(
    prepared: dict[str, Any],
    *,
    growth: Literal["linear", "logistic"],
    use_cap_col: bool,
    use_floor_col: bool,
    const_cap: float,
    const_floor: float,
    use_manual_cp: bool,
    max_changepoints: int,
    changepoint_range: float,
    changepoint_prior_scale: float,
    seasonalities_spec: tuple[tuple[str, float, int, float, str, float, str], ...],
    regressors_spec: tuple[tuple[str, float, bool, str], ...],
    estimation: Literal["map", "mcmc"],
    mcmc_samples: int,
    seed: int,
) -> ProphetModel:
    """Cached Prophet fit step — independent of display, CI width, prediction range, and plot toggles."""
    hist_mask = prepared["hist_mask"]
    ds_train = prepared["ds_all"][hist_mask]
    y_train = prepared["y_all"][hist_mask]

    cap_train: np.ndarray | None = None
    floor_train: np.ndarray | None = None
    if growth == "logistic":
        if use_cap_col and prepared["cap_all"] is not None:
            cap_train = prepared["cap_all"][hist_mask]
        else:
            cap_train = np.full(len(ds_train), float(const_cap), dtype=np.float64)

        if use_floor_col and prepared["floor_all"] is not None:
            floor_train = prepared["floor_all"][hist_mask]
        else:
            floor_train = np.full(len(ds_train), float(const_floor), dtype=np.float64)

    manual_cp: np.ndarray | None = None
    if use_manual_cp and prepared["cp_mask"] is not None:
        manual_cp = prepared["ds_all"][prepared["cp_mask"] & hist_mask]

    seas_cfgs = [
        SeasonalityConfig(
            name=s[0],
            period_days=s[1],
            fourier_order=s[2],
            prior_scale=s[3],
            mode="multiplicative" if s[4] == "multiplicative" else "additive",
            period_raw=s[5],
            unit=s[6],
        )
        for s in seasonalities_spec
    ]
    reg_cfgs = [
        RegressorConfig(
            name=r[0],
            prior_scale=r[1],
            standardize=r[2],
            mode="multiplicative" if r[3] == "multiplicative" else "additive",
        )
        for r in regressors_spec
    ]
    reg_train = {r.name: prepared["cov_arrays"][r.name][hist_mask] for r in reg_cfgs}

    return fit_prophet(
        ds_epochs=ds_train,
        y=y_train,
        growth=growth,
        cap=cap_train,
        floor=floor_train,
        manual_changepoints_ds=manual_cp,
        n_changepoints=max_changepoints,
        changepoint_range=changepoint_range,
        changepoint_prior_scale=changepoint_prior_scale,
        seasonalities=seas_cfgs,
        regressors=reg_cfgs,
        regressor_values=reg_train,
        estimation=estimation,
        mcmc_samples=mcmc_samples,
        interval_width=0.80,
        uncertainty_samples=0,
        seed=seed,
    )


@jasp.step(cache="auto")
def predict_prophet_step(
    model: ProphetModel,
    prepared: dict[str, Any],
    *,
    prediction_type: Literal["periodicalPrediction", "nonperiodicalPrediction"],
    periodical_number: int,
    periodical_unit: str,
    nonperiodical_start: str,
    nonperiodical_end: str,
    nonperiodical_unit: str,
    use_cap_col: bool,
    use_floor_col: bool,
    const_cap: float,
    const_floor: float,
    interval_width: float,
    uncertainty_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Cached forecast prediction step (keyed by STEP_REF(model) + prediction range + interval settings)."""
    if prediction_type == "periodicalPrediction":
        last_hist = float(np.max(model.history_ds))
        if periodical_number > 0:
            future_only = make_period_steps(last_hist, periodical_number, periodical_unit, include_start=False)
            fut_ds = np.concatenate([model.history_ds, future_only])
        else:
            fut_ds = model.history_ds.copy()
    else:
        t_start = parse_single_timestamp(nonperiodical_start)
        t_end = parse_single_timestamp(nonperiodical_end)
        fut_ds = make_range_sequence(t_start, t_end, nonperiodical_unit)

    ds_all = prepared["ds_all"]
    ds_to_idx: dict[int, int] = {int(round(float(t))): i for i, t in enumerate(ds_all.tolist())}

    def _lookup_col(arr: np.ndarray, err_msg: str) -> np.ndarray:
        out = np.empty(len(fut_ds), dtype=np.float64)
        for i, t in enumerate(fut_ds.tolist()):
            row_i = ds_to_idx.get(int(round(float(t))))
            if row_i is None:
                raise ValueError(err_msg)
            out[i] = float(arr[row_i])
        return out

    fut_cap: np.ndarray | None = None
    fut_floor: np.ndarray | None = None
    if model.growth == "logistic":
        if use_cap_col and prepared["cap_all"] is not None:
            fut_cap = _lookup_col(
                prepared["cap_all"],
                "When 'Carrying Capacity' is used in the model, predictions cannot be carried out "
                "unless 'Carrying Capacity' is also supplied for the predicted period.",
            )
        else:
            fut_cap = np.full(len(fut_ds), float(const_cap), dtype=np.float64)

        if use_floor_col and prepared["floor_all"] is not None:
            fut_floor = _lookup_col(
                prepared["floor_all"],
                "When 'Saturating Minimum' is used in the model, predictions cannot be carried out "
                "unless 'Saturating Minimum' is also supplied for the predicted period.",
            )
        else:
            fut_floor = np.full(len(fut_ds), float(const_floor), dtype=np.float64)

    fut_regs: dict[str, np.ndarray] = {}
    for reg in model.regressors:
        fut_regs[reg.name] = _lookup_col(
            prepared["cov_arrays"][reg.name],
            "When 'Covariates' are used in the model, predictions cannot be carried out "
            "unless the covariates are also observed for the predicted period.",
        )

    eff_unc = 1 if model.estimation == "mcmc" else int(uncertainty_samples)
    model_pred = ProphetModel(
        **{
            **model.__dict__,
            "interval_width": float(interval_width),
            "uncertainty_samples": max(0, eff_unc),
        }
    )
    return predict_prophet(
        model_pred,
        fut_ds,
        cap=fut_cap,
        floor=fut_floor,
        regressor_values=fut_regs,
        compute_uncertainty=(eff_unc > 0),
        seed=seed,
    )


@jasp.step(cache="auto")
def predict_seasonality_step(
    model: ProphetModel,
    seas_name: str,
    period_raw: float,
    unit: str,
    interval_width: float,
    seed: int,
) -> dict[str, Any]:
    """Per-seasonality 1-cycle prediction step (looped OUTSIDE the step for independent caching)."""
    if period_raw > 3.0 and unit == "years":
        start_ep = float(model.history_ds[0])
    else:
        start_ep = parse_single_timestamp("2018-01-01 00:00:00")

    n_steps = max(1, int(round(period_raw)))
    if n_steps <= 4 and unit != "years":
        total_sec = float(period_raw) * UNIT_TO_DAYS[unit] * 86400.0
        ds_grid = np.linspace(start_ep, start_ep + total_sec, 65, dtype=np.float64)
    else:
        ds_grid = make_period_steps(start_ep, n_steps, unit, include_start=True)

    cap_grid = np.ones(len(ds_grid), dtype=np.float64) if model.growth == "logistic" else None
    floor_grid = np.zeros(len(ds_grid), dtype=np.float64) if model.logistic_floor else None
    zero_regs = {r.name: np.zeros(len(ds_grid), dtype=np.float64) for r in model.regressors}

    eff_unc = 1 if model.estimation == "mcmc" else 0
    model_pred = ProphetModel(
        **{
            **model.__dict__,
            "interval_width": float(interval_width),
            "uncertainty_samples": eff_unc,
        }
    )
    pred = predict_prophet(
        model_pred,
        ds_grid,
        cap=cap_grid,
        floor=floor_grid,
        regressor_values=zero_regs,
        compute_uncertainty=(eff_unc > 0),
        seed=seed,
    )
    vals = pred[seas_name]
    lo = pred.get(f"{seas_name}_lower", vals)
    hi = pred.get(f"{seas_name}_upper", vals)
    return {
        "ds": ds_grid,
        "values": vals,
        "lower": lo,
        "upper": hi,
    }


@jasp.step(cache="auto")
def cross_validation_step(
    model: ProphetModel,
    *,
    horizon: int,
    unit: str,
    period: int,
    initial: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Cached simulated historical forecasts (cross-validation) step."""
    return cross_validation(
        model,
        horizon=float(horizon),
        unit=unit,
        period=float(period),
        initial=float(initial),
        seed=seed,
    )


# ── Helpers for Validation & Spec Construction ───────────────────────────────


def _parse_optional_range(
    enabled: bool, start_str: str, end_str: str
) -> tuple[float | None, float | None] | None:
    if not enabled:
        return None
    lo: float | None = None
    hi: float | None = None
    if start_str.strip():
        try:
            lo = parse_single_timestamp(start_str.strip())
        except ValueError as exc:
            raise ValueError("'Start' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss)") from exc
    if end_str.strip():
        try:
            hi = parse_single_timestamp(end_str.strip())
        except ValueError as exc:
            raise ValueError("'End' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss)") from exc
    if lo is not None and hi is not None and hi < lo:
        raise ValueError("'End' must be on or after 'Start'.")
    return (lo, hi)


def _build_regressor_specs(opts: ProphetOptions) -> tuple[tuple[str, float, bool, str], ...]:
    by_var = {item.variable: item for item in opts.assigned_covariates if item.variable}
    specs: list[tuple[str, float, bool, str]] = []
    for cov in opts.covariates:
        if not cov:
            continue
        item = by_var.get(cov)
        if item is not None:
            ps = item.prior_sigma if item.prior_sigma > 0.0 else 10.0
            specs.append((cov, float(ps), bool(item.standardize), item.mode))
        else:
            specs.append((cov, 10.0, True, "additive"))
    return tuple(specs)


def _build_seasonality_specs(
    opts: ProphetOptions,
) -> tuple[tuple[str, float, int, float, str, float, str], ...]:
    specs: list[tuple[str, float, int, float, str, float, str]] = []
    seen: set[str] = set()
    for idx, seas in enumerate(opts.seasonalities, start=1):
        raw_name = seas.name.strip()
        if not _is_valid_seasonality_name(raw_name):
            raise ValueError(
                "Seasonality names must only contain letters, numbers, dots, or underscores "
                "and must start with a letter or a dot not followed by a number."
            )
        name = raw_name if raw_name else f"seasonality_{idx}"
        if name in seen:
            name = f"{name}_{idx}"
        seen.add(name)
        period_raw = float(seas.period)
        if period_raw <= 0.0:
            raise ValueError(f"Seasonality '{name}' period must be positive.")
        period_days = period_raw * UNIT_TO_DAYS[seas.unit]
        ps = float(seas.prior_sigma) if seas.prior_sigma > 0.0 else 10.0
        fo = max(1, int(seas.fourier_order))
        specs.append((name, period_days, fo, ps, seas.mode, period_raw, seas.unit))
    return tuple(specs)


def _validate_logistic_bounds(opts: ProphetOptions, prepared: dict[str, Any]) -> None:
    if opts.growth != "logistic":
        return
    cap_all = prepared["cap_all"]
    floor_all = prepared["floor_all"]
    if cap_all is not None and floor_all is not None:
        if not bool(np.all(cap_all > floor_all)):
            raise ValueError("'Carrying Capacity' must always be larger than 'Saturating Minimum'.")
    elif cap_all is not None:
        if not bool(np.all(cap_all > opts.logistic_growth_saturating_min)):
            raise ValueError("'Carrying Capacity' must always be larger than 'Constant saturating minimum'.")
    elif floor_all is not None:
        if not bool(np.all(opts.logistic_growth_carrying_capacity > floor_all)):
            raise ValueError("'Constant carrying capacity' must always be larger than 'Saturating Minimum'.")
    else:
        if opts.logistic_growth_carrying_capacity <= opts.logistic_growth_saturating_min:
            raise ValueError(
                "'Constant carrying capacity' must always be larger than 'Constant saturating minimum'."
            )


# ── Main `@jasp.analysis("Prophet")` Entry Point ─────────────────────────────


@jasp.analysis("Prophet", options_model=ProphetOptions)
def prophet_analysis(data: jasp.Dataset, opts: ProphetOptions) -> jasp.Report:
    """Meta Prophet time-series forecasting analysis for NEO JASP."""
    report = jasp.Report()

    if opts.growth == "logistic":
        ready = bool(
            opts.dependent
            and opts.time
            and (
                opts.carrying_capacity
                or opts.logistic_growth_carrying_capacity != opts.logistic_growth_saturating_min
            )
        )
    else:
        ready = bool(opts.dependent and opts.time)

    if not ready:
        if opts.estimation == "mcmc":
            ci_pct_e = int(round(opts.ci_level * 100))
            report.table(
                "model_summary",
                "Posterior Summary Table",
                columns=[
                    _col("par", "Parameter", "string"),
                    _col("mean", "Mean"),
                    _col("sd", "SD"),
                    _col("lowerCri", "Lower", overtitle=f"{ci_pct_e}% CI"),
                    _col("upperCri", "Upper", overtitle=f"{ci_pct_e}% CI"),
                    _col("rhat", "R-hat"),
                    _col("bulkEss", "ESS (bulk)", "int"),
                    _col("tailEss", "ESS (tail)", "int"),
                ],
                rows=[],
                footnotes=[
                    _fn(
                        "fn_mcmc_hint",
                        "Prophet MCMC can take longer on large series; test with fewer MCMC samples first if needed.",
                    ),
                    _fn("fn_cit", _PROPHET_CITATION),
                ],
            )
        else:
            report.table(
                "model_summary",
                "Parameter Estimates Table",
                columns=[
                    _col("k", "Growth rate (k)"),
                    _col("m", "Offset (m)"),
                    _col("sigmaObs", "Residual SD (σ)"),
                ],
                rows=[],
                footnotes=[_fn("fn_cit", _PROPHET_CITATION)],
            )
        return report

    # Validate nonperiodical prediction dates early if supplied
    if (
        opts.prediction_type == "nonperiodicalPrediction"
        and opts.nonperiodical_prediction_start.strip()
        and opts.nonperiodical_prediction_end.strip()
    ):
        try:
            parse_single_timestamp(opts.nonperiodical_prediction_start.strip())
        except ValueError:
            report.callout(
                "validation_error",
                "'Start' for nonperiodical prediction must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss).",
                level="error",
                title="Validation Error",
            )
            return report
        try:
            parse_single_timestamp(opts.nonperiodical_prediction_end.strip())
        except ValueError:
            report.callout(
                "validation_error",
                "'End' for nonperiodical prediction must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss).",
                level="error",
                title="Validation Error",
            )
            return report

    use_cap_col = opts.growth == "logistic" and bool(opts.carrying_capacity)
    use_floor_col = opts.growth == "logistic" and bool(opts.minimum)
    needed_cols = list(
        dict.fromkeys(
            c
            for c in [
                opts.dependent,
                opts.time,
                opts.changepoints,
                opts.carrying_capacity if use_cap_col else "",
                opts.minimum if use_floor_col else "",
                opts.history_indicator,
                *opts.covariates,
            ]
            if c
        )
    )
    sub = data.select(needed_cols)

    dep_label = data.display_name(opts.dependent)
    time_label = data.display_name(opts.time)
    cov_labels = {c: data.display_name(c) for c in opts.covariates if c}

    # Step 1: Prepare & validate data
    try:
        prepared = prepare_prophet_data_step(
            sub,
            opts.dependent,
            opts.time,
            opts.changepoints,
            opts.carrying_capacity if use_cap_col else "",
            opts.minimum if use_floor_col else "",
            opts.history_indicator,
            tuple(c for c in opts.covariates if c),
        )
        _validate_logistic_bounds(opts, prepared)
        seas_specs = _build_seasonality_specs(opts)
        reg_specs = _build_regressor_specs(opts)
    except ValueError as exc:
        report.callout("validation_error", str(exc), level="error", title="Validation Error")
        return report

    # Step 2: Fit Prophet model (cached independently of tables/plots/CI/prediction horizon!)
    try:
        model = fit_prophet_step(
            prepared,
            growth=opts.growth,
            use_cap_col=use_cap_col,
            use_floor_col=use_floor_col,
            const_cap=float(opts.logistic_growth_carrying_capacity),
            const_floor=float(opts.logistic_growth_saturating_min),
            use_manual_cp=bool(opts.changepoints),
            max_changepoints=int(opts.max_changepoints),
            changepoint_range=float(opts.changepoint_range),
            changepoint_prior_scale=float(opts.changepoint_prior_scale),
            seasonalities_spec=seas_specs,
            regressors_spec=reg_specs,
            estimation=opts.estimation,
            mcmc_samples=int(opts.mcmc_samples),
            seed=int(opts.seed),
        )
    except ValueError as exc:
        report.callout("fit_error", str(exc), level="error", title="Model Estimation Error")
        return report

    # ── 1. History Plot ──
    if opts.history_plot:
        h_mask = prepared["hist_mask"]
        h_ds = prepared["ds_all"][h_mask]
        h_y = prepared["y_all"][h_mask]
        h_rids = [prepared["row_ids"][i] for i in np.flatnonzero(h_mask).tolist()]
        try:
            h_range = _parse_optional_range(opts.history_plot_range, opts.history_plot_start, opts.history_plot_end)
            h_chart = build_history_plot(
                h_ds,
                h_y,
                h_rids,
                time_label=time_label,
                dep_label=dep_label,
                plot_type=opts.history_plot_type,
                x_range=h_range,
            )
            report.plot("history_plot", "History Plot", h_chart)
        except ValueError as exc:
            report.callout("history_plot_error", str(exc), level="error", title="History Plot")

    # ── 2. Model Summary Table (MAP or MCMC) ──
    ci_pct = int(round(opts.ci_level * 100))
    scale_fn = _fn(
        "fn_scale",
        f"Parameters are estimated on Prophet's internal scaled coordinates "
        f"(y_scale = {model.y_scale:.4g}, t_scale = {model.t_scale / 86400.0:.4g} days).",
    )
    cit_fn = _fn("fn_cit", _PROPHET_CITATION)
    summary_footnotes = [scale_fn, cit_fn]
    for w_idx, w_msg in enumerate(model.warnings):
        summary_footnotes.append(_fn(f"fn_warn_{w_idx}", w_msg))

    if opts.estimation == "map":
        k_val = float(model.params_k[0])
        m_val = float(model.params_m[0])
        sig_val = float(model.params_sigma_obs[0])
        report.table(
            "model_summary",
            "Parameter Estimates Table",
            columns=[
                _col("k", "Growth rate (k)"),
                _col("m", "Offset (m)"),
                _col("sigmaObs", "Residual SD (σ)"),
            ],
            rows=[{"k": k_val, "m": m_val, "sigmaObs": sig_val}],
            footnotes=summary_footnotes,
            export={
                "estimation": "map",
                "growth": opts.growth,
                "yScale": model.y_scale,
                "tScaleSeconds": model.t_scale,
                "k": k_val,
                "m": m_val,
                "sigmaObs": sig_val,
            },
        )
    else:
        assert model.chains_k is not None
        assert model.chains_m is not None
        assert model.chains_sigma_obs is not None
        s_k = summarize_mcmc_parameter(model.chains_k, opts.ci_level)
        s_m = summarize_mcmc_parameter(model.chains_m, opts.ci_level)
        s_sig = summarize_mcmc_parameter(model.chains_sigma_obs, opts.ci_level)
        overtitle = f"{ci_pct}% CI"
        rows_mcmc = [
            {
                "par": "Growth rate (k)",
                "mean": s_k["mean"],
                "sd": s_k["sd"],
                "lowerCri": s_k["lower"],
                "upperCri": s_k["upper"],
                "rhat": s_k["rhat"],
                "bulkEss": int(s_k["bulk_ess"]),
                "tailEss": int(s_k["tail_ess"]),
            },
            {
                "par": "Offset (m)",
                "mean": s_m["mean"],
                "sd": s_m["sd"],
                "lowerCri": s_m["lower"],
                "upperCri": s_m["upper"],
                "rhat": s_m["rhat"],
                "bulkEss": int(s_m["bulk_ess"]),
                "tailEss": int(s_m["tail_ess"]),
            },
            {
                "par": "Residual SD (σ)",
                "mean": s_sig["mean"],
                "sd": s_sig["sd"],
                "lowerCri": s_sig["lower"],
                "upperCri": s_sig["upper"],
                "rhat": s_sig["rhat"],
                "bulkEss": int(s_sig["bulk_ess"]),
                "tailEss": int(s_sig["tail_ess"]),
            },
        ]
        report.table(
            "model_summary",
            "Posterior Summary Table",
            columns=[
                _col("par", "Parameter", "string"),
                _col("mean", "Mean"),
                _col("sd", "SD"),
                _col("lowerCri", "Lower", overtitle=overtitle),
                _col("upperCri", "Upper", overtitle=overtitle),
                _col("rhat", "R-hat"),
                _col("bulkEss", "ESS (bulk)", "int"),
                _col("tailEss", "ESS (tail)", "int"),
            ],
            rows=rows_mcmc,
            footnotes=summary_footnotes,
            export={
                "estimation": "mcmc",
                "growth": opts.growth,
                "yScale": model.y_scale,
                "tScaleSeconds": model.t_scale,
                "k": s_k,
                "m": s_m,
                "sigmaObs": s_sig,
            },
        )

    # Optional Covariate Estimates Table when extra covariates are included
    if model.regressors:
        cov_col_indices = {r.name: model.feature_names.index(r.name) for r in model.regressors}
        if opts.estimation == "map":
            cov_rows = [
                {
                    "covariate": cov_labels.get(r.name, data.display_name(r.name)),
                    "mode": r.mode.capitalize(),
                    "beta": float(model.params_beta[0, cov_col_indices[r.name]]),
                }
                for r in model.regressors
            ]
            report.table(
                "covariate_summary",
                "Covariate Estimates Table",
                columns=[
                    _col("covariate", "Covariate", "string"),
                    _col("mode", "Mode", "string"),
                    _col("beta", "Coefficient (β)"),
                ],
                rows=cov_rows,
            )
        else:
            assert model.chains_beta is not None
            overtitle = f"{ci_pct}% CI"
            cov_rows = []
            for r in model.regressors:
                j_col = cov_col_indices[r.name]
                sb = summarize_mcmc_parameter(model.chains_beta[:, :, j_col], opts.ci_level)
                cov_rows.append(
                    {
                        "covariate": cov_labels.get(r.name, data.display_name(r.name)),
                        "mode": r.mode.capitalize(),
                        "mean": sb["mean"],
                        "sd": sb["sd"],
                        "lowerCri": sb["lower"],
                        "upperCri": sb["upper"],
                        "rhat": sb["rhat"],
                        "bulkEss": int(sb["bulk_ess"]),
                        "tailEss": int(sb["tail_ess"]),
                    }
                )
            report.table(
                "covariate_summary",
                "Covariate Posterior Summary Table",
                columns=[
                    _col("covariate", "Covariate", "string"),
                    _col("mode", "Mode", "string"),
                    _col("mean", "Mean"),
                    _col("sd", "SD"),
                    _col("lowerCri", "Lower", overtitle=overtitle),
                    _col("upperCri", "Upper", overtitle=overtitle),
                    _col("rhat", "R-hat"),
                    _col("bulkEss", "ESS (bulk)", "int"),
                    _col("tailEss", "ESS (tail)", "int"),
                ],
                rows=cov_rows,
            )

    # ── 3. Changepoint Table ──
    if opts.change_point_table:
        cp_strs = format_timestamps_display(model.changepoints_ds)
        if opts.estimation == "map":
            deltas = model.params_delta[0] if not model.has_dummy_changepoint else np.array([], dtype=np.float64)
            cp_rows = [{"ds": s, "delta": float(d)} for s, d in zip(cp_strs, deltas.tolist())]
            report.table(
                "changepoint_table",
                "Changepoint Estimates Table",
                columns=[
                    _col("ds", "Changepoint", "string"),
                    _col("delta", "Change in growth rate (δ)"),
                ],
                rows=cp_rows,
                footnotes=[cit_fn],
            )
        else:
            assert model.chains_delta is not None
            overtitle_d = "Change in growth rate (δ)"
            overtitle_ci = f"{ci_pct}% CI"
            cp_rows = []
            if not model.has_dummy_changepoint:
                for idx_cp, s in enumerate(cp_strs):
                    sd_info = summarize_mcmc_parameter(model.chains_delta[:, :, idx_cp], opts.ci_level)
                    cp_rows.append(
                        {
                            "ds": s,
                            "mean": sd_info["mean"],
                            "sd": sd_info["sd"],
                            "lowerCri": sd_info["lower"],
                            "upperCri": sd_info["upper"],
                        }
                    )
            report.table(
                "changepoint_table",
                "Changepoint Posterior Summary Table",
                columns=[
                    _col("ds", "Changepoint", "string"),
                    _col("mean", "Mean", overtitle=overtitle_d),
                    _col("sd", "SD", overtitle=overtitle_d),
                    _col("lowerCri", "Lower", overtitle=overtitle_ci),
                    _col("upperCri", "Upper", overtitle=overtitle_ci),
                ],
                rows=cp_rows,
                footnotes=[cit_fn],
            )

    # ── 4. Predictions & Save Predictions Output Dataset ──
    has_periodical_pred = (
        opts.prediction_type == "periodicalPrediction"
        and (opts.periodical_prediction_number > 0 or opts.save_predictions)
    )
    has_nonperiodical_pred = (
        opts.prediction_type == "nonperiodicalPrediction"
        and bool(opts.nonperiodical_prediction_start.strip())
        and bool(opts.nonperiodical_prediction_end.strip())
    )
    need_predictions = has_periodical_pred or has_nonperiodical_pred

    pred_res: dict[str, Any] | None = None
    pred_err: str | None = None
    if need_predictions:
        try:
            pred_res = predict_prophet_step(
                model,
                prepared,
                prediction_type=opts.prediction_type,
                periodical_number=int(opts.periodical_prediction_number),
                periodical_unit=opts.periodical_prediction_unit,
                nonperiodical_start=opts.nonperiodical_prediction_start.strip(),
                nonperiodical_end=opts.nonperiodical_prediction_end.strip(),
                nonperiodical_unit=opts.nonperiodical_prediction_unit,
                use_cap_col=use_cap_col,
                use_floor_col=use_floor_col,
                const_cap=float(opts.logistic_growth_carrying_capacity),
                const_floor=float(opts.logistic_growth_saturating_min),
                interval_width=float(opts.prediction_interval_level),
                uncertainty_samples=int(opts.prediction_interval_samples),
                seed=int(opts.seed),
            )
        except ValueError as exc:
            pred_err = str(exc)
            report.callout("prediction_error", pred_err, level="error", title="Prediction Error")

    if opts.save_predictions and pred_res is not None:
        export_cols: dict[str, Any] = {
            "ds": format_timestamps_display(pred_res["ds"]),
            "trend": np.asarray(pred_res["trend"], dtype=np.float64),
            "trend_lower": np.asarray(pred_res["trend_lower"], dtype=np.float64),
            "trend_upper": np.asarray(pred_res["trend_upper"], dtype=np.float64),
            "yhat": np.asarray(pred_res["yhat"], dtype=np.float64),
            "yhat_lower": np.asarray(pred_res["yhat_lower"], dtype=np.float64),
            "yhat_upper": np.asarray(pred_res["yhat_upper"], dtype=np.float64),
            "additive_terms": np.asarray(
                pred_res.get("additive_terms", np.zeros_like(pred_res["yhat"])), dtype=np.float64
            ),
            "multiplicative_terms": np.asarray(
                pred_res.get("multiplicative_terms", np.zeros_like(pred_res["yhat"])), dtype=np.float64
            ),
        }
        col_types: dict[str, str] = {k: ("nominal" if k == "ds" else "scale") for k in export_cols}
        if "cap" in pred_res:
            export_cols["cap"] = np.asarray(pred_res["cap"], dtype=np.float64)
            col_types["cap"] = "scale"
        if "floor" in pred_res:
            export_cols["floor"] = np.asarray(pred_res["floor"], dtype=np.float64)
            col_types["floor"] = "scale"
        for s_cfg in model.seasonalities:
            if s_cfg.name in pred_res and s_cfg.name not in export_cols:
                export_cols[s_cfg.name] = np.asarray(pred_res[s_cfg.name], dtype=np.float64)
                col_types[s_cfg.name] = "scale"
        for r_cfg in model.regressors:
            clean_r = cov_labels.get(r_cfg.name, data.display_name(r_cfg.name))
            if r_cfg.name in pred_res and clean_r not in export_cols:
                export_cols[clean_r] = np.asarray(pred_res[r_cfg.name], dtype=np.float64)
                col_types[clean_r] = "scale"

        pred_df = pl.DataFrame(export_cols)
        ds_title = opts.predictions_dataset_title.strip() or "Prophet Predictions"
        report.output_dataset(
            "predictions",
            title=ds_title,
            data=pred_df,
            description=(
                f"Prophet forecast predictions ({pred_df.height} timestamps; "
                f"{opts.growth} growth, {opts.estimation.upper()})."
            ),
            column_types=col_types,
            commit="auto",
        )

    # ── 5. Cross-Validation (Simulated Historical Forecasts) & Evaluation Table ──
    cv_res: dict[str, np.ndarray] | None = None
    cv_err: str | None = None
    if opts.cross_validation:
        try:
            cv_res = cross_validation_step(
                model,
                horizon=int(opts.cross_validation_horizon),
                unit=opts.cross_validation_unit,
                period=int(opts.cross_validation_period),
                initial=int(opts.cross_validation_initial),
                seed=int(opts.seed),
            )
        except ValueError as exc:
            cv_err = str(exc)

    if opts.cross_validation and opts.performance_metrics:
        ev_cols = [_col("horizon", "Horizon")]
        if opts.performance_metrics_mse:
            ev_cols.append(_col("mse", "MSE"))
        if opts.performance_metrics_rmse:
            ev_cols.append(_col("rmse", "RMSE"))
        if opts.performance_metrics_mape:
            ev_cols.append(_col("mape", "MAPE"))

        ev_rows: list[dict[str, Any]] = []
        ev_fns = [cit_fn]
        if cv_err is not None:
            ev_fns.append(_fn("fn_cv_err", cv_err))
        elif cv_res is not None:
            pm = performance_metrics(cv_res, unit=opts.cross_validation_unit, rolling_window=0.0)
            if opts.performance_metrics_mape and not pm["can_mape"]:
                ev_fns.append(_fn("fn_mape_zero", "MAPE skipped because observed values are close to 0."))
            for i_h, hv in enumerate(pm["horizon"].tolist()):
                row: dict[str, Any] = {"horizon": float(hv)}
                if opts.performance_metrics_mse:
                    row["mse"] = float(pm["mse"][i_h])
                if opts.performance_metrics_rmse:
                    row["rmse"] = float(pm["rmse"][i_h])
                if opts.performance_metrics_mape:
                    row["mape"] = float(pm["mape"][i_h]) if pm["mape"] is not None else None
                ev_rows.append(row)

        report.table(
            "evaluation_table",
            "Simulated Historical Forecasts Table",
            columns=ev_cols,
            rows=ev_rows,
            footnotes=ev_fns,
        )

    # ── 6. Forecast Plots Section ──
    if opts.forecast_plot_overall or opts.forecast_plot_trend:
        fc_rep = jasp.Report()
        if pred_res is None:
            fc_rep.callout(
                "forecast_plots_empty",
                pred_err
                or "Cannot draw forecast plots; no forecasts computed. "
                "Set 'Number of periods' > 0 or supply a nonperiodical prediction date range.",
                level="warning",
                title="Forecast Plots",
            )
        else:
            h_mask = prepared["hist_mask"]
            h_ds = prepared["ds_all"][h_mask]
            h_y = prepared["y_all"][h_mask]
            h_rids = [prepared["row_ids"][i] for i in np.flatnonzero(h_mask).tolist()]
            if opts.forecast_plot_overall:
                try:
                    ov_range = _parse_optional_range(
                        opts.forecast_plot_overall_range,
                        opts.forecast_plot_overall_start,
                        opts.forecast_plot_overall_end,
                    )
                    ov_chart = build_forecast_plot(
                        pred_ds=pred_res["ds"],
                        y_pred=pred_res["yhat"],
                        y_lower=pred_res["yhat_lower"],
                        y_upper=pred_res["yhat_upper"],
                        hist_ds=h_ds,
                        hist_y=h_y,
                        hist_row_ids=h_rids,
                        changepoints_ds=model.changepoints_ds,
                        time_label=time_label,
                        dep_label=dep_label,
                        plot_kind="yhat",
                        show_data_points=opts.forecast_plot_overall_data_points,
                        show_changepoints=opts.forecast_plot_overall_changepoints,
                        cap=pred_res.get("cap"),
                        floor=pred_res.get("floor"),
                        show_cap=(opts.growth == "logistic" and opts.forecast_plot_overall_carrying_capacity),
                        show_floor=(opts.growth == "logistic" and opts.forecast_plot_overall_saturating_minimum),
                        x_range=ov_range,
                    )
                    fc_rep.plot("forecast_plot_overall", "Overall", ov_chart)
                except ValueError as exc:
                    fc_rep.callout("forecast_overall_err", str(exc), level="error", title="Overall")

            if opts.forecast_plot_trend:
                try:
                    tr_range = _parse_optional_range(
                        opts.forecast_plot_trend_range,
                        opts.forecast_plot_trend_start,
                        opts.forecast_plot_trend_end,
                    )
                    tr_chart = build_forecast_plot(
                        pred_ds=pred_res["ds"],
                        y_pred=pred_res["trend"],
                        y_lower=pred_res["trend_lower"],
                        y_upper=pred_res["trend_upper"],
                        hist_ds=h_ds,
                        hist_y=h_y,
                        hist_row_ids=None,
                        changepoints_ds=model.changepoints_ds,
                        time_label=time_label,
                        dep_label=dep_label,
                        plot_kind="trend",
                        show_data_points=False,
                        show_changepoints=opts.forecast_plot_trend_changepoints,
                        x_range=tr_range,
                    )
                    fc_rep.plot("forecast_plot_trend", "Trend", tr_chart)
                except ValueError as exc:
                    fc_rep.callout("forecast_trend_err", str(exc), level="error", title="Trend")

        report.section("forecast_plots", "Forecast Plots", fc_rep.to_document().nodes)

    # ── 7. Seasonality Plots (loop OUTSIDE @jasp.step per seasonality!) ──
    if opts.seasonality_plots and model.seasonalities:
        seas_by_name = {s.name: s for s in model.seasonalities}
        matched_seas = [seas_by_name[nm] for nm in opts.seasonality_plots if nm in seas_by_name]
        if matched_seas:
            seas_rep = jasp.Report()
            for idx_s, s_cfg in enumerate(matched_seas):
                s_pred = predict_seasonality_step(
                    model,
                    s_cfg.name,
                    s_cfg.period_raw,
                    s_cfg.unit,
                    float(opts.prediction_interval_level),
                    int(opts.seed),
                )
                s_chart = build_seasonality_plot(
                    s_pred["ds"],
                    s_pred["values"],
                    s_pred["lower"],
                    s_pred["upper"],
                    dep_label=dep_label,
                    period_raw=s_cfg.period_raw,
                    unit=s_cfg.unit,
                    mode=s_cfg.mode,
                )
                seas_rep.plot(_safe_slug("seasonality", s_cfg.name, idx_s), s_cfg.name, s_chart)
            report.section("seasonality_plots", "Seasonality Plots", seas_rep.to_document().nodes)

    # ── 8. Covariate Plots ──
    if opts.covariate_plots and model.regressors:
        reg_mode_map = {r.name: r.mode for r in model.regressors}
        valid_cov_plots = [cp for cp in opts.covariate_plots if cp.variable in prepared["cov_arrays"]]
        if valid_cov_plots:
            cov_rep = jasp.Report()
            for idx_c, cp_item in enumerate(valid_cov_plots):
                c_var = cp_item.variable
                c_lbl = cov_labels.get(c_var, data.display_name(c_var))
                c_chart = build_covariate_plot(
                    prepared["ds_all"],
                    prepared["cov_arrays"][c_var],
                    prepared["row_ids"],
                    time_label=time_label,
                    cov_label=c_lbl,
                    plot_type=cp_item.plot_type,
                    mode=reg_mode_map.get(c_var, "additive"),
                )
                cov_rep.plot(_safe_slug("covariate", c_lbl, idx_c), c_lbl, c_chart)
            report.section("covariate_plots", "Covariate Plots", cov_rep.to_document().nodes)

    # ── 9. Performance Plots (MSE, RMSE, MAPE vs Horizon) ──
    if opts.cross_validation and (opts.mse_plot or opts.rmse_plot or opts.mape_plot):
        perf_rep = jasp.Report()
        if cv_err is not None or cv_res is None:
            perf_rep.callout(
                "performance_plots_err",
                cv_err or "Cross-validation did not produce results.",
                level="error",
                title="Performance Plots",
            )
        else:
            pm_pts = performance_metrics(cv_res, unit=opts.cross_validation_unit, rolling_window=-1.0)
            pm_avg = performance_metrics(cv_res, unit=opts.cross_validation_unit, rolling_window=0.0)
            if opts.mse_plot:
                perf_rep.plot(
                    "performance_plot_mse",
                    "MSE",
                    build_performance_plot(
                        pm_pts["horizon"],
                        pm_pts["mse"],
                        pm_avg["horizon"],
                        pm_avg["mse"],
                        metric_label="MSE",
                        unit_label=opts.cross_validation_unit,
                    ),
                )
            if opts.rmse_plot:
                perf_rep.plot(
                    "performance_plot_rmse",
                    "RMSE",
                    build_performance_plot(
                        pm_pts["horizon"],
                        pm_pts["rmse"],
                        pm_avg["horizon"],
                        pm_avg["rmse"],
                        metric_label="RMSE",
                        unit_label=opts.cross_validation_unit,
                    ),
                )
            if opts.mape_plot:
                if pm_pts["mape"] is not None and pm_avg["mape"] is not None:
                    perf_rep.plot(
                        "performance_plot_mape",
                        "MAPE",
                        build_performance_plot(
                            pm_pts["horizon"],
                            pm_pts["mape"],
                            pm_avg["horizon"],
                            pm_avg["mape"],
                            metric_label="MAPE",
                            unit_label=opts.cross_validation_unit,
                            is_percentage=True,
                        ),
                    )
                else:
                    perf_rep.callout(
                        "performance_plot_mape_skip",
                        "MAPE plot skipped because observed values are close to 0.",
                        level="warning",
                        title="MAPE",
                    )
        report.section("performance_plots", "Performance Plots", perf_rep.to_document().nodes)

    # ── 10. Parameter Plots (Changepoint Plot & MCMC Posterior Distributions) ──
    show_post = opts.posterior_plot and opts.estimation == "mcmc"
    if opts.changepoint_plot or show_post:
        par_rep = jasp.Report()
        if opts.changepoint_plot:
            if model.has_dummy_changepoint or model.changepoints_ds.size == 0:
                par_rep.callout(
                    "changepoint_plot_empty",
                    "No changepoints were estimated for this model.",
                    level="info",
                    title="Changepoint Plot",
                )
            else:
                deltas_plot = (
                    model.params_delta[0]
                    if opts.estimation == "map"
                    else np.mean(model.params_delta, axis=0)
                )
                par_rep.plot(
                    "changepoint_plot",
                    "Changepoint Plot",
                    build_changepoint_plot(
                        model.changepoints_ds,
                        deltas_plot,
                        time_label=time_label,
                    ),
                )

        if show_post:
            assert model.chains_k is not None
            assert model.chains_m is not None
            assert model.chains_sigma_obs is not None
            post_rep = jasp.Report()
            core_specs = [
                ("posterior_k", "Growth rate", "Growth rate (k)", model.params_k, model.chains_k),
                ("posterior_m", "Offset", "Offset (m)", model.params_m, model.chains_m),
                (
                    "posterior_sigma_obs",
                    "Residual SD",
                    "Residual SD (σ)",
                    model.params_sigma_obs,
                    model.chains_sigma_obs,
                ),
            ]
            for pid, ptitle, plabel, draws_1d, chains_2d in core_specs:
                summ = summarize_mcmc_parameter(chains_2d, opts.ci_level)
                post_rep.plot(
                    pid,
                    ptitle,
                    build_posterior_density_plot(
                        draws_1d,
                        param_label=plabel,
                        ci_lower=summ["lower"],
                        ci_upper=summ["upper"],
                        ci_level=opts.ci_level,
                    ),
                )
            par_rep.section("posterior_distributions", "Posterior Distributions", post_rep.to_document().nodes)

        report.section("parameter_plots", "Parameter Plots", par_rep.to_document().nodes)

    return report
