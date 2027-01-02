"""Theme-free Altair / Vega-Lite v6 plot builders for `jaspProphetNeo`.

All emitted charts follow NEO JASP Vega-Lite v6 invariants:
- Completely theme-free (no hardcoded background, font families, or ink colors).
- Never emit `jasp_zoom` (injected/hoisted centrally by `@jasp/results-ui`).
- Always set `clip=True` on curves, ribbons, rules, and point layers.
- Pass identical `title=...` on shared `X`/`Y` encodings across layered charts.
- Include `_row_id` + `jasp_select` on raw-observation charts for desktop brushing.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl

from jasp.time import epoch_to_datetime_utc, format_timestamps_iso_utc
from jasp_graphs import fft_gaussian_kde

from ._prophet_engine import UNIT_TO_DAYS

# Okabe-Ito colorblind-safe accents (theme-free, readable in both light & dark themes)
_PRIMARY_BLUE = "#0072B2"
_ACCENT_VERMILION = "#D55E00"
_OBS_SLATE = "#64748B"
_CAP_TEAL = "#009E73"
_FLOOR_PURPLE = "#CC79A7"


def _nice_breaks(lo: float, hi: float, target_n: int = 6) -> list[float]:
    """Compute clean R-`pretty`-style axis breaks covering `[lo, hi]`."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0]
    if hi <= lo:
        pad = abs(lo) * 0.1 if lo != 0.0 else 1.0
        lo, hi = lo - pad, hi + pad
    raw_step = (hi - lo) / max(1, target_n)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    b_lo = math.floor(lo / step + 1e-12) * step
    b_hi = math.ceil(hi / step - 1e-12) * step
    n_steps = max(1, int(round((b_hi - b_lo) / step)))
    out = [round(b_lo + i * step, 10) for i in range(n_steps + 1)]
    return [0.0 if abs(v) < 1e-12 else v for v in out]


def _uniform_date_format(span_seconds: float) -> str:
    """Return a clean uniform strftime format for a temporal span (avoids D3 mixed formats)."""
    span_days = max(0.0, float(span_seconds)) / 86400.0
    if span_days <= 2.0:
        return "%H:%M"
    if span_days <= 180.0:
        return "%b %d"
    if span_days <= 730.0:
        return "%b %Y"
    return "%Y"


def _epoch_to_vl_datetime(epoch: float) -> alt.DateTime:
    d = epoch_to_datetime_utc(epoch)
    return alt.DateTime(
        year=d.year,
        month=d.month,
        date=d.day,
        hours=d.hour,
        minutes=d.minute,
        seconds=d.second,
    )


def _seasonality_axis_spec(period_raw: float, unit: str) -> tuple[str, str]:
    """Match `.prophetGetPrettyDateLabels` from `jaspProphet/R/prophet.R`."""
    days_period = float(period_raw) * UNIT_TO_DAYS.get(unit, 1.0)
    if days_period <= 3.0 / 1440.0:
        return "%M:%S", "Time (min:sec)"
    if days_period <= 1.0 / 8.0:
        return "%H:%M", "Time (hour:min)"
    if days_period <= 3.0:
        return "%H", "Time (hour)"
    if days_period <= 15.0:
        return "%a", "Weekday"
    if days_period <= 29.0:
        return "%d", "Time (day)"
    if days_period <= 183.0:
        return "%m-%d", "Time (month-day)"
    if days_period <= 366.0:
        return "%m", "Time (month)"
    if days_period <= 3.0 * 366.0:
        return "%b", "Time (month)"
    return "%Y", "Time (year)"


def _fft_gaussian_kde(values: np.ndarray, n_grid: int = 256, cut: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Binned FFT Gaussian KDE delegating to `jasp_graphs.fft_gaussian_kde` with degenerate guards."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        x0 = float(arr[0]) if n == 1 else 0.0
        return np.array([x0 - 1.0, x0, x0 + 1.0]), np.array([0.0, 1.0, 0.0])

    if float(np.ptp(arr)) == 0.0:
        x0 = float(arr[0])
        span = max(abs(x0) * 0.1, 1e-3)
        xg = np.linspace(x0 - span, x0 + span, 65)
        yg = np.exp(-0.5 * ((xg - x0) / (span / 3.0)) ** 2)
        yg /= max(1e-12, float(np.trapezoid(yg, xg)))
        return xg, yg

    xg, yg, _ = fft_gaussian_kde(arr, n_grid=n_grid, cut=cut)
    return xg, yg


# ── 1. History Plot ──────────────────────────────────────────────────────────


def build_history_plot(
    ds_epochs: np.ndarray,
    y: np.ndarray,
    row_ids: Sequence[int] | None,
    *,
    time_label: str,
    dep_label: str,
    plot_type: Literal["points", "line", "both"] = "points",
    x_range: tuple[float | None, float | None] | None = None,
) -> alt.Chart | alt.LayerChart:
    """Plot observed training history with optional `_row_id` point brushing and date range filter."""
    ds_arr = np.asarray(ds_epochs, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    rids = list(row_ids) if row_ids is not None else None

    mask = np.isfinite(ds_arr) & np.isfinite(y_arr)
    if x_range is not None:
        if x_range[0] is not None:
            mask &= ds_arr >= x_range[0]
        if x_range[1] is not None:
            mask &= ds_arr <= x_range[1]

    idx = np.flatnonzero(mask)
    ds_f = ds_arr[idx]
    y_f = y_arr[idx]
    ds_iso = format_timestamps_iso_utc(ds_f)

    cols: dict[str, Any] = {"ds": ds_iso, "y": y_f.tolist()}
    has_sel = (rids is not None) and (plot_type in ("points", "both"))
    if has_sel and rids is not None:
        cols["_row_id"] = [int(rids[i]) for i in idx.tolist()]
    df_plot = pl.DataFrame(cols)

    x_scale_kw: dict[str, Any] = {}
    if x_range is not None and (x_range[0] is not None or x_range[1] is not None) and ds_arr.size > 0:
        lo_ep = x_range[0] if x_range[0] is not None else float(np.min(ds_arr))
        hi_ep = x_range[1] if x_range[1] is not None else float(np.max(ds_arr))
        if hi_ep > lo_ep:
            x_scale_kw["scale"] = alt.Scale(domain=[_epoch_to_vl_datetime(lo_ep), _epoch_to_vl_datetime(hi_ep)])

    x_enc = alt.X("ds:T", title=time_label, **x_scale_kw)
    y_enc = alt.Y("y:Q", title=dep_label, scale=alt.Scale(zero=False))

    layers: list[alt.Chart] = []
    if plot_type in ("line", "both"):
        line_df = df_plot.select(["ds", "y"])
        layers.append(
            alt.Chart(line_df)
            .mark_line(strokeWidth=1.75, color=_PRIMARY_BLUE, clip=True)
            .encode(x=x_enc, y=y_enc)
        )
    if plot_type in ("points", "both"):
        pt_chart = alt.Chart(df_plot).mark_circle(size=42, color=_OBS_SLATE, clip=True)
        if has_sel:
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            pt_chart = pt_chart.encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
                tooltip=[
                    alt.Tooltip("ds:T", title=time_label),
                    alt.Tooltip("y:Q", title=dep_label, format=".4g"),
                ],
            ).add_params(sel)
        else:
            pt_chart = pt_chart.encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("ds:T", title=time_label),
                    alt.Tooltip("y:Q", title=dep_label, format=".4g"),
                ],
            )
        layers.append(pt_chart)

    chart = layers[0] if len(layers) == 1 else alt.layer(*layers)
    return chart.properties(width=480, height=320)


# ── 2. Forecast Plots (Overall & Trend) ──────────────────────────────────────


def build_forecast_plot(
    *,
    pred_ds: np.ndarray,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    hist_ds: np.ndarray,
    hist_y: np.ndarray,
    hist_row_ids: Sequence[int] | None,
    changepoints_ds: np.ndarray,
    time_label: str,
    dep_label: str,
    plot_kind: Literal["yhat", "trend"] = "yhat",
    show_data_points: bool = False,
    show_changepoints: bool = False,
    cap: np.ndarray | None = None,
    floor: np.ndarray | None = None,
    show_cap: bool = False,
    show_floor: bool = False,
    x_range: tuple[float | None, float | None] | None = None,
) -> alt.LayerChart:
    """Build Overall Forecast or Trend Forecast plot with shaded prediction ribbon and reference rules."""
    p_ds = np.asarray(pred_ds, dtype=np.float64)
    p_y = np.asarray(y_pred, dtype=np.float64)
    p_lo = np.asarray(y_lower, dtype=np.float64)
    p_hi = np.asarray(y_upper, dtype=np.float64)

    mask = np.isfinite(p_ds) & np.isfinite(p_y)
    if x_range is not None:
        if x_range[0] is not None:
            mask &= p_ds >= x_range[0]
        if x_range[1] is not None:
            mask &= p_ds <= x_range[1]

    p_idx = np.flatnonzero(mask)
    if p_idx.size == 0:
        p_idx = np.arange(len(p_ds))

    df_pred = pl.DataFrame(
        {
            "ds": format_timestamps_iso_utc(p_ds[p_idx]),
            "y": p_y[p_idx].tolist(),
            "lo": p_lo[p_idx].tolist(),
            "hi": p_hi[p_idx].tolist(),
        }
    )

    x_scale_kw: dict[str, Any] = {}
    if x_range is not None and (x_range[0] is not None or x_range[1] is not None) and p_ds.size > 0:
        lo_ep = x_range[0] if x_range[0] is not None else float(np.min(p_ds))
        hi_ep = x_range[1] if x_range[1] is not None else float(np.max(p_ds))
        if hi_ep > lo_ep:
            x_scale_kw["scale"] = alt.Scale(domain=[_epoch_to_vl_datetime(lo_ep), _epoch_to_vl_datetime(hi_ep)])

    x_enc = alt.X("ds:T", title=time_label, **x_scale_kw)
    y_enc = alt.Y("y:Q", title=dep_label, scale=alt.Scale(zero=False))

    layers: list[alt.Chart] = []

    # 1. Prediction / trend interval ribbon
    ribbon = (
        alt.Chart(df_pred)
        .mark_area(opacity=0.28, color=_PRIMARY_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("lo:Q", title=dep_label, scale=alt.Scale(zero=False)),
            y2="hi:Q",
        )
    )
    layers.append(ribbon)

    # 2. Optional historical data points (overall forecast only, with _row_id brushing)
    if plot_kind == "yhat" and show_data_points:
        h_ds = np.asarray(hist_ds, dtype=np.float64)
        h_y = np.asarray(hist_y, dtype=np.float64)
        h_mask = np.isfinite(h_ds) & np.isfinite(h_y)
        if x_range is not None:
            if x_range[0] is not None:
                h_mask &= h_ds >= x_range[0]
            if x_range[1] is not None:
                h_mask &= h_ds <= x_range[1]
        h_idx = np.flatnonzero(h_mask)
        if h_idx.size > 0:
            pts_dict: dict[str, Any] = {
                "ds": format_timestamps_iso_utc(h_ds[h_idx]),
                "y": h_y[h_idx].tolist(),
            }
            has_sel = hist_row_ids is not None
            if has_sel and hist_row_ids is not None:
                pts_dict["_row_id"] = [int(hist_row_ids[i]) for i in h_idx.tolist()]
            df_pts = pl.DataFrame(pts_dict)
            pt_layer = alt.Chart(df_pts).mark_circle(size=36, color=_OBS_SLATE, clip=True)
            if has_sel:
                sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                pt_layer = pt_layer.encode(
                    x=x_enc,
                    y=y_enc,
                    opacity=alt.condition(sel, alt.value(0.8), alt.value(0.18)),
                    tooltip=[
                        alt.Tooltip("ds:T", title=time_label),
                        alt.Tooltip("y:Q", title=f"Observed {dep_label}", format=".4g"),
                    ],
                ).add_params(sel)
            else:
                pt_layer = pt_layer.encode(
                    x=x_enc,
                    y=y_enc,
                    tooltip=[
                        alt.Tooltip("ds:T", title=time_label),
                        alt.Tooltip("y:Q", title=f"Observed {dep_label}", format=".4g"),
                    ],
                )
            layers.append(pt_layer)

    # 3. Main forecast / trend line
    line = (
        alt.Chart(df_pred)
        .mark_line(strokeWidth=2.0, color=_PRIMARY_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("ds:T", title=time_label),
                alt.Tooltip("y:Q", title=("Forecast" if plot_kind == "yhat" else "Trend"), format=".4g"),
                alt.Tooltip("lo:Q", title="Lower", format=".4g"),
                alt.Tooltip("hi:Q", title="Upper", format=".4g"),
            ],
        )
    )
    layers.append(line)

    # 4. Optional logistic carrying capacity & saturating minimum lines
    if plot_kind == "yhat" and show_cap and cap is not None:
        cap_arr = np.asarray(cap, dtype=np.float64)[p_idx]
        df_cap = pl.DataFrame({"ds": format_timestamps_iso_utc(p_ds[p_idx]), "cap": cap_arr.tolist()})
        layers.append(
            alt.Chart(df_cap)
            .mark_line(strokeDash=[5, 3], strokeWidth=1.4, color=_CAP_TEAL, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("cap:Q", title=dep_label, scale=alt.Scale(zero=False)),
            )
        )
    if plot_kind == "yhat" and show_floor and floor is not None:
        fl_arr = np.asarray(floor, dtype=np.float64)[p_idx]
        df_fl = pl.DataFrame({"ds": format_timestamps_iso_utc(p_ds[p_idx]), "floor": fl_arr.tolist()})
        layers.append(
            alt.Chart(df_fl)
            .mark_line(strokeDash=[5, 3], strokeWidth=1.4, color=_FLOOR_PURPLE, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("floor:Q", title=dep_label, scale=alt.Scale(zero=False)),
            )
        )

    # 5. Optional vertical changepoint rules
    if show_changepoints and changepoints_ds.size > 0:
        cp_arr = np.asarray(changepoints_ds, dtype=np.float64)
        cp_mask = np.isfinite(cp_arr)
        if x_range is not None:
            if x_range[0] is not None:
                cp_mask &= cp_arr >= x_range[0]
            if x_range[1] is not None:
                cp_mask &= cp_arr <= x_range[1]
        cp_vis = cp_arr[cp_mask]
        if cp_vis.size > 0:
            df_cp = pl.DataFrame({"ds": format_timestamps_iso_utc(cp_vis)})
            layers.append(
                alt.Chart(df_cp)
                .mark_rule(color=_ACCENT_VERMILION, opacity=0.55, strokeWidth=1.1, clip=True)
                .encode(x=x_enc)
            )

    # 6. Vertical dashed rule marking the end of training history
    if hist_ds.size > 0:
        last_hist = float(np.max(hist_ds))
        in_view = True
        if x_range is not None:
            if x_range[0] is not None and last_hist < x_range[0]:
                in_view = False
            if x_range[1] is not None and last_hist > x_range[1]:
                in_view = False
        if in_view:
            df_end = pl.DataFrame({"ds": format_timestamps_iso_utc([last_hist])})
            layers.append(
                alt.Chart(df_end)
                .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, opacity=0.75, clip=True)
                .encode(x=x_enc)
            )

    return alt.layer(*layers).properties(width=480, height=320)


# ── 3. Seasonality Plot ──────────────────────────────────────────────────────


def build_seasonality_plot(
    ds_epochs: np.ndarray,
    values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    dep_label: str,
    period_raw: float,
    unit: str,
    mode: Literal["additive", "multiplicative"] = "additive",
) -> alt.LayerChart:
    """Build single-cycle seasonality curve with uncertainty ribbon and non-duplicated weekday ticks."""
    fmt, x_title = _seasonality_axis_spec(period_raw, unit)
    ep_arr = np.asarray(ds_epochs, dtype=np.float64)
    val_arr = np.asarray(values, dtype=np.float64)
    lo_arr = np.asarray(lower, dtype=np.float64)
    hi_arr = np.asarray(upper, dtype=np.float64)

    df_s = pl.DataFrame(
        {
            "ds": format_timestamps_iso_utc(ep_arr),
            "y": val_arr.tolist(),
            "lo": lo_arr.tolist(),
            "hi": hi_arr.tolist(),
        }
    )

    if fmt == "%a" and ep_arr.size > 0:
        # Emit exact unique daily weekday ticks (e.g. Mon..Sun for 7-day cycle) in UTC
        t0 = float(np.min(ep_arr))
        n_days = max(1, min(7, int(round(float(period_raw) * UNIT_TO_DAYS.get(unit, 1.0)))))
        tick_vals = [int(round((t0 + k * 86400.0) * 1000.0)) for k in range(n_days)]
        x_enc = alt.X(
            "ds:T",
            title=x_title,
            scale=alt.Scale(type="utc"),
            axis=alt.Axis(format=fmt, values=tick_vals),
        )
    else:
        x_enc = alt.X(
            "ds:T",
            title=x_title,
            scale=alt.Scale(type="utc"),
            axis=alt.Axis(format=fmt),
        )

    fin_y = np.concatenate([val_arr[np.isfinite(val_arr)], lo_arr[np.isfinite(lo_arr)], hi_arr[np.isfinite(hi_arr)]])
    y_brks = _nice_breaks(float(np.min(fin_y)), float(np.max(fin_y)), target_n=6) if fin_y.size > 0 else [-1.0, 1.0]
    y_scale = alt.Scale(domain=[y_brks[0], y_brks[-1]], nice=False)
    y_axis = (
        alt.Axis(format=".0%", values=y_brks)
        if mode == "multiplicative"
        else alt.Axis(values=y_brks)
    )
    y_title = f"{dep_label} (%)" if mode == "multiplicative" else dep_label
    y_enc = alt.Y("y:Q", title=y_title, axis=y_axis, scale=y_scale)

    ribbon = (
        alt.Chart(df_s)
        .mark_area(opacity=0.28, color=_PRIMARY_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("lo:Q", title=y_title, axis=y_axis, scale=y_scale),
            y2="hi:Q",
        )
    )
    line = (
        alt.Chart(df_s)
        .mark_line(strokeWidth=2.0, color=_PRIMARY_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("ds:T", title=x_title, format=fmt),
                alt.Tooltip("y:Q", title=y_title, format=(".1%" if mode == "multiplicative" else ".4g")),
            ],
        )
    )
    return alt.layer(ribbon, line).properties(width=480, height=320)


# ── 4. Covariate Plot ────────────────────────────────────────────────────────


def build_covariate_plot(
    ds_epochs: np.ndarray,
    values: np.ndarray,
    row_ids: Sequence[int] | None,
    *,
    time_label: str,
    cov_label: str,
    plot_type: Literal["points", "line", "both"] = "both",
    mode: Literal["additive", "multiplicative"] = "additive",
) -> alt.Chart | alt.LayerChart:
    """Plot covariate time series over time with optional `_row_id` selection."""
    ds_arr = np.asarray(ds_epochs, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(ds_arr) & np.isfinite(v_arr)
    idx = np.flatnonzero(mask)

    cols: dict[str, Any] = {
        "ds": format_timestamps_iso_utc(ds_arr[idx]),
        "y": v_arr[idx].tolist(),
    }
    has_sel = (row_ids is not None) and (plot_type in ("points", "both"))
    if has_sel and row_ids is not None:
        cols["_row_id"] = [int(row_ids[i]) for i in idx.tolist()]
    df_c = pl.DataFrame(cols)

    x_enc = alt.X("ds:T", title=time_label)
    y_axis = alt.Axis(format=".0%") if mode == "multiplicative" else alt.Axis()
    y_enc = alt.Y("y:Q", title=cov_label, axis=y_axis, scale=alt.Scale(zero=False))

    layers: list[alt.Chart] = []
    if plot_type in ("line", "both"):
        layers.append(
            alt.Chart(df_c.select(["ds", "y"]))
            .mark_line(strokeWidth=1.75, color=_PRIMARY_BLUE, clip=True)
            .encode(x=x_enc, y=y_enc)
        )
    if plot_type in ("points", "both"):
        pt = alt.Chart(df_c).mark_circle(size=42, color=_OBS_SLATE, clip=True)
        if has_sel:
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            pt = pt.encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.condition(sel, alt.value(0.85), alt.value(0.2)),
                tooltip=[
                    alt.Tooltip("ds:T", title=time_label),
                    alt.Tooltip("y:Q", title=cov_label, format=".4g"),
                ],
            ).add_params(sel)
        else:
            pt = pt.encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("ds:T", title=time_label),
                    alt.Tooltip("y:Q", title=cov_label, format=".4g"),
                ],
            )
        layers.append(pt)

    chart = layers[0] if len(layers) == 1 else alt.layer(*layers)
    return chart.properties(width=480, height=320)


# ── 5. Cross-Validation Performance Plot ─────────────────────────────────────


def build_performance_plot(
    sample_horizon: np.ndarray,
    sample_values: np.ndarray,
    mean_horizon: np.ndarray,
    mean_values: np.ndarray,
    *,
    metric_label: str,
    unit_label: str,
    is_percentage: bool = False,
) -> alt.LayerChart:
    """Build CV performance plot: individual cutoff forecast errors + mean curve vs horizon."""
    scale_mult = 100.0 if is_percentage else 1.0
    s_h = np.asarray(sample_horizon, dtype=np.float64)
    s_v = np.asarray(sample_values, dtype=np.float64) * scale_mult
    m_h = np.asarray(mean_horizon, dtype=np.float64)
    m_v = np.asarray(mean_values, dtype=np.float64) * scale_mult

    df_pts = pl.DataFrame({"horizon": s_h.tolist(), "val": s_v.tolist()})
    df_mean = pl.DataFrame({"horizon": m_h.tolist(), "val": m_v.tolist()})

    all_y = np.concatenate([s_v[np.isfinite(s_v)], m_v[np.isfinite(m_v)]])
    y_hi_raw = float(np.max(all_y)) if all_y.size > 0 else 1.0
    y_lo_raw = min(0.0, float(np.min(all_y))) if all_y.size > 0 else 0.0
    y_brks = _nice_breaks(y_lo_raw, y_hi_raw * 1.04 if y_hi_raw > 0.0 else 1.0, target_n=6)

    x_title = f"Horizon ({unit_label})"
    y_title = f"{metric_label} (%)" if is_percentage else metric_label
    x_enc = alt.X("horizon:Q", title=x_title, scale=alt.Scale(zero=False, padding=12))
    y_enc = alt.Y(
        "val:Q",
        title=y_title,
        scale=alt.Scale(domain=[y_brks[0], y_brks[-1]], nice=False),
        axis=alt.Axis(values=y_brks),
    )

    pts = (
        alt.Chart(df_pts)
        .mark_circle(size=34, color=_OBS_SLATE, opacity=0.55, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("horizon:Q", title=x_title, format=".3g"),
                alt.Tooltip("val:Q", title=y_title, format=".4g"),
            ],
        )
    )
    line = (
        alt.Chart(df_mean)
        .mark_line(strokeWidth=2.2, color=_ACCENT_VERMILION, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("horizon:Q", title=x_title, format=".3g"),
                alt.Tooltip("val:Q", title=f"Mean {y_title}", format=".4g"),
            ],
        )
    )
    return alt.layer(pts, line).properties(width=480, height=320)


# ── 6. Changepoint Plot ──────────────────────────────────────────────────────


def build_changepoint_plot(
    changepoints_ds: np.ndarray,
    deltas: np.ndarray,
    *,
    time_label: str,
) -> alt.LayerChart:
    """Lollipop plot of rate changes delta_j at each changepoint timestamp with padded edges and uniform date ticks."""
    cp_arr = np.asarray(changepoints_ds, dtype=np.float64)
    d_arr = np.asarray(deltas, dtype=np.float64)
    df_cp = pl.DataFrame(
        {
            "ds": format_timestamps_iso_utc(cp_arr),
            "delta": d_arr.tolist(),
            "zero": [0.0] * len(d_arr),
        }
    )

    span_s = float(np.max(cp_arr) - np.min(cp_arr)) if cp_arr.size >= 2 else 86400.0
    date_fmt = _uniform_date_format(span_s)
    fin_d = d_arr[np.isfinite(d_arr)]
    y_lo_raw = min(0.0, float(np.min(fin_d))) if fin_d.size > 0 else 0.0
    y_hi_raw = max(0.0, float(np.max(fin_d))) if fin_d.size > 0 else 0.1
    y_span = max(y_hi_raw - y_lo_raw, 1e-6)
    y_brks = _nice_breaks(
        y_lo_raw - (0.04 * y_span if y_lo_raw < 0.0 else 0.0),
        y_hi_raw + (0.04 * y_span if y_hi_raw > 0.0 else 0.0),
        target_n=6,
    )

    x_enc = alt.X(
        "ds:T",
        title=time_label,
        scale=alt.Scale(type="utc", padding=16),
        axis=alt.Axis(format=date_fmt, tickCount=6),
    )
    y_title = "Change in growth rate (δ)"
    y_scale = alt.Scale(domain=[y_brks[0], y_brks[-1]], nice=False)
    y_axis = alt.Axis(values=y_brks)
    y_enc = alt.Y("delta:Q", title=y_title, scale=y_scale, axis=y_axis)

    zero_rule = alt.Chart(pl.DataFrame({"z": [0.0]})).mark_rule(strokeDash=[4, 4], opacity=0.6, clip=True).encode(
        y=alt.Y("z:Q", title=y_title, scale=y_scale, axis=y_axis)
    )
    stems = (
        alt.Chart(df_cp)
        .mark_rule(strokeWidth=1.5, color=_PRIMARY_BLUE, opacity=0.75, clip=True)
        .encode(x=x_enc, y=alt.Y("zero:Q", title=y_title, scale=y_scale, axis=y_axis), y2="delta:Q")
    )
    pts = (
        alt.Chart(df_cp)
        .mark_circle(size=55, color=_PRIMARY_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("ds:T", title=time_label, format=date_fmt),
                alt.Tooltip("delta:Q", title=y_title, format=".5g"),
            ],
        )
    )
    return alt.layer(zero_rule, stems, pts).properties(width=480, height=320)


# ── 7. Posterior Marginal Density Plot (MCMC) ────────────────────────────────


def build_posterior_density_plot(
    draws: np.ndarray,
    *,
    param_label: str,
    ci_lower: float,
    ci_upper: float,
    ci_level: float = 0.95,
) -> alt.LayerChart:
    """Build marginal posterior KDE curve with equal-tailed CrI whisker bar."""
    xg, yg = _fft_gaussian_kde(draws)
    max_y = float(np.max(yg)) if yg.size > 0 else 1.0
    if max_y <= 0.0:
        max_y = 1.0
    y_bar = 1.05 * max_y
    tick_half = 0.04 * max_y

    df_curve = pl.DataFrame({"x": xg.tolist(), "density": yg.tolist()})
    df_bar = pl.DataFrame({"lo": [float(ci_lower)], "hi": [float(ci_upper)], "y": [y_bar]})
    df_ticks = pl.DataFrame(
        {
            "x": [float(ci_lower), float(ci_upper)],
            "y_lo": [y_bar - tick_half, y_bar - tick_half],
            "y_hi": [y_bar + tick_half, y_bar + tick_half],
        }
    )

    x_enc = alt.X("x:Q", title=param_label)
    y_title = "Density"
    y_enc = alt.Y("density:Q", title=y_title)

    area = (
        alt.Chart(df_curve)
        .mark_area(opacity=0.22, color=_PRIMARY_BLUE, clip=True)
        .encode(x=x_enc, y=y_enc)
    )
    line = (
        alt.Chart(df_curve)
        .mark_line(strokeWidth=2.0, color=_PRIMARY_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", title=param_label, format=".4g"),
                alt.Tooltip("density:Q", title=y_title, format=".4g"),
            ],
        )
    )
    ci_pct = int(round(ci_level * 100))
    whisker = (
        alt.Chart(df_bar)
        .mark_rule(strokeWidth=2.0, color=_ACCENT_VERMILION, clip=True)
        .encode(
            x=alt.X("lo:Q", title=param_label),
            x2="hi:Q",
            y=alt.Y("y:Q", title=y_title),
            tooltip=[
                alt.Tooltip("lo:Q", title=f"{ci_pct}% CrI Lower", format=".4g"),
                alt.Tooltip("hi:Q", title=f"{ci_pct}% CrI Upper", format=".4g"),
            ],
        )
    )
    caps = (
        alt.Chart(df_ticks)
        .mark_rule(strokeWidth=2.0, color=_ACCENT_VERMILION, clip=True)
        .encode(
            x=alt.X("x:Q", title=param_label),
            y=alt.Y("y_lo:Q", title=y_title),
            y2="y_hi:Q",
        )
    )
    return alt.layer(area, line, whisker, caps).properties(width=480, height=320)
