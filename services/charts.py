"""Plotly figure builders for the calculator pages.

Every function is pure: DataFrame/arrays in, ``plotly.graph_objects.Figure`` out.
No Streamlit calls live here; pages render the result with ``st.plotly_chart``.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---- palette ---------------------------------------------------------------
SINGLE = "#0072B2"
INCREASE = "#D55E00"
DECREASE = "#0072B2"
OBSERVED = "#E69F00"
GRID = "#e8e8ec"
AXIS = "#8a8a94"
REFERENCE_GREY = "#8a8a94"
# Effect magnitudes: single-hue sequential ramp, light -> dark (same on every page).
EFFECT_COLORS = {10.0: "#9ecae1", 25.0: "#4292c6", 50.0: "#08519c"}
_FALLBACK_RAMP = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]

PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
               # the camera button saves a vector image (meeting 2 Dec: vector plots for figure assembly)
               "toImageButtonOptions": {"format": "svg", "filename": "perturbo_power_calculator_plot", "scale": 1}}


def effect_color(effect: float) -> str:
    """Colour for an effect-size magnitude (percent); identical on every page."""
    key = float(effect)
    if key in EFFECT_COLORS:
        return EFFECT_COLORS[key]
    ramp = _FALLBACK_RAMP
    return ramp[min(len(ramp) - 1, max(0, int(round(key / 100 * (len(ramp) - 1)))))]


# ---- shared layout ---------------------------------------------------------
def apply_layout(fig: go.Figure, *, xlabel: str, ylabel: str, percent_y: bool = False,
                 log_x: bool = False, x_tickvals: Sequence[float] | None = None,
                 height: int = 340, legend: bool | None = None) -> go.Figure:
    """Apply the shared look: white, value-axis grid only, tight margins, 13px axis titles."""
    n_series = sum(1 for t in fig.data if t.showlegend is not False)
    show_legend = (n_series >= 2) if legend is None else legend
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": '"Source Sans", "Source Sans Pro", sans-serif', "size": 13, "color": "#31333f"},
        margin={"l": 60, "r": 20, "t": 44 if show_legend else 20, "b": 50},
        height=height,
        showlegend=show_legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0,
                "itemsizing": "constant", "itemwidth": 30},
        hoverlabel={"font_size": 13},
    )
    fig.update_xaxes(
        title={"text": xlabel, "font": {"size": 13}}, showgrid=False, zeroline=False,
        showline=True, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
    )
    fig.update_yaxes(
        title={"text": ylabel, "font": {"size": 13}}, showgrid=True, gridcolor=GRID, zeroline=False,
        showline=True, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
    )
    if percent_y:
        fig.update_yaxes(range=[0, 1.0], tickformat=".0%")
    if log_x:
        fig.update_xaxes(type="log")
    if log_x and x_tickvals is None:
        xs = [x for t in fig.data if t.x is not None for x in np.asarray(t.x, dtype=float).ravel()
              if np.isfinite(x) and x > 0]
        if xs:
            x_tickvals = axis_ticks(xs)
    if x_tickvals is not None:
        vals = [float(v) for v in x_tickvals]
        fig.update_xaxes(tickmode="array", tickvals=vals, ticktext=[_fmt_tick(v) for v in vals])
    return fig


def _is_round(v: float) -> bool:
    """True for 1, 2, 2.5 or 5 times a power of ten."""
    if not np.isfinite(v) or v <= 0:
        return False
    m = v / 10.0 ** np.floor(np.log10(v))
    return any(abs(m - r) < 1e-6 * r for r in (1.0, 2.0, 2.5, 5.0, 10.0))


def axis_ticks(values) -> list[float]:
    """Tick values for a log axis: the simulated values themselves when they are round (or few),
    otherwise 1-2-5 ticks inside the range, plus a round-ish endpoint when no tick is close to it."""
    xs = np.asarray([float(v) for v in values if np.isfinite(v) and v > 0])
    if xs.size == 0:
        return []
    distinct = sorted({float(f"{x:.6g}") for x in xs})
    if len(distinct) <= 6 or all(_is_round(v) for v in distinct):
        return distinct
    lo, hi = distinct[0], distinct[-1]
    ticks = _log_ticks(lo, hi)
    for end in (lo, hi):
        if float(f"{end:.2g}") == end and all(abs(np.log(end / t)) > np.log(1.3) for t in ticks):
            ticks.append(end)
    return sorted(ticks)


def finalize_legend(fig: go.Figure) -> go.Figure:
    """Show the horizontal legend above the plot when there are at least two entries (or any reference line)."""
    entries = [t for t in fig.data if t.showlegend is True]
    has_ref = any(getattr(t, "meta", None) == "reference" for t in entries)
    show = len(entries) >= 2 or has_ref
    fig.update_layout(showlegend=show)
    if show:
        fig.update_layout(margin={"t": 44 if len(entries) < 4 else 66})
    return fig


def _fmt_tick(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}"


def _log_ticks(lo: float, hi: float) -> list[float]:
    """1-2-5 ticks covering [lo, hi] on a log axis, so labels read 25, 50, 100 ... not 10^x."""
    ticks = []
    for exp in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 2):
        for m in (1, 2, 5):
            v = m * 10.0 ** exp
            if lo / 1.0001 <= v <= hi * 1.0001:
                ticks.append(float(f"{v:.10g}"))
    return ticks if len(ticks) >= 2 else [lo, hi]


# ---- reference lines -------------------------------------------------------
def add_target_line(fig: go.Figure, target_power: float) -> go.Figure:
    """Dashed grey horizontal line with a small right-edge 'target 80%' note just above it."""
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y", y0=target_power, y1=target_power,
                  line={"color": REFERENCE_GREY, "width": 1.5, "dash": "dash"}, name="target power")
    fig.add_annotation(xref="paper", x=1, yref="y", y=target_power, text=f"target {target_power:.0%}",
                       showarrow=False, xanchor="right", yanchor="bottom", yshift=2,
                       font={"size": 12, "color": REFERENCE_GREY})
    return fig


def add_vertical_reference(fig: go.Figure, x: float, label: str, color: str, dash: str,
                           hover: str | None = None) -> go.Figure:
    """Vertical reference line drawn as a trace (unambiguous on log axes) with its own legend entry.

    The label lives in the legend, not on the plot, so reference lines never collide with each other.
    """
    fig.add_trace(go.Scatter(
        x=[x, x], y=[0, 1], mode="lines", line={"color": color, "width": 1.5, "dash": dash},
        name=label, showlegend=True, meta="reference",
        hovertemplate=(hover or f"{label}: {x:,.4g}") + "<extra></extra>",
    ))
    return finalize_legend(fig)


# ---- generic line chart ----------------------------------------------------
def _counts(df: pd.DataFrame, k_col: str | None, n_col: str | None):
    if k_col and n_col and k_col in df.columns and n_col in df.columns:
        return np.column_stack([pd.to_numeric(df[k_col], errors="coerce").to_numpy(),
                                pd.to_numeric(df[n_col], errors="coerce").to_numpy()])
    return None


def _line_trace(df: pd.DataFrame, x_col: str, y_col: str, *, name: str, color: str, x_scale: float,
                unit: str, y_noun: str, k_col: str | None, n_col: str | None, noun: str,
                showlegend: bool) -> go.Scatter:
    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(float) * x_scale
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(float)
    counts = _counts(df, k_col, n_col)
    if counts is not None:
        tmpl = (f"%{{x:,.4g}} {unit}<br>{y_noun} %{{y:.1%}} (%{{customdata[0]:,.0f}} of %{{customdata[1]:,.0f}} {noun})")
    else:
        tmpl = f"%{{x:,.4g}} {unit}<br>{y_noun} %{{y:.1%}}"
    if showlegend:
        tmpl = f"{name}<br>" + tmpl
    return go.Scatter(
        x=x, y=y, mode="lines+markers", name=name, showlegend=showlegend, customdata=counts,
        line={"color": color, "width": 2}, marker={"size": 7, "color": color},
        hovertemplate=tmpl + "<extra></extra>", connectgaps=False,
    )


def curve_chart(df: pd.DataFrame, x_col: str, xlabel: str, *, y_col: str = "fraction_powered",
                ylabel: str = "Fraction powered", unit: str = "cells per guide",
                y_noun: str = "power", x_scale: float = 1.0, log_x: bool = False,
                target_power: float | None = None, current_x: float | None = None,
                current_label: str = "current design", k_col: str | None = "n_powered",
                n_col: str | None = "n_evaluable", noun: str = "genes",
                x_tickvals: Sequence[float] | None = None, color: str = SINGLE,
                height: int = 340) -> go.Figure:
    """One-series line chart of a fraction/probability (0-1) against a design variable."""
    fig = go.Figure()
    if df is not None and len(df) and {x_col, y_col} <= set(df.columns):
        fig.add_trace(_line_trace(df, x_col, y_col, name=ylabel, color=color, x_scale=x_scale, unit=unit,
                                  y_noun=y_noun, k_col=k_col, n_col=n_col, noun=noun, showlegend=False))
    apply_layout(fig, xlabel=xlabel, ylabel=ylabel, percent_y=True, log_x=log_x,
                 x_tickvals=x_tickvals, height=height)
    if target_power is not None:
        add_target_line(fig, target_power)
    finalize_legend(fig)
    if current_x is not None and np.isfinite(current_x):
        add_vertical_reference(fig, float(current_x), f"{current_label} ({_fmt_tick(float(current_x))} {unit})", OBSERVED, "dash",
                               hover=f"{current_label}: {_fmt_tick(float(current_x))} {unit}")
    return fig


def effect_curves_chart(curves: Mapping[float, pd.DataFrame], x_col: str, xlabel: str, *,
                        y_col: str, ylabel: str, unit: str, y_noun: str = "power",
                        x_scale: float = 1.0, log_x: bool = False, target_power: float | None = None,
                        current_x: float | None = None, current_label: str = "current design",
                        k_col: str | None = None, n_col: str | None = None, noun: str = "pairs",
                        direction: str | None = None, markers: bool = True,
                        height: int = 340) -> go.Figure:
    """One line per effect size (10/25/50 %) on the shared light->dark ramp."""
    fig = go.Figure()
    multi = sum(1 for c in curves.values() if len(c)) >= 2
    for effect, df in curves.items():
        if df is None or df.empty:
            continue
        label = f"{float(effect):g}%" + (f" {direction}" if direction else "")
        tr = _line_trace(df, x_col, y_col, name=label, color=effect_color(effect), x_scale=x_scale,
                         unit=unit, y_noun=y_noun, k_col=k_col, n_col=n_col, noun=noun, showlegend=True)
        if not markers:
            tr.mode = "lines"
        fig.add_trace(tr)
    apply_layout(fig, xlabel=xlabel, ylabel=ylabel, percent_y=True, log_x=log_x, legend=multi)
    if target_power is not None:
        add_target_line(fig, target_power)
    finalize_legend(fig)
    if current_x is not None and np.isfinite(current_x):
        add_vertical_reference(fig, float(current_x), f"{current_label} ({_fmt_tick(float(current_x))} {unit})", OBSERVED, "dash",
                               hover=f"{current_label}: {_fmt_tick(float(current_x))} {unit}")
    return fig


def effect_overview_chart(df: pd.DataFrame, *, ylabel: str, direction: str,
                          target_power: float | None = None) -> go.Figure:
    """Fraction of pairs powered at each simulated effect size (categorical-like x)."""
    k, n = ("n_powered", "n_evaluable") if {"n_powered", "n_evaluable"} <= set(df.columns) else (None, None)
    ticks = pd.to_numeric(df["effect_percent"], errors="coerce").dropna().tolist()
    return curve_chart(df, "effect_percent", f"Expression change (% {direction})", ylabel=ylabel,
                       unit=f"% {direction}", x_tickvals=ticks, noun="pairs", k_col=k, n_col=n)


def decile_chart(summary: pd.DataFrame, y_col: str, ylabel: str, *, y_noun: str,
                 k_col: str, n_col: str, noun: str = "pairs") -> go.Figure:
    """Rate by baseline-expression decile (low -> high)."""
    fig = go.Figure()
    x = pd.to_numeric(summary["expression_bin"], errors="coerce").astype(int).to_numpy()
    custom = np.column_stack([
        pd.to_numeric(summary[k_col], errors="coerce").to_numpy(),
        pd.to_numeric(summary[n_col], errors="coerce").to_numpy(),
        pd.to_numeric(summary["expression_min"], errors="coerce").to_numpy(),
        pd.to_numeric(summary["expression_max"], errors="coerce").to_numpy(),
    ])
    fig.add_trace(go.Scatter(
        x=x, y=pd.to_numeric(summary[y_col], errors="coerce"), mode="lines+markers", name=ylabel,
        showlegend=False, customdata=custom, line={"color": SINGLE, "width": 2},
        marker={"size": 7, "color": SINGLE},
        hovertemplate=(f"decile %{{x}} (expression %{{customdata[2]:.3g}} to %{{customdata[3]:.3g}})<br>"
                       f"{y_noun} %{{y:.1%}} (%{{customdata[0]:,.0f}} of %{{customdata[1]:,.0f}} {noun})<extra></extra>"),
    ))
    apply_layout(fig, xlabel="Baseline-expression decile (low → high)", ylabel=ylabel,
                 percent_y=True, x_tickvals=x.tolist())
    return fig


DESIGN_COLORS = {"original": "#9aa0a6", "recommended": "#0072B2"}     # as in Figure 5


def expression_groups_chart(table: pd.DataFrame, designs: Sequence[str], target_power: float | None = None) -> go.Figure:
    """Average power per expression quantile for each design (grouped bars, standard error of the mean; Figure 5c)."""
    fig = go.Figure()
    n = len(table)
    labels = [f"Q{i}" for i in range(1, n + 1)]
    labels[0], labels[-1] = f"Q1 lowest", f"Q{n} highest"
    for name in designs:
        fig.add_trace(go.Bar(
            x=labels, y=table[name], name=name, marker={"color": DESIGN_COLORS.get(name, SINGLE)},
            error_y={"type": "data", "array": table[f"{name}_se"], "thickness": 1, "width": 3, "color": "#31333f"},
            text=[f"{100 * v:.0f}" for v in table[name]], textposition="inside", insidetextanchor="end",
            customdata=np.c_[table["umis_min"], table["umis_max"], table["n"]],
            hovertemplate=f"{name}<br>%{{x}}: %{{customdata[0]:.2g}}–%{{customdata[1]:.2g}} UMIs per cell<br>"
                          "average power %{y:.0%} (%{customdata[2]} true effects)<extra></extra>"))
    apply_layout(fig, xlabel="Expression of the affected gene (quintile)", ylabel="Average power", percent_y=True, legend=True)
    fig.update_layout(barmode="group", bargap=0.25)
    if target_power is not None:
        add_target_line(fig, target_power)
    return fig


def effect_size_chart(curve: pd.DataFrame, simulated: Mapping[str, Sequence[tuple[float, float]]] | None = None,
                      model_effects: Sequence[float] = (),
                      target_power: float | None = None, mark_effect: float | None = None) -> go.Figure:
    """Average power against the assumed effect (Figure 5d): the power model's curve per design, the simulated screens as
    open circles, and triangles at the effect sizes the model was simulated at."""
    fig = go.Figure()
    for name, frame in curve.groupby("design", sort=False):
        frame = frame.sort_values("effect_percent")
        color = DESIGN_COLORS.get(str(name), SINGLE)
        fig.add_trace(go.Scatter(
            x=frame["effect_percent"], y=frame["mean_power"], mode="lines", name=f"{name} (model)", line={"color": color, "width": 2.5},
            customdata=frame["lfc"], hovertemplate=f"{name}<br>%{{x:.0f}} % decrease (lnFC %{{customdata:.2f}})<br>average power %{{y:.1%}}<extra></extra>"))
    for name, points in (simulated or {}).items():
        if not points:
            continue
        fig.add_trace(go.Scatter(
            x=[p[0] for p in points], y=[p[1] for p in points], mode="markers", name=f"{name} (simulated screens)", showlegend=True,
            marker={"size": 11, "color": "white", "line": {"color": DESIGN_COLORS.get(name, SINGLE), "width": 2.5}},
            hovertemplate=f"{name}, simulated screens<br>%{{x:.0f}} % decrease<br>average power %{{y:.1%}}<extra></extra>"))
    if len(model_effects):
        fig.add_trace(go.Scatter(x=list(model_effects), y=[0] * len(model_effects), mode="markers", name="effects the model was simulated at",
                                 marker={"symbol": "triangle-up", "size": 10, "color": "#5f6368"}, hoverinfo="skip"))
    apply_layout(fig, xlabel="Assumed effect (% decrease)", ylabel="Average power", percent_y=True, legend=True)
    fig.update_yaxes(range=[-0.03, 1.03])
    if target_power is not None:
        add_target_line(fig, target_power)
    if mark_effect is not None:
        add_vertical_reference(fig, float(mark_effect), f"{mark_effect:.0f} % (simulated)", REFERENCE_GREY, "dot")
    return fig


def expected_observed_calls_chart(predicted: Sequence[tuple[str, float]], observed: Sequence[tuple[str, float]],
                                  n_eligible: int, effect_text: str) -> go.Figure:
    """Expected calls if every eligible target changes (per design) next to the calls of the real perturbation (Figure 5h)."""
    fig = go.Figure()
    rows = [(f"<b>Predicted</b>: {name}", v, DESIGN_COLORS.get(name, SINGLE), f"{v:.1f}") for name, v in predicted]
    rows += [(f"<b>Observed</b>: {name}", v, "#31333f", f"{v:.0f}") for name, v in observed]
    for label, v, color, text in rows[::-1]:
        fig.add_trace(go.Bar(y=[label], x=[v], orientation="h", marker={"color": color}, text=[text], textposition="outside",
                             showlegend=False, hovertemplate=f"{label}<br>%{{x:.1f}} of {n_eligible} targets<extra></extra>"))
    apply_layout(fig, xlabel=f"Targets called (of {n_eligible})", ylabel="", height=90 + 46 * len(rows), legend=False)
    fig.update_xaxes(range=[0, n_eligible * 1.08])
    fig.add_annotation(xref="paper", x=0, yref="paper", y=1.02, yanchor="bottom", showarrow=False, xanchor="left",
                       text=f"Predicted: expected calls if all {n_eligible} targets change by {effect_text}. "
                            "Observed: calls of the real perturbation (q < 0.1).", font={"size": 12, "color": AXIS})
    return fig


def gene_set_test_chart(curve: pd.DataFrame, false_positive: float | None, n_set: int, target_power: float | None = None,
                        mark_lfc: float | None = None) -> go.Figure:
    """Figure 5i in the app: power of the matched-set test against the targets' lnFC at the original design, one line per
    share of responding targets (solid, dashed, dash-dot, dotted), and the false-positive rate of unrelated gene sets on
    the real screen (red dotted). ``curve``: rows for the mean of the guide groups (responding, n_responding, lfc,
    effect_percent, power)."""
    fig = go.Figure()
    dashes = ["solid", "dash", "dashdot", "dot", "longdash"]
    for j, (share, frame) in enumerate(curve.groupby("responding", sort=False)):
        frame = frame.sort_values("lfc", ascending=False)
        n_resp = int(frame["n_responding"].iloc[0])
        label = (f"all {n_set} targets respond" if np.isclose(share, 1) else
                 f"a third respond ({n_resp} of {n_set})" if np.isclose(share, 1 / 3) else f"{n_resp} of {n_set} respond")
        fig.add_trace(go.Scatter(x=-frame["lfc"], y=frame["power"], mode="lines", name=label,
                                 line={"color": "#31333f", "width": 2.5, "dash": dashes[j % len(dashes)]},
                                 customdata=frame["effect_percent"],
                                 hovertemplate=f"{label}<br>lnFC −%{{x:.2f}} (%{{customdata:.0f}} % decrease)"
                                               f"<br>set detected in %{{y:.0%}} of screens<extra></extra>"))
    if false_positive is not None and np.isfinite(false_positive) and len(curve):
        xs = -curve["lfc"]
        fig.add_trace(go.Scatter(x=[xs.min(), xs.max()], y=[false_positive] * 2, mode="lines",
                                 name="unrelated gene sets (real screen)", line={"color": INCREASE, "width": 2, "dash": "dot"},
                                 hovertemplate="unrelated gene sets: detected in %{y:.1%} on the real calls<extra></extra>"))
    apply_layout(fig, xlabel="Effect on each responding target (−lnFC)", ylabel="Set detected (share of screens)",
                 percent_y=True, legend=True)
    fig.update_yaxes(range=[-0.03, 1.07])
    fig.add_annotation(xref="paper", x=1, yref="paper", y=0.88, showarrow=False, xanchor="right", text="original design",
                       font={"size": 12, "color": AXIS})
    if target_power is not None:
        add_target_line(fig, target_power)
    if mark_lfc is not None:
        add_vertical_reference(fig, -float(mark_lfc), "assumed effect", REFERENCE_GREY, "dot")
    return fig


def power_histogram_chart(values, target_power: float | None = None, low_power: float | None = None) -> go.Figure:
    """Distribution of per-pair empirical power (0-1) with the target as a reference line.

    With ``low_power`` the counts and shares at or below it and at or above the target are written on the chart.
    """
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    fig = go.Figure(go.Histogram(
        x=vals, xbins={"start": 0, "end": 1, "size": 0.05}, marker={"color": SINGLE, "line": {"color": "white", "width": 1}},
        hovertemplate="power %{x:.0%} bin<br>%{y:,} pairs<extra></extra>", name="pairs", showlegend=False,
    ))
    apply_layout(fig, xlabel="Empirical power", ylabel="Number of pairs")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    if target_power is not None:
        fig.add_shape(type="line", xref="x", x0=target_power, x1=target_power, yref="paper", y0=0, y1=1,
                      line={"color": REFERENCE_GREY, "width": 1.5, "dash": "dash"}, name="target power")
        fig.add_annotation(xref="x", x=target_power, yref="paper", y=1, text=f"target {target_power:.0%}",
                           showarrow=False, xanchor="left", yanchor="top", font={"size": 12, "color": REFERENCE_GREY})
    if low_power is not None and len(vals) and target_power is not None:
        n_low, n_high = int((vals <= low_power + 1e-12).sum()), int((vals >= target_power - 1e-12).sum())
        for x, anchor, text in ((0.01, "left", f"≤ {low_power:.0%} power: {n_low:,} ({n_low / len(vals):.0%})"),
                                (0.99, "right", f"≥ {target_power:.0%} power: {n_high:,} ({n_high / len(vals):.0%})")):
            fig.add_annotation(xref="paper", x=x, yref="paper", y=1.08, text=text, showarrow=False, xanchor=anchor,
                               font={"size": 13, "color": "#31333f"})
    return fig


def expression_histogram_chart(expression) -> go.Figure:
    """Histogram of baseline expression (mean UMI per cell) on a log-scaled axis of real values."""
    expr = pd.to_numeric(pd.Series(expression), errors="coerce").dropna()
    expr = expr[np.isfinite(expr) & (expr > 0)].to_numpy(float)
    fig = go.Figure()
    if expr.size:
        logs = np.log10(expr)
        counts, edges = np.histogram(logs, bins=40)
        centers = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(go.Bar(
            x=centers, y=counts, width=np.diff(edges), name="genes", showlegend=False,
            marker={"color": "#457b9d", "line": {"color": "white", "width": 1}},
            customdata=np.column_stack([10 ** edges[:-1], 10 ** edges[1:]]),
            hovertemplate="%{customdata[0]:.3g} to %{customdata[1]:.3g} mean UMI per cell<br>%{y:,} genes<extra></extra>",
        ))
    apply_layout(fig, xlabel="Baseline expression (mean UMI per cell, log scale)", ylabel="Number of genes", height=260)
    if expr.size:
        ticks = _log_ticks(expr.min(), expr.max())
        fig.update_xaxes(tickmode="array", tickvals=[float(np.log10(t)) for t in ticks],
                         ticktext=[_fmt_tick(t) for t in ticks])
    return fig


def expression_scatter_chart(result: pd.DataFrame, target_power: float | None = None,
                             observed_expression: float | None = None,
                             min_expression: float | None = None, *,
                             x_col: str = "reference_expression", y_col: str = "power",
                             label_col: str = "gene_symbol",
                             reference_label: str = "observed median") -> go.Figure:
    """Per-gene power against reference expression, with a reference line (default: observed median) and min-expression line."""
    x = pd.to_numeric(result[x_col], errors="coerce")
    y = pd.to_numeric(result[y_col], errors="coerce")
    valid = (np.isfinite(x) & np.isfinite(y) & (x > 0)).to_numpy()
    labels = (result[label_col].astype(str) if label_col in result.columns
              else pd.Series(result.index.astype(str), index=result.index))
    n = int(valid.sum())
    cls = go.Scattergl if n > 2000 else go.Scatter
    fig = go.Figure(cls(
        x=x[valid].to_numpy(float), y=y[valid].to_numpy(float), mode="markers", name="target genes", showlegend=False,
        customdata=labels[valid].to_numpy(), marker={"size": 5, "color": SINGLE, "opacity": 0.5},
        hovertemplate="%{customdata}<br>expression %{x:.3g} counts/cell<br>power %{y:.1%}<extra></extra>",
    ))
    apply_layout(fig, xlabel="Baseline expression (mean UMI per cell)", ylabel="Power", percent_y=True, log_x=bool(n))
    if target_power is not None:
        add_target_line(fig, target_power)
    if observed_expression is not None and np.isfinite(observed_expression) and observed_expression > 0:
        add_vertical_reference(fig, float(observed_expression), f"{reference_label} {observed_expression:.3g}", OBSERVED, "dash",
                               hover=f"{reference_label}: {observed_expression:.3g} counts/cell")
    if min_expression:
        add_vertical_reference(fig, float(min_expression), f"min expression {float(min_expression):.3g}", REFERENCE_GREY, "dot",
                               hover=f"min expression: {float(min_expression):.3g} counts/cell")
    return fig


# ---- Figure 6 (rc12 simulations) -------------------------------------------
SCREEN_COLORS = {"gasperini_cis": "#0072B2", "gwps_trans": "#009E73"}
TERTILE_COLORS = {"low": "#c6dbef", "mid": "#4292c6", "high": "#08306b"}
QUARTILE_COLORS = {"Q1": "#9ecae1", "Q2": "#6baed6", "Q3": "#2171b5", "Q4": "#08306b"}
QUINTILE_COLORS = {"Q1": "#c6dbef", "Q2": "#9ecae1", "Q3": "#4292c6", "Q4": "#2171b5", "Q5": "#08306b"}
STATUS_GREY = "#c4c7cf"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def band_curves_chart(series: Sequence[Mapping], x_col: str, xlabel: str, *, y_col: str, ylabel: str,
                      unit: str, lo_col: str | None = "lo", hi_col: str | None = "hi", log_x: bool = True,
                      x_scale: float = 1.0, target_power: float | None = None,
                      current_x: float | None = None, current_label: str = "selected design",
                      x_format: str = ",.4g", height: int = 360) -> go.Figure:
    """Lines with an optional shaded band per series. ``series``: dicts with name, frame, color."""
    fig = go.Figure()
    for item in series:
        df, color, name = item["frame"], item["color"], item["name"]
        if df is None or df.empty:
            continue
        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(float) * x_scale
        if lo_col and hi_col and {lo_col, hi_col} <= set(df.columns):
            fig.add_trace(go.Scatter(
                x=np.concatenate([x, x[::-1]]),
                y=np.concatenate([df[hi_col].to_numpy(float), df[lo_col].to_numpy(float)[::-1]]),
                fill="toself", fillcolor=_rgba(color, 0.18), line={"width": 0}, hoverinfo="skip",
                showlegend=False, name=f"{name} band"))
        fig.add_trace(go.Scatter(
            x=x, y=df[y_col].to_numpy(float), mode="lines+markers", name=name, showlegend=True,
            line={"color": color, "width": 2}, marker={"size": 7, "color": color},
            hovertemplate=f"{name}<br>%{{x:{x_format}}} {unit}<br>{ylabel.lower()} %{{y:.1%}}<extra></extra>"))
    apply_layout(fig, xlabel=xlabel, ylabel=ylabel, percent_y=True, log_x=log_x, height=height,
                 legend=sum(1 for s in series if s["frame"] is not None and len(s["frame"])) >= 2)
    if target_power is not None:
        add_target_line(fig, target_power)
    finalize_legend(fig)
    if current_x is not None and np.isfinite(current_x):
        add_vertical_reference(fig, float(current_x), f"{current_label} ({_fmt_tick(float(current_x))} {unit})",
                               OBSERVED, "dash", hover=f"{current_label}: {_fmt_tick(float(current_x))} {unit}")
    return fig


def _log_position(levels: Sequence[float], value: float) -> float:
    """Position of ``value`` on an index axis whose ticks are ``levels`` (log interpolation between ticks)."""
    logs = np.log(np.asarray(levels, dtype=float))
    return float(np.interp(np.log(value), logs, np.arange(len(levels)), left=-0.45, right=len(levels) - 0.55))


def budget_heatmap_chart(costed: pd.DataFrame, *, unit: str, best: tuple[float, float] | None = None,
                         selected: tuple[float, float] | None = None, real: tuple[float, float] | None = None,
                         replicates: int | None = None, height: int = 460, show_cost: bool = False) -> go.Figure:
    """Figure 6b: recovery of true effects on the UMIs-per-cell (x) x cells (y) grid, budget boundary, markers.

    ``costed`` needs cells_level, umis_per_cell, planted_recovery_mean, cost and affordable. Designs that were not
    simulated are left empty. The dashed boundary separates affordable designs (left/below) from the rest. Markers,
    explained in a legend above the chart: star = best design within budget, open square = selected design,
    diamond = the real screen's design (between tiles when it lies between simulated designs). An invisible point
    on every tile makes the tiles clickable (customdata = cells, UMIs).
    """
    cells = sorted(costed["cells_level"].astype(int).unique())
    umis = sorted(costed["umis_per_cell"].astype(float).unique())
    z = np.full((len(cells), len(umis)), np.nan)
    cost = np.full_like(z, np.nan)
    ok = np.zeros_like(z, dtype=bool)
    for _, r in costed.iterrows():
        i, j = cells.index(int(r["cells_level"])), umis.index(float(r["umis_per_cell"]))
        z[i, j], cost[i, j], ok[i, j] = r["planted_recovery_mean"], r["cost"], bool(r["affordable"])
    if show_cost:                                # power and cost in every tile (meeting 2 Dec: show them together)
        text = np.where(np.isfinite(z), np.vectorize(lambda v, c: f"{v:.0%}<br>${c / 1000:,.0f}k")(np.nan_to_num(z), np.nan_to_num(cost)), "")
    else:
        text = np.where(np.isfinite(z), np.vectorize(lambda v: f"{v:.0%}")(np.nan_to_num(z)), "")
    fig = go.Figure(go.Heatmap(
        z=z, x=list(range(len(umis))), y=list(range(len(cells))), zmin=0, zmax=1, colorscale="Viridis", text=text,
        texttemplate="%{text}", textfont={"size": 12 if show_cost else 14}, xgap=2, ygap=2, customdata=cost, hoverongaps=False, showlegend=False,
        colorbar={"title": {"text": "Average power", "side": "right"}, "tickformat": ".0%", "thickness": 12},
        hoverinfo="skip"))                       # hover and clicks go to the tile layer on top
    # budget boundary: in each cells row, the right edge of the last affordable depth
    path_x, path_y = [], []
    for i in range(len(cells)):
        cols = [j for j in range(len(umis)) if np.isfinite(z[i, j]) and ok[i, j]]
        edge = (max(cols) + 0.5) if cols else -0.5
        path_x += [edge, edge]
        path_y += [i - 0.5, i + 0.5]
    fig.add_trace(go.Scatter(x=path_x, y=path_y, mode="lines", showlegend=False, hoverinfo="skip",
                             line={"color": "#F7F6F2", "width": 4}))
    fig.add_trace(go.Scatter(x=path_x, y=path_y, mode="lines", name="budget limit", hoverinfo="skip",
                             line={"color": "#C2410C", "width": 2.5, "dash": "dash"}))

    def _tile(design):
        if design is None or int(design[0]) not in cells or float(design[1]) not in umis:
            return None
        return umis.index(float(design[1])), cells.index(int(design[0]))

    sel_tile, best_tile = _tile(selected), _tile(best)
    if sel_tile is not None:
        fig.add_trace(go.Scatter(x=[sel_tile[0]], y=[sel_tile[1]], mode="markers", name="selected design (details below)",
                                 hoverinfo="skip", marker={"symbol": "square-open", "size": 46, "color": "#31333f",
                                                           "line": {"width": 3}}))
    if best_tile is not None:
        fig.add_trace(go.Scatter(x=[best_tile[0]], y=[best_tile[1] + 0.3], mode="markers", name="recommended: best within budget",
                                 hoverinfo="skip", marker={"symbol": "star", "size": 20, "color": OBSERVED,
                                                           "line": {"color": "#31333f", "width": 1}}))
    if real is not None:                             # a large red open square around the nearest simulated design
        rj = int(np.argmin(np.abs(np.log(np.asarray(umis)) - np.log(real[1]))))
        ri = int(np.argmin(np.abs(np.log(np.asarray(cells, float)) - np.log(real[0]))))
        fig.add_trace(go.Scatter(x=[rj], y=[ri], mode="markers", name=f"original: the real screen (~{real[0]:,.0f} {unit})",
                                 hovertemplate=f"real screen: ~{real[0]:,.0f} {unit}, {real[1]:,.0f} UMIs per cell<extra></extra>",
                                 marker={"symbol": "square-open", "size": 46, "color": "#d62728", "line": {"width": 3}}))
    # clickable layer: one invisible point per simulated tile
    cx, cy, cd = [], [], []
    for i, c in enumerate(cells):
        for j, u in enumerate(umis):
            if np.isfinite(z[i, j]):
                cx.append(j); cy.append(i); cd.append([c, u, z[i, j], cost[i, j]])
    # hoverinfo must not be "skip": that would also block clicks; the tooltip replaces the heatmap's
    fig.add_trace(go.Scatter(x=cx, y=cy, customdata=cd, mode="markers", showlegend=False,
                             hovertemplate=f"%{{customdata[0]:,}} {unit} · %{{customdata[1]:,.0f}} UMIs per cell<br>"
                                           "average power %{customdata[2]:.0%} · cost $%{customdata[3]:,.0f}<br>"
                                           "<i>click to select</i><extra></extra>",
                             marker={"size": 40, "symbol": "square", "color": "rgba(0,0,0,0)"},
                             selected={"marker": {"opacity": 0}}, unselected={"marker": {"opacity": 0}}, name="tiles"))
    apply_layout(fig, xlabel="Mean UMIs per cell", ylabel=unit.capitalize(), height=height, legend=True)
    fig.update_layout(clickmode="event+select", dragmode=False,
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0})
    fig.update_xaxes(tickmode="array", tickvals=list(range(len(umis))), ticktext=[f"{u:,.0f}" for u in umis], showgrid=False,
                     range=[-0.5, len(umis) - 0.5])
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(cells))), ticktext=[f"{c:,}" for c in cells], showgrid=False,
                     range=[-0.5, len(cells) - 0.5])
    return fig


def budget_power_chart(steps: pd.DataFrame, *, budget: float, height: int = 380) -> go.Figure:
    """Best reachable power among the simulated designs as the budget grows (step curve)."""
    fig = go.Figure()
    if len(steps):
        x = np.append(steps["budget"].to_numpy(float), max(budget, float(steps["budget"].max())) * 1.15)
        y = np.append(steps["max_power"].to_numpy(float), float(steps["max_power"].iloc[-1]))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line={"color": SINGLE, "width": 2, "shape": "hv"}, name="best power",
                                 hovertemplate="budget $%{x:,.0f}<br>best power %{y:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=steps["budget"], y=steps["max_power"], mode="markers", showlegend=False,
                                 marker={"size": 7, "color": SINGLE}, hoverinfo="skip"))
    apply_layout(fig, xlabel="Budget (USD)", ylabel="Best share of true effects found", percent_y=True, log_x=True, height=height, legend=False)
    add_vertical_reference(fig, float(budget), f"your budget (${budget:,.0f})", OBSERVED, "dash",
                           hover=f"your budget: ${budget:,.0f}")
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return fig


def regulon_heatmap_chart(table: pd.DataFrame, *, metric_label: str, highlight: str | None = None,
                          n_targets: pd.Series | None = None, row_height: int = 30, left_margin: int = 150,
                          plain_numbers: bool = False, mark_cells: float | None = None, mark_label: str = "",
                          selected: tuple[str, float] | None = None) -> go.Figure:
    """Regulons or effect sizes (rows) x cells per guide (columns); tile text = value in percent.

    ``plain_numbers`` writes 61 instead of 61% (as in the paper's Figure 6h); ``mark_cells`` puts a triangle above the
    columns at that number of cells (e.g. the real screen's cells, between columns when needed); ``selected``
    (row label, cells) outlines the tile matching the sidebar settings.
    """
    cols = [c for c in table.columns]
    z = table[cols].to_numpy(float)
    labels = [f"{r} ({int(n_targets[r])})" if n_targets is not None and r in n_targets.index else str(r) for r in table.index]
    fmt = (lambda v: f"{100 * v:.0f}") if plain_numbers else (lambda v: f"{v:.0%}")
    text = np.where(np.isfinite(z), np.vectorize(fmt)(np.nan_to_num(z)), "—")
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{c:,}" for c in cols], y=labels, zmin=0, zmax=1, colorscale="Viridis", text=text,
        texttemplate="%{text}", textfont={"size": 14}, xgap=1, ygap=1,
        colorbar={"tickformat": ".0%", "thickness": 12, "len": min(1.0, 400 / max(400, row_height * len(labels)))},
        hovertemplate="%{y}<br>%{x} cells per guide<br>" + metric_label + " %{z:.0%}<extra></extra>"))
    height = max(260, 70 + row_height * len(labels))
    apply_layout(fig, xlabel="Cells per guide", ylabel="", height=height, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", showline=False, tickfont={"size": 14})
    fig.update_xaxes(side="top", ticks="", showline=False, tickfont={"size": 14})
    fig.update_layout(margin={"l": left_margin, "r": 20, "t": 56, "b": 20})
    if highlight is not None and highlight in table.index:
        i = list(table.index).index(highlight)
        fig.add_shape(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=i - 0.5, y1=i + 0.5,
                      line={"color": OBSERVED, "width": 3}, fillcolor="rgba(0,0,0,0)")
    if mark_cells is not None and len(cols) > 1:
        pos = _log_position([float(c) for c in cols], float(mark_cells))
        fig.add_annotation(x=pos, xref="x", y=1.0, yref="paper", yanchor="bottom", yshift=24, showarrow=False,
                           text=f"▼ {mark_label}".strip(), font={"size": 13, "color": "#31333f"})
    if selected is not None and selected[0] in table.index:
        i = list(table.index).index(selected[0])
        j = int(np.argmin(np.abs(np.log(np.asarray(cols, float)) - np.log(float(selected[1])))))
        fig.add_shape(type="rect", xref="x", yref="y", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                      line={"color": "#d62728", "width": 3}, fillcolor="rgba(0,0,0,0)")
    return fig


def stagger_labels(x: Sequence[float], labels: Sequence[str], span: float, rows: Sequence[float] = (0.42, 0.62, 0.82),
                   char_width: float = 1 / 110) -> list[float]:
    """A y row for each label so that labels in one row never overlap (genomic order kept along x).

    ``char_width`` is one character's width as a fraction of the axis span. Labels that fit nowhere go to the
    row whose last label ends first (rare with three rows).
    """
    order = np.argsort(np.asarray(x, dtype=float))
    ends = [-np.inf] * len(rows)
    out = [rows[0]] * len(labels)
    for i in order:
        half = (len(str(labels[i])) + 1) * char_width * span / 2
        start = float(x[i]) - half
        row = next((r for r in range(len(rows)) if ends[r] <= start), int(np.argmin(ends)))
        ends[row] = float(x[i]) + half
        out[i] = rows[row]
    return out


def locus_track_chart(result: pd.DataFrame, *, target_power: float, element_label: str,
                      observed: pd.DataFrame | None = None, height: int = 340) -> go.Figure:
    """Genes around one locus on genomic position: square area = predicted power at the design.

    Grey outlines: genes without an estimate (absent from the fit, filtered, outside the simulated
    range). Colour only when observed effects are supplied (log2FC, diverging); stars = observed q<0.1.
    """
    fig = go.Figure()
    frame = result.copy()
    frame["x_mb"] = pd.to_numeric(frame["gene_position"], errors="coerce") / 1e6
    centre = pd.to_numeric(frame.get("element_position"), errors="coerce").dropna()
    estimated = frame["power"].notna() & frame["status"].isin(["below_target", "powered"])
    size = 8 + 30 * np.sqrt(frame["power"].fillna(0).clip(0, 1))
    other = frame.loc[~estimated]
    if len(other):
        fig.add_trace(go.Scatter(
            x=other["x_mb"], y=np.zeros(len(other)), mode="markers", name="no estimate (absent / filtered / out of range)",
            marker={"symbol": "square-open", "size": 9, "color": STATUS_GREY, "line": {"width": 1.5}},
            text=other["gene_symbol"], customdata=other["status"],
            hovertemplate="%{text}<br>%{customdata}<extra></extra>"))
    est = frame.loc[estimated]
    eff = pd.Series(np.nan, index=est.index)
    if observed is not None and len(observed) and len(est):
        eff = est["gene"].astype(str).map(observed.drop_duplicates("gene").set_index("gene")["effect_log2fc"]).astype(float)
    if len(est):
        coloured = eff.notna()
        lim = float(np.nanmax(np.abs(eff))) if coloured.any() else 1.0
        for flag, name in ((False, "predicted power (square area)" if not coloured.any() else "not tested in the real screen"),
                           (True, "measured effect (colour)")):
            part = est.loc[coloured == flag]
            if part.empty:
                continue
            marker = {"symbol": "square", "size": size.loc[part.index], "opacity": 0.9, "line": {"color": "white", "width": 1}}
            if flag:
                marker.update({"color": eff.loc[part.index], "colorscale": "RdBu_r", "cmin": -(lim or 1.0), "cmax": lim or 1.0,
                               "colorbar": {"title": {"text": "Measured log2FC", "side": "right"}, "thickness": 12}})
            else:
                marker["color"] = SINGLE if not coloured.any() else "#9aa0a6"
            fig.add_trace(go.Scatter(
                x=part["x_mb"], y=np.zeros(len(part)), mode="markers", name=name, marker=marker, text=part["gene_symbol"],
                customdata=np.column_stack([part["power"], part["reference_expression"], eff.loc[part.index]]),
                hovertemplate="%{text}<br>predicted power %{customdata[0]:.0%}<br>%{customdata[1]:.3g} UMIs/cell"
                              + ("<br>measured log2FC %{customdata[2]:.2f}" if flag else "") + "<extra></extra>"))
        named = est["power"] >= target_power
        if observed is not None and len(observed) and "significant" in observed:
            named |= est["gene"].astype(str).isin(observed.loc[observed["significant"], "gene"].astype(str))
        labelled = est.loc[named]
        if len(labelled):
            xs_all = frame["x_mb"].dropna()
            span = float(xs_all.max() - xs_all.min()) or 1.0
            ys = stagger_labels(labelled["x_mb"].to_numpy(float), labelled["gene_symbol"].astype(str).tolist(), span)
            fig.add_trace(go.Scatter(x=labelled["x_mb"], y=ys, mode="text", text=labelled["gene_symbol"],
                                     textfont={"size": 12}, showlegend=False, hoverinfo="skip"))
        meets = est.loc[est["power"] >= target_power]
        if len(meets):                                    # a tick just above each gene that meets the target
            fig.add_trace(go.Scatter(x=meets["x_mb"], y=np.full(len(meets), 0.24), mode="text", text=["✓"] * len(meets),
                                     textfont={"size": 18, "color": "#1a7f37"}, showlegend=False, hoverinfo="skip"))
    if observed is not None and len(observed) and "significant" in observed:
        sig = frame.loc[frame["gene"].astype(str).isin(observed.loc[observed["significant"], "gene"].astype(str))]
        if len(sig):
            fig.add_trace(go.Scatter(x=sig["x_mb"], y=np.full(len(sig), -0.3), mode="markers", name="significant in the real screen",
                                     marker={"symbol": "star", "size": 16, "color": "#31333f"}, hoverinfo="skip"))
    if len(centre):
        c = float(centre.iloc[0]) / 1e6
        fig.add_trace(go.Scatter(x=[c, c], y=[-1, 1], mode="lines", name=element_label,
                                 line={"color": OBSERVED, "width": 2, "dash": "dash"}, hoverinfo="skip"))
    apply_layout(fig, xlabel="Genomic position (Mb)", ylabel="", height=height, legend=False)
    fig.update_layout(showlegend=False)                  # the page shows one legend row with every symbol
    fig.update_yaxes(visible=False, range=[-1, 1])
    fig.update_xaxes(tickformat=".2f")
    return fig


# predicted power 0 -> 100 %: viridis, the scale of the power heatmap (one power colour scale everywhere; Logan, 5 Dec)
POWER_SCALE = [[0.0, "#440154"], [0.111, "#482878"], [0.222, "#3e4989"], [0.333, "#31688e"], [0.444, "#26828e"],
               [0.556, "#1f9e89"], [0.667, "#35b779"], [0.778, "#6ece58"], [0.889, "#b5de2b"], [1.0, "#fde725"]]
CHECK_GREEN = "#1a7f37"


def _pack_rows(starts: np.ndarray, ends: np.ndarray, gap: float) -> np.ndarray:
    """Greedy interval packing (genome-browser 'expanded' view): the first row where the item fits."""
    row_end: list[float] = []
    rows = np.zeros(len(starts), int)
    for i in np.argsort(starts, kind="stable"):
        for r, last in enumerate(row_end):
            if starts[i] > last + gap:
                rows[i], row_end[r] = r, ends[i]
                break
        else:
            rows[i] = len(row_end)
            row_end.append(ends[i])
    return rows


def locus_browser_chart(result: pd.DataFrame, models: pd.DataFrame | None, *, target_power: float, element_label: str,
                        element_start: float | None, element_end: float | None = None,
                        other_elements: pd.DataFrame | None = None, observed: pd.DataFrame | None = None,
                        selected_gene: str | None = None, chrom: str = "", build: str = "GRCh37") -> go.Figure:
    """Genome-browser view of one locus (meeting 2 Dec 2026, Luca's sketch).

    Top track: the perturbed element (orange box) and the other perturbed elements in view (grey ticks). Below:
    gene models (gene body, exons of all transcripts collapsed, a bent arrow at the TSS pointing in the direction of
    transcription), overlapping genes on separate rows. Gene colour = predicted power; grey dotted = no estimate.
    Labels carry ✓ (meets the target) and ★ (significant in the real screen). Hover shows the numbers; a click selects
    the gene (customdata[0] = gene id).
    """
    from plotly.colors import sample_colorscale

    frame = result.copy()
    frame["gene"] = frame["gene"].astype(str)
    frame["tss"] = pd.to_numeric(frame["gene_position"], errors="coerce")
    frame = frame.loc[frame["tss"].notna()].copy()
    mod = models.drop_duplicates("gene").set_index("gene") if models is not None and len(models) else None
    in_mod = frame["gene"].isin(mod.index) if mod is not None else pd.Series(False, index=frame.index)
    frame["start"] = frame["tss"].where(~in_mod, frame["gene"].map(mod["start"]) if mod is not None else np.nan).astype(float)
    frame["end"] = frame["tss"].where(~in_mod, frame["gene"].map(mod["end"]) if mod is not None else np.nan).astype(float)
    frame["strand"] = pd.Series("+", index=frame.index).where(~in_mod, frame["gene"].map(mod["strand"]) if mod is not None else "+")
    estimated = frame["power"].notna() & frame["status"].isin(["below_target", "powered"])
    sig_genes: set[str] = set()
    eff = pd.Series(np.nan, index=frame.index)
    qval = pd.Series(np.nan, index=frame.index)
    if observed is not None and len(observed):
        o = observed.drop_duplicates("gene").set_index("gene")
        if "effect_log2fc" in o:
            eff = frame["gene"].map(o["effect_log2fc"]).astype(float)
        if "q_value" in o:
            qval = frame["gene"].map(o["q_value"]).astype(float)
        if "significant" in o:
            sig_genes = set(o.index[o["significant"].fillna(False).astype(bool)].astype(str))
    meets = estimated & (frame["power"] >= target_power)
    plain_label = (frame["gene_symbol"].astype(str) + np.where(meets, " ✓", "") + np.where(frame["gene"].isin(sig_genes), " ★", ""))
    e_lo = float(element_start) if element_start is not None and np.isfinite(element_start) else np.nan
    e_hi = float(element_end) if element_end is not None and np.isfinite(element_end) else e_lo
    lo = float(np.nanmin(np.r_[frame["start"].to_numpy(float), e_lo]))
    hi = float(np.nanmax(np.r_[frame["end"].to_numpy(float), e_hi]))
    span = max(hi - lo, 1.0)
    pad = 0.03 * span
    char = span / 150.0                                  # genomic width of one label character (approximate)
    centre = (frame["start"] + frame["end"]) / 2
    half_label = plain_label.str.len() * char / 2
    rows = _pack_rows(np.minimum(frame["start"], centre - half_label).to_numpy(float),
                      np.maximum(frame["end"], centre + half_label).to_numpy(float), gap=0.01 * span)
    frame["y"] = -1.0 - rows * 0.9
    n_rows = int(rows.max()) + 1 if len(rows) else 1
    bottom = -1.0 - (n_rows - 1) * 0.9 - 0.6
    fig = go.Figure()
    shapes: list[dict] = []
    # ---- the element track ------------------------------------------------------------------------------------
    if other_elements is not None and len(other_elements):
        pos = pd.to_numeric(other_elements["position"], errors="coerce")
        oe = other_elements.loc[pos.between(lo - pad, hi + pad)]
        if len(oe):
            fig.add_trace(go.Scatter(x=pd.to_numeric(oe["position"]) / 1e6, y=np.zeros(len(oe)), mode="markers",
                                     marker={"symbol": "line-ns", "size": 12, "line": {"color": "#9aa0a6", "width": 1.5}},
                                     text=oe["element"].astype(str), showlegend=False,
                                     hovertemplate="%{text}<extra>other perturbed element</extra>"))
    if np.isfinite(e_lo):
        w = max(e_hi - e_lo, 0.004 * span)
        mid = (e_lo + e_hi) / 2
        shapes.append({"type": "rect", "xref": "x", "yref": "y", "x0": (mid - w / 2) / 1e6, "x1": (mid + w / 2) / 1e6,
                       "y0": -0.22, "y1": 0.22, "fillcolor": OBSERVED, "line": {"color": "#a86b00", "width": 1}})
        shapes.append({"type": "line", "xref": "x", "yref": "y", "x0": mid / 1e6, "x1": mid / 1e6, "y0": -0.25, "y1": bottom,
                       "line": {"color": OBSERVED, "width": 1.5, "dash": "dash"}})
        fig.add_trace(go.Scatter(x=[mid / 1e6], y=[0.45], mode="text", text=[element_label], showlegend=False,
                                 textfont={"size": 12, "color": "#a86b00"}, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[mid / 1e6], y=[0], mode="markers", marker={"size": 14, "opacity": 0}, showlegend=False,
                                 hovertemplate=f"{element_label}<br>{chrom}:{e_lo:,.0f}-{e_hi:,.0f}<extra>perturbed element</extra>"))
    # ---- gene models ------------------------------------------------------------------------------------------
    grey_x: list = []
    grey_y: list = []
    arrows_x: list = []
    arrows_y: list = []
    heads = {"+": ([], []), "-": ([], [])}
    for idx, g in frame.iterrows():
        y = float(g["y"])
        ok = bool(estimated.loc[idx])
        colour = sample_colorscale(POWER_SCALE, [float(np.clip(g["power"], 0, 1))])[0] if ok else STATUS_GREY
        s, e = float(g["start"]), float(g["end"])
        if ok:
            fig.add_trace(go.Scatter(x=[s / 1e6, e / 1e6], y=[y, y], mode="lines", line={"color": colour, "width": 2.5},
                                     hoverinfo="skip", showlegend=False))
        else:
            grey_x += [s / 1e6, e / 1e6, None]
            grey_y += [y, y, None]
        gid = str(g["gene"])
        exons = list(zip(mod.loc[gid, "exon_starts"], mod.loc[gid, "exon_ends"])) if mod is not None and gid in mod.index else []
        if exons:
            for xs, xe in exons:
                shapes.append({"type": "rect", "xref": "x", "yref": "y", "x0": xs / 1e6,
                               "x1": max(float(xe), float(xs) + 0.0008 * span) / 1e6, "y0": y - 0.16, "y1": y + 0.16,
                               "fillcolor": colour, "line": {"width": 0}})
        else:                                               # no annotation: a small box at the TSS
            shapes.append({"type": "rect", "xref": "x", "yref": "y", "x0": (s - 0.002 * span) / 1e6,
                           "x1": (s + 0.002 * span) / 1e6, "y0": y - 0.16, "y1": y + 0.16, "fillcolor": colour,
                           "line": {"width": 0}})
        strand = g["strand"] if g["strand"] in heads else "+"
        tss = float(g["tss"])
        tip = tss + (1 if strand == "+" else -1) * 0.012 * span
        arrows_x += [tss / 1e6, tss / 1e6, tip / 1e6, None]
        arrows_y += [y + 0.16, y + 0.42, y + 0.42, None]
        heads[strand][0].append(tip / 1e6)
        heads[strand][1].append(y + 0.42)
    if grey_x:
        fig.add_trace(go.Scatter(x=grey_x, y=grey_y, mode="lines", hoverinfo="skip", showlegend=False,
                                 line={"color": STATUS_GREY, "width": 2, "dash": "dot"}))
    if arrows_x:
        fig.add_trace(go.Scatter(x=arrows_x, y=arrows_y, mode="lines", line={"color": "#5f6368", "width": 1.2},
                                 hoverinfo="skip", showlegend=False))
    for strand, symbol in (("+", "triangle-right"), ("-", "triangle-left")):
        if heads[strand][0]:
            fig.add_trace(go.Scatter(x=heads[strand][0], y=heads[strand][1], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker={"symbol": symbol, "size": 7, "color": "#5f6368"}))
    labels = [(f"<b>{sym}</b>" if gid == selected_gene else sym)
              + (f" <span style='color:{CHECK_GREEN}'>✓</span>" if m else "") + (" ★" if gid in sig_genes else "")
              for sym, gid, m in zip(frame["gene_symbol"].astype(str), frame["gene"], meets)]
    fig.add_trace(go.Scatter(x=centre / 1e6, y=frame["y"] - 0.42, mode="text", text=labels, textfont={"size": 12},
                             hoverinfo="skip", showlegend=False))
    # hover and click targets on each gene, which also carry the power colour bar
    status_names = {"absent": "not in the fit", "filtered_detection": "filtered out",
                    "outside_simulated_range": "outside the simulated expression range"}
    status_text = np.where(estimated, np.where(meets, "meets the target", "below the target"),
                           frame["status"].astype(str).map(lambda s: status_names.get(s, s)))
    obs_text = np.where(frame["gene"].isin(sig_genes), "significant",
                        np.where(qval.notna(), "tested, not significant", "not tested"))
    power_text = frame["power"].map(lambda p: f"{p:.0%}" if pd.notna(p) else "no estimate")
    custom = np.column_stack([frame["gene"], power_text, (pd.to_numeric(frame["distance_bp"], errors="coerce") / 1000).round(0),
                              pd.to_numeric(frame.get("reference_expression", np.nan), errors="coerce"), status_text, obs_text,
                              qval.map(lambda q: f"{q:.3g}" if pd.notna(q) else "—"),
                              eff.map(lambda v: f"{v:+.2f}" if pd.notna(v) else "—")])
    fig.add_trace(go.Scatter(
        x=centre / 1e6, y=frame["y"], mode="markers", showlegend=False, customdata=custom, text=frame["gene_symbol"],
        marker={"size": 18, "color": frame["power"].fillna(0).clip(0, 1), "colorscale": POWER_SCALE, "cmin": 0, "cmax": 1,
                "opacity": 0, "colorbar": {"title": {"text": "Predicted power", "side": "right"}, "thickness": 12,
                                           "tickformat": ".0%", "len": 0.8}},
        hovertemplate="<b>%{text}</b> (%{customdata[0]})<br>predicted power %{customdata[1]} · %{customdata[4]}"
                      "<br>%{customdata[2]} kb from the element · %{customdata[3]:.3g} UMIs per cell"
                      "<br>real screen: %{customdata[5]} (q %{customdata[6]}, log2FC %{customdata[7]})"
                      "<extra>click to select</extra>"))
    apply_layout(fig, xlabel=f"{chrom} position (Mb, {build})".strip(), ylabel="", height=170 + 62 * n_rows, legend=False)
    fig.update_layout(showlegend=False, shapes=shapes, margin={"l": 20, "r": 20, "t": 20, "b": 50})
    fig.update_yaxes(visible=False, range=[bottom - 0.15, 0.62], fixedrange=True)
    fig.update_xaxes(tickformat=".2f", range=[(lo - pad) / 1e6, (hi + pad) / 1e6], showgrid=True, gridcolor=GRID)
    return fig


def expression_theta_chart(pairs: pd.DataFrame, binned: pd.DataFrame, *, target_power: float | None = None,
                           y_col: str = "pair_power", ylabel: str = "Power over 20 simulated screens",
                           height: int = 360) -> go.Figure:
    """Per-pair (or per-gene) power vs population-mean expression, coloured by log10 dispersion theta (Fig. 6d)."""
    scatter = go.Scattergl if len(pairs) > 2000 else go.Scatter
    fig = go.Figure(scatter(
        x=pairs["population_mean_umis"], y=pairs[y_col], mode="markers", showlegend=False,
        marker={"size": 7 if len(pairs) <= 2000 else 4, "opacity": 0.8 if len(pairs) <= 2000 else 0.5,
                "color": np.log10(pairs["baseline_theta"].clip(lower=1e-3)),
                "colorscale": "Viridis", "colorbar": {"title": {"text": "log10 θ", "side": "right"}, "thickness": 12}},
        text=pairs.get("gene_symbol", pd.Series([""] * len(pairs))),
        customdata=np.column_stack([pairs["baseline_theta"]]),
        hovertemplate="%{text}<br>%{x:.3g} UMIs/cell · θ %{customdata[0]:.3g}<br>power %{y:.0%}<extra></extra>"))
    if len(binned):
        fig.add_trace(go.Scatter(x=binned["population_mean_umis"], y=binned["pair_power"], mode="lines+markers",
                                 name="binned mean", line={"color": "#31333f", "width": 2}, marker={"size": 6},
                                 hovertemplate="%{x:.3g} UMIs/cell<br>mean power %{y:.0%}<extra></extra>"))
    apply_layout(fig, xlabel="Mean UMIs per cell in the screen", ylabel=ylabel,
                 percent_y=True, log_x=True, height=height, legend=False)
    if target_power is not None:
        add_target_line(fig, target_power)
    return fig


def pair_power_scatter_chart(pairs: pd.DataFrame, binned: pd.DataFrame, *, target_power: float | None = None,
                             selected: tuple[str, str] | None = None, replicates: int | None = None,
                             height: int = 380) -> go.Figure:
    """Recovery of each true effect vs the affected gene's expression, at one design; clickable (customdata = element, gene).

    Colour = the gene's dispersion theta (low = noisier); the line = mean recovery in expression groups; the
    selected true effect is ringed.
    """
    scatter = go.Scattergl if len(pairs) > 2000 else go.Scatter
    label = pairs.get("gene_symbol", pairs["gene_id"]).astype(str)
    fig = go.Figure(scatter(
        x=pairs["population_mean_umis"], y=pairs["pair_power"], mode="markers", name="one true effect", showlegend=False,
        marker={"size": 8 if len(pairs) <= 2000 else 4, "opacity": 0.85 if len(pairs) <= 2000 else 0.5,
                "color": np.log10(pairs["baseline_theta"].clip(lower=1e-3)), "colorscale": "Viridis",
                "colorbar": {"title": {"text": "log10 θ", "side": "right"}, "thickness": 12}},
        customdata=np.column_stack([pairs["element"].astype(str), pairs["gene_id"].astype(str), label]),
        hovertemplate="%{customdata[2]} · %{customdata[0]}<br>%{x:.3g} UMIs per cell<br>recovery %{y:.0%}<extra></extra>"))
    if len(binned):
        fig.add_trace(go.Scatter(x=binned["population_mean_umis"], y=binned["pair_power"], mode="lines", name="mean in expression groups",
                                 line={"color": "#31333f", "width": 2}, hoverinfo="skip"))
    if selected is not None:
        hit = pairs.loc[pairs["element"].astype(str).eq(selected[0]) & pairs["gene_id"].astype(str).eq(selected[1])]
        if len(hit):
            fig.add_trace(go.Scatter(x=hit["population_mean_umis"], y=hit["pair_power"], mode="markers", name="selected true effect",
                                     hoverinfo="skip", marker={"symbol": "circle-open", "size": 18, "color": "#d62728",
                                                               "line": {"width": 3}}))
    apply_layout(fig, xlabel="Expression of the affected gene (mean UMIs per cell)",
                 ylabel="Recovery" + (f" (of {replicates} screens)" if replicates else ""), percent_y=True, log_x=True,
                 height=height, legend=True)
    if target_power is not None:
        add_target_line(fig, target_power)
    fig.update_layout(clickmode="event+select", dragmode=False)
    return finalize_legend(fig)


def locus_map_chart(grid: pd.DataFrame, genes: pd.DataFrame, elements: pd.DataFrame, *, target_power: float,
                    selected_element: str | None = None, height: int | None = None) -> go.Figure:
    """Figure 6g: enhancers (rows) x nearby genes (columns) in one region.

    ``grid``: element, gene, power, effect_log2fc (NaN = not tested in the real screen), significant (bool).
    ``genes``: gene, gene_symbol, expression (mean UMIs per cell), in column order. ``elements``: element,
    cells_per_guide, in row order. Square area = predicted power at the element's real coverage; colour = measured
    log2 fold change; star = significant in the real screen; hollow grey = pair not tested in the real screen.
    Bars: the genes' expression (top) and each enhancer's cells per guide (right).
    """
    from plotly.subplots import make_subplots
    gx = {g: i for i, g in enumerate(genes["gene"].astype(str))}
    ey = {e: i for i, e in enumerate(elements["element"].astype(str))}
    d = grid.assign(x=grid["gene"].astype(str).map(gx), y=grid["element"].astype(str).map(ey)).dropna(subset=["x", "y"])
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, column_widths=[0.84, 0.16],
                        row_heights=[0.18, 0.82], horizontal_spacing=0.02, vertical_spacing=0.03)
    size = 6 + 30 * np.sqrt(d["power"].fillna(0).clip(0, 1))
    tested = d["effect_log2fc"].notna()
    lim = float(np.nanmax(np.abs(d.loc[tested, "effect_log2fc"]))) if tested.any() else 1.0
    if (~tested).any():
        u = d.loc[~tested]
        fig.add_trace(go.Scatter(x=u["x"], y=u["y"], mode="markers", name="not tested in the real screen",
                                 marker={"symbol": "square-open", "size": size.loc[u.index], "color": STATUS_GREY, "line": {"width": 1.5}},
                                 customdata=np.column_stack([u["element"], u["gene_symbol"], u["power"]]),
                                 hovertemplate="%{customdata[0]} → %{customdata[1]}<br>predicted power %{customdata[2]:.0%}<br>not tested"
                                               "<extra></extra>"), row=2, col=1)
    if tested.any():
        s = d.loc[tested]
        fig.add_trace(go.Scatter(x=s["x"], y=s["y"], mode="markers", name="measured effect (colour)",
                                 marker={"symbol": "square", "size": size.loc[s.index], "color": s["effect_log2fc"],
                                         "colorscale": "RdBu_r", "cmin": -(lim or 1), "cmax": lim or 1, "line": {"color": "white", "width": 1},
                                         "colorbar": {"title": {"text": "Measured log2FC", "side": "right"}, "thickness": 12,
                                                      "x": 1.02, "len": 0.75, "y": 0.4}},
                                 customdata=np.column_stack([s["element"], s["gene_symbol"], s["power"], s["effect_log2fc"]]),
                                 hovertemplate="%{customdata[0]} → %{customdata[1]}<br>predicted power %{customdata[2]:.0%}"
                                               "<br>measured log2FC %{customdata[3]:.2f}<extra></extra>"), row=2, col=1)
    sig = d.loc[d["significant"].fillna(False).astype(bool)]
    if len(sig):
        fig.add_trace(go.Scatter(x=sig["x"], y=sig["y"], mode="markers", name="significant in the real screen",
                                 marker={"symbol": "star", "size": 12, "color": "#31333f", "line": {"color": "white", "width": 1}},
                                 hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Bar(x=list(range(len(genes))), y=genes["expression"], marker={"color": "#9aa0a6"}, showlegend=False,
                         customdata=genes["gene_symbol"], hovertemplate="%{customdata}: %{y:.3g} UMIs per cell<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Bar(y=list(range(len(elements))), x=elements["cells_per_guide"], orientation="h", marker={"color": "#9aa0a6"},
                         showlegend=False, customdata=elements["element"],
                         hovertemplate="%{customdata}: %{x:,.0f} cells per guide<extra></extra>"), row=2, col=2)
    if selected_element is not None and selected_element in ey:
        yy = ey[selected_element]
        fig.add_shape(type="rect", xref="x3", yref="y3", x0=-0.5, x1=len(genes) - 0.5, y0=yy - 0.5, y1=yy + 0.5,
                      line={"color": OBSERVED, "width": 2}, fillcolor="rgba(0,0,0,0)")
    fig.update_xaxes(tickmode="array", tickvals=list(range(len(genes))), ticktext=genes["gene_symbol"].astype(str).tolist(),
                     tickangle=-45, range=[-0.6, len(genes) - 0.4], showgrid=False, row=2, col=1)
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(elements))), ticktext=elements["element"].astype(str).tolist(),
                     range=[-0.6, len(elements) - 0.4], showgrid=False, autorange="reversed", row=2, col=1)
    fig.update_yaxes(type="log", title_text="UMIs/cell", row=1, col=1, showgrid=False)
    fig.update_xaxes(title_text="cells/guide", row=2, col=2, showgrid=False)
    fig.update_layout(height=height or max(380, 140 + 34 * len(elements)), plot_bgcolor="white", paper_bgcolor="white",
                      margin={"l": 10, "r": 10, "t": 30, "b": 10}, legend={"orientation": "h", "y": 1.08, "x": 0},
                      font={"size": 12})
    return fig


def locus_arc_strip_chart(genes: pd.DataFrame, elements: pd.DataFrame, links: pd.DataFrame, *,
                          selected_element: str | None = None, height: int = 190) -> go.Figure:
    """The genomic strip under Figure 6g: genes (top row) and enhancers (bottom row) at their positions, with an arc
    from each enhancer to every gene it significantly changes in the real screen.

    ``genes``: gene_symbol, position (bp). ``elements``: element, position (bp). ``links``: element, gene_symbol.
    """
    fig = go.Figure()
    gx = dict(zip(genes["gene_symbol"].astype(str), genes["position"].astype(float) / 1e6))
    ex = dict(zip(elements["element"].astype(str), elements["position"].astype(float) / 1e6))
    linked_genes, linked_elements = set(links["gene_symbol"].astype(str)), set(links["element"].astype(str))
    tt = np.linspace(0, 1, 40)
    for _, r in links.iterrows():
        e, g = str(r["element"]), str(r["gene_symbol"])
        if e in ex and g in gx:
            xs = (1 - tt) * ex[e] + tt * gx[g]
            ys = tt + 0.45 * np.sin(np.pi * tt)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": OBSERVED, "width": 2}, showlegend=False,
                                     hovertemplate=f"{e} → {g}: significant in the real screen<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(gx.values()), y=[1.0] * len(gx), mode="markers+text", showlegend=False,
                             marker={"symbol": "line-ns", "size": 14, "line": {"width": 2, "color": "#31333f"}},
                             text=[g if g in linked_genes else "" for g in gx], textposition="top center",
                             textfont={"size": 12}, hovertext=list(gx), hoverinfo="text"))
    colours = [OBSERVED if e == selected_element else "#31333f" for e in ex]
    fig.add_trace(go.Scatter(x=list(ex.values()), y=[0.0] * len(ex), mode="markers+text", showlegend=False,
                             marker={"symbol": "line-ns", "size": 14, "line": {"width": 2, "color": colours}},
                             text=[e.split("_")[0].replace("chr", "") if e in linked_elements or e == selected_element else ""
                                   for e in ex], textposition="bottom center", textfont={"size": 11},
                             hovertext=list(ex), hoverinfo="text"))
    apply_layout(fig, xlabel="Genomic position (Mb)", ylabel="", height=height, legend=False)
    fig.update_yaxes(tickmode="array", tickvals=[0, 1], ticktext=["Enhancers", "Genes"], range=[-0.6, 1.8], showgrid=False)
    fig.update_xaxes(tickformat=".2f", showgrid=False)
    fig.update_layout(margin={"l": 80, "r": 20, "t": 10, "b": 40})
    return fig


def cumulative_power_chart(curve: pd.DataFrame, *, target_power: float, share_at_target: float,
                           height: int = 360) -> go.Figure:
    """Figure 6e: genes ranked by power (x = cumulative fraction of genes), with the share reaching the target marked."""
    fig = go.Figure(go.Scatter(
        x=curve["fraction_of_genes"], y=curve["gene_power"], mode="lines", line={"color": SINGLE, "width": 2.5},
        fill="tozeroy", fillcolor=_rgba(SINGLE, 0.12), showlegend=False,
        hovertemplate="top %{x:.1%} of genes<br>power ≥ %{y:.0%}<extra></extra>"))
    apply_layout(fig, xlabel="Cumulative fraction of genes (ranked by power)", ylabel="Power", percent_y=True,
                 height=height, legend=False)
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    add_target_line(fig, target_power)
    if share_at_target > 0:
        fig.add_shape(type="line", x0=share_at_target, x1=share_at_target, y0=0, y1=target_power,
                      line={"color": OBSERVED, "width": 2, "dash": "dash"})
        fig.add_annotation(x=share_at_target, y=target_power, text=f"{share_at_target:.1%} of genes",
                           showarrow=False, xanchor="left", yanchor="bottom", xshift=6, yshift=4,
                           font={"size": 13, "color": OBSERVED})
    return fig


def simple_set_chart(curve: pd.DataFrame, target_power: float | None = None, effect_percent: float | None = None):
    """Gene-set power from two proportions (Figure 5i): one line per design against the share of targets that respond,
    and the unrelated set (nothing responds) as a dotted line."""
    import plotly.graph_objects as go
    fig = go.Figure()
    colours = {"Original": "#9aa0a6", "original": "#9aa0a6", "Recommended": "#0072B2", "recommended": "#0072B2"}
    for name, part in curve.loc[~curve["design"].eq("unrelated set")].groupby("design", sort=False):
        part = part.sort_values("share_responding")
        fig.add_trace(go.Scatter(x=100 * part["share_responding"], y=100 * part["power"], mode="lines", name=str(name),
                                 line=dict(color=colours.get(str(name), "#31333f"), width=3),
                                 customdata=np.c_[100 * part["set_proportion"], part["odds_ratio"]],
                                 hovertemplate="%{x:.0f} % respond: power %{y:.1f} %<br>set DE proportion %{customdata[0]:.1f} %, "
                                               "odds ratio %{customdata[1]:.1f}<extra>" + str(name) + "</extra>"))
    un = curve.loc[curve["design"].eq("unrelated set")]
    if len(un):
        fp = 100 * float(un["power"].iloc[0])
        fig.add_hline(y=fp, line=dict(color="#C2410C", dash="dot", width=2),
                      annotation_text=f"analytical null (nothing responds): {fp:.1f} %", annotation_position="top right",
                      annotation_font_color="#C2410C")
    if target_power is not None:
        fig.add_hline(y=100 * target_power, line=dict(color="#31333f", dash="dot", width=1))
    fig.update_layout(xaxis_title="Targets that respond (%" + (f"; {effect_percent:g} % decrease each" if effect_percent else "") + ")",
                      yaxis_title="Gene-set power (%)", yaxis_range=[-3, 105], height=380, margin=dict(l=60, r=20, t=20, b=50),
                      legend=dict(orientation="h", y=-0.25))
    return fig
