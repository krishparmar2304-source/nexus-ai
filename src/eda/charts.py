"""Plotly charts shared by the dashboard and the notebook.

The colours come from a palette tested for colour-blind safety, with separate steps
for light and dark mode. A category always keeps the same colour.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config.settings import money, settings

LIGHT = {
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
    "ramp": ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"], "negative": "#ec4647",
}
DARK = {
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    "surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "axis": "#474747",
    "ramp": ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd"], "negative": "#eb6263",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def palette(dark: bool) -> dict:
    return DARK if dark else LIGHT


def rgba(hex_colour: str, alpha: float) -> str:
    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def money_scale(biggest: float) -> tuple[float, str]:
    """Divisor and axis title, so money axes read '₹ Cr' instead of '1e7'."""
    if settings.currency_code == "INR":
        steps = [(1e7, "Cr"), (1e5, "L")]
    else:
        steps = [(1e6, "M"), (1e3, "K")]
    for size, suffix in steps:
        if abs(biggest) >= size:
            return size, f"{settings.currency_symbol} {suffix}".strip()
    return 1.0, settings.currency_symbol


def style(fig: go.Figure, dark: bool, height: int = 330, y_title: str = "", x_title: str = "",
          legend: bool = False, zero: bool = True) -> go.Figure:
    c = palette(dark)
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13,
                  color=c["muted"]),
        showlegend=legend,
        legend=dict(orientation="h", traceorder="normal", y=1.02, yanchor="bottom", x=0, font=dict(color=c["muted"])),
        hoverlabel=dict(bgcolor=c["surface"], bordercolor=c["axis"], font=dict(color=c["ink"])),
        bargap=.3,
    )
    common = dict(automargin=True, linecolor=c["axis"], tickcolor=c["axis"], zeroline=False)
    fig.update_xaxes(gridcolor=c["grid"], showgrid=False, title=x_title, **common)
    fig.update_yaxes(gridcolor=c["grid"], title=y_title, **common)
    if zero:
        fig.update_yaxes(rangemode="tozero")
    return fig


def lines(df: pd.DataFrame, x: str, columns: dict[str, str], dark: bool, is_money: bool = False,
          unit: str = "units", height: int = 330) -> go.Figure:
    """One line per column: ``columns`` maps a column to its display name (8 at most)."""
    c = palette(dark)
    scale, y_title = money_scale(df[list(columns)].max().max()) if is_money else (1.0, unit)
    fig = go.Figure()
    for i, (col, label) in enumerate(columns.items()):
        text = [money(v) if is_money else f"{v:,.0f} {unit}" for v in df[col]]
        fig.add_scatter(x=df[x], y=df[col] / scale, name=label, mode="lines", text=text,
                        line=dict(color=c["series"][i], width=2),
                        hovertemplate="%{text}<extra>" + label + "</extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, dark, height, y_title, legend=len(columns) > 1)


def category_lines(df: pd.DataFrame, categories: list[str], dark: bool) -> go.Figure:
    """Monthly revenue per category. ``categories`` is the full list, so colours stay fixed."""
    wide = df.pivot(index="date", columns="category", values="revenue").fillna(0)
    c = palette(dark)
    scale, y_title = money_scale(wide.max().max())
    fig = go.Figure()
    for i, name in enumerate(categories[:8]):
        if name in wide:
            fig.add_scatter(x=wide.index, y=wide[name] / scale, name=name, mode="lines",
                            line=dict(color=c["series"][i], width=2),
                            text=[money(v) for v in wide[name]],
                            hovertemplate="%{text}<extra>" + name + "</extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, dark, 380, y_title, legend=True)


def bars(df: pd.DataFrame, label: str, value: str, dark: bool, is_money: bool = False,
         suffix: str = "", limit: int = 10) -> go.Figure:
    """Horizontal bars in the given order, with the value written at the end of each bar."""
    d = df.head(limit).iloc[::-1]
    scale = money_scale(d[value].max())[0] if is_money else 1.0
    text = [money(v) if is_money else f"{v:,.1f}{suffix}" if suffix == "%" else f"{v:,.0f}{suffix}"
            for v in d[value]]
    c = palette(dark)
    fig = go.Figure(go.Bar(
        x=d[value] / scale, y=d[label].astype(str), orientation="h", text=text,
        textposition="outside", cliponaxis=False, textfont=dict(color=c["ink"]),
        marker=dict(color=c["series"][0], cornerradius=4),
        hovertemplate="%{y}: %{text}<extra></extra>"))
    style(fig, dark, max(170, 34 * len(d) + 30))
    top = max(float((d[value] / scale).max()), 0) if len(d) else 1
    low = min(float((d[value] / scale).min()), 0) if len(d) else 0
    fig.update_xaxes(visible=False, range=[low * 1.2, top * 1.25 or 1])
    fig.update_yaxes(showgrid=False, rangemode="normal")
    return fig


def growth_bars(df: pd.DataFrame, dark: bool) -> go.Figure:
    c = palette(dark)
    fig = go.Figure(go.Bar(
        x=df["month"], y=df["growth"],
        marker=dict(color=[c["series"][0] if v >= 0 else c["negative"] for v in df["growth"]],
                    cornerradius=4),
        hovertemplate="%{x|%b %Y}: %{y:+.1f}%<extra></extra>"))
    style(fig, dark, 300, "% vs a year earlier")
    fig.add_hline(y=0, line=dict(color=c["axis"], width=1))
    return fig


def forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame, dark: bool,
                   height: int = 400) -> go.Figure:
    """Daily history (date, units), then the forecast (date, predicted, low, high)."""
    c = palette(dark)
    fig = go.Figure()
    fig.add_scatter(x=history["date"], y=history["units"], name="Actual", mode="lines",
                    line=dict(color=c["series"][0], width=2),
                    hovertemplate="%{y:,.0f} units<extra>Actual</extra>")
    fig.add_scatter(x=forecast["date"], y=forecast["high"], mode="lines", line=dict(width=0),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=forecast["date"], y=forecast["low"], mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor=rgba(c["series"][1], .18),
                    name=f"{settings.interval_coverage:.0%} range",
                    customdata=forecast[["low", "high"]],
                    hovertemplate="%{customdata[0]:,.0f} to %{customdata[1]:,.0f}"
                                  "<extra>Likely range</extra>")
    fig.add_scatter(x=forecast["date"], y=forecast["predicted"], name="Forecast", mode="lines",
                    line=dict(color=c["series"][1], width=2),
                    hovertemplate="%{y:,.0f} units<extra>Forecast</extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, dark, height, "units per day", legend=True)


def seasonality_heatmap(table: pd.DataFrame, dark: bool) -> go.Figure:
    c = palette(dark)
    ramp = [[i / 3, colour] for i, colour in enumerate(c["ramp"])]
    fig = go.Figure(go.Heatmap(
        z=table.to_numpy(), x=[MONTHS[m - 1] for m in table.columns], y=list(table.index),
        colorscale=ramp, xgap=2, ygap=2,
        colorbar=dict(title="Index", thickness=12, outlinewidth=0),
        hovertemplate="%{y}, %{x}: %{z:.2f}x the average month<extra></extra>"))
    style(fig, dark, 300, zero=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def stock_chart(inv: pd.DataFrame, dark: bool) -> go.Figure:
    """Available stock (bar) against the reorder point (line marker), in days of demand."""
    d = inv[inv["daily_demand"] > 0].sort_values("days_left", ascending=False)
    c = palette(dark)
    reorder_days = d["reorder_point"] / d["daily_demand"]
    fig = go.Figure(go.Bar(
        x=d["days_left"], y=d["product_name"], orientation="h", name="Days of stock left",
        marker=dict(color=c["series"][0], cornerradius=4),
        customdata=d[["available_stock", "status"]],
        hovertemplate="%{x:.0f} days (%{customdata[0]:,} units), %{customdata[1]}<extra></extra>"))
    fig.add_scatter(
        x=reorder_days, y=d["product_name"], mode="markers", name="Reorder point",
        marker=dict(symbol="line-ns", size=16, line=dict(color=c["ink"], width=3)),
        customdata=d["reorder_point"],
        hovertemplate="Reorder below %{customdata:,.0f} units<extra></extra>")
    style(fig, dark, max(260, 27 * len(d) + 70), x_title="days", legend=True)
    furthest = max(d["days_left"].max(), reorder_days.max()) if len(d) else 1
    fig.update_xaxes(showgrid=True, range=[0, furthest * 1.05])
    fig.update_yaxes(showgrid=False, rangemode="normal")
    return fig


def grouped_bars(df: pd.DataFrame, label: str, columns: dict[str, str], dark: bool,
                 unit: str = "units", height: int | None = None) -> go.Figure:
    """Two or three measures on one scale, side by side for each label."""
    c, d = palette(dark), df.iloc[::-1]
    fig = go.Figure()
    # Plotly draws groups bottom-up, so add the measures in reverse to read top-down.
    for i, (col, name) in reversed(list(enumerate(columns.items()))):
        fig.add_bar(x=d[col], y=d[label], orientation="h", name=name,
                    marker=dict(color=c["series"][i], cornerradius=3),
                    hovertemplate="%{x:,.0f} " + unit + "<extra>" + name + "</extra>")
    style(fig, dark, height or max(260, 18 * len(columns) * len(d) + 80), x_title=unit, legend=True)
    fig.update_layout(barmode="group", bargap=.25, bargroupgap=.1, legend_traceorder="reversed")
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=False, rangemode="normal")
    return fig
