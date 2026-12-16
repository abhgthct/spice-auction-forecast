"""Interactive Plotly charts and shared visual themes for the dashboard."""

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go


_THEMES = {
    "dark": {
        "template": "plotly_dark",
        "background": "#0b1117",
        "surface": "#111a23",
        "text": "#e6edf3",
        "muted": "#9aa7b4",
        "border": "#283442",
        "grid": "#26313c",
        "accent": "#26a69a",
        "secondary": "#5b9cf6",
        "positive": "#26a69a",
        "negative": "#ef5350",
        "outer_fill": "rgba(38, 166, 154, 0.16)",
        "inner_fill": "rgba(38, 166, 154, 0.30)",
        "sample": "#8fa3b8",
    },
    "light": {
        "template": "plotly_white",
        "background": "#f2f5f8",
        "surface": "#ffffff",
        "text": "#17212b",
        "muted": "#5d6b78",
        "border": "#d4dde6",
        "grid": "#e4eaf0",
        "accent": "#008f83",
        "secondary": "#2868c7",
        "positive": "#008f83",
        "negative": "#d83a45",
        "outer_fill": "rgba(0, 143, 131, 0.14)",
        "inner_fill": "rgba(0, 143, 131, 0.26)",
        "sample": "#9aa7b4",
    },
}


def theme_palette(theme: str) -> Dict[str, str]:
    try:
        return _THEMES[theme.casefold()].copy()
    except (AttributeError, KeyError) as exc:
        raise ValueError(f"Unknown dashboard theme: {theme}") from exc


def build_theme_css(theme: str) -> str:
    colors = theme_palette(theme)
    return f"""
    <style>
    :root {{
        color-scheme: {"dark" if theme.casefold() == "dark" else "light"};
    }}
    [data-testid="stAppViewContainer"] {{
        background: {colors["background"]};
        color: {colors["text"]};
    }}
    [data-testid="stHeader"] {{
        background: {colors["background"]};
    }}
    [data-testid="stSidebar"] {{
        background: {colors["surface"]};
        border-right: 1px solid {colors["border"]};
    }}
    .st-key-stream-card {{
        background: {colors["surface"]};
        border: 1px solid {colors["border"]};
        border-radius: 12px;
        color: {colors["text"]};
        padding: 1rem;
    }}
    [data-testid="stMetric"] {{
        background: {colors["surface"]};
        border: 1px solid {colors["border"]};
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }}
    [data-testid="stMetricLabel"] {{
        color: {colors["muted"]};
        font-size: 0.76rem;
        letter-spacing: 0.045em;
        text-transform: uppercase;
    }}
    [data-testid="stMetricValue"] {{
        color: {colors["text"]};
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.025em;
    }}
    h1, h2, h3 {{
        letter-spacing: -0.025em;
    }}
    .status-badge {{
        border: 1px solid {colors["border"]};
        border-radius: 999px;
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.055em;
        padding: 0.22rem 0.55rem;
    }}
    .status-badge--live {{
        background: rgba(38, 166, 154, 0.16);
        border-color: {colors["positive"]};
        color: {colors["positive"]};
    }}
    .status-badge--latest {{
        background: rgba(91, 156, 246, 0.14);
        border-color: {colors["secondary"]};
        color: {colors["secondary"]};
    }}
    .status-badge--paused {{
        background: rgba(239, 83, 80, 0.13);
        border-color: {colors["negative"]};
        color: {colors["negative"]};
    }}
    .status-badge--tick {{
        background: rgba(38, 166, 154, 0.16);
        border-color: {colors["positive"]};
        color: {colors["positive"]};
    }}
    </style>
    """


def _base_figure(theme: str) -> go.Figure:
    colors = theme_palette(theme)
    figure = go.Figure()
    figure.update_layout(
        template=colors["template"],
        paper_bgcolor=colors["background"],
        plot_bgcolor=colors["surface"],
        font={"color": colors["text"], "family": "Arial, sans-serif"},
        margin={"l": 12, "r": 18, "t": 58, "b": 12},
        legend={
            "bgcolor": colors["surface"],
            "bordercolor": colors["border"],
            "borderwidth": 1,
        },
    )
    figure.update_xaxes(showgrid=True, gridcolor=colors["grid"])
    figure.update_yaxes(showgrid=True, gridcolor=colors["grid"])
    return figure


def _range_buttons():
    return [
        {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
        {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
        {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
        {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
        {"label": "All", "step": "all"},
    ]


def build_price_figure(
    daily_df: pd.DataFrame,
    lookback_days: int,
    theme: str,
) -> go.Figure:
    if daily_df.empty:
        raise ValueError("Cannot chart an empty auction price series.")

    history = daily_df.tail(max(1, int(lookback_days)))
    dates = pd.to_datetime(history["Date"])
    prices = pd.to_numeric(history["Price"], errors="raise")
    colors = theme_palette(theme)
    figure = _base_figure(theme)
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=prices,
            mode="lines",
            name="Daily VWAP",
            line={"color": colors["accent"], "width": 2.4},
            hovertemplate=(
                "Date: %{x|%Y-%m-%d}<br>"
                "VWAP: ₹%{y:,.2f}/kg<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"Daily Auction VWAP · Last {len(history)} Sessions",
        height=390,
        hovermode="x unified",
        dragmode="zoom",
        uirevision=f"price-{theme}-{lookback_days}",
    )
    figure.update_xaxes(
        type="date",
        rangeselector={"buttons": _range_buttons()},
        rangeslider={
            "visible": True,
            "thickness": 0.08,
            "bgcolor": colors["surface"],
            "bordercolor": colors["border"],
        },
    )
    figure.update_yaxes(title_text="Average Price (₹/kg)", tickformat=",.2f")
    return figure


def build_forecast_figure(
    daily_df: pd.DataFrame,
    forecast: dict,
    lookback_days: int,
    theme: str,
    sample_path_limit: int = 20,
    animate: bool = False,
    animation_duration: int = 180,
    visible_steps: Optional[int] = None,
    revision_key: Optional[str] = None,
) -> go.Figure:
    trajectory = forecast["trajectory"]
    if trajectory.empty:
        raise ValueError("Cannot chart an empty forecast trajectory.")

    total_steps = len(trajectory)
    if visible_steps is None:
        visible_steps = total_steps
    elif not 0 <= visible_steps <= total_steps:
        raise ValueError("visible_steps must be within the forecast horizon.")

    origin_date = pd.to_datetime(forecast["origin_date"])
    dates = [origin_date] + list(
        pd.to_datetime(trajectory["Est_Auction_Date"])
    )
    visible_dates = dates[: visible_steps + 1]
    origin_price = float(forecast["origin_price"])
    colors = theme_palette(theme)
    figure = _base_figure(theme)

    history = daily_df.tail(max(1, int(lookback_days)))
    figure.add_trace(
        go.Scatter(
            x=pd.to_datetime(history["Date"]),
            y=pd.to_numeric(history["Price"], errors="raise"),
            mode="lines",
            name="Historical VWAP",
            line={"color": colors["secondary"], "width": 1.8},
            connectgaps=False,
            hovertemplate=(
                "Date: %{x|%Y-%m-%d}<br>"
                "VWAP: ₹%{y:,.2f}/kg<extra></extra>"
            ),
        )
    )

    sample_paths = np.asarray(forecast.get("sample_paths", []), dtype=float)
    sample_trace_indices = []
    animated_sample_paths = []
    if sample_paths.ndim == 2:
        for index, path in enumerate(sample_paths[: max(0, sample_path_limit)]):
            if len(path) != len(dates):
                continue
            figure.add_trace(
                go.Scatter(
                    y=path[: visible_steps + 1],
                    x=visible_dates,
                    mode="lines",
                    name=f"Sample path {index + 1}",
                    legendgroup="sample-paths",
                    showlegend=False,
                    opacity=0.34,
                    line={"color": colors["sample"], "width": 0.8},
                    hovertemplate=(
                        "Date: %{x|%Y-%m-%d}<br>"
                        f"Sample {index + 1}: ₹%{{y:,.2f}}/kg<extra></extra>"
                    ),
                )
            )
            sample_trace_indices.append(len(figure.data) - 1)
            animated_sample_paths.append(path)

    quantiles = (
        ("P90", "P90_Bullish", colors["positive"]),
        ("P10", "P10_Bearish", colors["negative"]),
        ("P75", "P75_Upper", colors["positive"]),
        ("P25", "P25_Lower", colors["negative"]),
        ("P50", "P50_Median", colors["accent"]),
    )
    quantile_trace_indices = []
    animated_quantiles = []
    for label, column, color in quantiles:
        values = [origin_price] + pd.to_numeric(
            trajectory[column], errors="raise"
        ).tolist()
        fill = None
        fillcolor = None
        if label == "P10":
            fill = "tonexty"
            fillcolor = colors["outer_fill"]
        elif label == "P25":
            fill = "tonexty"
            fillcolor = colors["inner_fill"]
        figure.add_trace(
            go.Scatter(
                x=visible_dates,
                y=values[: visible_steps + 1],
                mode="lines+markers" if label == "P50" else "lines",
                name=label,
                line={
                    "color": color,
                    "width": 2.6 if label == "P50" else 1.4,
                },
                marker={"size": 5} if label == "P50" else None,
                fill=fill,
                fillcolor=fillcolor,
                hovertemplate=(
                    "Date: %{x|%Y-%m-%d}<br>"
                    f"{label}: ₹%{{y:,.2f}}/kg<extra></extra>"
                ),
            )
        )
        quantile_trace_indices.append(len(figure.data) - 1)
        animated_quantiles.append(values)

    figure.add_vline(
        x=origin_date,
        line_dash="dash",
        line_color=colors["muted"],
        annotation_text="Forecast origin",
        annotation_position="top",
    )
    figure.update_layout(
        title=(
            "Forecast Fan · VWAP and Monte Carlo Quantiles"
            if visible_steps == total_steps
            else f"Forecast Fan · t+{visible_steps}/{total_steps}"
        ),
        height=500,
        hovermode="x unified",
        dragmode="zoom",
        uirevision=f"forecast-{theme}-{lookback_days}-{revision_key}",
    )
    first_history_date = pd.to_datetime(history["Date"]).min()
    figure.update_xaxes(
        range=[
            min(first_history_date, origin_date) - pd.Timedelta(days=1),
            dates[-1] + pd.Timedelta(days=1),
        ],
    )
    visible_prices = [
        pd.to_numeric(history["Price"], errors="coerce").to_numpy(dtype=float),
        *animated_quantiles,
        *animated_sample_paths,
    ]
    all_prices = np.concatenate(visible_prices)
    all_prices = all_prices[np.isfinite(all_prices)]
    if all_prices.size:
        lower = float(all_prices.min())
        upper = float(all_prices.max())
        padding = max((upper - lower) * 0.06, abs(upper) * 0.005, 1.0)
        figure.update_yaxes(range=[lower - padding, upper + padding])
    figure.update_xaxes(
        type="date",
        rangeselector={"buttons": _range_buttons()},
        rangeslider={"visible": False},
    )
    figure.update_yaxes(title_text="Auction VWAP (₹/kg)", tickformat=",.2f")
    if animate:
        animated_trace_indices = sample_trace_indices + quantile_trace_indices
        frames = []
        for step in range(1, len(dates)):
            frame_data = [
                go.Scatter(x=dates[: step + 1], y=path[: step + 1])
                for path in animated_sample_paths
            ]
            frame_data.extend(
                go.Scatter(
                    x=dates[: step + 1],
                    y=values[: step + 1],
                )
                for values in animated_quantiles
            )
            frames.append(
                go.Frame(
                    name=f"t+{step}",
                    data=frame_data,
                    traces=animated_trace_indices,
                )
            )
        figure.frames = frames
        frame_duration = max(0, int(animation_duration))
        figure.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "left",
                    "x": 0,
                    "y": 1.14,
                    "showactive": False,
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {
                                        "duration": frame_duration,
                                        "redraw": True,
                                    },
                                    "fromcurrent": True,
                                    "transition": {
                                        "duration": frame_duration,
                                        "easing": "linear",
                                    },
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [
                                [None],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0, "redraw": False},
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                    ],
                }
            ],
            sliders=[
                {
                    "active": 0,
                    "currentvalue": {"prefix": "Forecast step: "},
                    "steps": [
                        {
                            "label": f"t+{step}",
                            "method": "animate",
                            "args": [
                                [f"t+{step}"],
                                {
                                    "mode": "immediate",
                                    "frame": {
                                        "duration": frame_duration,
                                        "redraw": True,
                                    },
                                    "transition": {
                                        "duration": frame_duration,
                                        "easing": "linear",
                                    },
                                },
                            ],
                        }
                        for step in range(1, len(dates))
                    ],
                }
            ],
        )
    return figure


def build_terminal_distribution_figure(
    forecast: dict,
    theme: str,
    revision_key: Optional[str] = None,
) -> go.Figure:
    terminal_prices = np.asarray(
        forecast.get("terminal_prices", []), dtype=float
    )
    if terminal_prices.ndim != 1 or terminal_prices.size == 0:
        sample_paths = np.asarray(forecast.get("sample_paths", []), dtype=float)
        if sample_paths.ndim != 2 or sample_paths.shape[0] == 0:
            raise ValueError(
                "Terminal distribution requires Monte Carlo sample paths."
            )
        terminal_prices = sample_paths[:, -1]
    if terminal_prices.ndim != 1 or terminal_prices.size == 0:
        raise ValueError("Terminal distribution requires Monte Carlo sample paths.")
    terminal_prices = terminal_prices[np.isfinite(terminal_prices)]
    if terminal_prices.size == 0:
        raise ValueError("Terminal distribution requires finite sample paths.")
    histogram_counts, _ = np.histogram(terminal_prices, bins=30)
    max_count = max(1, int(histogram_counts.max()))
    colors = theme_palette(theme)
    figure = _base_figure(theme)
    figure.add_trace(
        go.Histogram(
            x=terminal_prices,
            nbinsx=30,
            name="Terminal sample paths",
            marker_color=colors["secondary"],
            opacity=0.68,
            hovertemplate=(
                "Terminal VWAP: ₹%{x:,.2f}/kg<br>"
                "Paths: %{y}<extra></extra>"
            ),
        )
    )

    for label, key, color in (
        ("P10", "terminal_p10", colors["negative"]),
        ("P50", "terminal_p50", colors["accent"]),
        ("P90", "terminal_p90", colors["positive"]),
    ):
        figure.add_trace(
            go.Scatter(
                x=[forecast[key], forecast[key]],
                y=[0, max_count],
                mode="lines",
                name=f"{label} · ₹{forecast[key]:,.2f}",
                line={"color": color, "width": 2, "dash": "dash"},
                hovertemplate=(
                    f"{label}: ₹%{{x:,.2f}}/kg<extra></extra>"
                ),
            )
        )

    figure.update_layout(
        title="Terminal Price Distribution",
        height=360,
        barmode="overlay",
        hovermode="closest",
        dragmode="zoom",
        uirevision=f"distribution-{theme}-{revision_key}",
    )
    lower = float(terminal_prices.min())
    upper = float(terminal_prices.max())
    padding = max((upper - lower) * 0.06, abs(upper) * 0.005, 1.0)
    figure.update_xaxes(
        title_text="Terminal VWAP (₹/kg)",
        tickformat=",.2f",
        range=[lower - padding, upper + padding],
    )
    figure.update_yaxes(title_text="Monte Carlo paths", rangemode="tozero")
    return figure
