"""Reusable Plotly chart builders with consistent dark analytical styling."""

from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from components.placeholders import render_empty_state
from config import THEME

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - surfaced cleanly if plotly is missing
    go = None  # type: ignore[assignment]


_GRID_COLOR = "#1B2533"
_AXIS_LINE_COLOR = "#243040"
_FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _has_columns(df: Optional[pd.DataFrame], required: List[str]) -> bool:
    """Return True if DataFrame is non-empty and contains all required columns."""
    if df is None or df.empty:
        return False
    return all(col in df.columns for col in required)


def apply_civic_theme(
    fig: "go.Figure",
    height: int = 300,
    x_title: Optional[str] = None,
    y_title: Optional[str] = None,
    show_legend: bool = False,
) -> "go.Figure":
    """Apply standardized Palantir/Linear-inspired styling to a Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=12, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 32, 0.55)",
        font=dict(family=_FONT_FAMILY, size=11, color=THEME["text_secondary"]),
        hovermode="x unified",
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=THEME["text_secondary"]),
        ),
        hoverlabel=dict(
            bgcolor=THEME["bg_secondary"],
            bordercolor=THEME["border"],
            font=dict(family=_FONT_FAMILY, size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        title=dict(text=x_title or "", font=dict(size=11, color=THEME["text_muted"])),
        showgrid=False,
        zeroline=False,
        linecolor=_AXIS_LINE_COLOR,
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        title=dict(text=y_title or "", font=dict(size=11, color=THEME["text_muted"])),
        showgrid=True,
        gridcolor=_GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        linecolor=_AXIS_LINE_COLOR,
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    return fig


def render_chart_or_empty(
    fig: Optional["go.Figure"],
    empty_title: str = "Visualization awaiting analytical output",
    empty_message: str = "Connect aggregated backend data to render this chart.",
    integration_hint: Optional[str] = None,
    height_px: int = 240,
) -> None:
    """Render a Plotly figure cleanly or show an empty-state placeholder."""
    if go is None:
        render_empty_state(
            "Plotly dependency missing",
            "Install `plotly` from requirements.txt to render interactive visualizations.",
            integration_hint="pip install plotly",
            min_height_px=height_px,
        )
        return

    if fig is None:
        render_empty_state(
            empty_title,
            empty_message,
            integration_hint=integration_hint,
            min_height_px=height_px,
        )
        return

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False, "responsive": True},
    )


def build_line_chart(
    df: Optional[pd.DataFrame],
    x_col: str,
    y_col: str,
    series_name: str = "Value",
    line_color: str = THEME["accent"],
    height: int = 290,
    x_title: Optional[str] = None,
    y_title: Optional[str] = None,
    fill_area: bool = True,
) -> Optional["go.Figure"]:
    """Build a minimal dark time-series line chart with subtle area shading."""
    if go is None or not _has_columns(df, [x_col, y_col]):
        return None

    clean_df = df.dropna(subset=[x_col, y_col])
    if clean_df.empty:
        return None

    fill_color = "rgba(56, 189, 248, 0.08)" if line_color == THEME["accent"] else "rgba(148, 163, 184, 0.08)"

    fig = go.Figure(
        data=[
            go.Scatter(
                x=clean_df[x_col],
                y=clean_df[y_col],
                name=series_name,
                mode="lines+markers",
                line=dict(color=line_color, width=2),
                marker=dict(size=4.5, color=line_color, line=dict(width=1, color=THEME["bg_card"])),
                fill="tozeroy" if fill_area else None,
                fillcolor=fill_color if fill_area else None,
                hovertemplate="%{x}<br><b>%{y:,}</b><extra></extra>",
            )
        ]
    )
    return apply_civic_theme(fig, height=height, x_title=x_title, y_title=y_title)


def build_horizontal_bar_chart(
    df: Optional[pd.DataFrame],
    label_col: str,
    value_col: str,
    bar_color: str = THEME["accent_muted"],
    height: int = 290,
    x_title: Optional[str] = None,
) -> Optional["go.Figure"]:
    """Build a clean horizontal bar chart sorted ascending so highest sits at top."""
    if go is None or not _has_columns(df, [label_col, value_col]):
        return None

    clean_df = df.dropna(subset=[label_col, value_col]).sort_values(value_col, ascending=True)
    if clean_df.empty:
        return None

    fig = go.Figure(
        data=[
            go.Bar(
                x=clean_df[value_col],
                y=clean_df[label_col],
                orientation="h",
                marker=dict(color=bar_color, line=dict(width=0)),
                hovertemplate="%{y}: <b>%{x:,}</b><extra></extra>",
            )
        ]
    )
    apply_civic_theme(fig, height=height, x_title=x_title)
    fig.update_layout(hovermode="y unified")
    fig.update_xaxes(showgrid=True, gridcolor=_GRID_COLOR)
    fig.update_yaxes(showgrid=False)
    return fig


def build_bar_chart(
    df: Optional[pd.DataFrame],
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    color_map: Optional[Dict[str, str]] = None,
    default_color: str = THEME["accent_muted"],
    height: int = 280,
    x_title: Optional[str] = None,
    y_title: Optional[str] = None,
    y_hover_format: str = ",",
) -> Optional["go.Figure"]:
    """Build a vertical bar chart with optional category-to-color mapping."""
    required = [x_col, y_col] + ([color_col] if color_col else [])
    if go is None or not _has_columns(df, required):
        return None

    clean_df = df.dropna(subset=[x_col, y_col])
    if clean_df.empty:
        return None

    if color_col and color_map:
        colors = [color_map.get(str(v), default_color) for v in clean_df[color_col]]
    else:
        colors = default_color

    fig = go.Figure(
        data=[
            go.Bar(
                x=clean_df[x_col],
                y=clean_df[y_col],
                marker=dict(color=colors, line=dict(width=0)),
                hovertemplate=f"%{{x}}: <b>%{{y:{y_hover_format}}}</b><extra></extra>",
            )
        ]
    )
    return apply_civic_theme(fig, height=height, x_title=x_title, y_title=y_title)


def build_heatmap(
    matrix_df: Optional[pd.DataFrame],
    height: int = 300,
    zmin: Optional[float] = None,
    zmax: Optional[float] = None,
    diverging: bool = False,
) -> Optional["go.Figure"]:
    """Build a minimal heatmap from a 2D DataFrame (index=rows, columns=cols)."""
    if go is None or matrix_df is None or matrix_df.empty:
        return None

    colorscale = (
        [
            [0.0, "#1E3A5F"],
            [0.5, "#151D27"],
            [1.0, THEME["accent"]],
        ]
        if diverging
        else [
            [0.0, "#151D27"],
            [0.5, "#1E4E79"],
            [1.0, THEME["accent"]],
        ]
    )

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=matrix_df.values,
                x=[str(c) for c in matrix_df.columns],
                y=[str(i) for i in matrix_df.index],
                colorscale=colorscale,
                zmin=zmin,
                zmax=zmax,
                xgap=2,
                ygap=2,
                hovertemplate="%{y} | %{x}: <b>%{z:.2f}</b><extra></extra>",
                colorbar=dict(
                    thickness=9,
                    len=0.85,
                    outlinewidth=0,
                    tickfont=dict(size=10, color=THEME["text_secondary"]),
                ),
            )
        ]
    )
    apply_civic_theme(fig, height=height)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_xaxes(showgrid=False)
    return fig


def build_dual_series_chart(
    df: Optional[pd.DataFrame],
    x_col: str,
    y1_col: str,
    y2_col: str,
    name1: str,
    name2: str,
    height: int = 290,
) -> Optional["go.Figure"]:
    """Build a clean two-series comparison chart."""
    if go is None or not _has_columns(df, [x_col, y1_col, y2_col]):
        return None

    clean_df = df.dropna(subset=[x_col])
    if clean_df.empty:
        return None

    fig = go.Figure(
        data=[
            go.Scatter(
                x=clean_df[x_col],
                y=clean_df[y1_col],
                name=name1,
                mode="lines+markers",
                line=dict(color=THEME["accent"], width=2),
                marker=dict(size=4),
            ),
            go.Scatter(
                x=clean_df[x_col],
                y=clean_df[y2_col],
                name=name2,
                mode="lines+markers",
                line=dict(color=THEME["risk_moderate"], width=1.8, dash="dot"),
                marker=dict(size=4),
            ),
        ]
    )
    return apply_civic_theme(fig, height=height, show_legend=True)


def build_forecast_chart(
    df: Optional[pd.DataFrame],
    x_col: str,
    actual_col: str,
    pred_col: str,
    height: int = 290,
) -> Optional["go.Figure"]:
    """Build a historical vs. predicted trajectory chart."""
    if go is None or not _has_columns(df, [x_col, actual_col, pred_col]):
        return None

    if df.empty:
        return None

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df[x_col],
                y=df[actual_col],
                name="Historical (Illustrative)",
                mode="lines+markers",
                line=dict(color=THEME["text_secondary"], width=2),
                marker=dict(size=4),
            ),
            go.Scatter(
                x=df[x_col],
                y=df[pred_col],
                name="Predicted (Illustrative)",
                mode="lines+markers",
                line=dict(color=THEME["accent"], width=2, dash="dash"),
                marker=dict(size=4.5),
            ),
        ]
    )
    return apply_civic_theme(fig, height=height, show_legend=True)
