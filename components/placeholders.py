"""Empty, loading, error, GIS placeholder, table, and methodology components."""

from html import escape
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from config import SEVERITY_COLORS


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly without extra whitespace."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def render_empty_state(
    title: str,
    message: str,
    integration_hint: Optional[str] = None,
    min_height_px: int = 180,
) -> None:
    """Render a clean bordered empty or pending-integration placeholder."""
    hint_html = (
        f'<div class="ca-empty-hint">{escape(integration_hint)}</div>'
        if integration_hint
        else ""
    )
    st.html(
        _compact_html(
            f"""
            <div class="ca-empty-box" style="min-height: {min_height_px}px;">
                <div class="ca-empty-title">{escape(title)}</div>
                <div class="ca-empty-text">{escape(message)}</div>
                {hint_html}
            </div>
            """
        )
    )


def render_simple_empty_state(
    message: str,
    action_label: Optional[str] = None,
    action_key: Optional[str] = None,
) -> bool:
    """Render a minimal one-line empty state with an optional recovery button.

    Returns True if the optional recovery button is clicked.
    """
    st.html(_compact_html(f'<div class="ca-simple-empty">{escape(str(message))}</div>'))
    if action_label:
        return st.button(
            action_label,
            key=action_key or f"empty_action_{abs(hash(message)) % 100000}",
            type="secondary",
        )
    return False


def render_gis_placeholder(
    title: str = "Geographical Boundary Integration Pending",
    message: str = (
        "Ward-level GeoJSON boundaries and spatial joins are not yet connected. "
        "Geographical layers will render here once verified ward polygons are integrated."
    ),
    integration_hint: str = "Pending: data/geojson/bbmp_wards.geojson -> views/gis_map.py",
    min_height_px: int = 280,
) -> None:
    """Render a dedicated GIS placeholder without fabricating map geometry."""
    render_empty_state(
        title=title,
        message=message,
        integration_hint=integration_hint,
        min_height_px=min_height_px,
    )


def render_loading_state(label: str = "Loading analytical view...") -> Any:
    """Return a clean Streamlit spinner context for future backend operations."""
    return st.spinner(label)


def render_error_state(title: str, detail: Optional[str] = None) -> None:
    """Render a structured non-crashing error notice."""
    msg = f"**{title}**"
    if detail:
        msg = f"{msg} — {detail}"
    st.error(msg)


def render_data_table(
    df: Optional[pd.DataFrame],
    empty_title: str = "No records available",
    empty_message: str = "Table rows will populate when analytical outputs are connected.",
    column_config: Optional[Dict[str, Any]] = None,
    height: Optional[int] = None,
) -> None:
    """Safely render a Pandas DataFrame or a clean empty state."""
    if df is None or df.empty:
        render_empty_state(empty_title, empty_message, min_height_px=150)
        return

    kwargs: Dict[str, Any] = {
        "width": "stretch",
        "hide_index": True,
    }
    if column_config is not None:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = height

    st.dataframe(df, **kwargs)


def render_risk_legend(include_unmapped: bool = True) -> None:
    """Render a compact horizontal risk severity legend."""
    items = [
        ("Critical Risk", SEVERITY_COLORS["critical"]),
        ("Moderate Risk", SEVERITY_COLORS["moderate"]),
        ("Low Risk", SEVERITY_COLORS["low"]),
    ]
    if include_unmapped:
        items.append(("Pending / Unmapped", "#94A3B8"))

    spans = "".join(
        f'<span class="ca-legend-item">'
        f'<span class="ca-sev-dot" style="background-color: {color}; margin-right: 0;"></span>'
        f"{escape(label)}</span>"
        for label, color in items
    )
    st.html(f'<div class="ca-legend">{spans}</div>')


def render_methodology_section(
    title: str,
    methodology_points: List[str],
    limitations: List[str],
) -> None:
    """Render a collapsible methodology and limitations section."""
    with st.expander(title, expanded=False):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("**Methodology Scope**")
            for point in methodology_points:
                st.markdown(f"- {point}")
        with col2:
            st.markdown("**Limitations & Data Disclaimers**")
            for item in limitations:
                st.markdown(f"- {item}")
