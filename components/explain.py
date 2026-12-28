"""Simple reusable explanation components for charts and methodology notes.

All functions in this file use basic Python and deterministic rules.
No external APIs, LLMs, or generative AI are used.
"""

from html import escape
from typing import List, Optional

import streamlit as st


def _compact_html(raw: str) -> str:
    """Remove extra spaces and newlines so Streamlit renders HTML cleanly."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


SUBCATEGORY_LABELS = {
    "street light not working": "street-light failures",
    "garbage dump": "uncollected garbage",
    "pothole": "pothole issues",
    "potholes": "pothole issues",
    "blocked drain": "blocked drains",
    "drain blockage": "blocked drains",
    "waterlogging": "waterlogging issues",
    "tree branch cutting": "tree-branch issues",
    "fallen tree": "fallen-tree incidents",
    "road damage": "road damage reports",
    "lamp outage": "streetlight outages",
}


SUBCATEGORY_LIMITATIONS = {
    "street light not working": "Reports may involve different street lights.",
    "lamp outage": "Reports may involve different street lights.",
    "garbage dump": "Reports may involve different spots in the ward.",
    "pothole": "Reports may involve different road sections.",
    "potholes": "Reports may involve different road sections.",
    "road damage": "Reports may involve different road sections.",
    "blocked drain": "Reports may involve different drain sections.",
    "drain blockage": "Reports may involve different drain sections.",
    "waterlogging": "Reports may involve different streets or low-lying spots.",
    "tree branch cutting": "Reports may involve different trees or roads.",
    "fallen tree": "Reports may involve different trees or locations.",
}


def humanize_issue_label(subcategory: str) -> str:
    """Turn a raw database subcategory label into natural phrasing with a safe fallback."""
    cleaned = str(subcategory or "").strip().lower()
    if cleaned in SUBCATEGORY_LABELS:
        return SUBCATEGORY_LABELS[cleaned]
    if not cleaned:
        return "recurring issues"
    if cleaned.endswith(("complaints", "issues", "failures", "reports", "outages")):
        return cleaned
    return f"{cleaned} complaints"


def get_issue_limitation(subcategory: str) -> str:
    """Return a short plain-English limitation specific to the issue with safe fallback."""
    cleaned = str(subcategory or "").strip().lower()
    if cleaned in SUBCATEGORY_LIMITATIONS:
        return SUBCATEGORY_LIMITATIONS[cleaned]
    return "Reports may involve different locations in the ward."


def safe_pct(part: float, total: float) -> float:
    """Return percentage safely without crashing when total is zero."""
    if total is None or total == 0:
        return 0.0
    return (float(part) / float(total)) * 100.0


def render_chart_explanation(
    insight: str,
    how_it_helps: str,
    recommended_action: str,
) -> None:
    """Render a compact explanation box directly below a chart.

    Shows three clearly labeled lines:
    - KEY INSIGHT: Calculated directly from the data shown in the chart.
    - HOW THIS HELPS: Why this chart matters for a municipal officer.
    - RECOMMENDED ACTION: Practical next step supported by the chart data.
    """
    insight_text = escape(str(insight))
    helps_text = escape(str(how_it_helps))
    action_text = escape(str(recommended_action))

    html = f"""
    <div class="ca-explain-box">
        <div class="ca-explain-row">
            <span class="ca-explain-dot" style="background-color: #38BDF8;"></span>
            <div>
                <span class="ca-explain-label" style="color: #38BDF8;">Key Insight</span>
                <span>{insight_text}</span>
            </div>
        </div>
        <div class="ca-explain-row">
            <span class="ca-explain-dot" style="background-color: #34D399;"></span>
            <div>
                <span class="ca-explain-label" style="color: #34D399;">How This Helps</span>
                <span>{helps_text}</span>
            </div>
        </div>
        <div class="ca-explain-row">
            <span class="ca-explain-dot" style="background-color: #FBBF24;"></span>
            <div>
                <span class="ca-explain-label" style="color: #FBBF24;">Recommended Action</span>
                <span>{action_text}</span>
            </div>
        </div>
    </div>
    """
    st.html(_compact_html(html))


def render_takeaway(text: str) -> None:
    """Render a compact one-line takeaway beneath a chart or panel."""
    st.html(_compact_html(f'<div class="ca-takeaway">{escape(str(text))}</div>'))


def render_insight_heading(
    headline: str,
    explanation: Optional[str] = None,
    popover_label: str = "i",
) -> None:
    """Render a short dynamic chart conclusion with an optional info popover."""
    if not explanation:
        st.html(_compact_html(f'<div class="ca-insight-heading">{escape(str(headline))}</div>'))
        return

    text_col, info_col = st.columns([11, 1], gap="small", vertical_alignment="center")
    with text_col:
        st.html(_compact_html(f'<div class="ca-insight-heading">{escape(str(headline))}</div>'))
    with info_col:
        with st.popover(popover_label, help="Why this matters"):
            st.markdown(str(explanation))


def render_data_limitation(
    text: str,
    kind: str = "assumption",
) -> None:
    """Render a compact one-line indicator for missing data, small samples, or assumptions."""
    tag_map = {
        "assumption": "ASSUMPTION",
        "small_sample": "SMALL SAMPLE",
        "missing": "MISSING DATA",
    }
    tag = tag_map.get(str(kind).strip().lower(), str(kind).upper())
    st.html(
        _compact_html(
            f"""
            <div class="ca-limitation">
                <span class="ca-limitation-tag">{escape(tag)}</span>
                <span>{escape(str(text))}</span>
            </div>
            """
        )
    )


def render_detailed_analysis(
    title: str = "Explore detailed analysis",
    expanded: bool = False,
):
    """Return a reusable collapsed expander for secondary charts and diagnostics."""
    return st.expander(title, expanded=expanded)


def render_supporting_records(
    title: str = "View supporting records",
    expanded: bool = False,
):
    """Return a reusable collapsed expander for underlying data tables."""
    return st.expander(title, expanded=expanded)


def render_how_calculated(
    points: List[str],
    limitations: Optional[List[str]] = None,
    title: str = "How is this calculated?",
) -> None:
    """Render a compact collapsed expander explaining chart calculation in plain English."""
    with st.expander(title, expanded=False):
        for point in points:
            st.markdown(f"- {point}")
        if limitations:
            st.markdown("**Important Limitations**")
            for item in limitations:
                st.markdown(f"- {item}")
