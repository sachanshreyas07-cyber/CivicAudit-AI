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
            <span class="ca-explain-dot" style="background-color: #2563EB;"></span>
            <div>
                <span class="ca-explain-label" style="color: #2563EB;">Key Insight</span>
                <span>{insight_text}</span>
            </div>
        </div>
        <div class="ca-explain-row">
            <span class="ca-explain-dot" style="background-color: #059669;"></span>
            <div>
                <span class="ca-explain-label" style="color: #059669;">How This Helps</span>
                <span>{helps_text}</span>
            </div>
        </div>
        <div class="ca-explain-row">
            <span class="ca-explain-dot" style="background-color: #D97706;"></span>
            <div>
                <span class="ca-explain-label" style="color: #D97706;">Recommended Action</span>
                <span>{action_text}</span>
            </div>
        </div>
    </div>
    """
    st.html(_compact_html(html))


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
