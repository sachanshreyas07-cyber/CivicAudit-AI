"""Reusable card components: KPI cards, panel headers, finding cards, and module previews."""

from html import escape
from typing import Any, Dict, List, Optional

import streamlit as st

from components.icons import get_icon_svg
from config import SEVERITY_COLORS, THEME


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly without extra whitespace."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def render_kpi_row(metrics: List[Dict[str, Any]]) -> None:
    """Render horizontally arranged KPI cards with large tabular numerical typography."""
    if not metrics:
        return

    cols = st.columns(len(metrics), gap="small")
    for idx, metric in enumerate(metrics):
        label = escape(str(metric.get("label", "Metric")))
        value = escape(str(metric.get("value", "—")))
        caption = escape(str(metric.get("caption", "")))
        badge = metric.get("badge")
        severity = str(metric.get("severity", "neutral")).lower()

        dot_html = ""
        if severity in {"critical", "high", "moderate", "medium", "low", "info"}:
            dot_color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["neutral"])
            dot_html = f'<span class="ca-sev-dot" style="background-color: {dot_color};"></span>'

        badge_html = (
            f'<span class="ca-kpi-badge">{escape(str(badge))}</span>' if badge else ""
        )
        caption_html = f'<div class="ca-kpi-caption">{caption}</div>' if caption else ""

        with cols[idx]:
            st.html(
                _compact_html(
                    f"""
                    <div class="ca-kpi-card">
                        <div class="ca-kpi-top">
                            <span class="ca-kpi-label">{dot_html}{label}</span>
                            {badge_html}
                        </div>
                        <div class="ca-kpi-value">{value}</div>
                        {caption_html}
                    </div>
                    """
                )
            )


def render_panel_header(
    title: str,
    subtitle: Optional[str] = None,
    tag: Optional[str] = None,
    icon_key: Optional[str] = None,
) -> None:
    """Render a consistent header inside a chart or content container."""
    icon_html = (
        get_icon_svg(icon_key, color=THEME["accent"], size=15) if icon_key else ""
    )
    subtitle_html = (
        f'<p class="ca-panel-subtitle">{escape(subtitle)}</p>' if subtitle else ""
    )
    tag_html = f'<span class="ca-panel-tag">{escape(tag)}</span>' if tag else ""
    st.html(
        _compact_html(
            f"""
            <div class="ca-panel-header">
                <div>
                    <div class="ca-panel-title-wrap">
                        {icon_html}
                        <h3 class="ca-panel-title">{escape(title)}</h3>
                    </div>
                    {subtitle_html}
                </div>
                {tag_html}
            </div>
            """
        )
    )


def render_finding_card(
    title: str,
    severity: str,
    explanation: str,
    evidence: Optional[str] = None,
) -> None:
    """Render a single intelligence finding item with severity indicator."""
    sev_key = severity.lower()
    sev_color = SEVERITY_COLORS.get(sev_key, SEVERITY_COLORS["neutral"])
    sev_label = escape(severity.title())
    evidence_html = (
        f'<div class="ca-finding-evidence">{escape(evidence)}</div>'
        if evidence
        else ""
    )

    st.html(
        _compact_html(
            f"""
            <div class="ca-finding-item" style="border-left-color: {sev_color};">
                <div class="ca-finding-top">
                    <span class="ca-finding-title">{escape(title)}</span>
                    <span class="ca-finding-sev" style="color: {sev_color}; border-color: {sev_color}55;">
                        <span class="ca-sev-dot" style="background-color: {sev_color};"></span>{sev_label}
                    </span>
                </div>
                <div class="ca-finding-desc">{escape(explanation)}</div>
                {evidence_html}
            </div>
            """
        )
    )


def render_findings_list(
    findings: Optional[List[Dict[str, Any]]],
    empty_title: str = "No intelligence findings loaded",
    empty_message: str = "Analytical findings will appear here once backend modules process the grievance dataset.",
) -> None:
    """Render a list of finding dicts or an empty state if none are present."""
    if not findings:
        from components.placeholders import render_empty_state

        render_empty_state(empty_title, empty_message)
        return

    for item in findings:
        render_finding_card(
            title=str(item.get("title", "Placeholder Finding")),
            severity=str(item.get("severity", "info")),
            explanation=str(item.get("explanation", "")),
            evidence=item.get("evidence"),
        )


def render_minimal_kpi(
    label: str,
    value: Any,
    caption: Optional[str] = None,
    severity: Optional[str] = None,
) -> None:
    """Render a minimal KPI card with no decorative icons by default."""
    dot_html = ""
    if severity and severity.lower() in {"critical", "high", "moderate", "medium", "low", "info"}:
        dot_color = SEVERITY_COLORS.get(severity.lower(), SEVERITY_COLORS["neutral"])
        dot_html = f'<span class="ca-sev-dot" style="background-color: {dot_color}; margin-right: 0;"></span>'

    caption_html = (
        f'<div class="ca-min-kpi-caption">{escape(str(caption))}</div>' if caption else ""
    )
    st.html(
        _compact_html(
            f"""
            <div class="ca-min-kpi">
                <div>
                    <div class="ca-min-kpi-label">{dot_html}{escape(str(label))}</div>
                    <div class="ca-min-kpi-value">{escape(str(value))}</div>
                </div>
                {caption_html}
            </div>
            """
        )
    )


def render_minimal_kpi_row(metrics: List[Dict[str, Any]]) -> None:
    """Render a row of minimal KPI cards from a list of dicts."""
    if not metrics:
        return
    cols = st.columns(len(metrics), gap="small")
    for idx, metric in enumerate(metrics):
        with cols[idx]:
            render_minimal_kpi(
                label=metric.get("label", "Metric"),
                value=metric.get("value", "—"),
                caption=metric.get("caption"),
                severity=metric.get("severity"),
            )


def render_recommended_action(
    action: str,
    evidence: Optional[str] = None,
    label: str = "RECOMMENDED ACTION",
    button_label: Optional[str] = None,
    button_key: Optional[str] = None,
    severity: str = "info",
) -> bool:
    """Render a compact recommended-action block with subtle accent border.

    severity:
        - "info" (default): blue accent for routine guidance.
        - "caution" / "warning" / "moderate": amber accent for caution.
        - "neutral": muted grey for unavailable/demo states.

    Returns True when the optional action button is clicked.
    """
    sev_key = str(severity or "info").strip().lower()
    if sev_key in ("caution", "warning", "moderate"):
        box_cls = "ca-action-box ca-action-box--caution"
        label_cls = "ca-action-label ca-action-label--caution"
    elif sev_key == "neutral":
        box_cls = "ca-action-box ca-action-box--neutral"
        label_cls = "ca-action-label ca-action-label--neutral"
    else:
        box_cls = "ca-action-box"
        label_cls = "ca-action-label"

    evidence_html = (
        f'<div class="ca-action-evidence">{escape(str(evidence))}</div>'
        if evidence
        else ""
    )
    st.html(
        _compact_html(
            f"""
            <div class="{box_cls}">
                <div class="{label_cls}">{escape(str(label))}</div>
                <div class="ca-action-text">{escape(str(action))}</div>
                {evidence_html}
            </div>
            """
        )
    )
    if button_label:
        return st.button(
            button_label,
            key=button_key or f"action_btn_{abs(hash(action)) % 100000}",
            type="secondary",
        )
    return False
