"""Module 02: Resolution Quality & Remarks Auditor page view."""

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from components.cards import render_findings_list, render_kpi_row, render_panel_header
from components.charts import (
    build_bar_chart,
    build_horizontal_bar_chart,
    render_chart_or_empty,
)
from components.demo_data import (
    DEMO_CATEGORIES,
    DEMO_WARDS,
    get_resolution_audit_demo_data,
)
from components.layout import render_page_header
from components.placeholders import render_data_table, render_methodology_section
from config import PAGE_MAP, THEME
from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results


def _compute_live_audit(
    df: pd.DataFrame,
    ward: str,
    category: str,
    min_len: int,
    min_hours: float,
) -> Dict[str, Any]:
    """Run src/resolution_auditor.py on filtered data without unnecessary full copies."""
    filtered = df
    if ward != "All Wards" and config.COL_WARD in filtered.columns:
        filtered = filtered[filtered[config.COL_WARD] == ward]
    if category != "All Categories" and config.COL_CATEGORY in filtered.columns:
        filtered = filtered[filtered[config.COL_CATEGORY] == category]

    audited_df = audit_resolution_remarks(
        filtered, min_remark_length=min_len, min_resolution_hours=min_hours
    )
    summary = summarize_audit_results(audited_df)
    generic_count = int(audited_df["flag_generic_remark"].sum()) if "flag_generic_remark" in audited_df.columns else 0

    kpis = [
        {
            "label": "Records Reviewed",
            "value": f"{int(summary['total_records']):,}",
            "caption": "Grievances evaluated for remark & closure signals",
            "badge": "Live Engine",
        },
        {
            "label": "Flagged Closures",
            "value": f"{int(summary['flagged_records']):,}",
            "caption": f"{summary['flag_rate_pct']:.1f}% marked Flagged for Review",
            "badge": "Live Engine",
            "severity": "critical" if summary["flag_rate_pct"] >= 20 else "moderate",
        },
        {
            "label": "Repeated Generic Remarks",
            "value": f"{generic_count:,}",
            "caption": "Boilerplate closure notes matching generic phrases",
            "badge": "Live Engine",
        },
        {
            "label": "Citizen Feedback Coverage",
            "value": (
                "N/A"
                if config.COL_RATING not in audited_df.columns
                else f"{audited_df[config.COL_RATING].notna().mean() * 100:.1f}%"
            ),
            "caption": "Missing ratings are tracked separately, not as negative",
            "badge": "Live Engine",
        },
    ]

    status_df = pd.DataFrame(columns=["Status", "Count"])
    if config.COL_STATUS in audited_df.columns and not audited_df.empty:
        status_df = (
            audited_df[config.COL_STATUS]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Count")
        )

    rating_df = pd.DataFrame(
        {
            "Rating Bucket": ["Missing / Unrated"],
            "Count": [len(audited_df)],
        }
    )

    remarks_df = pd.DataFrame(columns=["Remark Template (Sample)", "Occurrences"])
    if config.COL_REMARKS in audited_df.columns and not audited_df.empty:
        remarks_df = (
            audited_df[config.COL_REMARKS]
            .fillna("(Empty)")
            .astype(str)
            .value_counts()
            .head(8)
            .rename_axis("Remark Template (Sample)")
            .reset_index(name="Occurrences")
        )

    ward_risk_df = pd.DataFrame(columns=["Ward", "Flagged Share (%)"])
    if config.COL_WARD in audited_df.columns and not audited_df.empty:
        ward_risk_df = (
            audited_df.groupby(config.COL_WARD)["audit_flag"]
            .mean()
            .mul(100.0)
            .round(1)
            .sort_values(ascending=False)
            .head(10)
            .rename_axis("Ward")
            .reset_index(name="Flagged Share (%)")
        )

    # Slice before building display reason strings to avoid iterating over 1M+ rows.
    flagged = (
        audited_df[audited_df["audit_flag"]].head(50).copy()
        if "audit_flag" in audited_df.columns
        else audited_df.iloc[0:0]
    )
    if not flagged.empty:
        reasons = []
        for _, row in flagged.iterrows():
            r = []
            if row.get("flag_empty_or_short_remark"):
                r.append("Short/empty remark")
            if row.get("flag_generic_remark"):
                r.append("Generic boilerplate remark")
            if row.get("flag_instant_closure"):
                r.append("Rapid closure turnaround")
            reasons.append(", ".join(r) if r else "Flagged for Review")
        flagged["Review Reason"] = reasons

    findings = [
        {
            "title": f"{int(summary['flagged_records']):,} Closures Flagged for Administrative Review",
            "severity": "moderate" if summary["flagged_records"] > 0 else "low",
            "explanation": (
                f"Audited {int(summary['total_records']):,} records with minimum remark length "
                f"{min_len} chars and rapid closure threshold {min_hours:.1f}h."
            ),
            "evidence": f"Flag rate: {summary['flag_rate_pct']:.2f}% (neutral review criteria)",
        }
    ]

    return {
        "kpis": kpis,
        "status_df": status_df,
        "rating_df": rating_df,
        "remarks_df": remarks_df,
        "ward_risk_df": ward_risk_df,
        "table_df": flagged.head(50),
        "findings": findings,
    }


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Resolution Quality & Remarks Auditor page."""
    spec = PAGE_MAP["resolution_audit"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = "Synthetic Demo Mode" if is_demo else ("Real Historical Data" if is_live else "Awaiting Data")

    render_page_header(
        spec.title,
        spec.subtitle,
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    wards = (
        ["All Wards"] + sorted(df[config.COL_WARD].dropna().astype(str).unique().tolist())
        if is_live and config.COL_WARD in df.columns
        else DEMO_WARDS
    )
    categories = (
        ["All Categories"] + sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())
        if is_live and config.COL_CATEGORY in df.columns
        else DEMO_CATEGORIES
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.0, 1.0], gap="medium")
        with c1:
            ward = st.selectbox("Ward", wards, key="ra_ward")
        with c2:
            category = st.selectbox("Category", categories, key="ra_category")
        with c3:
            min_len = st.slider("Min Remark Length (chars)", 3, 30, 8, key="ra_min_len")
        with c4:
            min_hours = st.slider(
                "Rapid Closure Threshold (hrs)", 0.1, 6.0, 0.5, step=0.1, key="ra_min_hrs"
            )

    data = (
        _compute_live_audit(df, ward, category, min_len, min_hours)
        if is_live
        else get_resolution_audit_demo_data()
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            render_panel_header(
                "Grievance Status Distribution",
                "Closure and lifecycle status counts.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            status_fig = build_bar_chart(
                data.get("status_df"),
                x_col="Status",
                y_col="Count",
                default_color=THEME["accent_muted"],
                height=265,
                y_title="Records",
            )
            render_chart_or_empty(status_fig, empty_title="Status distribution unavailable")

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Citizen Rating Distribution",
                "Missing / Unrated feedback is preserved separately from numeric ratings.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            rating_fig = build_bar_chart(
                data.get("rating_df"),
                x_col="Rating Bucket",
                y_col="Count",
                color_col="Rating Bucket",
                color_map={
                    "5": THEME["risk_low"],
                    "4": THEME["accent_muted"],
                    "3": THEME["text_secondary"],
                    "2": THEME["risk_moderate"],
                    "1": THEME["risk_critical"],
                    "Missing / Unrated": "#475569",
                },
                height=265,
                y_title="Records",
            )
            render_chart_or_empty(rating_fig, empty_title="Rating distribution unavailable")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    sup_left, sup_right = st.columns(2, gap="medium")
    with sup_left:
        with st.container(border=True):
            render_panel_header(
                "Repeated Remarks Frequency",
                "Most frequent staff closure remarks.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            remarks_fig = build_horizontal_bar_chart(
                data.get("remarks_df"),
                label_col="Remark Template (Sample)",
                value_col="Occurrences",
                bar_color=THEME["accent_muted"],
                height=250,
                x_title="Occurrences",
            )
            render_chart_or_empty(remarks_fig, empty_title="Repeated remarks unavailable")

    with sup_right:
        with st.container(border=True):
            render_panel_header(
                "Ward-Level Audit Review Rate",
                "Share of closures marked Flagged for Review by ward.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            ward_fig = build_horizontal_bar_chart(
                data.get("ward_risk_df"),
                label_col="Ward",
                value_col="Flagged Share (%)",
                bar_color=THEME["risk_moderate"],
                height=250,
                x_title="Flagged Share (%)",
            )
            render_chart_or_empty(ward_fig, empty_title="Ward review ranking unavailable")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Review-Worthy Complaints",
            "Records marked 'Flagged for Review' for administrative verification.",
            tag="Live Output" if is_live else "Pending Data",
        )
        render_data_table(
            data.get("table_df"),
            empty_title="No flagged closure records loaded",
            empty_message="Load a dataset in data/ or adjust thresholds to inspect flagged closures.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Intelligence Findings",
            "Administrative review observations and quality signals.",
        )
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Audit logic in `src/resolution_auditor.py` evaluates short/empty remarks, generic boilerplate phrases, and turnaround speed.",
            "All UI labels use neutral review terminology ('Flagged for Review') rather than accusatory assertions.",
        ],
        limitations=[
            "Missing or unrated citizen feedback is treated strictly as missing data and is NEVER counted as a negative rating.",
            "A record flagged for review indicates a pattern worth administrative inspection, not proven misconduct.",
        ],
    )
