"""Module 01 (Hero): Chronic Loop & Waste Estimator page view."""

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from components.cards import render_findings_list, render_kpi_row, render_panel_header
from components.charts import (
    build_heatmap,
    build_horizontal_bar_chart,
    build_line_chart,
    render_chart_or_empty,
)
from components.demo_data import (
    DEMO_CATEGORIES,
    DEMO_SUBCATEGORIES,
    DEMO_WARDS,
    get_chronic_loop_demo_data,
)
from components.layout import render_page_header
from components.placeholders import render_data_table, render_methodology_section
from config import PAGE_MAP, THEME
from src.chronic_loop import detect_chronic_loops, estimate_loop_waste


def _compute_live_chronic(
    df: pd.DataFrame,
    ward: str,
    category: str,
    window_days: int,
    min_repeats: int,
    unit_cost: float,
) -> Dict[str, Any]:
    """Run src/chronic_loop.py on filtered grievance data without unnecessary full copies."""
    filtered = df
    if ward != "All Wards" and config.COL_WARD in filtered.columns:
        filtered = filtered[filtered[config.COL_WARD] == ward]
    if category != "All Categories" and config.COL_CATEGORY in filtered.columns:
        filtered = filtered[filtered[config.COL_CATEGORY] == category]

    loops_df = detect_chronic_loops(filtered, window_days=window_days, min_repeats=min_repeats)
    waste = estimate_loop_waste(loops_df, unit_cost_inr=unit_cost)

    chronicity_idx = (
        round(waste["avoidable_tickets"] / max(1, len(filtered)) * 100.0, 2)
        if not filtered.empty
        else 0.0
    )

    kpis = [
        {
            "label": "Persistent Complaint Clusters",
            "value": f"{int(waste['total_loops']):,}",
            "caption": f"Ward-category windows with >= {min_repeats} repeats",
            "badge": "Live Engine",
            "severity": "moderate" if waste["total_loops"] > 0 else "low",
        },
        {
            "label": "Chronicity Index",
            "value": f"{chronicity_idx:.1f}%",
            "caption": "Avoidable repeat share of filtered tickets",
            "badge": "Live Engine",
        },
        {
            "label": "Recurring Complaint Volume",
            "value": f"{int(waste['avoidable_tickets']):,}",
            "caption": "Repeat tickets beyond initial complaint",
            "badge": "Live Engine",
        },
        {
            "label": "Estimated Maintenance Exposure",
            "value": f"INR {waste['estimated_waste_inr']:,.0f}",
            "caption": "Assumption-based estimate, not audited spend",
            "badge": "Assumption",
        },
    ]

    heatmap_df = pd.DataFrame()
    exposure_df = pd.DataFrame(columns=["Category", "Indicative Units"])
    if not loops_df.empty:
        work = loops_df.copy()
        work["Cluster"] = work[config.COL_WARD].astype(str) + " · " + work[config.COL_CATEGORY].astype(str)
        work["Window"] = work["window_start"].dt.strftime("%Y-%m-%d")
        heatmap_df = work.pivot_table(
            index="Cluster", columns="Window", values="repeat_count", aggfunc="sum", fill_value=0
        ).head(10)

        exposure_df = (
            work.assign(avoidable=(work["repeat_count"] - 1).clip(lower=0))
            .groupby(config.COL_CATEGORY, as_index=False)["avoidable"]
            .sum()
            .rename(columns={config.COL_CATEGORY: "Category", "avoidable": "Indicative Units"})
            .head(8)
        )

    trend_df = pd.DataFrame(columns=["Month", "Complaints"])
    if config.COL_CREATED_AT in filtered.columns and not filtered.empty:
        trend_df = (
            filtered[config.COL_CREATED_AT]
            .dropna()
            .dt.to_period("D")
            .astype(str)
            .value_counts()
            .sort_index()
            .rename_axis("Month")
            .reset_index(name="Complaints")
        )

    findings = [
        {
            "title": (
                f"{int(waste['total_loops']):,} Chronic Loops Flagged"
                if waste["total_loops"] > 0
                else "No Chronic Loops Exceeded Current Threshold"
            ),
            "severity": "moderate" if waste["total_loops"] > 0 else "low",
            "explanation": (
                f"Evaluated {len(filtered):,} records across {window_days}-day rolling buckets "
                f"with minimum repeat threshold {min_repeats}."
            ),
            "evidence": f"Indicative exposure: INR {waste['estimated_waste_inr']:,.0f} at INR {unit_cost:,.0f}/ticket",
        }
    ]

    return {
        "kpis": kpis,
        "heatmap_df": heatmap_df,
        "trend_df": trend_df,
        "exposure_df": exposure_df,
        "table_df": loops_df.head(50),
        "findings": findings,
    }


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Chronic Loop & Waste Estimator page."""
    spec = PAGE_MAP["chronic_loop"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = "Synthetic Demo Mode" if is_demo else ("Real Historical Data" if is_live else "Awaiting Data")

    # 1. Page title and short description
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
    subcategories = (
        ["All Subcategories"] + sorted(df[config.COL_SUBCATEGORY].dropna().astype(str).unique().tolist())
        if is_live and config.COL_SUBCATEGORY in df.columns
        else DEMO_SUBCATEGORIES
    )

    # 2. Analytical controls
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.1, 1.2], gap="medium")
        with c1:
            ward = st.selectbox("Ward", wards, key="cl_ward")
        with c2:
            category = st.selectbox("Category", categories, key="cl_category")
        with c3:
            st.selectbox("Subcategory", subcategories, key="cl_subcategory")
        with c4:
            window_days = st.slider(
                "Rolling Window (Days)", 7, 90, config.CHRONIC_LOOP_WINDOW_DAYS, key="cl_window"
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Configurable assumptions & repeat controls
    with st.container(border=True):
        render_panel_header(
            "Configurable Cost & Threshold Assumptions",
            "Adjust rolling persistence thresholds and assumed unit-handling cost (INR).",
            tag="Assumptions",
        )
        a1, a2, a3 = st.columns(3, gap="medium")
        with a1:
            min_repeats = st.slider(
                "Min Repeats to Flag", 2, 20, config.CHRONIC_MIN_REPEATS, key="cl_min_repeats"
            )
        with a2:
            unit_cost = st.number_input(
                "Assumed Repeat-Visit Cost (INR)",
                min_value=100.0,
                value=config.DEFAULT_UNIT_COST_INR,
                step=250.0,
                key="cl_unit_cost",
            )
        with a3:
            st.selectbox(
                "Exposure Banding Basis",
                ["Single Unit Cost", "Low / Mid / High Scenario", "Category-Specific Lookup"],
                key="cl_banding_basis",
            )

    data = (
        _compute_live_chronic(df, ward, category, window_days, min_repeats, unit_cost)
        if is_live
        else get_chronic_loop_demo_data()
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 3. KPI cards
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 4. Primary visualization row
    col_left, col_right = st.columns([3, 2], gap="medium")
    with col_left:
        with st.container(border=True):
            render_panel_header(
                "Monthly / Window Complaint Recurrence Heatmap",
                "Recurrence intensity across ward-category clusters.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            hm_fig = build_heatmap(data.get("heatmap_df"), height=290)
            render_chart_or_empty(
                hm_fig,
                empty_title="No recurrence clusters exceeded threshold",
                empty_message="Lower Min Repeats or expand window to inspect recurrence clusters.",
            )

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Historical Complaint Trend",
                "Complaint trajectory for the selected scope.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            trend_fig = build_line_chart(
                data.get("trend_df"),
                x_col="Month",
                y_col="Complaints",
                line_color=THEME["accent"],
                height=290,
                y_title="Complaints",
            )
            render_chart_or_empty(
                trend_fig,
                empty_title="Historical trend unavailable",
                empty_message="No timestamped records available for selected scope.",
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Supporting visualization
    with st.container(border=True):
        render_panel_header(
            "Estimated Maintenance Exposure by Category",
            "Avoidable repeat ticket volume by category (assumption-based proxy).",
            tag="Live Engine" if is_live else "Illustrative",
        )
        exp_fig = build_horizontal_bar_chart(
            data.get("exposure_df"),
            label_col="Category",
            value_col="Indicative Units",
            bar_color=THEME["risk_moderate"],
            height=240,
            x_title="Repeat Tickets",
        )
        render_chart_or_empty(
            exp_fig,
            empty_title="No repeat exposure by category",
            empty_message="Exposure bars populate when recurring clusters are detected.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 6. Detailed findings table
    with st.container(border=True):
        render_panel_header(
            "Ranked Persistent Ward-Category Combinations",
            "Top recurring loops sorted by repeat volume.",
            tag="Live Output" if is_live else "Pending Data",
        )
        render_data_table(
            data.get("table_df"),
            empty_title="No persistent cluster records loaded",
            empty_message="Load a dataset in data/ or adjust thresholds to inspect recurring clusters.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 7. Intelligence findings panel
    with st.container(border=True):
        render_panel_header(
            "Intelligence Findings",
            "Observed chronic loop patterns and cluster summaries.",
        )
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 8. Methodology & Limitations
    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Chronicity metrics group complaints into rolling day buckets per ward and category in `src/chronic_loop.py`.",
            "Estimated maintenance exposure multiplies repeat tickets (beyond the initial ticket) by the configured unit-cost assumption.",
        ],
        limitations=[
            "Estimated maintenance expenditure exposure is an assumption-based proxy—it is NOT verified government spending or proven financial waste.",
            "High complaint recurrence may reflect population density or active citizen reporting rather than neglect alone.",
        ],
    )
