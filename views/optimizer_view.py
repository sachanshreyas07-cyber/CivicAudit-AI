"""Module 05: Anti-Waste Resource Optimizer page view."""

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
from components.demo_data import get_optimizer_demo_data
from components.layout import render_page_header
from components.placeholders import render_data_table, render_methodology_section
from config import PAGE_MAP, THEME
from src.hotspot_predictor import compute_ward_neglect_scores
from src.resource_optimizer import optimize_crew_allocation


def _compute_live_optimizer(
    df: pd.DataFrame,
    budget_inr: int,
    workforce: int,
) -> Dict[str, Any]:
    """Run src/resource_optimizer.py on computed ward neglect scores."""
    ward_scores = compute_ward_neglect_scores(df)
    plan_df = optimize_crew_allocation(ward_scores, total_crews=workforce)

    allocated_crews = int(plan_df["allocated_crews"].sum()) if not plan_df.empty else 0
    remaining_crews = max(0, workforce - allocated_crews)

    kpis = [
        {
            "label": "Available Budget",
            "value": f"INR {budget_inr:,}",
            "caption": "Configurable assumption input (not municipal accounting)",
            "badge": "Input",
        },
        {
            "label": "Allocated Field Crews",
            "value": f"{allocated_crews:,} / {workforce:,}",
            "caption": "Crews distributed proportionally by neglect score",
            "badge": "Live Engine",
        },
        {
            "label": "Prioritized Wards",
            "value": f"{len(plan_df):,}",
            "caption": "Wards included in crew allocation plan",
            "badge": "Live Engine",
        },
        {
            "label": "Unallocated Crew Buffer",
            "value": f"{remaining_crews:,}",
            "caption": "Rounding remainder available for reserve",
            "badge": "Live Engine",
        },
    ]

    allocation_df = (
        plan_df[[config.COL_WARD, "allocation_share_pct"]].head(10).rename(
            columns={config.COL_WARD: "Category", "allocation_share_pct": "Indicative Share"}
        )
        if not plan_df.empty
        else pd.DataFrame(columns=["Category", "Indicative Share"])
    )

    priority_df = (
        plan_df[[config.COL_WARD, "neglect_score"]].head(10).rename(
            columns={config.COL_WARD: "Intervention", "neglect_score": "Priority Score"}
        )
        if not plan_df.empty
        else pd.DataFrame(columns=["Intervention", "Priority Score"])
    )

    utilization_df = pd.DataFrame(
        {
            "Resource": ["Configured Workforce", "Allocated Workforce"],
            "Configured (%)": [100, round((allocated_crews / max(1, workforce)) * 100, 1)],
        }
    )

    findings = [
        {
            "title": (
                f"Top Crew Allocation: {plan_df.iloc[0][config.COL_WARD]} ({int(plan_df.iloc[0]['allocated_crews'])} crews)"
                if not plan_df.empty
                else "No Allocation Generated"
            ),
            "severity": "info",
            "explanation": (
                f"Distributed {allocated_crews} of {workforce} field crews across {len(plan_df)} wards "
                "using proportional neglect-score weighting."
            ),
            "evidence": "Engine: src/resource_optimizer.py",
        }
    ]

    return {
        "kpis": kpis,
        "allocation_df": allocation_df,
        "priority_df": priority_df,
        "utilization_df": utilization_df,
        "table_df": plan_df,
        "findings": findings,
    }


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Anti-Waste Resource Optimizer page."""
    spec = PAGE_MAP["resource_optimizer"]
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

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.1, 0.9, 1.0, 1.2, 0.9], gap="medium")
        with c1:
            budget_inr = st.number_input(
                "Available Budget (INR)",
                min_value=100000,
                max_value=500000000,
                value=5000000,
                step=250000,
                key="opt_budget",
                help="Configurable planning assumption; not an official municipal budget record.",
            )
        with c2:
            workforce = st.number_input(
                "Available Workforce (Crews)",
                min_value=5,
                max_value=500,
                value=50,
                step=5,
                key="opt_workforce",
            )
        with c3:
            st.selectbox("Planning Period", ["Monthly", "Quarterly", "Semi-Annual"], key="opt_period")
        with c4:
            st.multiselect(
                "Priority Preferences",
                [
                    "Chronic Recurrence Reduction",
                    "High-Risk Ward Mitigation",
                    "Resolution Quality Remediation",
                ],
                default=["Chronic Recurrence Reduction", "High-Risk Ward Mitigation"],
                key="opt_priorities",
            )
        with c5:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            run_clicked = st.button(
                "Run Optimization",
                key="opt_run_btn",
                type="secondary",
                width="stretch",
            )

    if run_clicked and not is_live:
        st.info(
            "No grievance dataset is currently loaded. Load data in `data/` or enable the demo sample "
            "to run `src/resource_optimizer.py`."
        )

    data = (
        _compute_live_optimizer(df, int(budget_inr), int(workforce))
        if is_live
        else get_optimizer_demo_data(int(budget_inr), int(workforce))
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            render_panel_header(
                "Proposed Resource Allocation Share",
                "Allocation share across priority targets.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            alloc_fig = build_horizontal_bar_chart(
                data.get("allocation_df"),
                label_col="Category",
                value_col="Indicative Share",
                bar_color=THEME["accent_muted"],
                height=260,
                x_title="Share (%)",
            )
            render_chart_or_empty(alloc_fig, empty_title="Allocation breakdown unavailable")

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Intervention Priority Ranking",
                "Highest-priority wards by neglect score.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            prio_fig = build_horizontal_bar_chart(
                data.get("priority_df"),
                label_col="Intervention",
                value_col="Priority Score",
                bar_color=THEME["accent"],
                height=260,
                x_title="Priority Score",
            )
            render_chart_or_empty(prio_fig, empty_title="Priority ranking unavailable")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Resource Utilization Profile",
            "Configured capacity ceiling vs. allocated utilization.",
            tag="Live Engine" if is_live else "Illustrative",
        )
        util_fig = build_bar_chart(
            data.get("utilization_df"),
            x_col="Resource",
            y_col="Configured (%)",
            default_color="#2D4A68",
            height=220,
            y_title="Capacity (%)",
        )
        render_chart_or_empty(util_fig, empty_title="Utilization profile unavailable")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Recommended Ward Allocation Plan",
            "Proportional crew allocation computed by `src/resource_optimizer.py`.",
            tag="Live Output" if is_live else "Pending Data",
        )
        render_data_table(
            data.get("table_df"),
            empty_title="No allocation plan computed",
            empty_message="Load a dataset in data/ to compute constrained crew allocation.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header("Intelligence Findings", "Constraint status and planning assumptions.")
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Allocates field crews proportionally to ward neglect scores via `src/resource_optimizer.py`.",
        ],
        limitations=[
            "Resource costs, workforce capacities, and budget inputs are configurable planning assumptions, NOT actual municipal financial records.",
        ],
    )
