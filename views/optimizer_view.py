"""Module 05: Anti-Waste Resource Optimizer page view."""

from typing import Optional, Tuple

import pandas as pd
import streamlit as st

import config
from components.cards import render_finding_card, render_kpi_row, render_panel_header
from components.charts import (
    apply_civic_theme,
    build_horizontal_bar_chart,
    render_chart_or_empty,
)
from components.explain import render_chart_explanation, render_how_calculated, safe_pct
from components.layout import render_page_header
from components.placeholders import (
    render_data_table,
    render_empty_state,
    render_methodology_section,
)
from config import PAGE_MAP, THEME
from src.resource_optimizer import optimize_resource_plan

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - handled gracefully if plotly is missing
    go = None  # type: ignore[assignment]

ALLOCATION_TABLE_COLS = [
    "Zone",
    "Ward",
    "Pending Complaints",
    "Median Age",
    "Priority Score",
    "Allocated Crews",
]

REVIEW_TABLE_COLS = [
    "Zone",
    "Ward",
    "Pending Complaints",
    "Median Age",
    "Last Complaint Date",
    "Eligibility Status",
    "Allocated Crews",
]


def _reset_optimizer_filters() -> None:
    """Reset Resource Optimizer filters back to defaults."""
    st.session_state["opt_zone"] = "All Zones"
    st.session_state["opt_category"] = "All Categories"
    st.session_state["opt_total_crews"] = config.OPTIMIZER_DEFAULT_CREWS
    st.session_state["opt_include_long_term"] = False
    st.session_state["opt_include_review_required"] = False


def _explain_priority_bar(top_bar_df: Optional[pd.DataFrame]) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Top 10 Eligible Locations chart."""
    how_it_helps = (
        "Turns backlog count, pending age, and recent 7-day inflow into one ranked list "
        "so supervisors can decide which locations deserve crews first."
    )
    if top_bar_df is None or top_bar_df.empty:
        return (
            "No eligible locations with pending complaints matched the active filters.",
            how_it_helps,
            "No crew deployment can be recommended for an empty pool. Widen filters or check Review Required locations.",
        )

    top = top_bar_df.iloc[0]
    loc = str(top["Location"])
    score = float(top["Priority Score"])
    pending = int(top["Pending Complaints"])
    crews = int(top["Allocated Crews"])

    insight = (
        f"'{loc}' ranks highest with a Priority Score of {score:.1f}/100 "
        f"({pending:,} pending complaints, suggested allocation: {crews:,} simulated crew(s))."
    )
    action = (
        f"Review open tickets in '{loc}' first when planning crew dispatch; confirm actual staff availability locally."
    )
    return insight, how_it_helps, action


def _explain_scatter(pool_df: Optional[pd.DataFrame]) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Pending vs Seven-Day Inflow scatter plot."""
    how_it_helps = (
        "Separates locations with old large backlogs (far right) from fast-growing new surges "
        "(high up), helping teams pick between cleanup drives and added daily capacity."
    )
    if pool_df is None or pool_df.empty:
        return (
            "No locations with pending backlog are available to plot for these filters.",
            how_it_helps,
            "No workload-concentration recommendation can be made without eligible locations.",
        )

    max_pending_row = pool_df.loc[pool_df["Pending Complaints"].idxmax()]
    max_inflow_row = pool_df.loc[pool_df["Seven-Day Inflow"].idxmax()]
    p_loc = f"{max_pending_row['Zone']} · {max_pending_row['Ward']}"
    i_loc = f"{max_inflow_row['Zone']} · {max_inflow_row['Ward']}"
    p_val = int(max_pending_row["Pending Complaints"])
    i_val = int(max_inflow_row["Seven-Day Inflow"])

    if p_loc == i_loc:
        insight = (
            f"'{p_loc}' faces both the largest pending backlog ({p_val:,}) and the highest "
            f"7-day inflow ({i_val:,}) across {len(pool_df):,} pool locations."
        )
        action = (
            f"Focus immediate review on '{p_loc}', as it combines high existing workload with rapid new arrivals."
        )
    else:
        insight = (
            f"Largest backlog is '{p_loc}' ({p_val:,} pending), while fastest recent inflow is "
            f"'{i_loc}' ({i_val:,} complaints in 7 days)."
        )
        action = (
            f"Consider targeted backlog clearance in '{p_loc}' and proactive intake capacity planning in '{i_loc}'."
        )
    return insight, how_it_helps, action


def _get_dropdown_options(df: Optional[pd.DataFrame], col: str, default_label: str) -> list[str]:
    """Return default option followed by sorted unique non-null values from a column."""
    if df is None or df.empty or col not in df.columns:
        return [default_label]
    values = sorted(
        {
            str(v).strip()
            for v in df[col].dropna().tolist()
            if str(v).strip()
        }
    )
    return [default_label] + values


def _build_scatter_chart(df: pd.DataFrame) -> Optional["go.Figure"]:
    """Build Pending Complaints vs Seven-Day Inflow scatter plot colored by Priority Score."""
    if go is None or df.empty:
        return None

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["Pending Complaints"],
                y=df["Seven-Day Inflow"],
                mode="markers",
                customdata=df[["Zone", "Ward"]].values,
                marker=dict(
                    size=9,
                    opacity=0.85,
                    color=df["Priority Score"],
                    colorscale=[
                        [0.0, "#BFDBFE"],
                        [0.5, "#2563EB"],
                        [1.0, "#DC2626"],
                    ],
                    line=dict(width=0.7, color="#FFFFFF"),
                    colorbar=dict(
                        title=dict(text="Priority", font=dict(size=10.5, color=THEME["text_secondary"])),
                        thickness=10,
                        len=0.85,
                        outlinewidth=0,
                        tickfont=dict(size=10, color=THEME["text_secondary"]),
                    ),
                ),
                hovertemplate=(
                    "<b>%{customdata[0]} · %{customdata[1]}</b>"
                    "<br>Pending Complaints: %{x:,}"
                    "<br>Seven-Day Inflow: %{y:,}"
                    "<br>Priority Score: %{marker.color:.2f}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    apply_civic_theme(
        fig,
        height=320,
        x_title="Pending Complaints",
        y_title="Seven-Day Inflow",
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0")
    return fig


def _get_pool_df(plan_df: pd.DataFrame, include_review_required: bool) -> pd.DataFrame:
    """Return locations that participate in priority scoring and crew allocation."""
    if plan_df.empty:
        return plan_df
    if include_review_required:
        return plan_df[plan_df["Pending Complaints"] > 0].copy()
    return plan_df[plan_df["Eligibility Status"] == "Eligible"].copy()


def _build_recommendation_card(
    pool_df: pd.DataFrame,
    summary: dict,
    total_crews: int,
) -> tuple[str, str, str, str]:
    """Create honest recommendation card text from actual optimizer output."""
    unallocated = int(summary.get("unallocated_crews", 0))
    allocated = int(summary.get("allocated_crews", 0))

    if pool_df.empty:
        extra = ""
        if unallocated > 0:
            extra = f" All {unallocated:,} configured crews remain unallocated."
        return (
            "No Eligible Locations for Crew Allocation",
            "info",
            (
                "No Zone-Ward locations have actionable unresolved backlog under the current "
                "filters and eligibility settings." + extra
            ),
            "Source: src/resource_optimizer.py",
        )

    top = pool_df.sort_values(
        by=["Priority Score", "Pending Complaints", "Zone", "Ward"],
        ascending=[False, False, True, True],
    ).iloc[0]

    zone_name = str(top["Zone"])
    ward_name = str(top["Ward"])
    pending = int(top["Pending Complaints"])
    median_age = float(top["Median Age"])
    priority_score = float(top["Priority Score"])
    top_crews = int(top["Allocated Crews"])

    if total_crews == 0:
        title = f"Highest Priority Location: {zone_name} · {ward_name}"
        severity = "moderate"
        explanation = (
            f"This location ranks highest with {pending:,} pending complaints, a median age of "
            f"{median_age:.1f} days, and a priority score of {priority_score:.2f}. "
            "No crews are currently assigned because Available Crews is set to 0."
        )
    else:
        title = f"Top Recommendation: {zone_name} · {ward_name} ({top_crews:,} crew{'s' if top_crews != 1 else ''})"
        severity = "info"
        explanation = (
            f"{zone_name} · {ward_name} is the highest-priority eligible location with "
            f"{pending:,} pending complaints, a median pending age of {median_age:.1f} days, "
            f"and a priority score of {priority_score:.2f}. "
            f"Recommended allocation: {top_crews:,} of {allocated:,} allocated crews."
        )
        if unallocated > 0:
            explanation += (
                f" Note: {unallocated:,} of {total_crews:,} crews remain unallocated because "
                "eligible pending demand is lower than total available crews."
            )

    evidence = (
        f"Status: {top['Eligibility Status']} · "
        f"7-day inflow: {int(top['Seven-Day Inflow']):,} · "
        f"Over 90 days: {int(top['Pending Over 90 Days']):,}"
    )
    return title, severity, explanation, evidence


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Anti-Waste Resource Optimizer page."""
    spec = PAGE_MAP["resource_optimizer"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = (
        "Synthetic Demo Mode"
        if is_demo
        else ("Real Historical Data" if is_live else "Awaiting Data")
    )

    render_page_header(
        spec.title,
        "Prioritize Zone-Ward backlog using pending count, median age, and recent inflow to allocate integer field crews.",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    if not is_live:
        render_empty_state(
            "No grievance dataset loaded",
            "Load cleaned_data.csv in data/processed/ or enable Demo Mode to run the Resource Optimizer.",
            integration_hint="Backend: src/resource_optimizer.py -> optimize_resource_plan()",
        )
        return

    zone_options = _get_dropdown_options(df, config.COL_ZONE, "All Zones")
    category_options = _get_dropdown_options(df, config.COL_CATEGORY, "All Categories")

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.0, 0.55], gap="medium")
        with c1:
            selected_zone = st.selectbox("Zone", zone_options, key="opt_zone")
        with c2:
            selected_category = st.selectbox("Category", category_options, key="opt_category")
        with c3:
            total_crews = int(
                st.number_input(
                    "Available Crews (Simulated)",
                    min_value=0,
                    max_value=5000,
                    value=config.OPTIMIZER_DEFAULT_CREWS,
                    step=1,
                    key="opt_total_crews",
                    help="Simulated crew count used for planning only.",
                )
            )
        with c4:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="opt_reset", on_click=_reset_optimizer_filters, width="stretch")

        with st.expander("Advanced Settings", expanded=False):
            a1, a2 = st.columns(2, gap="medium")
            with a1:
                include_long_term = st.checkbox(
                    "Include Long-Term Solutions",
                    value=False,
                    key="opt_include_long_term",
                    help="Add 'long term solution' tickets to unresolved backlog.",
                )
            with a2:
                include_review_required = st.checkbox(
                    "Include Review Required Locations",
                    value=False,
                    key="opt_include_review_required",
                    help="Allow locations with no complaints in the last 30 days to receive crews.",
                )

    result = optimize_resource_plan(
        df=df,
        total_crews=total_crews,
        zone=None if selected_zone == "All Zones" else selected_zone,
        category=None if selected_category == "All Categories" else selected_category,
        include_long_term=include_long_term,
        include_review_required=include_review_required,
    )
    plan_df: pd.DataFrame = result["plan_df"]
    summary: dict = result["summary"]

    ref_date_text = summary.get("reference_date") or "Unavailable"
    st.caption(
        f"Reference Date: **{ref_date_text}** · "
        "Crew availability is **simulated** for planning and is not official municipal staffing data."
    )

    kpis = [
        {
            "label": "Total Pending Complaints",
            "value": f"{int(summary.get('total_pending', 0)):,}",
            "caption": "Unresolved complaints across filtered locations",
            "badge": "Backlog",
        },
        {
            "label": "Allocation Pool Locations",
            "value": f"{int(summary.get('allocation_pool_locations', 0)):,}",
            "caption": (
                f"{int(summary.get('eligible_locations', 0)):,} eligible · "
                f"{int(summary.get('review_required_locations', 0)):,} review required"
            ),
            "badge": "Pool",
        },
        {
            "label": "Allocated / Available Crews",
            "value": f"{int(summary.get('allocated_crews', 0)):,} / {total_crews:,}",
            "caption": f"{int(summary.get('unallocated_crews', 0)):,} unallocated crews",
            "badge": "Simulated",
            "severity": "info" if int(summary.get("allocated_crews", 0)) > 0 else "moderate",
        },
    ]
    render_kpi_row(kpis)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    pool_df = _get_pool_df(plan_df, include_review_required=include_review_required)
    rec_title, rec_severity, rec_explanation, rec_evidence = _build_recommendation_card(
        pool_df,
        summary=summary,
        total_crews=total_crews,
    )
    with st.container(border=True):
        render_panel_header("Top Planning Recommendation", "Generated directly from optimizer output.")
        render_finding_card(
            title=rec_title,
            severity=rec_severity,
            explanation=rec_explanation,
            evidence=rec_evidence,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            render_panel_header(
                "Which eligible locations should receive field crews first?",
                "Ranks the top 10 Zone-Ward locations by weighted Priority Score (0–100); longer bars mean higher combined urgency.",
                tag="Live Engine" if not is_demo else "Demo Data",
            )
            top_bar_df = pd.DataFrame()
            if not pool_df.empty:
                top_bar_df = (
                    pool_df.sort_values(
                        by=["Priority Score", "Pending Complaints", "Zone", "Ward"],
                        ascending=[False, False, True, True],
                    )
                    .head(10)
                    .copy()
                )
                top_bar_df["Location"] = top_bar_df["Zone"] + " · " + top_bar_df["Ward"]
                bar_fig = build_horizontal_bar_chart(
                    top_bar_df,
                    label_col="Location",
                    value_col="Priority Score",
                    bar_color=THEME["accent"],
                    height=320,
                    x_title="Priority Score (0–100)",
                )
            else:
                bar_fig = None
            render_chart_or_empty(
                bar_fig,
                empty_title="No eligible locations to rank",
                empty_message="Adjust filters or enable Review Required locations if backlog exists.",
            )
            pb_insight, pb_helps, pb_action = _explain_priority_bar(top_bar_df)
            render_chart_explanation(pb_insight, pb_helps, pb_action)
            render_how_calculated(
                [
                    "Priority Score = `50%` Pending Backlog + `30%` Median Pending Age (capped at 90 days) + `20%` 7-Day Inflow.",
                    "Allocates simulated integer crews using the Largest Remainder method.",
                ],
                limitations=[
                    "Simulated crew counts are planning scenarios—not proven workforce efficiency improvements or actual shift data.",
                ],
            )

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Where is workload high from old backlog vs. rapid new inflow?",
                "Each dot is one Zone-Ward location. Further right means more pending tickets; higher up means faster 7-day inflow; redder means higher Priority Score.",
                tag="Live Engine" if not is_demo else "Demo Data",
            )
            scatter_fig = _build_scatter_chart(pool_df)
            render_chart_or_empty(
                scatter_fig,
                empty_title="No scatter points available",
                empty_message="No eligible locations with pending backlog match the selected filters.",
            )
            sc_insight, sc_helps, sc_action = _explain_scatter(pool_df)
            render_chart_explanation(sc_insight, sc_helps, sc_action)
            render_how_calculated(
                [
                    "X-axis counts unresolved complaints (`registered`, `reopen`, `in progress`) up to the reference date.",
                    "Y-axis counts all complaints logged in the last 7 calendar days.",
                ],
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Recommended Allocation Plan",
            "Sorted by allocated crews first, then descending priority score.",
            tag=f"{len(plan_df):,} Locations",
        )
        ctrl_left, ctrl_right = st.columns([3.0, 1.4], gap="medium")
        with ctrl_left:
            show_all = st.checkbox("Show All Locations", value=False, key="opt_show_all")
        with ctrl_right:
            csv_bytes = plan_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Full CSV",
                data=csv_bytes,
                file_name="resource_optimizer_plan.csv",
                mime="text/csv",
                disabled=plan_df.empty,
                width="stretch",
                key="opt_download_csv",
            )

        if plan_df.empty:
            render_data_table(
                plan_df,
                empty_title="No allocation records match filters",
                empty_message="Try changing Zone, Category, or Advanced Settings.",
            )
        else:
            table_df = plan_df[ALLOCATION_TABLE_COLS].copy()
            if not show_all:
                table_df = table_df.head(10)
            render_data_table(table_df)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    review_df = (
        plan_df[plan_df["Eligibility Status"] == "Review Required"][REVIEW_TABLE_COLS].copy()
        if not plan_df.empty
        else pd.DataFrame(columns=REVIEW_TABLE_COLS)
    )
    with st.expander(f"Locations Requiring Review ({len(review_df):,})", expanded=False):
        st.caption(
            f"Locations with pending backlog but no complaints across all categories in the last "
            f"{config.OPTIMIZER_ACTIVITY_DAYS} calendar days. "
            + (
                "Currently INCLUDED in crew allocation (Advanced Settings)."
                if include_review_required
                else "Currently EXCLUDED from crew allocation by default."
            )
        )
        render_data_table(
            review_df,
            empty_title="No locations require review",
            empty_message="All pending locations under the current filters had activity within the last 30 days.",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    render_methodology_section(
        "Methodology and Limitations",
        methodology_points=[
            (
                f"**Priority Score Formula:** "
                f"`{config.OPTIMIZER_WEIGHT_BACKLOG:.2f} × Backlog + "
                f"{config.OPTIMIZER_WEIGHT_AGE:.2f} × Age + "
                f"{config.OPTIMIZER_WEIGHT_INFLOW:.2f} × Inflow` "
                "(each normalized to 0–100 across eligible locations only; zero denominators handled safely)."
            ),
            (
                f"**90-Day Age Cap:** Median pending age is capped at `{config.OPTIMIZER_AGE_CAP_DAYS}` days "
                "inside the priority score so very old tickets do not dominate everything else. "
                "The actual uncapped `Median Age` is still shown in the table."
            ),
            (
                "**Largest Remainder Method (Crew Allocation):** Converts priority shares into exact "
                "integer crews using floor allocations first, then assigns leftover crews by largest "
                "fractional remainder (tie-breaking: higher priority, higher backlog, alphabetical Zone & Ward). "
                "No location receives more crews than its `Pending Complaints`."
            ),
            (
                f"**Windows & Grouping:** Always groups by `Zone Name` + `Ward Name` together to avoid "
                f"duplicate ward-name collisions. Uses inclusive `{config.OPTIMIZER_INFLOW_DAYS}`-day inflow "
                f"(all statuses) and `{config.OPTIMIZER_ACTIVITY_DAYS}`-day activity checks (all categories)."
            ),
        ],
        limitations=[
            (
                "**Simulated Crews:** `Available Crews` is a user-configurable planning assumption, "
                "not actual municipal staffing or shift data. Staff name columns do not represent crews."
            ),
            (
                "**Missing Closure Dates:** `cleaned_data.csv` has no closure timestamp, so turnaround "
                "duration cannot be calculated. Pending age is measured from `Grievance Date` to the reference date."
            ),
            (
                "**Stale Records & Zone Changes:** Historical backlog from reorganized/older Zone-Ward "
                "names can remain open with zero recent complaints; such locations are flagged `Review Required`."
            ),
            (
                "**Reference Date & Exclusions:** Defaults to `2026-12-05` for the BBMP dataset because "
                "`2026-12-06` is incomplete, and excludes non-field `bbmp ho / non ward` records."
            ),
        ],
    )
