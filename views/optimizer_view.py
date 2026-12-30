"""Module 05: Resource Optimizer page view (presentation & investigation handling).

NOTE: Suggested crew allocations are simulated planning scenarios computed by
src/resource_optimizer.py. They are NOT actual staffing deployments or proven
waste reduction.
"""

from html import escape

import pandas as pd
import streamlit as st

import config
from components.cards import (
    render_finding_card,
    render_kpi_row,
    render_minimal_kpi_row,
    render_panel_header,
    render_recommended_action,
)
from components.charts import (
    apply_civic_theme,
    build_horizontal_bar_chart,
    render_chart_or_empty,
)
from components.explain import render_chart_explanation, render_how_calculated, safe_pct
from components.layout import (
    format_date_label,
    get_investigation_context,
    get_view_mode,
    is_investigation_active,
    render_investigation_transition,
    render_page_header,
    render_story_header,
)
from components.placeholders import (
    render_data_table,
    render_empty_state,
    render_methodology_section,
    render_simple_empty_state,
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
    "Eligibility Status",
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


def _explain_priority_bar(top_bar_df: pd.DataFrame) -> tuple:
    """Generate dynamic explanation for Top 10 Allocation Pool Locations chart."""
    how_it_helps = (
        "Combines pending complaint count, median age since filing, and recent 7-day inflow "
        "into one ranked planning list."
    )
    if top_bar_df is None or top_bar_df.empty:
        return (
            "No eligible locations with pending complaints matched the active filters.",
            how_it_helps,
            "No simulated crew suggestion can be made for an empty pool. Widen filters or check Review Required locations.",
        )

    top = top_bar_df.iloc[0]
    loc = str(top["Location"])
    score = float(top["Priority Score"])
    pending = int(top["Pending Complaints"])
    crews = int(top["Allocated Crews"])

    insight = (
        f"'{loc}' ranks highest in the allocation pool with Priority Score {score:.1f}/100 "
        f"({pending:,} pending complaints; simulated suggestion: {crews:,} crew(s))."
    )
    action = (
        f"Review open records in '{loc}' first during planning and confirm local staffing availability before dispatch."
    )
    return insight, how_it_helps, action


def _explain_scatter(pool_df: pd.DataFrame) -> tuple:
    """Generate dynamic explanation for Pending vs Seven-Day Inflow scatter plot."""
    how_it_helps = (
        "Separates locations with large existing backlogs (far right) from faster recent "
        "arrivals (higher up) for planning review."
    )
    if pool_df is None or pool_df.empty:
        return (
            "No locations with pending backlog are available to plot for these filters.",
            how_it_helps,
            "Adjust filters or settings to inspect backlog vs. recent inflow.",
        )

    max_pending_row = pool_df.loc[pool_df["Pending Complaints"].idxmax()]
    max_inflow_row = pool_df.loc[pool_df["Seven-Day Inflow"].idxmax()]
    p_loc = f"{max_pending_row['Zone']} · {max_pending_row['Ward']}"
    i_loc = f"{max_inflow_row['Zone']} · {max_inflow_row['Ward']}"
    p_val = int(max_pending_row["Pending Complaints"])
    i_val = int(max_inflow_row["Seven-Day Inflow"])

    if p_loc == i_loc:
        insight = (
            f"'{p_loc}' has both the largest pending backlog ({p_val:,}) and the highest "
            f"7-day inflow ({i_val:,}) across {len(pool_df):,} pool locations."
        )
        action = (
            f"Inspect '{p_loc}' first—it combines large unresolved volume with high recent intake."
        )
    else:
        insight = (
            f"Largest backlog is '{p_loc}' ({p_val:,} pending), while highest recent inflow is "
            f"'{i_loc}' ({i_val:,} complaints in 7 days)."
        )
        action = (
            f"Review backlog clearance needs in '{p_loc}' and recent intake trends in '{i_loc}'."
        )
    return insight, how_it_helps, action


def _get_dropdown_options(df: pd.DataFrame, col: str, default_label: str) -> list:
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


def _build_scatter_chart(df: pd.DataFrame):
    """Build Pending Complaints vs Seven-Day Inflow scatter plot colored by Priority Score."""
    if go is None or df.empty:
        return None

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["Pending Complaints"],
                y=df["Seven-Day Inflow"],
                mode="markers",
                customdata=df[["Zone", "Ward", "Eligibility Status"]].values,
                marker=dict(
                    size=9,
                    opacity=0.85,
                    color=df["Priority Score"],
                    colorscale=[
                        [0.0, THEME["text_secondary"]],
                        [0.5, THEME["accent"]],
                        [1.0, THEME["risk_critical"]],
                    ],
                    line=dict(width=0.7, color=THEME["bg_card"]),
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
                    "<br>Status: %{customdata[2]}"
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
    fig.update_xaxes(showgrid=True, gridcolor=THEME["border"])
    return fig


def _get_sorted_pool_df(plan_df: pd.DataFrame, include_review_required: bool) -> pd.DataFrame:
    """Return actual allocation pool sorted strictly by descending Priority Score.

    Using this sorted pool for priority rank avoids confusing allocation-table
    row index with Priority Score rank.
    """
    if plan_df is None or plan_df.empty:
        return pd.DataFrame()
    if include_review_required:
        pool = plan_df[plan_df["Pending Complaints"] > 0].copy()
    else:
        pool = plan_df[plan_df["Eligibility Status"] == "Eligible"].copy()
    if pool.empty:
        return pool
    return pool.sort_values(
        by=["Priority Score", "Pending Complaints", "Zone", "Ward"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def _compute_backlog_breakdown(plan_df: pd.DataFrame, summary: dict) -> dict:
    """Separate eligible pending backlog from review-required pending backlog."""
    total_pending = int(summary.get("total_pending", 0))
    if plan_df is None or plan_df.empty:
        return {
            "total_pending": 0,
            "eligible_pending": 0,
            "eligible_pct": 0.0,
            "review_pending": 0,
            "review_pct": 0.0,
            "review_locations": 0,
            "review_crews": 0,
            "review_crews_locations": 0,
        }

    elig_df = plan_df[plan_df["Eligibility Status"] == "Eligible"]
    rev_df = plan_df[plan_df["Eligibility Status"] == "Review Required"]

    eligible_pending = int(elig_df["Pending Complaints"].sum())
    review_pending = int(rev_df["Pending Complaints"].sum())
    review_locations = int(len(rev_df))
    review_crews = int(rev_df["Allocated Crews"].sum())
    review_crews_locations = int((rev_df["Allocated Crews"] > 0).sum())

    return {
        "total_pending": total_pending,
        "eligible_pending": eligible_pending,
        "eligible_pct": safe_pct(eligible_pending, total_pending),
        "review_pending": review_pending,
        "review_pct": safe_pct(review_pending, total_pending),
        "review_locations": review_locations,
        "review_crews": review_crews,
        "review_crews_locations": review_crews_locations,
    }


def _lookup_active_case(
    plan_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    inv_zone: str,
    inv_ward: str,
    include_review_required: bool,
) -> dict:
    """Look up the exact Zone + Ward case and compute true Priority Score rank in pool_df."""
    z_low = str(inv_zone or "").strip().lower()
    w_low = str(inv_ward or "").strip().lower()
    if plan_df is None or plan_df.empty or not z_low or not w_low:
        return {"found": False, "zone": inv_zone, "ward": inv_ward}

    matches = plan_df[
        (plan_df["Zone"].astype(str).str.strip().str.lower() == z_low)
        & (plan_df["Ward"].astype(str).str.strip().str.lower() == w_low)
    ]
    if matches.empty:
        return {"found": False, "zone": inv_zone, "ward": inv_ward}

    row = matches.iloc[0]
    pool_rank = None
    pool_size = int(len(pool_df))
    if not pool_df.empty:
        p_matches = pool_df[
            (pool_df["Zone"].astype(str).str.strip().str.lower() == z_low)
            & (pool_df["Ward"].astype(str).str.strip().str.lower() == w_low)
        ]
        if not p_matches.empty:
            pool_rank = int(p_matches.index[0]) + 1

    pool_label = "pool locations (incl. review-required)" if include_review_required else "eligible locations"
    return {
        "found": True,
        "zone": str(row["Zone"]),
        "ward": str(row["Ward"]),
        "eligibility": str(row["Eligibility Status"]),
        "pending": int(row["Pending Complaints"]),
        "median_age": float(row["Median Age"]),
        "over_90": int(row["Pending Over 90 Days"]),
        "inflow_7d": int(row["Seven-Day Inflow"]),
        "priority_score": float(row["Priority Score"]),
        "allocated_crews": int(row["Allocated Crews"]),
        "pool_rank": pool_rank,
        "pool_size": pool_size,
        "pool_label": pool_label,
    }


def _build_recommendation_card(
    pool_df: pd.DataFrame,
    summary: dict,
    total_crews: int,
    is_demo: bool,
    include_review_required: bool,
    breakdown: dict,
) -> tuple:
    """Create honest simulated planning suggestion card from optimizer output."""
    unallocated = int(summary.get("unallocated_crews", 0))
    allocated = int(summary.get("allocated_crews", 0))
    total_pending = int(summary.get("total_pending", 0))

    if is_demo and total_pending == 0:
        return (
            "Demo Mode Has Zero Pending Backlog",
            "info",
            (
                "All 60 synthetic demo rows are marked 'closed', so 0 locations are eligible "
                f"and all {unallocated:,} simulated crews remain unallocated. Switch off Demo "
                "Mode to inspect real historical planning suggestions."
            ),
            "Source: synthetic demo sample (simulated only)",
        )

    if total_pending == 0:
        return (
            "Zero Pending Backlog in Current Scope",
            "info",
            (
                "No unresolved complaints exist under the selected Zone, Category, and status "
                f"settings. All {unallocated:,} simulated crews remain unallocated."
            ),
            "Simulated planning suggestion only — not actual deployment",
        )

    if pool_df.empty:
        extra = f" All {unallocated:,} simulated crews remain unallocated." if unallocated > 0 else ""
        return (
            "No Eligible Locations in Allocation Pool",
            "moderate",
            (
                f"All {total_pending:,} pending complaints are in inactive Review Required "
                "locations (no complaints in the last 30 days)." + extra
            ),
            "Simulated planning suggestion only — verify reporting activity first",
        )

    top = pool_df.iloc[0]
    zone_name = str(top["Zone"])
    ward_name = str(top["Ward"])
    pending = int(top["Pending Complaints"])
    median_age = float(top["Median Age"])
    priority_score = float(top["Priority Score"])
    top_crews = int(top["Allocated Crews"])
    pool_label = "pool locations (incl. review-required)" if include_review_required else "eligible locations"

    if total_crews == 0:
        title = f"Top Priority (No Crews Configured): {zone_name} · {ward_name}"
        severity = "moderate"
        explanation = (
            f"Ranks #1 of {len(pool_df):,} {pool_label} with {pending:,} pending complaints, "
            f"median age {median_age:.1f} days since filing, and Priority Score {priority_score:.2f}. "
            "No crews are suggested because Available Crews is set to 0."
        )
    else:
        title = (
            f"Top Simulated Suggestion: {zone_name} · {ward_name} "
            f"({top_crews:,} simulated crew{'s' if top_crews != 1 else ''})"
        )
        severity = "moderate" if (include_review_required and breakdown["review_crews"] > 0) else "info"
        explanation = (
            f"Ranks #1 of {len(pool_df):,} {pool_label} with {pending:,} pending complaints, "
            f"median age {median_age:.1f} days since filing, and Priority Score {priority_score:.2f}. "
            f"Suggested share: {top_crews:,} of {allocated:,} simulated crews."
        )
        if unallocated > 0:
            explanation += (
                f" Note: {unallocated:,} of {total_crews:,} simulated crews remain unallocated "
                "because eligible pending demand is lower than the crew budget."
            )
        if include_review_required and breakdown["review_crews"] > 0:
            explanation += (
                f" Warning: {breakdown['review_crews']:,} simulated crews are suggested for "
                "inactive Review Required locations."
            )

    evidence = (
        f"Status: {top['Eligibility Status']} · "
        f"7-day inflow: {int(top['Seven-Day Inflow']):,} · "
        f"Over 90 days since filing: {int(top['Pending Over 90 Days']):,} · "
        "Simulated suggestion (not actual deployment or proven waste reduction)"
    )
    return title, severity, explanation, evidence


def _word_for_count(count: int, singular: str, plural: str) -> str:
    """Return singular or plural word based on count."""
    if count == 1:
        return singular
    return plural


def _build_exec_recommendation(
    summary: dict,
    breakdown: dict,
    total_crews: int,
    is_demo: bool,
    active_case: dict = None,
) -> tuple:
    """Build one concise non-causal recommended action and evidence line.

    Addresses the active investigated location first when present while keeping
    critical citywide warnings. Avoids repeating chart statistics.
    """
    unallocated_n = int(summary.get("unallocated_crews", 0))
    total_pending = int(breakdown.get("total_pending", 0))
    eligible_pending = int(breakdown.get("eligible_pending", 0))
    review_pending = int(breakdown.get("review_pending", 0))
    review_pct = float(breakdown.get("review_pct", 0.0))
    review_crews = int(breakdown.get("review_crews", 0))
    review_crews_locs = int(breakdown.get("review_crews_locations", 0))

    has_active_in_pool = (
        active_case is not None
        and bool(active_case.get("found"))
        and active_case.get("pool_rank") is not None
    )
    w_title = str(active_case.get("ward", "")).title() if active_case is not None else ""
    z_title = str(active_case.get("zone", "")).title() if active_case is not None else ""

    # 1. Demo or unavailable case
    if is_demo:
        return (
            "Switch off Demo Mode to view real suggestions before planning.",
            "Synthetic demo rows are all closed.",
        )
    if active_case is not None and not active_case.get("found"):
        return (
            f"Verify records for {w_title} ({z_title} Zone) or widen filters.",
            "Selected location is not found in the current filtered scope.",
        )

    # 2. Review-required crews assigned
    if review_crews > 0:
        if has_active_in_pool:
            if str(active_case.get("eligibility", "")) == "Review Required":
                other_note = (
                    "Other locations with no recent recorded reports are also included."
                    if review_crews_locs > 1
                    else "This location has no recent recorded reports."
                )
                return (
                    f"Verify {w_title} before any simulated dispatch.",
                    other_note,
                )
            return (
                f"Check {w_title}'s suggestion locally, and verify review-required locations before dispatch.",
                f"{w_title} is eligible; this plan also assigns crews to locations with no recent recorded reports.",
            )
        extra = " Some budget remains unallocated." if unallocated_n > 0 else ""
        return (
            "Verify review-required locations before any simulated dispatch.",
            "Plan assigns crews to locations with no recent recorded reports." + extra,
        )

    # 3. Selected location excluded
    if (
        active_case is not None
        and active_case.get("found")
        and active_case.get("pool_rank") is None
    ):
        return (
            f"Verify ticket status and reporting activity for {w_title}.",
            "Excluded from the allocation pool — no recent recorded reports.",
        )

    # 4. Zero backlog
    if total_pending <= 0:
        return (
            "Verify recorded complaint status to confirm records are complete.",
            "No pending complaints exist in the current scope.",
        )

    # 5. Zero budget
    if total_crews <= 0:
        return (
            "Set a simulated crew budget above 0 to model allocations.",
            "Priority order is visible, but no crews are budgeted.",
        )

    # 6. Review-only backlog (recommend record verification before budget adjustment)
    if eligible_pending == 0 and review_pending > 0:
        return (
            "Verify records for locations with no recent recorded reports before adjusting the budget.",
            "All pending backlog is excluded from the allocation pool.",
        )

    # 7. Unallocated crews
    if unallocated_n > 0:
        if has_active_in_pool:
            return (
                f"Validate {w_title}'s suggestion locally, and review budget against modeled limits.",
                f"{w_title} is eligible; remaining budget stays unallocated under current limits.",
            )
        return (
            "Review the simulated crew budget against modeled per-location limits.",
            "Eligible locations reached their pending cap before the budget ran out.",
        )

    # 8. Review-required backlog >= 50%
    if review_pct >= 50.0:
        if has_active_in_pool:
            return (
                f"Validate {w_title}'s suggestion locally, and verify broader records with no recent recorded reports.",
                f"{w_title} is eligible; most pending backlog in this scope is excluded for review.",
            )
        return (
            "Prioritize record verification for locations with no recent recorded reports.",
            "Most pending backlog in this scope is excluded from the allocation pool.",
        )

    # 9. Otherwise
    if has_active_in_pool:
        return (
            f"Validate {w_title}'s simulated suggestion against local field needs.",
            f"{w_title} is eligible within the active allocation pool.",
        )
    return (
        "Validate simulated suggestions against local field needs before acting.",
        "All budgeted crews are assigned to eligible locations.",
    )


def _build_exec_optimizer_kpis_and_headline(
    summary: dict,
    pool_df: pd.DataFrame,
    breakdown: dict,
    total_crews: int,
    is_demo: bool,
    include_review_required: bool,
    active_case: dict = None,
) -> tuple:
    """Build exactly 3 minimal Executive KPIs and one short dynamic headline."""
    allocated_n = int(summary.get("allocated_crews", 0))
    unallocated_n = int(summary.get("unallocated_crews", 0))
    pool_n = int(summary.get("allocation_pool_locations", 0))
    elig_locs = int(summary.get("eligible_locations", 0))
    rev_locs = int(breakdown.get("review_locations", 0))
    total_pending = int(breakdown.get("total_pending", 0))

    # Active investigation case KPIs (Priority Rank, Pending Complaints, Suggested Crews)
    if active_case is not None:
        w_title = str(active_case.get("ward", "")).title()
        z_title = str(active_case.get("zone", "")).title()
        if not active_case.get("found"):
            headline = f"{w_title} ({z_title} Zone) is not in the current scope."
            kpis = [
                {"label": "Priority Rank", "value": "N/A", "caption": "Not in filtered scope", "severity": "neutral"},
                {"label": "Pending Complaints", "value": "N/A", "caption": "Not in filtered scope", "severity": "neutral"},
                {"label": "Suggested Crews", "value": "N/A", "caption": "Not in filtered scope", "severity": "neutral"},
            ]
            return kpis, headline

        pending_n = int(active_case["pending"])
        median_age = float(active_case["median_age"])
        case_crews = int(active_case["allocated_crews"])
        pool_rank = active_case["pool_rank"]
        pool_size = int(active_case["pool_size"])
        pool_label = str(active_case["pool_label"])

        if is_demo and total_pending == 0:
            headline = "Demo mode has only closed synthetic rows."
            rank_val = "N/A"
            rank_cap = "Zero pending demo rows"
            rank_sev = "neutral"
        elif pool_rank is None:
            headline = f"{w_title} ({z_title} Zone) is outside the allocation pool."
            rank_val = "Not in pool"
            rank_cap = f"{active_case['eligibility']} status"
            rank_sev = "neutral"
        elif total_crews == 0:
            headline = f"{w_title} ranks #{pool_rank} of {pool_size:,} (0 crews set)."
            rank_val = f"#{pool_rank} of {pool_size:,}"
            rank_cap = pool_label
            rank_sev = "moderate"
        else:
            crew_w = _word_for_count(case_crews, "crew", "crews")
            headline = f"{w_title} ranks #{pool_rank} of {pool_size:,} ({case_crews:,} simulated {crew_w})."
            rank_val = f"#{pool_rank} of {pool_size:,}"
            rank_cap = pool_label
            rank_sev = "info"

        if total_crews == 0:
            crew_val = "0 / 0"
            crew_cap = "Budget set to 0 (simulated)"
            crew_sev = "moderate"
        else:
            crew_val = f"{case_crews:,}"
            crew_cap = f"Of {allocated_n:,} assigned ({total_crews:,} budget)"
            crew_sev = "info" if case_crews > 0 else "neutral"

        kpis = [
            {"label": "Priority Rank", "value": rank_val, "caption": rank_cap, "severity": rank_sev},
            {
                "label": "Pending Complaints",
                "value": f"{pending_n:,}",
                "caption": f"Median {median_age:.1f}d since filing",
                "severity": "info" if pending_n > 0 else "neutral",
            },
            {"label": "Suggested Crews", "value": crew_val, "caption": crew_cap, "severity": crew_sev},
        ]
        return kpis, headline

    # Citywide KPIs (Eligible Backlog, Allocation Pool Locations, Suggested / Available Crews)
    if is_demo and total_pending == 0:
        headline = "Demo mode has only closed synthetic rows."
    elif total_pending == 0:
        headline = "No pending backlog in this scope."
    elif pool_df.empty:
        headline = "All pending complaints lack recent recorded reports."
    elif total_crews == 0:
        headline = "Budget is 0 — showing priority order only."
    elif include_review_required and breakdown["review_crews"] > 0:
        rev_crew_w = _word_for_count(breakdown["review_crews"], "crew", "crews")
        headline = (
            f"{breakdown['review_crews']:,} simulated {rev_crew_w} target locations "
            "with no recent recorded reports."
        )
    elif unallocated_n > 0:
        un_w = _word_for_count(unallocated_n, "crew", "crews")
        headline = f"{unallocated_n:,} simulated {un_w} remain unallocated."
    else:
        top = pool_df.iloc[0]
        headline = f"Top priority: {str(top['Zone']).title()} · {str(top['Ward']).title()} (simulated)."

    pool_cap = (
        f"{elig_locs:,} eligible · {rev_locs:,} included (review)"
        if include_review_required
        else f"{elig_locs:,} eligible · {rev_locs:,} excluded (review)"
    )
    kpis = [
        {
            "label": "Eligible Backlog",
            "value": f"{breakdown['eligible_pending']:,}",
            "caption": (
                f"Review-required: {breakdown['review_pending']:,} ({breakdown['review_pct']:.1f}%)"
                if total_pending > 0
                else "0 total pending complaints"
            ),
            "severity": "moderate" if breakdown["review_pct"] >= 50.0 else "info",
        },
        {
            "label": "Allocation Pool Locations",
            "value": f"{pool_n:,}",
            "caption": pool_cap,
            "severity": "info" if pool_n > 0 else "neutral",
        },
        {
            "label": "Suggested / Available Crews",
            "value": f"{allocated_n:,} / {total_crews:,}",
            "caption": f"{unallocated_n:,} unallocated (simulated)",
            "severity": "info" if allocated_n > 0 else "moderate",
        },
    ]
    return kpis, headline


def _build_exec_top10_bar_df(pool_df: pd.DataFrame, active_case: dict = None) -> pd.DataFrame:
    """Build Top 10 priority bar dataframe and append/mark exact active Zone + Ward."""
    if pool_df is None or pool_df.empty:
        return pd.DataFrame(columns=["Location", "Priority Score"])

    top_slice = pool_df.head(10).copy()
    has_active = active_case is not None and active_case.get("found") and active_case.get("pool_rank") is not None
    if has_active:
        az = str(active_case["zone"]).strip().lower()
        aw = str(active_case["ward"]).strip().lower()
        in_top = (
            (top_slice["Zone"].astype(str).str.strip().str.lower() == az)
            & (top_slice["Ward"].astype(str).str.strip().str.lower() == aw)
        ).any()
        if not in_top:
            extra_row = pool_df[
                (pool_df["Zone"].astype(str).str.strip().str.lower() == az)
                & (pool_df["Ward"].astype(str).str.strip().str.lower() == aw)
            ].head(1)
            top_slice = pd.concat([top_slice, extra_row], ignore_index=True)

    labels = []
    for _, row in top_slice.iterrows():
        lbl = f"{row['Zone']} · {row['Ward']}"
        if has_active:
            if (
                str(row["Zone"]).strip().lower() == str(active_case["zone"]).strip().lower()
                and str(row["Ward"]).strip().lower() == str(active_case["ward"]).strip().lower()
            ):
                lbl = f"{lbl} ★"
        labels.append(lbl)

    return pd.DataFrame(
        {
            "Location": labels,
            "Priority Score": top_slice["Priority Score"].astype(float).values,
        }
    )


def _get_unallocated_reason(
    summary: dict,
    pool_df: pd.DataFrame,
    breakdown: dict,
    total_crews: int,
    is_demo: bool,
) -> str:
    """Return a plain-English reason for zero or unused simulated crew budget."""
    unallocated = int(summary.get("unallocated_crews", 0))
    total_pending = int(breakdown.get("total_pending", 0))
    eligible_pending = int(breakdown.get("eligible_pending", 0))

    if total_crews == 0:
        return "Budget set to 0 — showing priority order only."
    if unallocated <= 0:
        return "All simulated crews are assigned across eligible capacity."
    if is_demo and total_pending == 0:
        return "Synthetic demo rows are all closed (0 pending)."
    if total_pending == 0:
        return "Zero pending complaints in current filtered scope."
    if pool_df is None or pool_df.empty:
        return "No eligible locations in pool (all pending are review-required)."
    pool_pending = int(pool_df["Pending Complaints"].sum())
    if pool_pending < total_crews:
        return (
            f"Pool pending capacity ({pool_pending:,}) is lower than budget "
            f"(each location is capped at its pending complaints)."
        )
    if eligible_pending < total_crews:
        return f"Eligible pending capacity ({eligible_pending:,}) is lower than budget."
    return "Remaining budget could not be assigned under current constraints."


def _build_backlog_split_bar(
    breakdown: dict,
    include_review_required: bool,
    is_demo: bool,
) -> dict:
    """Build a compact horizontal stacked bar for eligible vs review-required backlog."""
    total_pending = int(breakdown.get("total_pending", 0))
    eligible_pending = int(breakdown.get("eligible_pending", 0))
    eligible_pct = float(breakdown.get("eligible_pct", 0.0))
    review_pending = int(breakdown.get("review_pending", 0))
    review_pct = float(breakdown.get("review_pct", 0.0))
    review_locs = int(breakdown.get("review_locations", 0))

    if total_pending <= 0:
        if is_demo:
            takeaway = "No pending complaints exist in demo mode (all rows are closed)."
        else:
            takeaway = "No pending backlog exists in the current filtered scope."
        return {
            "fig": None,
            "counts_line": "No pending complaints to split.",
            "takeaway": takeaway,
            "total_pending": 0,
            "eligible_pending": 0,
            "review_pending": 0,
        }

    counts_line = (
        f"Green = Eligible: {eligible_pending:,} ({eligible_pct:.1f}%) · "
        f"Amber = Review-required: {review_pending:,} ({review_pct:.1f}%)"
    )

    if eligible_pending == 0:
        pend_w = _word_for_count(total_pending, "complaint", "complaints")
        takeaway = (
            f"All {total_pending:,} pending {pend_w} are in locations with no recent recorded reports."
        )
    elif review_pending == 0:
        pend_w = _word_for_count(total_pending, "complaint", "complaints")
        takeaway = (
            f"All {total_pending:,} pending {pend_w} are in eligible locations with recent reports."
        )
    elif include_review_required:
        takeaway = (
            f"{review_pct:.1f}% of backlog ({review_pending:,}) has no recent recorded reports "
            "and is included in this run."
        )
    else:
        takeaway = (
            f"{review_pct:.1f}% of backlog ({review_pending:,}) has no recent recorded reports, "
            "excluded by default."
        )

    fig = None
    if go is not None:
        traces = []
        if eligible_pending > 0:
            elig_text = f"{eligible_pct:.1f}%" if eligible_pct >= 18.0 else ""
            traces.append(
                go.Bar(
                    name="Eligible",
                    x=[eligible_pct],
                    y=["Backlog"],
                    orientation="h",
                    marker=dict(color="#34D399"),
                    text=[elig_text],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=11, color="#0F172A"),
                    hovertemplate=(
                        f"<b>Eligible pending</b><br>{eligible_pending:,} complaints "
                        f"({eligible_pct:.1f}% of {total_pending:,})<extra></extra>"
                    ),
                )
            )
        if review_pending > 0:
            rev_text = f"{review_pct:.1f}%" if review_pct >= 18.0 else ""
            traces.append(
                go.Bar(
                    name="Review-required",
                    x=[review_pct],
                    y=["Backlog"],
                    orientation="h",
                    marker=dict(color="#FBBF24"),
                    text=[rev_text],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=11, color="#0F172A"),
                    hovertemplate=(
                        f"<b>Review-required pending</b><br>{review_pending:,} complaints "
                        f"({review_pct:.1f}% of {total_pending:,})<br>"
                        f"{review_locs:,} {_word_for_count(review_locs, 'location', 'locations')} "
                        "with no recent recorded reports<extra></extra>"
                    ),
                )
            )
        fig = go.Figure(data=traces)
        fig.update_layout(
            barmode="stack",
            height=52,
            margin=dict(l=0, r=0, t=4, b=4),
            paper_bgcolor=THEME["bg_card"],
            plot_bgcolor=THEME["bg_card"],
            showlegend=False,
            hoverlabel=dict(
                bgcolor=THEME["bg_main"],
                bordercolor=THEME["border_hover"],
                font=dict(size=12, color=THEME["text_primary"]),
            ),
        )
        fig.update_xaxes(range=[0, 100], visible=False)
        fig.update_yaxes(visible=False)

    return {
        "fig": fig,
        "counts_line": counts_line,
        "takeaway": takeaway,
        "total_pending": total_pending,
        "eligible_pending": eligible_pending,
        "review_pending": review_pending,
    }


def _build_crew_distribution_bar(
    summary: dict,
    breakdown: dict,
    total_crews: int,
    total_pending: int,
    is_demo: bool,
) -> dict:
    """Build a compact horizontal stacked bar of simulated crew budget distribution."""
    allocated = int(summary.get("allocated_crews", 0))
    review_crews = int(breakdown.get("review_crews", 0))
    elig_crews = allocated - review_crews
    unallocated = int(summary.get("unallocated_crews", 0))

    if total_crews <= 0:
        return {
            "fig": None,
            "counts_line": "Available budget: 0 crews.",
            "takeaway": "Crew budget is set to 0, so no simulated crews can be distributed.",
            "elig_crews": elig_crews,
            "review_crews": review_crews,
            "unallocated": unallocated,
            "elig_pct": 0.0,
            "review_pct": 0.0,
            "unalloc_pct": 0.0,
        }

    if total_pending <= 0:
        if is_demo:
            takeaway = "No pending backlog exists in demo mode, so all crews remain unallocated."
        else:
            takeaway = "No pending backlog exists in this scope, so all crews remain unallocated."
        return {
            "fig": None,
            "counts_line": (
                f"Assigned: 0 · Unallocated: {unallocated:,} of {total_crews:,} budget "
                "(no pending backlog)."
            ),
            "takeaway": takeaway,
            "elig_crews": elig_crews,
            "review_crews": review_crews,
            "unallocated": unallocated,
            "elig_pct": 0.0,
            "review_pct": 0.0,
            "unalloc_pct": 0.0,
        }

    elig_pct = safe_pct(elig_crews, total_crews)
    review_pct = safe_pct(review_crews, total_crews)
    unalloc_pct = safe_pct(unallocated, total_crews)

    counts_line = (
        f"Green = Eligible: {elig_crews:,} ({elig_pct:.1f}%) · "
        f"Amber = Review-required: {review_crews:,} ({review_pct:.1f}%) · "
        f"Grey = Unallocated: {unallocated:,} ({unalloc_pct:.1f}%)"
    )

    if allocated == 0:
        takeaway = (
            f"No crews assigned from the {total_crews:,}-crew budget because no eligible "
            "backlog is in the pool."
        )
    elif review_crews > 0 and unallocated > 0:
        takeaway = (
            f"{review_pct:.1f}% of budget goes to locations with no recent recorded reports "
            f"and {unalloc_pct:.1f}% stays unallocated due to location limits."
        )
    elif review_crews > 0:
        takeaway = (
            f"{review_pct:.1f}% of the {total_crews:,}-crew budget goes to locations "
            "with no recent recorded reports."
        )
    elif unallocated > 0:
        un_w = _word_for_count(unallocated, "crew", "crews")
        takeaway = (
            f"{unallocated:,} of {total_crews:,} {un_w} ({unalloc_pct:.1f}%) remain unallocated "
            "because eligible locations hit their pending cap."
        )
    else:
        crew_w = _word_for_count(total_crews, "crew", "crews")
        takeaway = f"All {total_crews:,} simulated {crew_w} are assigned to eligible locations."

    fig = None
    if go is not None:
        traces = []
        if elig_crews > 0:
            elig_text = f"{elig_pct:.1f}%" if elig_pct >= 18.0 else ""
            traces.append(
                go.Bar(
                    name="Eligible crews",
                    x=[elig_pct],
                    y=["Crews"],
                    orientation="h",
                    marker=dict(color="#34D399"),
                    text=[elig_text],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=11, color="#0F172A"),
                    hovertemplate=(
                        f"<b>Assigned to eligible locations</b><br>{elig_crews:,} crews "
                        f"({elig_pct:.1f}% of {total_crews:,} budget)<extra></extra>"
                    ),
                )
            )
        if review_crews > 0:
            rev_text = f"{review_pct:.1f}%" if review_pct >= 18.0 else ""
            traces.append(
                go.Bar(
                    name="Review-required crews",
                    x=[review_pct],
                    y=["Crews"],
                    orientation="h",
                    marker=dict(color="#FBBF24"),
                    text=[rev_text],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=11, color="#0F172A"),
                    hovertemplate=(
                        f"<b>Assigned to review-required locations</b><br>{review_crews:,} crews "
                        f"({review_pct:.1f}% of {total_crews:,} budget)<extra></extra>"
                    ),
                )
            )
        if unallocated > 0:
            un_text = f"{unalloc_pct:.1f}%" if unalloc_pct >= 18.0 else ""
            traces.append(
                go.Bar(
                    name="Unallocated crews",
                    x=[unalloc_pct],
                    y=["Crews"],
                    orientation="h",
                    marker=dict(color="#64748B"),
                    text=[un_text],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=11, color="#F8FAFC"),
                    hovertemplate=(
                        f"<b>Unallocated crews</b><br>{unallocated:,} crews "
                        f"({unalloc_pct:.1f}% of {total_crews:,} budget)<extra></extra>"
                    ),
                )
            )
        fig = go.Figure(data=traces)
        fig.update_layout(
            barmode="stack",
            height=52,
            margin=dict(l=0, r=0, t=4, b=4),
            paper_bgcolor=THEME["bg_card"],
            plot_bgcolor=THEME["bg_card"],
            showlegend=False,
            hoverlabel=dict(
                bgcolor=THEME["bg_main"],
                bordercolor=THEME["border_hover"],
                font=dict(size=12, color=THEME["text_primary"]),
            ),
        )
        fig.update_xaxes(range=[0, 100], visible=False)
        fig.update_yaxes(visible=False)

    return {
        "fig": fig,
        "counts_line": counts_line,
        "takeaway": takeaway,
        "elig_crews": elig_crews,
        "review_crews": review_crews,
        "unallocated": unallocated,
        "elig_pct": elig_pct,
        "review_pct": review_pct,
        "unalloc_pct": unalloc_pct,
    }


def _build_exec_priority_chart(pool_df: pd.DataFrame, active_case: dict = None) -> dict:
    """Build a compact horizontal Plotly Top 10 priority bar chart.

    - Fixed 0-100 axis, highest score first, exact readable Zone · Ward labels.
    - Shows priority score, pending complaints, and suggested crews.
    - Highlights investigated location (appending it if outside Top 10).
    - Distinguishes allocated (sky blue), zero allocation (muted grey), and
      review-required locations (amber).
    """
    empty_result = {
        "fig": None,
        "has_alloc_in_chart": False,
        "has_review_in_chart": False,
        "has_zero_alloc_in_chart": False,
        "has_highlight": False,
        "appended_active": False,
    }
    if go is None or pool_df is None or pool_df.empty:
        return empty_result

    top_slice = pool_df.head(10).copy()
    has_active = (
        active_case is not None
        and bool(active_case.get("found"))
        and active_case.get("pool_rank") is not None
    )
    appended_active = False

    if has_active:
        az = str(active_case["zone"]).strip().lower()
        aw = str(active_case["ward"]).strip().lower()
        in_top = (
            (top_slice["Zone"].astype(str).str.strip().str.lower() == az)
            & (top_slice["Ward"].astype(str).str.strip().str.lower() == aw)
        ).any()
        if not in_top:
            extra_row = pool_df[
                (pool_df["Zone"].astype(str).str.strip().str.lower() == az)
                & (pool_df["Ward"].astype(str).str.strip().str.lower() == aw)
            ].head(1)
            if not extra_row.empty:
                top_slice = pd.concat([top_slice, extra_row], ignore_index=True)
                appended_active = True

    labels = []
    scores = []
    colors = []
    line_colors = []
    line_widths = []
    bar_texts = []
    hover_rows = []
    has_alloc = False
    has_review = False
    has_zero_alloc = False

    for _, row in top_slice.iterrows():
        z_raw = str(row["Zone"]).strip()
        w_raw = str(row["Ward"]).strip()
        label = f"{z_raw.title()} · {w_raw.title()}"

        is_target = False
        if has_active:
            if z_raw.lower() == str(active_case["zone"]).strip().lower() and w_raw.lower() == str(active_case["ward"]).strip().lower():
                is_target = True
                label = f"{label} ★"

        score_val = float(row["Priority Score"])
        pending_val = int(row["Pending Complaints"])
        crews_val = int(row["Allocated Crews"])
        status_text = str(row["Eligibility Status"])
        is_review = status_text == "Review Required"

        crew_word = "crew" if crews_val == 1 else "crews"
        if is_review:
            has_review = True
            bar_color = THEME["risk_moderate"]
            bar_text = f"{score_val:.1f} · {pending_val:,} pending · {crews_val} {crew_word} (review)"
        elif crews_val == 0:
            has_zero_alloc = True
            bar_color = "#64748B"
            bar_text = f"{score_val:.1f} · {pending_val:,} pending · 0 crews"
        else:
            has_alloc = True
            bar_color = THEME["accent"]
            bar_text = f"{score_val:.1f} · {pending_val:,} pending · {crews_val} {crew_word}"

        if is_target:
            line_colors.append("#F1F5F9")
            line_widths.append(2.0)
        else:
            line_colors.append(THEME["bg_card"])
            line_widths.append(0.0)

        labels.append(label)
        scores.append(score_val)
        colors.append(bar_color)
        bar_texts.append(bar_text)
        hover_rows.append([status_text, f"{pending_val:,}", f"{crews_val:,} (simulated)"])

    chart_height = 355 if len(labels) > 10 else 330
    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=scores,
                orientation="h",
                marker=dict(
                    color=colors,
                    line=dict(color=line_colors, width=line_widths),
                ),
                text=bar_texts,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color=THEME["text_primary"]),
                customdata=hover_rows,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Priority score: %{x:.2f} / 100<br>"
                    "Status: %{customdata[0]}<br>"
                    "Pending complaints: %{customdata[1]}<br>"
                    "Suggested crews: %{customdata[2]}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        height=chart_height,
        margin=dict(l=8, r=190, t=10, b=34),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font=dict(size=11, color=THEME["text_secondary"]),
        showlegend=False,
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        showgrid=True,
        gridcolor=THEME["border"],
        zeroline=True,
        zerolinecolor=THEME["border_hover"],
        title_text="Priority Score (0–100)",
        title_font=dict(size=11, color=THEME["text_secondary"]),
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickfont=dict(size=11, color=THEME["text_primary"]),
    )

    return {
        "fig": fig,
        "has_alloc_in_chart": has_alloc,
        "has_review_in_chart": has_review,
        "has_zero_alloc_in_chart": has_zero_alloc,
        "has_highlight": has_active,
        "appended_active": appended_active,
    }


def _render_executive_optimizer(df=None) -> None:
    """Render the minimal Executive View for 05 Act (Simulated Resource Optimizer)."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty

    if not is_live:
        render_story_header(
            "05 / 05 · ACT",
            "How could available teams be allocated?",
            "Load cleaned_data.csv or enable Demo Mode in Settings to inspect simulated crew suggestions.",
        )
        render_simple_empty_state("No grievance dataset is loaded.")
        render_investigation_transition("resource_optimizer")
        return

    zone_options = _get_dropdown_options(df, config.COL_ZONE, "All Zones")
    category_options = _get_dropdown_options(df, config.COL_CATEGORY, "All Categories")

    if st.session_state.get("opt_zone") not in zone_options:
        st.session_state["opt_zone"] = "All Zones"
    if st.session_state.get("opt_category") not in category_options:
        st.session_state["opt_category"] = "All Categories"
    if "opt_total_crews" not in st.session_state:
        st.session_state["opt_total_crews"] = config.OPTIMIZER_DEFAULT_CREWS
    if "opt_include_long_term" not in st.session_state:
        st.session_state["opt_include_long_term"] = False
    if "opt_include_review_required" not in st.session_state:
        st.session_state["opt_include_review_required"] = False

    header_slot = st.empty()
    meta_left, meta_right = st.columns([5.0, 1.3], gap="small", vertical_alignment="center")
    with meta_left:
        scope_slot = st.empty()
    with meta_right:
        with st.popover("Filters", help="Adjust zone, category, or eligibility settings", width="stretch"):
            selected_zone = st.selectbox("Zone", zone_options, key="opt_zone")
            selected_category = st.selectbox("Category", category_options, key="opt_category")
            include_long_term = st.checkbox(
                "Include Long-Term Solutions",
                key="opt_include_long_term",
                help="Add 'long term solution' tickets to unresolved backlog.",
            )
            include_review_required = st.checkbox(
                "Include Review Required Locations",
                key="opt_include_review_required",
                help="Allow locations with no complaints in the last 30 days into the allocation pool.",
            )
            st.button("Reset", key="opt_reset", on_click=_reset_optimizer_filters, width="stretch")

    # Slots filled right after reading the single opt_total_crews control below.
    disclosures_slot = st.container()
    kpi_slot = st.empty()
    bars_slot = st.container()

    # Primary chart container with single opt_total_crews widget placed ABOVE the chart
    dist_scope_label = (
        "CITYWIDE"
        if (selected_zone == "All Zones" and selected_category == "All Categories")
        else "FILTERED SCOPE"
    )
    st.html(f'<div class="ca-section-label">{dist_scope_label} TOP PRIORITY LOCATIONS</div>')
    with st.container(border=True):
        b_col1, b_col2 = st.columns([1.45, 3.55], gap="medium", vertical_alignment="bottom")
        with b_col1:
            total_crews = int(
                st.number_input(
                    "Simulated Crew Budget",
                    min_value=0,
                    max_value=5000,
                    step=1,
                    key="opt_total_crews",
                    help="Simulated crew count for planning suggestions only — not official staffing.",
                )
            )
        budget_info_slot = b_col2.empty()

        # Run existing optimizer once with all live widget values.
        result = optimize_resource_plan(
            df=df,
            total_crews=total_crews,
            zone=None if selected_zone == "All Zones" else selected_zone,
            category=None if selected_category == "All Categories" else selected_category,
            include_long_term=include_long_term,
            include_review_required=include_review_required,
        )
        plan_df = result["plan_df"]
        summary = result["summary"]
        pool_df = _get_sorted_pool_df(plan_df, include_review_required=include_review_required)
        breakdown = _compute_backlog_breakdown(plan_df, summary)

        allocated_n = int(summary.get("allocated_crews", 0))
        unallocated_n = int(summary.get("unallocated_crews", 0))
        unalloc_reason = _get_unallocated_reason(
            summary=summary,
            pool_df=pool_df,
            breakdown=breakdown,
            total_crews=total_crews,
            is_demo=is_demo,
        )
        with budget_info_slot:
            st.caption(
                f"Assigned: **{allocated_n:,}** · Available: **{total_crews:,}** · "
                f"Unallocated: **{unallocated_n:,}** (simulated) — {unalloc_reason}"
            )

        active_case = None
        inv_zone = ""
        inv_ward = ""
        inv_cat = ""
        if is_investigation_active():
            inv_ctx = get_investigation_context()
            inv_zone = str(inv_ctx.get("zone", "")).strip()
            inv_ward = str(inv_ctx.get("ward", "")).strip()
            inv_cat = str(inv_ctx.get("category", "")).strip()
            active_case = _lookup_active_case(
                plan_df=plan_df,
                pool_df=pool_df,
                inv_zone=inv_zone,
                inv_ward=inv_ward,
                include_review_required=include_review_required,
            )

        kpis, headline = _build_exec_optimizer_kpis_and_headline(
            summary=summary,
            pool_df=pool_df,
            breakdown=breakdown,
            total_crews=total_crews,
            is_demo=is_demo,
            include_review_required=include_review_required,
            active_case=active_case,
        )

        # Render primary Plotly horizontal Top 10 priority chart (or honest empty state)
        if is_demo and breakdown["total_pending"] == 0:
            render_simple_empty_state(
                "Zero pending backlog in synthetic demo mode. Switch off Demo Mode for real priorities."
            )
        elif breakdown["total_pending"] == 0:
            render_simple_empty_state(
                "Zero pending complaints in the current filtered scope."
            )
        elif pool_df.empty:
            render_simple_empty_state(
                "No eligible locations in the allocation pool. Check Locations needing review below."
            )
        else:
            chart_res = _build_exec_priority_chart(pool_df, active_case=active_case)
            render_chart_or_empty(
                chart_res["fig"],
                empty_title="No eligible locations to rank",
                height_px=355 if chart_res["appended_active"] else 330,
            )
            legend_parts = []
            if chart_res["has_alloc_in_chart"]:
                legend_parts.append("Blue = suggested ≥1 crew")
            if chart_res["has_zero_alloc_in_chart"]:
                legend_parts.append("Grey = 0 crews suggested")
            if chart_res["has_review_in_chart"]:
                legend_parts.append("Amber = review-required (no recent recorded reports)")
            if chart_res["has_highlight"]:
                legend_parts.append(
                    f"★ = {str(active_case['zone']).title()} · {str(active_case['ward']).title()}"
                )
            if legend_parts:
                st.caption(" · ".join(legend_parts) + ".")

    # Populate header, scope, disclosures, and 3 KPIs using the live optimizer result
    with header_slot:
        render_story_header(
            "05 / 05 · ACT",
            "How could available teams be allocated?",
            headline,
        )

    raw_ref_date = summary.get("reference_date")
    ref_date_text = format_date_label(raw_ref_date) if raw_ref_date else "Unavailable"
    lt_short = "long-term on" if include_long_term else "long-term off"
    rev_short = "review-required on" if include_review_required else "review-required off"
    crew_word = _word_for_count(total_crews, "crew", "crews")
    with scope_slot:
        st.html(
            f'<div class="ca-find-period">'
            f'Ref {ref_date_text} · {selected_zone} · {selected_category} · '
            f'{total_crews:,} simulated {crew_word} · {lt_short} · {rev_short}</div>'
        )

    with disclosures_slot:
        st.caption(
            "Simulated suggestions only — not actual deployment or proven waste reduction. "
            "Backlog age is days since complaint filing. "
            "Ref date uses the last complete dataset day (unlike Predict's historical pressure section, which includes the partial final day)."
        )
        if is_demo:
            st.info(
                "Demo mode contains 60 synthetic rows that are all marked 'closed', so pending backlog "
                "is 0 and no crews are assigned. Switch off Demo Mode to view real suggestions."
            )
        if include_review_required and breakdown["review_locations"] > 0:
            alloc_c_w = _word_for_count(allocated_n, "crew", "crews")
            rev_verb = "is" if breakdown["review_crews"] == 1 else "are"
            rev_l_w = _word_for_count(breakdown["review_crews_locations"], "location", "locations")
            st.warning(
                f"Review-required locations are included: **{breakdown['review_crews']:,} of "
                f"{allocated_n:,} simulated {alloc_c_w}** {rev_verb} suggested for "
                f"**{breakdown['review_crews_locations']:,}** {rev_l_w} with no recent recorded "
                f"reports in the last {config.OPTIMIZER_ACTIVITY_DAYS} days."
            )
        if is_investigation_active():
            override_parts = []
            if selected_zone != "All Zones" and selected_zone.strip().lower() != inv_zone.lower():
                override_parts.append(f"zone = {selected_zone.title()}")
            if selected_category != "All Categories" and inv_cat and selected_category.strip().lower() != inv_cat.lower():
                override_parts.append(f"category = {selected_category.title()}")
            if override_parts:
                st.caption(
                    f"Manual override ({', '.join(override_parts)}) differs from the original investigation case above."
                )
            elif selected_zone == "All Zones" and selected_category == "All Categories":
                st.caption(
                    "Scope widened: Uses All Zones and All Categories for fair citywide crew comparison."
                )

    with kpi_slot:
        with st.container():
            if active_case is not None:
                case_label = f"{str(active_case.get('ward', '')).upper()} ({str(active_case.get('zone', '')).upper()} ZONE)"
                st.html(f'<div class="ca-section-label">SELECTED LOCATION · {escape(case_label)}</div>')
            render_minimal_kpi_row(kpis)

    backlog_bar = _build_backlog_split_bar(
        breakdown=breakdown,
        include_review_required=include_review_required,
        is_demo=is_demo,
    )
    crew_bar = _build_crew_distribution_bar(
        summary=summary,
        breakdown=breakdown,
        total_crews=total_crews,
        total_pending=breakdown["total_pending"],
        is_demo=is_demo,
    )
    with bars_slot:
        bar_col1, bar_col2 = st.columns(2, gap="medium")
        with bar_col1:
            with st.container(border=True):
                st.html(f'<div class="ca-section-label">{dist_scope_label} BACKLOG SPLIT</div>')
                if backlog_bar["fig"] is not None:
                    st.plotly_chart(
                        backlog_bar["fig"],
                        width="stretch",
                        config={"displayModeBar": False, "responsive": True},
                        key="opt_exec_backlog_split_chart",
                    )
                    st.caption(backlog_bar["counts_line"])
                st.caption(backlog_bar["takeaway"])
        with bar_col2:
            with st.container(border=True):
                st.html(f'<div class="ca-section-label">{dist_scope_label} CREW DISTRIBUTION</div>')
                if crew_bar["fig"] is not None:
                    st.plotly_chart(
                        crew_bar["fig"],
                        width="stretch",
                        config={"displayModeBar": False, "responsive": True},
                        key="opt_exec_crew_dist_chart",
                    )
                    st.caption(crew_bar["counts_line"])
                st.caption(crew_bar["takeaway"])

    # Compact recommended action BEFORE guided navigation
    rec_action, rec_evidence = _build_exec_recommendation(
        summary=summary,
        breakdown=breakdown,
        total_crews=total_crews,
        is_demo=is_demo,
        active_case=active_case,
    )
    if is_demo or breakdown["total_pending"] <= 0 or total_crews <= 0 or (active_case is not None and not active_case.get("found")):
        act_rec_sev = "neutral"
    elif (
        breakdown["review_crews"] > 0
        or breakdown["eligible_pending"] == 0
        or unallocated_n > 0
        or float(breakdown["review_pct"]) >= 50.0
        or (active_case is not None and active_case.get("pool_rank") is None)
    ):
        act_rec_sev = "caution"
    else:
        act_rec_sev = "info"
    render_recommended_action(action=rec_action, evidence=rec_evidence, severity=act_rec_sev)

    # Guided navigation BEFORE the four flat collapsed expanders
    render_investigation_transition("resource_optimizer")

    # Four flat collapsed Executive expanders
    with st.expander("Explore allocation plan", expanded=False):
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
                empty_message="Try changing Zone, Category, or eligibility settings in Filters.",
            )
        else:
            table_df = plan_df[ALLOCATION_TABLE_COLS].copy()
            if not show_all:
                table_df = table_df.head(10)
            render_data_table(table_df)

    with st.expander("Explore backlog vs. recent demand", expanded=False):
        scatter_fig = _build_scatter_chart(pool_df)
        render_chart_or_empty(
            scatter_fig,
            empty_title="No scatter points available",
            empty_message="No pool locations with pending backlog match the selected filters.",
        )

    review_df = (
        plan_df[plan_df["Eligibility Status"] == "Review Required"][REVIEW_TABLE_COLS].copy()
        if not plan_df.empty
        else pd.DataFrame(columns=REVIEW_TABLE_COLS)
    )
    with st.expander("Locations needing review", expanded=False):
        rev_loc_w = _word_for_count(len(review_df), "location", "locations")
        rev_crew_w = _word_for_count(breakdown["review_crews"], "crew", "crews")
        st.caption(
            f"**{len(review_df):,}** {rev_loc_w} with no recent recorded reports · "
            f"**{breakdown['review_pending']:,}** pending "
            f"({breakdown['review_pct']:.1f}% of total backlog). Zero recorded complaints across "
            f"all categories in the last {config.OPTIMIZER_ACTIVITY_DAYS} days. "
            + (
                f"Currently INCLUDED — **{breakdown['review_crews']:,}** simulated {rev_crew_w} suggested."
                if include_review_required
                else "Currently EXCLUDED from crew allocation by default."
            )
        )
        render_data_table(
            review_df,
            empty_title="No locations need review",
            empty_message="All pending locations under the current filters had activity within the last 30 days.",
        )

    with st.expander("How are allocations calculated?", expanded=False):
        st.markdown(
            f"- **Priority Score:** `{config.OPTIMIZER_WEIGHT_BACKLOG:.2f} × Backlog + "
            f"{config.OPTIMIZER_WEIGHT_AGE:.2f} × Age + {config.OPTIMIZER_WEIGHT_INFLOW:.2f} × Inflow` "
            "(normalized to 0–100 inside the active allocation pool).\n"
            f"- **Age Cap:** Median age since complaint filing is capped at `{config.OPTIMIZER_AGE_CAP_DAYS}` "
            "days in the score; uncapped median age stays visible in tables (no closure dates exist).\n"
            "- **Largest Remainder Method:** Converts priority shares into integer simulated crews, "
            "capped at each location's `Pending Complaints`.\n"
            "- **Grouping & Exclusions:** Groups by `Zone Name` + `Ward Name` together to keep duplicate "
            "ward names separate. Defaults to `2026-12-05` (excludes incomplete `2026-12-06`) and excludes "
            "`bbmp ho / non ward`.\n"
            "- **Limitations:** Simulated suggestions only — not actual deployment, shift rosters, or "
            "proven waste reduction. Switch to **Analyst View** for full diagnostics and explanations."
        )


def render(df=None) -> None:
    """Route 05 Act between minimal Executive View and full Analyst View."""
    if get_view_mode() != "Analyst":
        _render_executive_optimizer(df)
        return
    _render_analyst_optimizer(df)


def _render_analyst_optimizer(df=None) -> None:
    """Render the corrected Analyst View for Resource Optimizer (Module 05)."""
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
        (
            "Generates simulated crew allocation suggestions per Zone-Ward using pending backlog, "
            "median age since filing, and 7-day inflow (not actual deployment or proven waste reduction)."
        ),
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
        render_investigation_transition("resource_optimizer")
        return

    zone_options = _get_dropdown_options(df, config.COL_ZONE, "All Zones")
    category_options = _get_dropdown_options(df, config.COL_CATEGORY, "All Categories")

    # Guard session state values safely before rendering widgets.
    if st.session_state.get("opt_zone") not in zone_options:
        st.session_state["opt_zone"] = "All Zones"
    if st.session_state.get("opt_category") not in category_options:
        st.session_state["opt_category"] = "All Categories"
    if "opt_total_crews" not in st.session_state:
        st.session_state["opt_total_crews"] = config.OPTIMIZER_DEFAULT_CREWS
    if "opt_include_long_term" not in st.session_state:
        st.session_state["opt_include_long_term"] = False
    if "opt_include_review_required" not in st.session_state:
        st.session_state["opt_include_review_required"] = False

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.0, 0.55], gap="medium")
        with c1:
            selected_zone = st.selectbox("Zone", zone_options, key="opt_zone")
        with c2:
            selected_category = st.selectbox("Category", category_options, key="opt_category")
        with c3:
            total_crews = int(
                st.number_input(
                    "Simulated Crew Budget",
                    min_value=0,
                    max_value=5000,
                    step=1,
                    key="opt_total_crews",
                    help="Simulated crew count for planning suggestions only — not official staffing.",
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
                    key="opt_include_long_term",
                    help="Add 'long term solution' tickets to unresolved backlog.",
                )
            with a2:
                include_review_required = st.checkbox(
                    "Include Review Required Locations",
                    key="opt_include_review_required",
                    help="Allow locations with no complaints in the last 30 days into the allocation pool.",
                )

    result = optimize_resource_plan(
        df=df,
        total_crews=total_crews,
        zone=None if selected_zone == "All Zones" else selected_zone,
        category=None if selected_category == "All Categories" else selected_category,
        include_long_term=include_long_term,
        include_review_required=include_review_required,
    )
    plan_df = result["plan_df"]
    summary = result["summary"]
    pool_df = _get_sorted_pool_df(plan_df, include_review_required=include_review_required)
    breakdown = _compute_backlog_breakdown(plan_df, summary)

    ref_date_text = summary.get("reference_date") or "Unavailable"
    lt_text = "Included" if include_long_term else "Excluded"
    rev_text = "Included" if include_review_required else "Excluded"
    st.caption(
        f"**Scope:** Reference Date = **{ref_date_text}** · Zone = **{selected_zone}** · "
        f"Category = **{selected_category}** · Simulated Budget = **{total_crews:,} crews** · "
        f"Long-term = **{lt_text}** · Review-required = **{rev_text}**."
    )
    st.caption(
        "All crew counts are **simulated suggestions** for planning — not actual deployment or proven waste reduction. "
        "Backlog age is days since complaint filing (no closure timestamps exist)."
    )

    # Demo mode notice
    if is_demo:
        st.info(
            "Demo mode contains 60 synthetic rows that are all marked 'closed', so pending backlog "
            "is 0 and no crews are assigned. Switch off Demo Mode to view real historical suggestions."
        )

    # Warning when Review Required locations are included in allocation
    if include_review_required and breakdown["review_locations"] > 0:
        st.warning(
            f"Review-required locations are included: **{breakdown['review_crews']:,} of "
            f"{int(summary.get('allocated_crews', 0)):,} simulated crews** are suggested for "
            f"**{breakdown['review_crews_locations']:,}** inactive/legacy location(s) with zero "
            "complaints in the last 30 days. Verify active reporting before acting."
        )

    # Manual scope override notice & exact Zone + Ward investigation highlight
    if is_investigation_active():
        inv_ctx = get_investigation_context()
        inv_zone = str(inv_ctx.get("zone", "")).strip()
        inv_ward = str(inv_ctx.get("ward", "")).strip()
        inv_cat = str(inv_ctx.get("category", "")).strip()

        override_parts = []
        if selected_zone != "All Zones" and selected_zone.strip().lower() != inv_zone.lower():
            override_parts.append(f"zone = {selected_zone.title()}")
        if selected_category != "All Categories" and inv_cat and selected_category.strip().lower() != inv_cat.lower():
            override_parts.append(f"category = {selected_category.title()}")
        if override_parts:
            st.caption(
                f"Manual scope override ({', '.join(override_parts)}) differs from the active investigation banner."
            )

        case = _lookup_active_case(
            plan_df=plan_df,
            pool_df=pool_df,
            inv_zone=inv_zone,
            inv_ward=inv_ward,
            include_review_required=include_review_required,
        )
        if not case["found"]:
            st.caption(
                f"Active case: **{inv_ward.title()}** ({inv_zone.title()} Zone) is not present in the current filtered scope."
            )
        elif case["pool_rank"] is not None:
            st.caption(
                f"Active case: **{case['ward'].title()}** ({case['zone'].title()} Zone) — "
                f"Priority rank **#{case['pool_rank']} of {case['pool_size']:,} {case['pool_label']}** · "
                f"Score **{case['priority_score']:.2f}/100** · "
                f"**{case['pending']:,}** pending (median **{case['median_age']:.1f}d** since filing) · "
                f"**{case['allocated_crews']:,}** simulated crew(s) suggested."
            )
        else:
            st.caption(
                f"Active case: **{case['ward'].title()}** ({case['zone'].title()} Zone) — "
                f"Status **{case['eligibility']}** (not in allocation pool) · "
                f"**{case['pending']:,}** pending · **0** simulated crews suggested."
            )

    # Clear separation of eligible vs review-required backlog
    if breakdown["total_pending"] > 0:
        st.caption(
            f"**Backlog split:** Eligible = **{breakdown['eligible_pending']:,}** "
            f"({breakdown['eligible_pct']:.1f}%) across {int(summary.get('eligible_locations', 0)):,} locations · "
            f"Review-required = **{breakdown['review_pending']:,}** "
            f"({breakdown['review_pct']:.1f}%) across {breakdown['review_locations']:,} inactive locations "
            f"({'included' if include_review_required else 'excluded by default'})."
        )

    # KPI row
    allocated_n = int(summary.get("allocated_crews", 0))
    unallocated_n = int(summary.get("unallocated_crews", 0))
    kpis = [
        {
            "label": "Eligible Pending Backlog",
            "value": f"{breakdown['eligible_pending']:,}",
            "caption": (
                f"Review-required: {breakdown['review_pending']:,} ({breakdown['review_pct']:.1f}% of total)"
                if breakdown["total_pending"] > 0
                else "0 total pending complaints"
            ),
            "badge": "Backlog",
            "severity": "moderate" if breakdown["review_pct"] >= 50.0 else "info",
        },
        {
            "label": "Allocation Pool Locations",
            "value": f"{int(summary.get('allocation_pool_locations', 0)):,}",
            "caption": (
                f"{int(summary.get('eligible_locations', 0)):,} eligible · "
                f"{breakdown['review_locations']:,} review required"
            ),
            "badge": "Pool",
        },
        {
            "label": "Suggested / Budget Crews",
            "value": f"{allocated_n:,} / {total_crews:,}",
            "caption": f"{unallocated_n:,} unallocated (simulated)",
            "badge": "Simulated",
            "severity": "info" if allocated_n > 0 else "moderate",
        },
    ]
    render_kpi_row(kpis)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    rec_title, rec_severity, rec_explanation, rec_evidence = _build_recommendation_card(
        pool_df=pool_df,
        summary=summary,
        total_crews=total_crews,
        is_demo=is_demo,
        include_review_required=include_review_required,
        breakdown=breakdown,
    )
    with st.container(border=True):
        render_panel_header(
            "Top Simulated Planning Suggestion",
            "Generated directly from optimizer output (planning scenario only).",
        )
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
                "Which pool locations rank highest by Priority Score?",
                "Top 10 Zone-Ward locations sorted by weighted Priority Score (0–100).",
                tag="Simulated" if not is_demo else "Demo Data",
            )
            top_bar_df = pd.DataFrame()
            if not pool_df.empty:
                top_bar_df = pool_df.head(10).copy()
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
                    "Priority Score = `50%` Pending Backlog + `30%` Median Age since filing (capped at 90 days) + `20%` 7-Day Inflow.",
                    "Allocates simulated integer crews using the Largest Remainder method.",
                ],
                limitations=[
                    "Simulated crew counts are planning suggestions—not actual deployment or proven waste reduction.",
                ],
            )

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Where is workload high from backlog vs. recent inflow?",
                "Each dot is one Zone-Ward location in the allocation pool.",
                tag="Simulated" if not is_demo else "Demo Data",
            )
            scatter_fig = _build_scatter_chart(pool_df)
            render_chart_or_empty(
                scatter_fig,
                empty_title="No scatter points available",
                empty_message="No pool locations with pending backlog match the selected filters.",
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
            "Suggested Allocation Plan (Simulated)",
            "Sorted by simulated crews suggested first, then descending Priority Score.",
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

    # Guided closing action
    render_investigation_transition("resource_optimizer")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    review_df = (
        plan_df[plan_df["Eligibility Status"] == "Review Required"][REVIEW_TABLE_COLS].copy()
        if not plan_df.empty
        else pd.DataFrame(columns=REVIEW_TABLE_COLS)
    )
    with st.expander(f"Locations Requiring Review ({len(review_df):,})", expanded=False):
        st.caption(
            f"Pending backlog: **{breakdown['review_pending']:,}** ({breakdown['review_pct']:.1f}% of total). "
            f"These locations had zero complaints across all categories in the last "
            f"{config.OPTIMIZER_ACTIVITY_DAYS} calendar days. "
            + (
                f"Currently INCLUDED — **{breakdown['review_crews']:,}** simulated crew(s) suggested for them."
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
                "(normalized to 0–100 within the active allocation pool)."
            ),
            (
                f"**90-Day Age Cap:** Median age since complaint filing is capped at `{config.OPTIMIZER_AGE_CAP_DAYS}` "
                "days inside the priority score. The uncapped `Median Age` is shown in the table."
            ),
            (
                "**Largest Remainder Method:** Converts priority shares into integer simulated crews, "
                "capping each location at its `Pending Complaints`."
            ),
            (
                f"**Windows & Grouping:** Groups by `Zone Name` + `Ward Name` together to keep duplicate "
                f"ward names separate. Uses `{config.OPTIMIZER_INFLOW_DAYS}`-day inflow and "
                f"`{config.OPTIMIZER_ACTIVITY_DAYS}`-day activity checks."
            ),
        ],
        limitations=[
            (
                "**Simulated Suggestions Only:** Crew counts are planning scenarios—not actual "
                "deployment, shift rosters, or proven waste reduction."
            ),
            (
                "**No Closure Dates:** Backlog age is measured from complaint filing date to the "
                "reference date because closure timestamps are not present in `cleaned_data.csv`."
            ),
            (
                "**Inactive / Legacy Backlog:** Stale records under older Zone-Ward names account for "
                "over half of citywide open tickets and are flagged `Review Required`."
            ),
            (
                "**Reference Date & Exclusions:** Defaults to `2026-12-05` because `2026-12-06` is "
                "incomplete; excludes `bbmp ho / non ward` (while `unknown` zone rows stay with 0 pending)."
            ),
        ],
    )
