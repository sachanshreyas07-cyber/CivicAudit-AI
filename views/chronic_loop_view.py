"""Module 01 (Hero): Chronic Loop & Waste Estimator page view."""

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

import config
from components.cards import (
    render_finding_card,
    render_kpi_row,
    render_panel_header,
)
from components.charts import (
    apply_civic_theme,
    build_dual_series_chart,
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
from src.chronic_loop import (
    EXPOSURE_DISCLAIMER,
    analyze_chronic_loops,
    simulate_chronic_exposure,
)

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - surfaced cleanly if plotly is missing
    go = None  # type: ignore[assignment]

_BASIS_MAP: Dict[str, str] = {
    "Unique Days": "unique_days",
    "Total Complaints": "total_complaints",
}


def format_inr(amount: float) -> str:
    """Format a non-negative number using Indian Rupee digit grouping."""
    value = float(amount)
    is_negative = value < 0
    value = abs(value)

    if abs(value - round(value)) >= 0.01:
        int_part, dec_part = f"{value:.2f}".split(".")
        suffix = f".{dec_part}"
    else:
        int_part = str(int(round(value)))
        suffix = ""

    if len(int_part) > 3:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups: List[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        groups.reverse()
        formatted = ",".join(groups) + "," + last_three
    else:
        formatted = int_part

    sign = "-" if is_negative else ""
    return f"{sign}₹{formatted}{suffix}"


def _build_flags_label(row: pd.Series) -> str:
    """Build a short human-readable data quality flag label for a row."""
    flags: List[str] = []
    if bool(row.get("limited_history", False)):
        flags.append("Limited History")
    if bool(row.get("possible_restructuring", False)):
        flags.append("Possible Restructuring")
    burst_days = int(row.get("burst_days", 0))
    if burst_days > 0:
        flags.append(f"Bursts ({burst_days}d)")
    return " · ".join(flags) if flags else "None"


def _get_filter_combos(
    df: pd.DataFrame,
    is_demo: bool,
) -> pd.DataFrame:
    """Extract unique valid (Zone, Ward, Category, Sub Category) combos once per dataset."""
    required = [
        config.COL_ZONE,
        config.COL_WARD,
        config.COL_CATEGORY,
        config.COL_SUBCATEGORY,
    ]
    if not all(col in df.columns for col in required):
        return pd.DataFrame(columns=required)

    cache_key = (id(df), len(df), is_demo)
    if st.session_state.get("_cl_filter_cache_key") == cache_key:
        cached = st.session_state.get("_cl_filter_combos")
        if isinstance(cached, pd.DataFrame):
            return cached

    combos = df[required].dropna().drop_duplicates().copy()
    for col in required:
        combos[col] = combos[col].astype(str).str.strip().str.lower()

    # Mirror backend exclusions so dropdowns only show analyzable locations.
    excluded_zones = {z.strip().lower() for z in config.CHRONIC_EXCLUDED_ZONES}
    excluded_pairs = {
        (z.strip().lower(), w.strip().lower())
        for z, w in config.CHRONIC_EXCLUDED_LOCATIONS
    }
    bad_zone = combos[config.COL_ZONE].isin(excluded_zones)
    bad_pair = pd.Series(False, index=combos.index)
    for ex_zone, ex_ward in excluded_pairs:
        bad_pair = bad_pair | (
            (combos[config.COL_ZONE] == ex_zone)
            & (combos[config.COL_WARD] == ex_ward)
        )
    combos = combos[~(bad_zone | bad_pair)].reset_index(drop=True)

    st.session_state["_cl_filter_cache_key"] = cache_key
    st.session_state["_cl_filter_combos"] = combos
    return combos


def _get_cached_analysis(
    df: pd.DataFrame,
    is_demo: bool,
    zone: str,
    ward: str,
    category: str,
    subcategory: str,
) -> Dict[str, Any]:
    """Run analyze_chronic_loops only when dataset or filter values change."""
    cache_key: Tuple[Any, ...] = (
        id(df),
        len(df),
        is_demo,
        zone,
        ward,
        category,
        subcategory,
    )
    if st.session_state.get("_cl_analysis_key") == cache_key:
        cached = st.session_state.get("_cl_analysis_result")
        if isinstance(cached, dict):
            return cached

    result = analyze_chronic_loops(
        df,
        zone=zone,
        ward=ward,
        category=category,
        subcategory=subcategory,
    )
    st.session_state["_cl_analysis_key"] = cache_key
    st.session_state["_cl_analysis_result"] = result
    return result


def _ensure_valid_selection(state_key: str, options: List[str], default_value: str) -> None:
    """Reset a selectbox session value if cascading filters removed the previous choice."""
    current = st.session_state.get(state_key)
    if current not in options:
        st.session_state[state_key] = default_value


def _reset_chronic_filters() -> None:
    """Reset Chronic Loop filter dropdowns back to All."""
    st.session_state["cl_zone"] = "All Zones"
    st.session_state["cl_ward"] = "All Wards"
    st.session_state["cl_category"] = "All Categories"
    st.session_state["cl_subcategory"] = "All Subcategories"


def _explain_top_groups(ranking_df: pd.DataFrame) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Top 10 Persistent Groups chart."""
    how_it_helps = (
        "Helps officers pinpoint which exact ward and subcategory show repeated complaint days "
        "so inspections focus on potential long-term maintenance needs rather than one-off tickets."
    )
    if ranking_df is None or ranking_df.empty:
        return (
            "No complaint groups matched the active filters and complete calendar months.",
            how_it_helps,
            "No targeted field inspection can be recommended from this selection.",
        )

    top = ranking_df.iloc[0]
    ward = str(top[config.COL_WARD])
    zone = str(top[config.COL_ZONE])
    subcat = str(top[config.COL_SUBCATEGORY])
    days = int(top["unique_days"])
    rec_months = int(top["recurring_months"])
    chronicity = float(top["monthly_chronicity_index"])

    if len(ranking_df) >= 2 and int(ranking_df.iloc[1]["unique_days"]) == days:
        tie_note = " (tied on distinct complaint days)"
    else:
        tie_note = ""

    insight = (
        f"'{ward} ({zone}) · {subcat}' ranks #1{tie_note} with {days:,} distinct complaint days "
        f"across {rec_months} recurring month(s) (Chronicity Index: {chronicity:.1f}%)."
    )
    if rec_months >= 1:
        action = (
            f"Prioritise '{ward} · {subcat}' for a field verification check to confirm whether "
            "complaints come from the same physical asset or separate incidents."
        )
    else:
        action = (
            "None of the displayed groups reached the recurring threshold (2+ distinct days per month). "
            "Monitor normal service queues instead of launching chronic-loop inspections."
        )
    return insight, how_it_helps, action


def _explain_monthly_trend(monthly_trend_df: pd.DataFrame) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Monthly Active vs Recurring Groups chart."""
    how_it_helps = (
        "Shows whether recurring complaint groups are rising, steady, or falling over time "
        "relative to all active groups, helping leadership judge whether repeat issues are growing."
    )
    if monthly_trend_df is None or monthly_trend_df.empty:
        return (
            "Not enough complete calendar months to compare active and recurring groups.",
            how_it_helps,
            "Switch to a dataset with complete calendar months before tracking monthly recurrence.",
        )

    peak_idx = monthly_trend_df["recurring_groups"].idxmax()
    peak_month = str(monthly_trend_df.loc[peak_idx, "year_month"])
    peak_rec = int(monthly_trend_df.loc[peak_idx, "recurring_groups"])
    peak_act = int(monthly_trend_df.loc[peak_idx, "active_groups"])
    share_pct = safe_pct(peak_rec, peak_act)

    if peak_rec == 0:
        return (
            f"Across {len(monthly_trend_df)} complete month(s), zero groups reached the recurring threshold (2+ distinct days in a month).",
            how_it_helps,
            "No chronic monthly escalation appears in the selected data; continue routine monitoring.",
        )

    insight = (
        f"Recurring groups peaked in {peak_month} at {peak_rec:,} out of {peak_act:,} active groups "
        f"({share_pct:.1f}%)."
    )
    action = (
        f"Review what changed around {peak_month} (for example, seasonal rain or reporting spikes) "
        "and check whether the latest month remains elevated."
    )
    return insight, how_it_helps, action


def _build_top_groups_bar_chart(ranking_df: pd.DataFrame) -> Optional["go.Figure"]:
    """Build horizontal bar chart of Top 10 persistent groups in exact backend rank order."""
    if go is None or ranking_df is None or ranking_df.empty:
        return None

    top_df = ranking_df.head(10).copy()
    labels: List[str] = []
    custom_data: List[List[Any]] = []
    for _, row in top_df.iterrows():
        ward = str(row[config.COL_WARD])
        subcat = str(row[config.COL_SUBCATEGORY])
        short_sub = subcat if len(subcat) <= 28 else subcat[:25] + "..."
        labels.append(f"#{int(row['rank'])} {ward} · {short_sub}")

        med_gap = row["median_gap_days"]
        gap_text = "N/A (1 day)" if pd.isna(med_gap) else f"{float(med_gap):.1f} days"
        custom_data.append(
            [
                str(row[config.COL_ZONE]),
                ward,
                str(row[config.COL_CATEGORY]),
                subcat,
                int(row["total_complaints"]),
                gap_text,
                float(row["monthly_chronicity_index"]),
                int(row["recurring_months"]),
                int(row["burst_days"]),
                _build_flags_label(row),
            ]
        )

    fig = go.Figure(
        data=[
            go.Bar(
                x=top_df["unique_days"].tolist(),
                y=labels,
                orientation="h",
                marker=dict(color=THEME["accent"], line=dict(width=0)),
                customdata=custom_data,
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[0]})<br>"
                    "%{customdata[2]} · %{customdata[3]}<br>"
                    "Distinct Days: <b>%{x:,}</b> | Complaints: %{customdata[4]:,}<br>"
                    "Recurring Months: %{customdata[7]} | Chronicity: %{customdata[6]:.1f}%<br>"
                    "Median Gap: %{customdata[5]} | Burst Days: %{customdata[8]}<br>"
                    "Flags: %{customdata[9]}<extra></extra>"
                ),
            )
        ]
    )
    apply_civic_theme(fig, height=320, x_title="Distinct Complaint Days", y_title="Rank · Ward & Issue")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def _render_priority_investigation(
    ranking_df: pd.DataFrame,
    selected_months: int,
) -> None:
    """Render the Priority Investigation card for the highest-ranked recurring group."""
    if ranking_df is None or ranking_df.empty:
        render_empty_state(
            "No recurring group available for priority inspection",
            "No complaint groups matched the active filters and complete calendar months.",
            min_height_px=120,
        )
        return

    recurring_only = ranking_df[ranking_df["recurring_months"] >= 1]
    if recurring_only.empty:
        render_empty_state(
            "No recurring groups met the monthly threshold",
            "Groups in this selection appeared on fewer than 2 distinct days in every complete month.",
            min_height_px=120,
        )
        return

    top = recurring_only.iloc[0]
    zone = str(top[config.COL_ZONE])
    ward = str(top[config.COL_WARD])
    category = str(top[config.COL_CATEGORY])
    subcategory = str(top[config.COL_SUBCATEGORY])
    chronicity = float(top["monthly_chronicity_index"])
    rec_months = int(top["recurring_months"])
    unique_days = int(top["unique_days"])
    total_complaints = int(top["total_complaints"])
    burst_days = int(top["burst_days"])
    med_gap = top["median_gap_days"]
    gap_text = "Unavailable (single day)" if pd.isna(med_gap) else f"{float(med_gap):.1f} days"
    flags_label = _build_flags_label(top)

    severity = "critical" if chronicity >= 75 else ("moderate" if chronicity >= 40 else "info")

    explanation = (
        f"Highest-ranked recurring pattern in {ward} ({zone}): '{category} · {subcategory}'. "
        f"Recorded on {unique_days:,} distinct days ({total_complaints:,} total tickets) across "
        f"{rec_months} of {selected_months} complete months (Chronicity Index: {chronicity:.1f}%, "
        f"median distinct-day gap: {gap_text}). "
        "Recommended next step: schedule a field verification check to assess whether complaints "
        "stem from a shared physical issue or separate incidents, and review closure remarks. "
        "This pattern does not confirm a failed repair."
    )
    evidence_parts = [
        f"Date Range: {top['first_date']} to {top['last_date']}",
        f"Burst Days (≥{config.CHRONIC_BURST_DAY_THRESHOLD} tickets/day): {burst_days}",
        f"Flags: {flags_label}",
    ]
    render_finding_card(
        title=f"#{int(top['rank'])} Priority Inspection Candidate · {ward} — {subcategory}",
        severity=severity,
        explanation=explanation,
        evidence="  |  ".join(evidence_parts),
    )


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Chronic Loop & Waste Estimator page."""
    spec = PAGE_MAP["chronic_loop"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    has_df = df is not None and not df.empty
    tag_label = (
        "Synthetic Demo Mode"
        if is_demo
        else ("Real Historical Data" if has_df else "Awaiting Data")
    )

    # 1. Header & 2. Purpose
    render_page_header(
        spec.title,
        "Helps officers find ward-category issues that repeatedly resurface across months and explore scenario-based rework exposure.",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    if not has_df or df is None:
        render_empty_state(
            "Awaiting grievance dataset",
            "Load cleaned_data.csv in data/processed/ or enable Demo Mode to inspect this view.",
            min_height_px=220,
        )
        return

    # Initialize simulator state before reading so KPI cards stay in sync with controls below.
    if "cl_unit_cost" not in st.session_state:
        st.session_state["cl_unit_cost"] = float(config.DEFAULT_UNIT_COST_INR)
    if "cl_exposure_basis" not in st.session_state:
        st.session_state["cl_exposure_basis"] = "Unique Days"

    # Cascading filters: Zone -> Ward -> Category -> Subcategory + Reset
    combos = _get_filter_combos(df, is_demo=is_demo)
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.0, 1.0, 1.0, 1.0, 0.5], gap="medium")

        zone_options = ["All Zones"] + sorted(combos[config.COL_ZONE].unique().tolist())
        _ensure_valid_selection("cl_zone", zone_options, "All Zones")
        with c1:
            zone = st.selectbox("Zone", zone_options, key="cl_zone")

        ward_pool = combos if zone == "All Zones" else combos[combos[config.COL_ZONE] == zone]
        ward_options = ["All Wards"] + sorted(ward_pool[config.COL_WARD].unique().tolist())
        _ensure_valid_selection("cl_ward", ward_options, "All Wards")
        with c2:
            ward = st.selectbox("Ward", ward_options, key="cl_ward")

        cat_pool = ward_pool if ward == "All Wards" else ward_pool[ward_pool[config.COL_WARD] == ward]
        cat_options = ["All Categories"] + sorted(cat_pool[config.COL_CATEGORY].unique().tolist())
        _ensure_valid_selection("cl_category", cat_options, "All Categories")
        with c3:
            category = st.selectbox("Category", cat_options, key="cl_category")

        sub_pool = cat_pool if category == "All Categories" else cat_pool[cat_pool[config.COL_CATEGORY] == category]
        sub_options = ["All Subcategories"] + sorted(sub_pool[config.COL_SUBCATEGORY].unique().tolist())
        _ensure_valid_selection("cl_subcategory", sub_options, "All Subcategories")
        with c4:
            subcategory = st.selectbox("Subcategory", sub_options, key="cl_subcategory")
        with c5:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="cl_reset", on_click=_reset_chronic_filters, width="stretch")

    # Run backend analysis once per dataset/filter combination.
    result = _get_cached_analysis(
        df,
        is_demo=is_demo,
        zone=zone,
        ward=ward,
        category=category,
        subcategory=subcategory,
    )
    ranking_df: pd.DataFrame = result["ranking_df"]
    monthly_trend_df: pd.DataFrame = result["monthly_trend_df"]
    summary: Dict[str, Any] = result["summary"]

    # Show selected analysis period and honest status notes.
    start_m = summary.get("selected_start_month")
    end_m = summary.get("selected_end_month")
    sel_months = int(summary.get("selected_complete_months", 0))
    excluded_b = summary.get("excluded_boundary_months", [])
    excluded_loc = int(summary.get("excluded_location_rows", 0))

    if sel_months > 0 and start_m and end_m:
        excl_text = f" · Excluded incomplete boundary month(s): {', '.join(excluded_b)}" if excluded_b else ""
        st.caption(
            f"Analysis Period: **{start_m} to {end_m}** ({sel_months} complete calendar months){excl_text}"
            f" · Excluded non-field/unknown location rows: {excluded_loc:,}"
        )
    else:
        st.warning(
            "Insufficient complete calendar months in the active dataset to compute recurring "
            "chronic loop metrics."
            + (f" Incomplete boundary month(s) excluded: {', '.join(excluded_b)}." if excluded_b else "")
            + (" Synthetic Demo Mode only spans a partial month; switch off Demo Mode for real historical data." if is_demo else "")
        )

    # Read current simulator assumptions and compute dynamic hypothetical exposure.
    unit_cost = max(0.0, float(st.session_state.get("cl_unit_cost", config.DEFAULT_UNIT_COST_INR)))
    basis_label = str(st.session_state.get("cl_exposure_basis", "Unique Days"))
    if basis_label not in _BASIS_MAP:
        basis_label = "Unique Days"
    basis_key = _BASIS_MAP[basis_label]
    exposure = simulate_chronic_exposure(ranking_df, unit_cost_inr=unit_cost, basis=basis_key)

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # 2. Three KPI cards
    kpis = [
        {
            "label": "Complaints Analysed",
            "value": f"{int(summary['total_complaints']):,}",
            "caption": f"{int(summary['total_groups']):,} groups across {sel_months} complete months",
            "badge": "Demo" if is_demo else "Live",
        },
        {
            "label": "Groups with Recurring Complaints",
            "value": f"{int(summary['recurring_groups']):,}",
            "caption": f"≥ {config.CHRONIC_RECURRING_MIN_DAYS_PER_MONTH} distinct complaint days in a month",
            "badge": "Live" if not is_demo else "Demo",
            "severity": "moderate" if summary["recurring_groups"] > 0 else "low",
        },
        {
            "label": "Hypothetical Exposure",
            "value": format_inr(exposure["estimated_exposure_inr"]),
            "caption": (
                f"Assumed {format_inr(unit_cost)} / unit · Basis: {basis_label} "
                f"({int(exposure['total_exposure_units']):,} units) · Not verified spend"
            ),
            "badge": "Hypothetical",
        },
    ]
    render_kpi_row(kpis)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 3. Dynamic Priority Investigation card
    with st.container(border=True):
        render_panel_header(
            "Priority Investigation Candidate",
            "Highest-ranked recurring complaint group for targeted field verification (non-causal).",
            tag="Dynamic Rank #1",
        )
        _render_priority_investigation(ranking_df, selected_months=sel_months)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 4. Two side-by-side Plotly charts with full explainability
    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            render_panel_header(
                "Which specific ward-issue groups keep coming back most often?",
                "Shows the top 10 ranked groups; longer bars mean complaints appeared on more separate calendar days (hover for full details).",
                tag="Live Engine" if not is_demo else "Demo",
            )
            top_fig = _build_top_groups_bar_chart(ranking_df)
            render_chart_or_empty(
                top_fig,
                empty_title="No persistent groups in selection",
                empty_message="Adjust filters or ensure complete calendar months are available.",
                height_px=280,
            )
            tg_insight, tg_helps, tg_action = _explain_top_groups(ranking_df)
            render_chart_explanation(tg_insight, tg_helps, tg_action)
            render_how_calculated(
                [
                    "Groups complaints by `Zone Name + Ward Name + Category + Sub Category` using distinct calendar days.",
                    "Ranked descending by recurring months (≥2 distinct days in a month), then distinct days, then total complaints.",
                ],
                limitations=[
                    "Potential recurrence does not prove the same physical asset failed repeatedly without asset IDs or GPS pins.",
                ],
            )

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Are recurring complaint groups rising or falling month by month?",
                "Compares all active groups (solid blue) against recurring groups (dashed amber) across complete calendar months.",
                tag="Live Engine" if not is_demo else "Demo",
            )
            trend_fig = build_dual_series_chart(
                monthly_trend_df,
                x_col="year_month",
                y1_col="active_groups",
                y2_col="recurring_groups",
                name1="Active Groups",
                name2="Recurring Groups",
                height=320,
                x_title="Calendar Month",
                y_title="Number of Groups",
            )
            render_chart_or_empty(
                trend_fig,
                empty_title="Monthly trend unavailable",
                empty_message="Complete calendar months are required to render monthly recurrence.",
                height_px=280,
            )
            mt_insight, mt_helps, mt_action = _explain_monthly_trend(monthly_trend_df)
            render_chart_explanation(mt_insight, mt_helps, mt_action)
            render_how_calculated(
                [
                    "An active group has ≥1 complaint in a month; a recurring group has ≥2 distinct complaint days in that month.",
                    "Incomplete boundary months are excluded so partial months do not look like false drops.",
                ],
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Interactive Exposure Simulator
    with st.container(border=True):
        render_panel_header(
            "Interactive Exposure Simulator",
            "Hypothetical exposure only — NOT verified expenditure or confirmed financial waste.",
            tag="Assumption-Only",
        )
        sim_c1, sim_c2, sim_c3 = st.columns([1.2, 1.4, 1.6], gap="medium")
        with sim_c1:
            sim_cost = st.number_input(
                "Assumed Unit Cost (INR)",
                min_value=0.0,
                step=250.0,
                key="cl_unit_cost",
            )
        with sim_c2:
            sim_basis_label = st.radio(
                "Calculation Basis",
                ["Unique Days", "Total Complaints"],
                horizontal=True,
                key="cl_exposure_basis",
            )
        sim_basis_key = _BASIS_MAP.get(sim_basis_label, "unique_days")
        sim_result = simulate_chronic_exposure(
            ranking_df,
            unit_cost_inr=float(sim_cost),
            basis=sim_basis_key,
        )
        with sim_c3:
            basis_formula = (
                "max(unique_days - 1, 0)"
                if sim_basis_key == "unique_days"
                else "max(total_complaints - 1, 0)"
            )
            st.markdown(
                f"**Estimated Hypothetical Exposure:** {format_inr(sim_result['estimated_exposure_inr'])}\n\n"
                f"Repeat units: `{int(sim_result['total_exposure_units']):,}` using `{basis_formula}` "
                f"× {format_inr(float(sim_cost))}/unit."
            )
        st.caption(EXPOSURE_DISCLAIMER)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 6. Ranked table (Top 10 default, Show All checkbox, CSV download)
    with st.container(border=True):
        render_panel_header(
            "Ranked Persistent Complaint Groups",
            "Sorted by recurring months, distinct complaint days, and total complaints (descending).",
            tag=f"{len(ranking_df):,} Groups",
        )

        if ranking_df is None or ranking_df.empty:
            render_empty_state(
                "No ranked groups to display",
                "Adjust filters or ensure complete calendar months are available.",
                min_height_px=150,
            )
        else:
            t_col1, t_col2 = st.columns([3, 1.2], gap="small")
            with t_col1:
                show_all = st.checkbox(
                    f"Show All ({len(ranking_df):,} rows)",
                    value=False,
                    key="cl_show_all",
                )

            # Recompute per-row hypothetical exposure cleanly from active simulator settings.
            basis_col = "unique_days" if sim_basis_key == "unique_days" else "total_complaints"
            full_table = pd.DataFrame(
                {
                    "Rank": ranking_df["rank"],
                    "Zone": ranking_df[config.COL_ZONE],
                    "Ward": ranking_df[config.COL_WARD],
                    "Subcategory": ranking_df[config.COL_SUBCATEGORY],
                    "Complaints": ranking_df["total_complaints"],
                    "Unique Days": ranking_df["unique_days"],
                    "Median Gap (Days)": ranking_df["median_gap_days"].round(1),
                    "Chronicity (%)": ranking_df["monthly_chronicity_index"].round(1),
                    "Exposure (INR)": (
                        (ranking_df[basis_col] - 1).clip(lower=0) * float(sim_cost)
                    ).round(0),
                    "Data Quality Flags": ranking_df.apply(_build_flags_label, axis=1),
                }
            )

            with t_col2:
                csv_bytes = full_table.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download CSV",
                    data=csv_bytes,
                    file_name="chronic_loop_ranked_groups.csv",
                    mime="text/csv",
                    key="cl_download_csv",
                )

            display_table = full_table if show_all else full_table.head(10)
            render_data_table(
                display_table,
                column_config={
                    "Exposure (INR)": st.column_config.NumberColumn(format="₹%.0f"),
                    "Chronicity (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Median Gap (Days)": st.column_config.NumberColumn(format="%.1f"),
                },
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 7. Collapsed Methodology & Limitations
    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "**Grouping & Time Window:** Groups complaints by `Zone Name + Ward Name + Category + Sub Category` using calendar-day precision. Defaults to the latest 12 complete calendar months (excluding incomplete boundary months) and excludes `bbmp ho / non ward` and `unknown` zones.",
            "**Recurring Months:** A month counts as recurring when a group has at least 2 distinct complaint days in that month.",
            "**Monthly Chronicity Index:** `100 × recurring_months / selected_complete_months` (zero-report months remain in the denominator).",
            "**Median Gap:** Median calendar-day gap between *distinct* complaint days inside a group (`NaN` when only 1 unique day exists).",
            "**Ranking Order:** Sorted descending by `recurring_months`, then `unique_days`, then `total_complaints`.",
            "**Hypothetical Exposure Formula:** Multiplies repeat units—either `max(unique_days - 1, 0)` (default, burst-resistant) or `max(total_complaints - 1, 0)`—by your editable assumed unit cost in INR.",
        ],
        limitations=[
            "**Not Verified Expenditure:** All financial figures are hypothetical scenario estimates based on user-configured unit-cost assumptions, NOT audited municipal spend, verified waste, or confirmed repair expense.",
            "**Missing Asset IDs & Closure Dates:** Without pole/road/drain IDs, GPS coordinates, or closure timestamps, repeated complaints in the same ward and subcategory cannot prove they relate to the same physical asset or a failed repair.",
            "**Same-Day Complaint Bursts:** Days with 5+ tickets in a group are flagged as bursts because mass reporting or citizen drives inflate raw ticket counts; the default `Unique Days` exposure basis reduces this distortion.",
            "**Limited Location History:** Locations active in fewer than 6 months (within a 12-month window) are flagged `Limited History` because short observation spans can exaggerate or hide chronicity.",
            "**Historical Zone Restructuring:** Legacy and reorganized zones are never merged automatically. Wards appearing across multiple zones or zones with incomplete active spans are flagged `Possible Restructuring`.",
            "**Data Completeness:** Missing interior calendar days and historical shifts in complaint logging volume may affect trend comparisons.",
        ],
    )
