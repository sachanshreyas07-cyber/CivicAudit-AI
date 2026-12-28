"""Module 01 (Hero): Chronic Loop & Waste Estimator page view."""

from html import escape
from typing import Any, Dict, List, Optional, Tuple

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
    build_dual_series_chart,
    render_chart_or_empty,
)
from components.explain import (
    get_issue_limitation,
    humanize_issue_label,
    render_chart_explanation,
    render_how_calculated,
    safe_pct,
)
from components.layout import (
    format_month_range,
    get_view_mode,
    render_filter_mismatch_notice,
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
    fig.update_xaxes(showgrid=True, gridcolor=THEME["border"])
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


def _format_month_full(ym_str: Optional[str]) -> str:
    """Format 'YYYY-MM' as 'Dec 2025' safely."""
    if not ym_str:
        return ""
    try:
        return pd.Period(str(ym_str), freq="M").strftime("%b %Y")
    except Exception:
        return str(ym_str)


def _format_period_range(start_m: Optional[str], end_m: Optional[str]) -> str:
    """Format start/end YYYY-MM into a human-readable period range."""
    if not start_m or not end_m:
        return "Period unavailable"
    if str(start_m) == str(end_m):
        return _format_month_full(start_m)
    return f"{_format_month_full(start_m)} – {_format_month_full(end_m)}"


def _get_daily_counts_for_window(
    df: pd.DataFrame,
    zone: str,
    ward: str,
    category: str,
    subcategory: str,
    start_m: str,
    end_m: str,
) -> pd.Series:
    """Return a Series indexed by every calendar day in start_m..end_m with actual complaint counts."""
    start_day = pd.Period(str(start_m), freq="M").start_time.floor("D")
    end_day = pd.Period(str(end_m), freq="M").end_time.floor("D")
    all_days = pd.date_range(start=start_day, end=end_day, freq="D")

    work = df[[config.COL_ZONE, config.COL_WARD, config.COL_CATEGORY, config.COL_SUBCATEGORY, config.COL_CREATED_AT]].copy()
    work[config.COL_CREATED_AT] = pd.to_datetime(work[config.COL_CREATED_AT], errors="coerce")
    work = work.dropna(subset=[config.COL_CREATED_AT])
    work["day"] = work[config.COL_CREATED_AT].dt.floor("D")
    work = work[(work["day"] >= start_day) & (work["day"] <= end_day)]

    for col, val, all_lbl in [
        (config.COL_ZONE, zone, "All Zones"),
        (config.COL_WARD, ward, "All Wards"),
        (config.COL_CATEGORY, category, "All Categories"),
        (config.COL_SUBCATEGORY, subcategory, "All Subcategories"),
    ]:
        if val != all_lbl:
            work = work[work[col].astype(str).str.strip().str.lower() == str(val).strip().lower()]

    if work.empty:
        return pd.Series(0, index=all_days, dtype=int)

    counts = work.groupby("day").size()
    return counts.reindex(all_days, fill_value=0).astype(int)


def _build_daily_calendar_heatmap(daily_series: pd.Series) -> Optional["go.Figure"]:
    """Build a GitHub-style Mon-Sun daily complaint calendar heatmap using THEME tokens."""
    if go is None or daily_series is None or daily_series.empty:
        return None

    start_day = daily_series.index.min()
    end_day = daily_series.index.max()
    # Align grid to Monday of the first week through Sunday of the last week.
    grid_start = start_day - pd.Timedelta(days=start_day.weekday())
    grid_end = end_day + pd.Timedelta(days=(6 - end_day.weekday()))
    total_weeks = int(((grid_end - grid_start).days + 1) // 7)

    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    z_grid = [[None for _ in range(total_weeks)] for _ in range(7)]
    text_grid = [["" for _ in range(total_weeks)] for _ in range(7)]

    for day, count in daily_series.items():
        offset = int((day - grid_start).days)
        w_idx = offset // 7
        d_idx = offset % 7
        cnt = int(count)
        z_grid[d_idx][w_idx] = cnt
        word = "complaint" if cnt == 1 else "complaints"
        text_grid[d_idx][w_idx] = f"<b>{day.strftime('%a, %d %b %Y')}</b><br>{cnt:,} {word}"

    # Place one month tick label at the first week containing day 1 (or grid_start).
    tick_vals: List[int] = []
    tick_labels: List[str] = []
    seen_months = set()
    for day in daily_series.index:
        ym = (day.year, day.month)
        if ym not in seen_months:
            seen_months.add(ym)
            w_idx = int((day - grid_start).days) // 7
            tick_vals.append(w_idx)
            tick_labels.append(day.strftime("%b"))

    max_val = max(1, int(daily_series.max()))
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_grid,
                x=list(range(total_weeks)),
                y=weekdays,
                text=text_grid,
                hovertemplate="%{text}<extra></extra>",
                colorscale=[
                    [0.0, THEME["bg_surface"]],
                    [0.01, "#0C4A6E"],
                    [0.45, THEME["accent_muted"]],
                    [1.0, THEME["accent"]],
                ],
                zmin=0,
                zmax=max_val,
                showscale=False,
                xgap=3,
                ygap=3,
            )
        ]
    )
    fig.update_layout(
        height=205,
        margin=dict(l=40, r=8, t=26, b=8),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        side="top",
        tickmode="array",
        tickvals=tick_vals,
        ticktext=tick_labels,
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    return fig


def _build_monthly_complaints_chart(monthly_trend_df: pd.DataFrame) -> Optional["go.Figure"]:
    """Build a compact monthly complaint count bar chart for progressive disclosure."""
    if go is None or monthly_trend_df is None or monthly_trend_df.empty:
        return None

    labels = [
        pd.Period(str(m), freq="M").strftime("%b %y")
        for m in monthly_trend_df["year_month"].tolist()
    ]
    counts = [int(v) for v in monthly_trend_df["total_complaints"].tolist()]
    bursts = [int(v) for v in monthly_trend_df["burst_days"].tolist()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                customdata=bursts,
                marker=dict(color=THEME["accent"], line=dict(width=0)),
                hovertemplate="<b>%{x}</b><br>%{y:,} complaints<br>High-volume days (5+): %{customdata}<extra></extra>",
            )
        ]
    )
    apply_civic_theme(fig, height=230, x_title="", y_title="Complaints")
    fig.update_xaxes(showgrid=False)
    return fig


def _build_exec_narrative(
    monthly_trend_df: pd.DataFrame,
    subcategory: str,
    sel_months: int,
    is_single_group: bool,
) -> Tuple[str, str, str]:
    """Generate dynamic (question, subtitle, recommended_action) from actual trend data.

    Compares the latest 3 complete months against the preceding 3 complete months
    when at least 6 complete months are available, and distinguishes recent trend
    from peak-to-latest change. Refers to recorded complaints, not confirmed
    recurring physical failures.
    """
    if monthly_trend_df is None or monthly_trend_df.empty or sel_months <= 0:
        return (
            "How has complaint reporting changed?",
            "Not enough complete calendar months to assess trends yet.",
            "Switch to historical records or broaden filters to review complete monthly trends.",
        )

    if not is_single_group:
        return (
            "Which civic issues keep coming back?",
            "Select a single ward and issue to inspect its daily recorded complaints.",
            "Focus field checks on the highest-ranked groups of recorded complaints first.",
        )

    issue_label = humanize_issue_label(subcategory)
    counts = [int(c) for c in monthly_trend_df["total_complaints"].tolist()]
    months = [str(m) for m in monthly_trend_df["year_month"].tolist()]
    active_months = 0
    for c in counts:
        if c > 0:
            active_months += 1

    month_word = "month" if sel_months == 1 else "months"
    if active_months == sel_months:
        persistence = f"In all {sel_months} {month_word}"
    else:
        persistence = f"In {active_months} of {sel_months} {month_word}"

    question = "How has complaint reporting changed?"
    peak_val = max(counts)
    peak_idx = counts.index(peak_val)
    peak_name = pd.Period(months[peak_idx], freq="M").strftime("%b %Y")
    latest_val = counts[-1]
    latest_name = pd.Period(months[-1], freq="M").strftime("%b %Y")

    has_peak_decline = False
    peak_drop_pct = 0.0
    peak_note = ""
    if peak_val > 0 and peak_idx < len(counts) - 1:
        peak_drop_pct = ((peak_val - latest_val) / peak_val) * 100.0
        has_peak_decline = peak_drop_pct >= 20.0
        peak_note = (
            f"down {peak_drop_pct:.0f}% from the {peak_name} peak "
            f"({peak_val:,} to {latest_val:,})"
        )
    elif peak_val > 0 and peak_idx == len(counts) - 1:
        peak_note = f"latest month ({latest_name}, {latest_val:,}) is the period peak"

    # Compare latest 3 complete months against preceding 3 when >= 6 months exist.
    if len(counts) >= 6:
        recent_3 = sum(counts[-3:])
        prev_3 = sum(counts[-6:-3])
        recent_range = (
            f"{pd.Period(months[-3], freq='M').strftime('%b')}–"
            f"{pd.Period(months[-1], freq='M').strftime('%b %Y')}"
        )
        prev_range = (
            f"{pd.Period(months[-6], freq='M').strftime('%b')}–"
            f"{pd.Period(months[-4], freq='M').strftime('%b %Y')}"
        )

        if prev_3 == 0:
            if recent_3 > 0:
                subtitle = (
                    f"{persistence}. Recent 3 months ({recent_range}: {recent_3:,} recorded) "
                    f"rose from 0 in {prev_range}."
                )
                action = (
                    "Inspect affected locations and review recorded complaints "
                    "where reporting recently resumed."
                )
            else:
                subtitle = (
                    f"{persistence}. Zero complaints were recorded across the latest "
                    "6 complete months."
                )
                action = (
                    "Verify reporting activity and ticket status rather than assuming "
                    "the issue is resolved."
                )
            return question, subtitle, action

        recent_change_pct = ((recent_3 - prev_3) / prev_3) * 100.0
        if recent_change_pct >= 15.0:
            if has_peak_decline:
                subtitle = (
                    f"{persistence}. Recent 3 months rose {recent_change_pct:.0f}% vs preceding 3 "
                    f"({recent_range}: {recent_3:,} vs {prev_range}: {prev_3:,}), "
                    f"though {latest_name} is {peak_note}."
                )
                action = (
                    "Monitor recorded complaints closely; recent reporting rose even though "
                    "monthly counts remain below the earlier peak."
                )
            else:
                subtitle = (
                    f"{persistence}. Recent 3 months rose {recent_change_pct:.0f}% vs preceding 3 "
                    f"({recent_range}: {recent_3:,} vs {prev_range}: {prev_3:,})."
                )
                action = (
                    "Inspect affected locations and review recorded complaints where "
                    "recent reporting is rising."
                )
            return question, subtitle, action

        if recent_change_pct <= -15.0:
            extra_peak = f" {latest_name} is {peak_note}." if has_peak_decline else ""
            subtitle = (
                f"{persistence}. Recent 3 months fell {abs(recent_change_pct):.0f}% vs preceding 3 "
                f"({recent_range}: {recent_3:,} vs {prev_range}: {prev_3:,}).{extra_peak}"
            )
            action = (
                "Review recent maintenance records and verify whether lower recorded "
                "complaints persist (lower counts do not confirm resolution)."
            )
            return question, subtitle, action

        # Mixed / steady recent 3 months (-15% to +15%)
        if has_peak_decline:
            subtitle = (
                f"{persistence}. Recent 3 months stayed close to the preceding 3 "
                f"({recent_change_pct:+.0f}%: {recent_3:,} vs {prev_3:,}), "
                f"while {latest_name} is {peak_note}."
            )
            action = (
                "Monitor recorded complaints to check whether the lower level after "
                "the earlier peak holds."
            )
        else:
            subtitle = (
                f"{persistence}. Recent 3 months stayed close to the preceding 3 "
                f"({recent_change_pct:+.0f}%: {recent_3:,} vs {prev_3:,})."
            )
            action = (
                "Verify whether recorded complaints reflect ongoing field issues or "
                "separate incidents."
            )
        return question, subtitle, action

    # Fewer than 6 complete months: avoid a 3-vs-3 comparison and stay honest.
    if len(counts) == 1:
        subtitle = (
            f"{persistence}. Only 1 complete month is available "
            f"({latest_name}: {latest_val:,} recorded complaints)."
        )
        action = "Gather more complete months of recorded complaints before judging trend direction."
        return question, subtitle, action

    if has_peak_decline:
        subtitle = (
            f"{persistence}. Fewer than 6 complete months are available for a 3-month comparison; "
            f"{latest_name} is {peak_note}."
        )
        action = (
            "Gather more complete months before concluding whether the decline "
            "in recorded complaints persists."
        )
        return question, subtitle, action

    if peak_val > 0 and peak_idx == len(counts) - 1 and latest_val > counts[0]:
        subtitle = (
            f"{persistence}. Fewer than 6 complete months are available for a 3-month comparison; "
            f"{latest_name} reached a period high of {latest_val:,} recorded complaints."
        )
        action = "Monitor recorded complaints closely and gather more complete months of history."
        return question, subtitle, action

    subtitle = (
        f"{persistence}. Fewer than 6 complete months are available for a 3-month comparison."
    )
    action = "Gather more complete months of recorded complaints before judging trend direction."
    return question, subtitle, action


def _render_filter_controls(combos: pd.DataFrame) -> Tuple[str, str, str, str]:
    """Render cascading Zone -> Ward -> Category -> Subcategory filters sharing cl_* keys."""
    zone_options = ["All Zones"] + sorted(combos[config.COL_ZONE].unique().tolist())
    _ensure_valid_selection("cl_zone", zone_options, "All Zones")
    zone = st.selectbox("Zone", zone_options, key="cl_zone")

    ward_pool = combos if zone == "All Zones" else combos[combos[config.COL_ZONE] == zone]
    ward_options = ["All Wards"] + sorted(ward_pool[config.COL_WARD].unique().tolist())
    _ensure_valid_selection("cl_ward", ward_options, "All Wards")
    ward = st.selectbox("Ward", ward_options, key="cl_ward")

    cat_pool = ward_pool if ward == "All Wards" else ward_pool[ward_pool[config.COL_WARD] == ward]
    cat_options = ["All Categories"] + sorted(cat_pool[config.COL_CATEGORY].unique().tolist())
    _ensure_valid_selection("cl_category", cat_options, "All Categories")
    category = st.selectbox("Category", cat_options, key="cl_category")

    sub_pool = cat_pool if category == "All Categories" else cat_pool[cat_pool[config.COL_CATEGORY] == category]
    sub_options = ["All Subcategories"] + sorted(sub_pool[config.COL_SUBCATEGORY].unique().tolist())
    _ensure_valid_selection("cl_subcategory", sub_options, "All Subcategories")
    subcategory = st.selectbox("Subcategory", sub_options, key="cl_subcategory")

    st.button("Reset", key="cl_reset", on_click=_reset_chronic_filters, width="stretch")
    return zone, ward, category, subcategory


def _render_cost_simulator(ranking_df: pd.DataFrame) -> Tuple[float, str]:
    """Render the shared assumption-based exposure simulator controls."""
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
        units_n = int(sim_result["total_exposure_units"])
        unit_word = "unit" if units_n == 1 else "units"
        if sim_basis_key == "unique_days":
            basis_plain = "extra reporting days after the first day in each group"
        else:
            basis_plain = "extra recorded complaints after the first complaint in each group"
        st.markdown(
            f"**Hypothetical Cost Scenario:** {format_inr(sim_result['estimated_exposure_inr'])}\n\n"
            f"Counts **{units_n:,}** repeat {unit_word} ({basis_plain}) × "
            f"{format_inr(float(sim_cost))} assumed cost per unit. "
            "This is a what-if illustration, not actual spending."
        )
    st.caption(EXPOSURE_DISCLAIMER)
    return float(sim_cost), sim_basis_key


def _render_ranked_table_section(ranking_df: pd.DataFrame, sim_cost: float, sim_basis_key: str) -> None:
    """Render ranked persistent complaint groups with CSV download."""
    if ranking_df is None or ranking_df.empty:
        render_empty_state(
            "No ranked groups to display",
            "Adjust filters or ensure complete calendar months are available.",
            min_height_px=150,
        )
        return

    t_col1, t_col2 = st.columns([3, 1.2], gap="small")
    with t_col1:
        show_all = st.checkbox(
            f"Show All ({len(ranking_df):,} rows)",
            value=False,
            key="cl_show_all",
        )

    basis_col = "unique_days" if sim_basis_key == "unique_days" else "total_complaints"
    full_table = pd.DataFrame(
        {
            "Rank": ranking_df["rank"],
            "Zone": ranking_df[config.COL_ZONE],
            "Ward": ranking_df[config.COL_WARD],
            "Subcategory": ranking_df[config.COL_SUBCATEGORY],
            "Complaints": ranking_df["total_complaints"],
            "Days with Reports": ranking_df["unique_days"],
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


def _render_executive_find(df: pd.DataFrame, is_demo: bool) -> None:
    """Render the minimal, story-driven Executive view for 01 Find."""
    if "cl_unit_cost" not in st.session_state:
        st.session_state["cl_unit_cost"] = float(config.DEFAULT_UNIT_COST_INR)
    if "cl_exposure_basis" not in st.session_state:
        st.session_state["cl_exposure_basis"] = "Unique Days"

    combos = _get_filter_combos(df, is_demo=is_demo)

    # Render compact Filters popover in a top-right meta row so controls remain accessible.
    header_slot = st.empty()
    meta_left, meta_right = st.columns([5.0, 1.3], gap="small", vertical_alignment="center")
    with meta_right:
        with st.popover("Filters", help="Filter zone, ward, category, or subcategory", width="stretch"):
            zone, ward, category, subcategory = _render_filter_controls(combos)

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

    start_m = summary.get("selected_start_month")
    end_m = summary.get("selected_end_month")
    sel_months = int(summary.get("selected_complete_months", 0))
    period_text = format_month_range(start_m, end_m)
    if zone == "All Zones":
        loc_scope = "Citywide"
    elif ward == "All Wards":
        loc_scope = f"{zone.title()} Zone"
    else:
        loc_scope = f"{ward.title()} ({zone.title()} Zone)"
    if subcategory != "All Subcategories":
        issue_scope = subcategory.title()
    elif category != "All Categories":
        issue_scope = category.title()
    else:
        issue_scope = "All Categories"
    scope_line = f"{period_text} · {loc_scope} · {issue_scope}"
    is_single_group = len(ranking_df) == 1

    active_subcat = (
        str(ranking_df.iloc[0][config.COL_SUBCATEGORY])
        if is_single_group
        else (subcategory if subcategory != "All Subcategories" else category)
    )
    question, subtitle, action_text = _build_exec_narrative(
        monthly_trend_df=monthly_trend_df,
        subcategory=active_subcat,
        sel_months=sel_months,
        is_single_group=is_single_group,
    )

    with header_slot:
        render_story_header("01 / 05 · FIND", question, subtitle)

    with meta_left:
        st.html(f'<div class="ca-find-period">{escape(scope_line)}</div>')

    render_filter_mismatch_notice(current_zone=zone, current_ward=ward, current_category=category)

    # Insufficient complete months (e.g., Synthetic Demo Mode)
    if sel_months == 0 or ranking_df.empty:
        msg = (
            "Not enough complete calendar months in the active dataset to analyse recurrence."
            + (" Switch off Demo Mode in Settings to inspect historical records." if is_demo else "")
        )
        render_simple_empty_state(msg)
        render_investigation_transition("chronic_loop")
        return

    # Single-group / Active Investigation storytelling experience
    if is_single_group:
        daily_series = _get_daily_counts_for_window(
            df, zone=zone, ward=ward, category=category, subcategory=subcategory,
            start_m=start_m, end_m=end_m,
        )
        total_days = len(daily_series)
        reporting_days = int((daily_series > 0).sum())
        zero_days = total_days - reporting_days
        reporting_pct = safe_pct(reporting_days, total_days)
        burst_threshold = int(config.CHRONIC_BURST_DAY_THRESHOLD)
        burst_days = int((daily_series >= burst_threshold).sum())
        avg_per_active = (
            float(daily_series[daily_series > 0].mean()) if reporting_days > 0 else 0.0
        )

        render_minimal_kpi_row(
            [
                {
                    "label": "Days with reports",
                    "value": f"{reporting_pct:.1f}%",
                    "caption": f"{reporting_days:,} of {total_days:,} days",
                },
                {
                    "label": "High-volume days",
                    "value": f"{burst_days:,}",
                    "caption": f"{burst_threshold}+ complaints in a day",
                    "severity": "moderate" if burst_days > 0 else None,
                },
                {
                    "label": "Reports per reporting day",
                    "value": f"{avg_per_active:.2f}",
                    "caption": f"Peak: {int(daily_series.max()):,} in one day",
                },
            ]
        )

        dur_label = f"{sel_months} MONTH" if sel_months == 1 else f"{sel_months} MONTHS"
        st.html(f'<div class="ca-section-label">DAILY RECORDED COMPLAINTS · {dur_label}</div>')
        cal_fig = _build_daily_calendar_heatmap(daily_series)
        with st.container(border=True):
            render_chart_or_empty(
                cal_fig,
                empty_title="Daily activity unavailable",
                height_px=190,
            )
        st.html(
            _compact_html(
                f"""
                <div class="ca-cal-legend">
                    <span>No reports</span>
                    <span class="ca-cal-swatch" style="background-color: {THEME['bg_surface']};"></span>
                    <span class="ca-cal-swatch" style="background-color: #0C4A6E;"></span>
                    <span class="ca-cal-swatch" style="background-color: {THEME['accent_muted']};"></span>
                    <span class="ca-cal-swatch" style="background-color: {THEME['accent']};"></span>
                    <span>High activity</span>
                </div>
                """
            )
        )
        day_word = "day" if zero_days == 1 else "days"
        st.html(
            f'<div class="ca-cal-note">Only {zero_days:,} {day_word} had no reported complaints.</div>'
            if zero_days > 0
            else '<div class="ca-cal-note">Complaints were reported every single day in this period.</div>'
        )
        render_recommended_action(
            action_text,
            severity="neutral" if sel_months < 6 else "info",
        )
        st.html(
            f'<div class="ca-find-limitation">{escape(get_issue_limitation(active_subcat))}</div>'
        )
    else:
        # Independent citywide / multi-group browsing view (3 clean KPIs + Top 10 bar chart)
        total_groups_n = int(summary["total_groups"])
        rec_groups_n = int(summary["recurring_groups"])
        rec_share_pct = safe_pct(rec_groups_n, total_groups_n)
        render_minimal_kpi_row(
            [
                {
                    "label": "Complaints",
                    "value": f"{int(summary['total_complaints']):,}",
                    "caption": f"{total_groups_n:,} ward-issue groups",
                },
                {
                    "label": "Recurring groups",
                    "value": f"{rec_groups_n:,}",
                    "caption": "2+ days in at least one month",
                    "severity": "moderate" if rec_groups_n > 0 else None,
                },
                {
                    "label": "Recurring-group share",
                    "value": f"{rec_share_pct:.1f}%" if total_groups_n > 0 else "N/A",
                    "caption": f"{rec_groups_n:,} of {total_groups_n:,} groups",
                },
            ]
        )
        st.html('<div class="ca-section-label">TOP RECURRING ISSUES</div>')
        with st.container(border=True):
            render_chart_or_empty(
                _build_top_groups_bar_chart(ranking_df),
                empty_title="No persistent groups in selection",
                height_px=260,
            )
        render_recommended_action(
            action_text,
            severity="neutral" if sel_months < 6 else "info",
        )

    # Guided storytelling transition (only visible during active investigation)
    render_investigation_transition("chronic_loop")

    # Progressive disclosure expanders (compact, closed by default)
    with st.expander("Explore monthly trends", expanded=False):
        m_fig = _build_monthly_complaints_chart(monthly_trend_df)
        render_chart_or_empty(m_fig, empty_title="Monthly trend unavailable", height_px=200)

    with st.expander("Estimate potential repeat-service costs", expanded=False):
        sim_cost, sim_basis_key = _render_cost_simulator(ranking_df)

    with st.expander("View supporting records", expanded=False):
        _render_ranked_table_section(ranking_df, sim_cost=sim_cost, sim_basis_key=sim_basis_key)

    render_how_calculated(
        [
            "Groups complaints by `Zone Name + Ward Name + Category + Sub Category` across complete calendar months.",
            "A month counts as recurring when complaints appear on at least 2 distinct days in that month.",
            f"High-volume days mark dates with {config.CHRONIC_BURST_DAY_THRESHOLD}+ complaints in the same group.",
            "Incomplete boundary months and non-field (`bbmp ho / non ward`, `unknown`) rows are excluded.",
        ],
        limitations=[
            "Repeated reports in the same ward and category do not prove the same physical asset failed repeatedly.",
            "Financial figures in the cost estimator are editable assumptions, not audited municipal spending.",
        ],
        title="How is recurrence calculated?",
    )


def _compact_html(raw: str) -> str:
    """Remove extra indentation so HTML renders cleanly."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Route 01 Find between Executive story view (default) and full Analyst view."""
    if get_view_mode() != "Analyst":
        is_demo = bool(st.session_state.get("use_demo_dataset", False))
        if df is None or df.empty:
            render_story_header("01 / 05 · FIND", "Is this problem getting better?")
            render_simple_empty_state(
                "Load cleaned_data.csv or enable Demo Mode in Settings to inspect this view."
            )
            render_investigation_transition("chronic_loop")
            return
        _render_executive_find(df, is_demo=is_demo)
        return

    _render_analyst_find(df)


def _render_analyst_find(df: Optional[pd.DataFrame] = None) -> None:
    """Render the full Analyst Chronic Loop & Waste Estimator page."""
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
        render_investigation_transition("chronic_loop")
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

    # Guided transition after primary findings (before optional simulator & full table)
    render_investigation_transition("chronic_loop")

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
