"""Module 03: Lead-Lag Cross-Category Engine page view.

Simplified hackathon view for municipal officers:
1. Key decision KPIs and one plain-English recommendation appear at the top.
2. Two visual charts and the top 5 discovered patterns sit directly below.
3. All technical diagnostics live inside one collapsed "View Technical Analysis" expander.
"""

from html import escape

import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - surfaced cleanly if plotly is missing
    go = None  # type: ignore[assignment]

import config
from components.cards import (
    render_finding_card,
    render_kpi_row,
    render_minimal_kpi_row,
    render_panel_header,
    render_recommended_action,
)
from components.charts import (
    build_bar_chart,
    build_dual_series_chart,
    build_heatmap,
    render_chart_or_empty,
)
from components.explain import render_chart_explanation, render_how_calculated
from components.layout import (
    format_month_range,
    get_investigation_context,
    get_view_mode,
    is_investigation_active,
    render_filter_mismatch_notice,
    render_investigation_transition,
    render_page_header,
    render_story_header,
)
from components.placeholders import (
    render_data_table,
    render_error_state,
    render_methodology_section,
    render_simple_empty_state,
)
from config import PAGE_MAP, THEME
from src.lead_lag import (
    analyze_differenced_correlation,
    build_historical_series,
    build_lag_aligned_series,
    build_weekly_category_counts,
    calculate_autocorrelation,
    calculate_lag_correlation,
    check_category_sparsity,
    compute_weekly_cross_category_matrix,
    discover_weekly_lead_lag_pairs,
    filter_by_location,
    find_best_lag,
    get_weekly_matrix_summary,
    validate_historical_relationship,
)


def _reset_lead_lag_filters() -> None:
    """Reset Lead-Lag filters and clear auto-default tracking so safe defaults re-apply."""
    st.session_state["ll_zone"] = "All Zones"
    st.session_state["ll_scope"] = "All Wards"
    st.session_state["ll_max_lag"] = config.LEAD_LAG_MAX_LAG_WEEKS
    st.session_state["ll_min_corr"] = config.LEAD_LAG_MIN_ABS_CORR
    st.session_state["ll_heatmap_lag"] = 0
    for key in (
        "ll_primary",
        "ll_secondary",
        "_ll_default_scope",
        "_ll_auto_pair",
        "_ll_auto_reason",
        "_ll_auto_no_match",
    ):
        st.session_state.pop(key, None)


def _get_cached_weekly(
    df: pd.DataFrame,
    is_demo: bool,
    zone: str,
    ward: str,
) -> tuple:
    """Cache weekly count matrix and coverage summary for the current location scope."""
    cache_key = (id(df), len(df), bool(is_demo), zone, ward)
    if st.session_state.get("_ll_weekly_key") == cache_key:
        cached = st.session_state.get("_ll_weekly_val")
        if cached is not None:
            return cached

    filtered = filter_by_location(df, zone, ward)
    weekly = build_weekly_category_counts(filtered)
    matrix_summary = get_weekly_matrix_summary(weekly)
    result = (weekly, matrix_summary)
    st.session_state["_ll_weekly_key"] = cache_key
    st.session_state["_ll_weekly_val"] = result
    return result


def _get_cached_quick_discovery(
    df: pd.DataFrame,
    is_demo: bool,
    zone: str,
    ward: str,
    weekly: pd.DataFrame,
    max_lag_weeks: int,
    min_corr: float,
) -> dict:
    """Run Quick Discovery once per dataset, location, and threshold configuration."""
    cache_key = (
        id(df),
        len(df),
        bool(is_demo),
        zone,
        ward,
        int(max_lag_weeks),
        round(float(min_corr), 4),
    )
    if st.session_state.get("_ll_quick_key") == cache_key:
        cached = st.session_state.get("_ll_quick_val")
        if isinstance(cached, dict):
            return cached

    quick_res = discover_weekly_lead_lag_pairs(
        weekly=weekly,
        discovery_mode="quick",
        max_lag=max_lag_weeks,
        min_weeks=config.LEAD_LAG_MIN_WEEKS,
        min_corr=min_corr,
        quick_top_n=config.LEAD_LAG_QUICK_DISCOVERY_CATEGORIES,
        min_nonzero_pct=config.LEAD_LAG_MIN_NONZERO_PCT,
        fdr_alpha=config.LEAD_LAG_FDR_ALPHA,
        autocorr_warning=config.LEAD_LAG_AUTOCORR_WARNING,
        corr_drop_warning=config.LEAD_LAG_CORR_DROP_WARNING,
        train_ratio=config.LEAD_LAG_TRAIN_RATIO,
        validation_drop_warning=config.LEAD_LAG_VALIDATION_DROP_WARNING,
    )
    st.session_state["_ll_quick_key"] = cache_key
    st.session_state["_ll_quick_val"] = quick_res
    return quick_res


def _filter_non_sparse_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Return discovery pairs with sparse candidates excluded."""
    if pairs_df is None or pairs_df.empty or "Sparse Flag" not in pairs_df.columns:
        return pd.DataFrame() if pairs_df is None else pairs_df
    return pairs_df[pairs_df["Sparse Flag"].astype(str) != "Yes"].copy()


def _select_default_pair(
    pairs_df: pd.DataFrame,
    required_primary: str = None,
) -> tuple:
    """Pick the best eligible Quick Discovery pair without modifying calculations.

    Priority:
    1. Historically consistent, non-sparse, non-reversed pair.
    2. Non-sparse, non-reversed exploratory pair with positive improvement.
    Never recommends sparse or direction-reversed pairs.
    """
    if pairs_df is None or pairs_df.empty:
        if required_primary:
            return (
                None,
                None,
                "No Qualifying Pattern",
                f"No suitable delayed pattern involving '{required_primary}' (measured earlier) was found in Quick Discovery.",
            )
        return (
            None,
            None,
            "No Qualifying Pattern",
            "No suitable delayed relationship met the current thresholds in Quick Discovery.",
        )

    candidates = _filter_non_sparse_pairs(pairs_df)
    if required_primary:
        target_low = str(required_primary).strip().lower()
        candidates = candidates[
            candidates["Leading Category"].astype(str).str.strip().str.lower() == target_low
        ].copy()

    # Exclude direction-reversed pairs and require positive baseline improvement.
    candidates = candidates[
        (candidates["Relationship Status"].astype(str) != "Direction Reversal")
        & (candidates["Correlation Improvement"].fillna(-1.0) > 0)
    ].copy()

    if candidates.empty:
        if required_primary:
            return (
                None,
                None,
                "No Qualifying Pattern",
                f"No qualifying earlier-to-later pattern for '{required_primary}' showed stronger association than same week.",
            )
        return (
            None,
            None,
            "No Qualifying Pattern",
            "No non-sparse, non-reversed pair with positive baseline improvement was found in Quick Discovery.",
        )

    consistent = candidates[
        candidates["Relationship Status"].astype(str) == "Historically Consistent Candidate"
    ].sort_values(
        by=["Correlation Improvement", "Peak Correlation"],
        ascending=[False, False],
        na_position="last",
    )
    if not consistent.empty:
        row = consistent.iloc[0]
        lead_cat = str(row["Leading Category"])
        follow_cat = str(row["Following Category"])
        reason = (
            f"Showing a pair involving '{required_primary}' that passed all historical consistency checks."
            if required_primary
            else "Showing the top pair that passed all historical consistency checks."
        )
        return (lead_cat, follow_cat, str(row["Relationship Status"]), reason)

    exploratory = candidates.sort_values(
        by=["Correlation Improvement", "Peak Correlation"],
        ascending=[False, False],
        na_position="last",
    )
    row = exploratory.iloc[0]
    lead_cat = str(row["Leading Category"])
    follow_cat = str(row["Following Category"])
    val_status = str(row["Relationship Status"])
    reason = (
        f"Exploratory pair only — none involving '{required_primary}' passed all historical "
        f"consistency checks (validation: {val_status})."
        if required_primary
        else f"Exploratory pair only — no pair passed all historical consistency checks (validation: {val_status})."
    )
    return (lead_cat, follow_cat, val_status, reason)


def _explain_dual_history(
    dual_df: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
    standardized: bool,
) -> tuple:
    """Generate dynamic explanation for Historical Category Comparison chart."""
    how_it_helps = (
        "Lets officers compare whether the leading category and following category rise and fall "
        "around the same periods or follow separate seasonal patterns."
    )
    if dual_df is None or dual_df.empty:
        return (
            "No overlapping weekly complaint series exist for these filters.",
            how_it_helps,
            "Select a wider zone or choose two more active categories.",
        )

    p_valid = dual_df["Primary"].dropna()
    s_valid = dual_df["Secondary"].dropna()
    if p_valid.empty or s_valid.empty:
        return (
            "One or both categories have no active data in the selected scope.",
            how_it_helps,
            "Broaden location filters to compare both categories.",
        )

    p_peak_w = str(dual_df.loc[p_valid.idxmax(), "Period"])
    s_peak_w = str(dual_df.loc[s_valid.idxmax(), "Period"])
    if standardized:
        insight = (
            f"Using standardized trends (for visual shape only), '{primary_cat}' peaked around "
            f"{p_peak_w} while '{secondary_cat}' peaked around {s_peak_w}."
        )
    else:
        insight = (
            f"'{primary_cat}' averaged {p_valid.mean():.1f}/week (peak {p_valid.max():.0f} on {p_peak_w}); "
            f"'{secondary_cat}' averaged {s_valid.mean():.1f}/week (peak {s_valid.max():.0f} on {s_peak_w})."
        )
    action = (
        "Use the Lag Correlation Profile chart beside this one to check whether peaks occur "
        "with a consistent time gap rather than just visual coincidence."
    )
    return insight, how_it_helps, action


def _explain_lag_profile(
    lag_results: pd.DataFrame,
    best_lag: dict,
    is_consistent: bool,
    primary_cat: str,
    secondary_cat: str,
) -> tuple:
    """Generate dynamic explanation for Lag Correlation Profile bar chart."""
    how_it_helps = (
        "Tests whether rises in the leading category match rises in the following category "
        "several weeks later—stronger than same-week overlap (Lag 0w)."
    )
    if lag_results is None or lag_results.empty:
        return (
            f"Not enough overlapping weeks (needs ≥ {config.LEAD_LAG_MIN_WEEKS}) to test lag correlations.",
            how_it_helps,
            "No delayed-coordination action can be recommended without sufficient weekly history.",
        )

    lag_w = best_lag.get("lag_weeks")
    peak_r = best_lag.get("peak_correlation")
    if lag_w is None or peak_r is None:
        return (
            "No eligible positive delayed correlation was found across the tested lag weeks.",
            how_it_helps,
            "No early-warning intervention is recommended for this category pair.",
        )

    unit = "week" if lag_w == 1 else "weeks"
    if is_consistent:
        insight = (
            f"Strongest delayed association is at Lag {lag_w} {unit} (r = {peak_r:.2f}), which "
            f"held up in later historical weeks and exceeded the matched same-week baseline. Correlation does not prove causation."
        )
        action = (
            f"Consider testing preventive coordination: when '{primary_cat}' spikes, inspect "
            f"'{secondary_cat}' risk areas over the next {lag_w} {unit}."
        )
    elif peak_r < 0:
        insight = (
            f"Observed peak at Lag {lag_w} {unit} is negative (r = {peak_r:.2f}), meaning higher "
            f"'{primary_cat}' tended to coincide with lower '{secondary_cat}'."
        )
        action = (
            "No preventive early-warning action is recommended from a negative or unvalidated link."
        )
    else:
        insight = (
            f"Peak exploratory correlation is at Lag {lag_w} {unit} (r = {peak_r:.2f}), but it "
            "did not pass all consistency checks against same-week overlap and validation splits."
        )
        action = (
            "Treat this strictly as exploratory. Do not reallocate teams based only on this correlation."
        )
    return insight, how_it_helps, action


def _explain_lag_aligned(aligned_df: pd.DataFrame, primary_cat: str, secondary_cat: str, lag_w, peak_r, is_consistent: bool) -> tuple:
    """Generate dynamic explanation for Lag-Aligned Comparison chart."""
    how_it_helps = (
        "Shifts the leading category forward by the selected lag so officers can visually check "
        "whether peaks actually line up or only match in a few isolated spikes."
    )
    if aligned_df is None or aligned_df.empty or lag_w is None:
        return (
            "No eligible delayed alignment is available for the selected filters.",
            how_it_helps,
            "No visual alignment check can be performed without an eligible lag.",
        )

    label = "historically consistent" if is_consistent else "exploratory (unvalidated)"
    insight = (
        f"'{primary_cat}' is shifted forward by +{lag_w} week(s) against '{secondary_cat}' "
        f"(r = {peak_r:.2f}; {label})."
    )
    action = (
        "Verify whether peaks line up across multiple years—not just a single spike—before coordinating teams."
    )
    return insight, how_it_helps, action


def _explain_corr_heatmap(corr_matrix: pd.DataFrame, heatmap_lag: int) -> tuple:
    """Generate dynamic explanation for Cross-Category Correlation Heatmap."""
    how_it_helps = (
        "Scans the top 10 active categories at once so officers can spot pairs worth testing "
        "closely. Sky blue means positive association; red means negative; dark slate means near zero."
    )
    if corr_matrix is None or corr_matrix.empty:
        return (
            "Not enough active categories or valid weeks to build a correlation matrix.",
            how_it_helps,
            "Broaden location filters to compare multiple categories.",
        )

    # Find strongest off-diagonal cell so we don't highlight category vs itself at lag 0
    best_abs = -1.0
    best_row = ""
    best_col = ""
    best_val = 0.0
    for r_name in corr_matrix.index:
        for c_name in corr_matrix.columns:
            if heatmap_lag == 0 and str(r_name) == str(c_name):
                continue
            val = corr_matrix.loc[r_name, c_name]
            if pd.notna(val) and abs(float(val)) > best_abs:
                best_abs = abs(float(val))
                best_row = str(r_name)
                best_col = str(c_name)
                best_val = float(val)

    if best_abs < 0:
        return (
            f"All off-diagonal category correlations at Lag {heatmap_lag}w are unavailable.",
            how_it_helps,
            "Try selecting 'All Zones' or a smaller lag.",
        )

    direction = "positive" if best_val >= 0 else "negative"
    insight = (
        f"At Lag {heatmap_lag}w, the strongest off-diagonal association is '{best_row}' → "
        f"'{best_col}' (r = {best_val:+.2f}, {direction}). Remember: correlation does not prove causation."
    )
    action = (
        f"Select '{best_row}' as Primary and '{best_col}' as Secondary above to check whether "
        "this pair beats same-week overlap and holds up in validation."
    )
    return insight, how_it_helps, action


def _format_raw_p_value(p_value) -> str:
    """Format an exploratory p-value using scientific notation for very small values."""
    if p_value is None or pd.isna(p_value):
        return "Unavailable"
    p_float = float(p_value)
    if p_float <= 0.0:
        # Floating-point underflow can round extremely tiny p-values to 0.0.
        return "< 1e-300"
    if p_float < 0.001:
        return f"{p_float:.2e}"
    return f"{p_float:.4f}"


def _standardize_two_series(df: pd.DataFrame, col1: str, col2: str):
    """Apply Z-score standardization separately to two columns for chart display only."""
    if df is None or df.empty or col1 not in df.columns or col2 not in df.columns:
        return pd.DataFrame(), []

    result = df.copy()
    warnings = []

    for col in [col1, col2]:
        series = result[col]
        valid = series.dropna()
        if len(valid) < 2:
            result[col] = float("nan")
            warnings.append(f"{col}: not enough valid weeks to standardize.")
            continue

        mean_val = valid.mean()
        std_val = valid.std()
        if pd.isna(std_val) or std_val == 0:
            result[col] = float("nan")
            warnings.append(f"{col}: constant series cannot be standardized.")
            continue

        result[col] = (series - mean_val) / std_val

    return result, warnings


def _short_status_label(full_status: str) -> str:
    """Convert backend relationship status into a short label for the top-5 table."""
    if full_status == "Historically Consistent Candidate":
        return "Consistent"
    if full_status == "No Baseline Improvement":
        return "No Improvement"
    if full_status == "Insufficient Data":
        return "Insufficient Data"
    if full_status == "No Qualifying Training Pattern":
        return "Unvalidated"
    if full_status == "Weaker in Validation":
        return "Exploratory"
    if full_status == "Direction Reversal":
        return "Reversed"
    if full_status == "Trend-Sensitive Association":
        return "Trend-Sensitive"
    if full_status == "Sparse Data":
        return "Sparse Data"
    return "Exploratory"


def _get_simple_status(best_lag: dict, is_consistent: bool) -> tuple:
    """Return (simple_status_label, severity_color) for the selected pair."""
    if best_lag.get("lag_weeks") is None:
        return "Insufficient Data", "neutral"
    if is_consistent:
        return "Consistent", "low"
    improvement = best_lag.get("correlation_improvement")
    if improvement is not None and improvement <= 0:
        return "No Improvement", "critical"
    return "Exploratory", "moderate"


def _build_main_kpis(best_lag: dict, is_consistent: bool) -> list:
    """Build the three compact executive KPI cards."""
    status_label, status_severity = _get_simple_status(best_lag, is_consistent)
    lag_w = best_lag.get("lag_weeks")
    peak_r = best_lag.get("peak_correlation")

    # 1. Time Delay — never present a non-qualifying lag as an actionable delay.
    if is_consistent and lag_w is not None:
        unit = "week" if lag_w == 1 else "weeks"
        delay_value = f"{lag_w} {unit}"
        delay_caption = "Actionable historical delay"
        delay_badge = "Consistent"
        delay_severity = "low"
    elif lag_w is None:
        delay_value = "—"
        delay_caption = "No eligible delay found"
        delay_badge = "Unavailable"
        delay_severity = "neutral"
    else:
        delay_value = "—"
        delay_caption = "No reliable delay established"
        delay_badge = "Not Actionable"
        delay_severity = "moderate"

    # 2. Correlation Strength (coefficient and descriptive label)
    if peak_r is None:
        corr_value = "—"
        corr_caption = "Not enough weekly data"
        corr_badge = "Unavailable"
        corr_severity = "neutral"
    else:
        strength = best_lag.get("strength", "Weak")
        corr_value = f"{peak_r:.2f} ({strength})"
        corr_caption = "Peak delayed association"
        corr_badge = "Consistent" if is_consistent else "Exploratory"
        corr_severity = "low" if is_consistent else "moderate"

    # 3. Relationship Status
    status_caption_map = {
        "Consistent": "Held up in later historical weeks",
        "Exploratory": "Needs more evidence before acting",
        "No Improvement": "Same-week link is stronger",
        "Insufficient Data": "Too few valid weekly records",
    }

    return [
        {
            "label": "Time Delay",
            "value": delay_value,
            "caption": delay_caption,
            "badge": delay_badge,
            "severity": delay_severity,
        },
        {
            "label": "Correlation Strength",
            "value": corr_value,
            "caption": corr_caption,
            "badge": corr_badge,
            "severity": corr_severity,
        },
        {
            "label": "Relationship Status",
            "value": status_label,
            "caption": status_caption_map[status_label],
            "badge": "Screening",
            "severity": status_severity,
        },
    ]


def _build_technical_kpis(best_lag: dict, matrix_summary: dict, is_consistent: bool) -> list:
    """Build the remaining KPI metrics shown inside View Technical Analysis."""
    total_weeks = matrix_summary["total_expected_weeks"]
    lag_w = best_lag.get("lag_weeks")
    matched_base = best_lag.get("matched_baseline_corr")
    overall_base = best_lag.get("overall_baseline_corr")
    improvement = best_lag.get("correlation_improvement")

    if best_lag.get("matched_weeks_used", 0) > 0:
        valid_pairs = int(best_lag["matched_weeks_used"])
    else:
        valid_pairs = int(best_lag.get("weeks_used", 0))

    if matched_base is not None:
        base_val = f"{matched_base:.4f}"
        base_cap = f"Overall Lag 0: {overall_base:.4f}" if overall_base is not None else "Matched target weeks"
        base_badge = "Matched"
    elif overall_base is not None:
        base_val = f"{overall_base:.4f}"
        base_cap = "Matched base unavailable"
        base_badge = "Overall"
    else:
        base_val = "—"
        base_cap = "Unavailable"
        base_badge = "N/A"

    if improvement is None:
        imp_val = "—"
        imp_badge = "N/A"
        imp_sev = "neutral"
    else:
        imp_val = f"{improvement:+.4f}"
        if is_consistent and improvement > 0:
            imp_badge = "Consistent +"
            imp_sev = "low"
        elif improvement > 0:
            imp_badge = "Exploratory +"
            imp_sev = "moderate"
        else:
            imp_badge = "No Gain"
            imp_sev = "critical"

    return [
        {
            "label": "Baseline Correlation",
            "value": base_val,
            "caption": base_cap,
            "badge": base_badge,
            "severity": "info" if matched_base is not None else "neutral",
        },
        {
            "label": "Correlation Improvement",
            "value": imp_val,
            "caption": "Peak minus matched baseline",
            "badge": imp_badge,
            "severity": imp_sev,
        },
        {
            "label": "Valid Observation Pairs",
            "value": f"{valid_pairs:,}",
            "caption": f"Of {total_weeks} calendar weeks",
            "badge": f"≥ {config.LEAD_LAG_MIN_WEEKS}" if valid_pairs >= config.LEAD_LAG_MIN_WEEKS else f"< {config.LEAD_LAG_MIN_WEEKS}",
            "severity": "info" if valid_pairs >= config.LEAD_LAG_MIN_WEEKS else "moderate",
        },
        {
            "label": "Raw Peak Positive Lag",
            "value": f"{lag_w} wk(s)" if lag_w is not None else "—",
            "caption": "Exploratory peak (Lag > 0)",
            "badge": "Consistent" if is_consistent else "Exploratory",
            "severity": "low" if is_consistent else "moderate",
        },
    ]


def _build_key_finding_card(
    primary_cat: str,
    secondary_cat: str,
    zone: str,
    ward: str,
    best_lag: dict,
    is_consistent: bool,
) -> dict:
    """Build ONE short, plain-English finding and recommendation card (3–4 sentences max)."""
    if zone == "All Zones":
        location_text = "citywide"
    elif ward == "All Wards":
        location_text = f"in {zone}"
    else:
        location_text = f"in {ward} ({zone})"

    status_label, status_severity = _get_simple_status(best_lag, is_consistent)
    title = f"{primary_cat} → {secondary_cat}"

    if is_consistent:
        lag_w = best_lag["lag_weeks"]
        unit = "week" if lag_w == 1 else "weeks"
        explanation = (
            f"Increases in {primary_cat} complaints {location_text} were followed by increases "
            f"in {secondary_cat} complaints about {lag_w} {unit} later. "
            f"This pattern stayed consistent in a later historical period and was stronger than "
            f"same-week overlap. "
            f"Recommended action: When {primary_cat} complaints spike, schedule a quick preventive "
            f"check on {secondary_cat} areas within the next {lag_w} {unit}."
        )
        evidence = f"Status: {status_label} · Historical pattern only (not proof of causation)"
    elif status_label == "Insufficient Data":
        explanation = (
            f"There is not enough active weekly data {location_text} to test whether "
            f"{primary_cat} complaints lead {secondary_cat} complaints. "
            f"No preventive action is suggested based on this analysis."
        )
        evidence = f"Status: {status_label} · Try selecting a larger zone or All Zones"
    elif status_label == "No Improvement":
        explanation = (
            f"{primary_cat} and {secondary_cat} complaints {location_text} tend to rise together "
            f"in the same week rather than with a reliable delay. "
            f"Waiting for a delayed signal does not add clarity over checking both issues together. "
            f"No preventive action is suggested based on this analysis."
        )
        evidence = f"Status: {status_label} · Open Technical Analysis for full comparison"
    else:
        explanation = (
            f"The data {location_text} shows only an exploratory delayed link between "
            f"{primary_cat} and {secondary_cat}, which did not hold up reliably enough across "
            f"all checks. "
            f"It may reflect shared seasonal trends or normal week-to-week fluctuation. "
            f"No preventive action is suggested based on this analysis."
        )
        evidence = f"Status: {status_label} · Open Technical Analysis for full diagnostics"

    return {
        "title": title,
        "severity": status_severity,
        "explanation": explanation,
        "evidence": evidence,
    }


def _build_lag_chart_data(lag_results: pd.DataFrame, best_lag: dict, is_consistent: bool) -> pd.DataFrame:
    """Prepare the lag correlation table with clear labels and bar colors."""
    if lag_results.empty:
        return pd.DataFrame(columns=["Lag Label", "Correlation", "Bar Type"])

    best_lag_num = best_lag.get("lag_weeks")
    labels = []
    bar_types = []

    for _, row in lag_results.iterrows():
        lag_num = int(row["Lag (Weeks)"])
        corr_val = float(row["Correlation"])

        labels.append("Lag 0w" if lag_num == 0 else f"Lag {lag_num}w")

        if lag_num == best_lag_num and is_consistent:
            bar_types.append("candidate")
        elif lag_num == best_lag_num:
            bar_types.append("exploratory_peak")
        elif lag_num == 0:
            bar_types.append("baseline")
        elif corr_val < 0:
            bar_types.append("negative")
        else:
            bar_types.append("positive")

    return pd.DataFrame(
        {
            "Lag Label": labels,
            "Correlation": lag_results["Correlation"].values,
            "Bar Type": bar_types,
        }
    )


def _sort_discovery_pairs(ranked_pairs: pd.DataFrame) -> pd.DataFrame:
    """Place Historically Consistent Candidate rows first, then highest improvement."""
    if ranked_pairs.empty or "Relationship Status" not in ranked_pairs.columns:
        return ranked_pairs

    sorted_df = ranked_pairs.copy()
    priority_list = []
    for status_text in sorted_df["Relationship Status"]:
        priority_list.append(0 if status_text == "Historically Consistent Candidate" else 1)

    sorted_df["_priority"] = priority_list
    sorted_df = sorted_df.sort_values(
        by=["_priority", "Correlation Improvement", "Peak Correlation"],
        ascending=[True, False, False],
        na_position="last",
    )
    return sorted_df.drop(columns=["_priority"]).reset_index(drop=True)


def _build_top5_discovery_table(sorted_pairs: pd.DataFrame) -> pd.DataFrame:
    """Return compact top-5 discovery table with officer-friendly columns."""
    columns = ["Leading Category", "Following Category", "Delay", "Correlation", "Status"]
    if sorted_pairs.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    top_df = sorted_pairs.head(5)
    for _, row in top_df.iterrows():
        lag_num = int(row["Selected Lag"])
        unit = "wk" if lag_num == 1 else "wks"
        rows.append(
            {
                "Leading Category": row["Leading Category"],
                "Following Category": row["Following Category"],
                "Delay": f"{lag_num} {unit}",
                "Correlation": round(float(row["Peak Correlation"]), 2),
                "Status": _short_status_label(str(row["Relationship Status"])),
            }
        )
    return pd.DataFrame(rows)


def _format_pairs_for_display(ranked_pairs: pd.DataFrame) -> pd.DataFrame:
    """Format detailed discovery table values without changing raw backend numbers."""
    if ranked_pairs.empty:
        return ranked_pairs

    display_df = ranked_pairs.copy()
    round_4_cols = [
        "Peak Correlation",
        "Matched Baseline",
        "Correlation Improvement",
        "Differenced Correlation",
    ]
    for col in round_4_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(4)

    for col in ["Raw Pearson p-value", "BH-adjusted p-value"]:
        if col in display_df.columns:
            formatted = []
            for val in display_df[col]:
                formatted.append(_format_raw_p_value(val))
            display_df[col] = formatted

    return display_df


def _format_lag_table_for_display(lag_results: pd.DataFrame) -> pd.DataFrame:
    """Format lag-by-lag statistical details table for clean display."""
    if lag_results.empty:
        return lag_results

    display_df = lag_results.copy()
    display_df["Correlation"] = display_df["Correlation"].round(4)
    formatted_pvals = []
    for val in display_df["Raw Pearson p-value (exploratory)"]:
        formatted_pvals.append(_format_raw_p_value(val))
    display_df["Raw Pearson p-value (exploratory)"] = formatted_pvals
    return display_df


def _compute_live_lead_lag(
    df: pd.DataFrame,
    zone: str,
    ward: str,
    primary_cat: str,
    secondary_cat: str,
    max_lag_weeks: int,
    min_corr: float,
    heatmap_lag: int,
    weekly: pd.DataFrame = None,
    matrix_summary: dict = None,
) -> dict:
    """Run all pair-level calculations and diagnostics for the selected filters."""
    if weekly is None or matrix_summary is None:
        filtered = filter_by_location(df, zone, ward)
        weekly = build_weekly_category_counts(filtered)
        matrix_summary = get_weekly_matrix_summary(weekly)

    primary_sparsity = check_category_sparsity(
        weekly, primary_cat, min_nonzero_pct=config.LEAD_LAG_MIN_NONZERO_PCT
    )
    secondary_sparsity = check_category_sparsity(
        weekly, secondary_cat, min_nonzero_pct=config.LEAD_LAG_MIN_NONZERO_PCT
    )

    dual_df = build_historical_series(weekly, primary_cat, secondary_cat)
    lag_results = calculate_lag_correlation(
        weekly,
        primary_cat,
        secondary_cat,
        max_lag=max_lag_weeks,
        min_weeks=config.LEAD_LAG_MIN_WEEKS,
        include_lag_zero=True,
    )
    best_lag = find_best_lag(
        lag_results=lag_results,
        weekly=weekly,
        primary_cat=primary_cat,
        secondary_cat=secondary_cat,
        min_corr=min_corr,
        min_weeks=config.LEAD_LAG_MIN_WEEKS,
        primary_sparsity=primary_sparsity,
        secondary_sparsity=secondary_sparsity,
    )

    aligned_df = pd.DataFrame()
    if best_lag["lag_weeks"] is not None:
        aligned_df = build_lag_aligned_series(
            weekly, primary_cat, secondary_cat, lag_weeks=best_lag["lag_weeks"]
        )

    corr_matrix = compute_weekly_cross_category_matrix(
        weekly, lag_weeks=heatmap_lag, top_n=10, min_weeks=config.LEAD_LAG_MIN_WEEKS
    )

    autocorr_primary = calculate_autocorrelation(
        weekly, primary_cat, lag=1, min_weeks=config.LEAD_LAG_MIN_WEEKS,
        warning_threshold=config.LEAD_LAG_AUTOCORR_WARNING,
    )
    autocorr_secondary = calculate_autocorrelation(
        weekly, secondary_cat, lag=1, min_weeks=config.LEAD_LAG_MIN_WEEKS,
        warning_threshold=config.LEAD_LAG_AUTOCORR_WARNING,
    )
    diff_result = analyze_differenced_correlation(
        weekly=weekly, primary_cat=primary_cat, secondary_cat=secondary_cat,
        lag_weeks=best_lag["lag_weeks"], min_weeks=config.LEAD_LAG_MIN_WEEKS,
        drop_warning=config.LEAD_LAG_CORR_DROP_WARNING,
    )
    validation_result = validate_historical_relationship(
        weekly=weekly, primary_cat=primary_cat, secondary_cat=secondary_cat,
        max_lag=max_lag_weeks, min_corr=min_corr, min_weeks=config.LEAD_LAG_MIN_WEEKS,
        train_ratio=config.LEAD_LAG_TRAIN_RATIO,
        drop_warning=config.LEAD_LAG_VALIDATION_DROP_WARNING,
        min_nonzero_pct=config.LEAD_LAG_MIN_NONZERO_PCT,
    )

    is_consistent = (
        bool(best_lag.get("is_candidate", False))
        and not bool(best_lag.get("is_sparse_pair", False))
        and validation_result.get("outcome_label") == "Historically Consistent"
        and validation_result.get("train_lag") == best_lag.get("lag_weeks")
    )

    return {
        "weekly": weekly,
        "matrix_summary": matrix_summary,
        "primary_sparsity": primary_sparsity,
        "secondary_sparsity": secondary_sparsity,
        "dual_df": dual_df,
        "aligned_df": aligned_df,
        "lag_results": lag_results,
        "best_lag": best_lag,
        "is_consistent": is_consistent,
        "corr_matrix": corr_matrix,
        "autocorr_primary": autocorr_primary,
        "autocorr_secondary": autocorr_secondary,
        "diff_result": diff_result,
        "validation_result": validation_result,
        "main_kpis": _build_main_kpis(best_lag, is_consistent),
        "tech_kpis": _build_technical_kpis(best_lag, matrix_summary, is_consistent),
    }


def _format_period_label(matrix_summary: dict) -> str:
    """Format the observed weekly date range cleanly."""
    start_dt = matrix_summary.get("start_date")
    end_dt = matrix_summary.get("end_date")
    if start_dt is not None and end_dt is not None:
        return format_month_range(start_dt, end_dt)
    return "No weekly data"


def _format_location_label(zone: str, ward: str) -> str:
    """Format the active geographic scope in plain language."""
    if zone == "All Zones":
        return "Citywide"
    if ward == "All Wards":
        return f"{zone.title()} Zone"
    return f"{ward.title()} ({zone.title()} Zone)"


def _run_full_discovery(
    weekly: pd.DataFrame,
    max_lag_weeks: int,
    min_corr: float,
    cache_key: tuple,
) -> dict:
    """Run Full Discovery and store results in session state under cache_key."""
    full_res = discover_weekly_lead_lag_pairs(
        weekly=weekly,
        discovery_mode="full",
        max_lag=max_lag_weeks,
        min_weeks=config.LEAD_LAG_MIN_WEEKS,
        min_corr=min_corr,
        quick_top_n=config.LEAD_LAG_QUICK_DISCOVERY_CATEGORIES,
        min_nonzero_pct=config.LEAD_LAG_MIN_NONZERO_PCT,
        fdr_alpha=config.LEAD_LAG_FDR_ALPHA,
        autocorr_warning=config.LEAD_LAG_AUTOCORR_WARNING,
        corr_drop_warning=config.LEAD_LAG_CORR_DROP_WARNING,
        train_ratio=config.LEAD_LAG_TRAIN_RATIO,
        validation_drop_warning=config.LEAD_LAG_VALIDATION_DROP_WARNING,
    )
    st.session_state["ll_full_discovery_cache"] = {
        "cache_key": cache_key,
        "result": full_res,
    }
    return full_res


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def _render_relationship_strip(
    primary_cat: str,
    secondary_cat: str,
    best_lag: dict,
    is_consistent: bool,
    status_label_override: str = None,
    tone_override: str = None,
) -> None:
    """Render a compact non-causal strip showing earlier/later categories and delay."""
    if status_label_override is not None and tone_override is not None:
        status_label = status_label_override
        if tone_override == "green":
            line_cls = "ca-rel-line ca-rel-line-green"
            pill_cls = "ca-rel-status ca-rel-status-green"
        elif tone_override == "amber":
            line_cls = "ca-rel-line ca-rel-line-amber"
            pill_cls = "ca-rel-status ca-rel-status-amber"
        else:
            line_cls = "ca-rel-line ca-rel-line-grey"
            pill_cls = "ca-rel-status ca-rel-status-grey"
    else:
        status_label, status_sev = _get_simple_status(best_lag, is_consistent)
        line_cls = "ca-rel-line ca-rel-line-solid" if is_consistent else "ca-rel-line"
        if status_sev == "low":
            pill_cls = "ca-rel-status ca-rel-status-consistent"
        elif status_sev == "critical":
            pill_cls = "ca-rel-status ca-rel-status-critical"
        elif status_sev == "moderate":
            pill_cls = "ca-rel-status ca-rel-status-exploratory"
        else:
            pill_cls = "ca-rel-status"

    lag_w = best_lag.get("lag_weeks")
    if lag_w is not None:
        unit = "week" if int(lag_w) == 1 else "weeks"
        delay_text = f"{int(lag_w)} {unit} later"
    else:
        delay_text = "No eligible delay"

    st.html(
        _compact_html(
            f"""
            <div class="ca-rel-strip">
                <div class="ca-rel-node">
                    <div class="ca-rel-role">Measured earlier</div>
                    <div class="ca-rel-name">{escape(primary_cat.title())}</div>
                </div>
                <div class="ca-rel-connector">
                    <div class="ca-rel-delay">{escape(delay_text)}</div>
                    <div class="{line_cls}"></div>
                    <span class="{pill_cls}">{escape(status_label)}</span>
                </div>
                <div class="ca-rel-node ca-rel-node-right">
                    <div class="ca-rel-role">Measured later</div>
                    <div class="ca-rel-name">{escape(secondary_cat.title())}</div>
                </div>
            </div>
            """
        )
    )


def _format_weeks_phrase(lag_value) -> str:
    """Turn a lag number into plain words like '1 week' or '2 weeks'."""
    if lag_value is None:
        return "an unknown delay"
    lag_num = int(lag_value)
    if lag_num == 1:
        return "1 week"
    return f"{lag_num} weeks"


def _evaluate_executive_evidence(
    primary_cat: str,
    secondary_cat: str,
    best_lag: dict,
    validation_result: dict,
    diff_result: dict,
    autocorr_primary: dict,
    autocorr_secondary: dict,
    min_corr: float,
) -> dict:
    """Build two compact evidence indicators, warnings, and one takeaway for Executive View.

    Uses only existing backend results. Color tone is strictly:
    - "green": successful check
    - "amber": caution or weakened relationship
    - "grey": unavailable or insufficient evidence
    """
    full_lag = best_lag.get("lag_weeks")
    matched_base = best_lag.get("matched_baseline_corr")
    matched_peak = best_lag.get("matched_peak_corr")
    improvement = best_lag.get("correlation_improvement")
    matched_n = int(best_lag.get("matched_weeks_used", 0) or 0)
    comp_type = best_lag.get("baseline_comparison_type")
    is_sparse = bool(best_lag.get("is_sparse_pair", False))
    is_candidate = bool(best_lag.get("is_candidate", False))

    val_res = validation_result if validation_result is not None else {}
    val_flags = val_res.get("flags", {})
    val_outcome = val_res.get("outcome_label")
    train_lag = val_res.get("train_lag")
    train_corr = val_res.get("train_delayed_corr")
    val_corr = val_res.get("val_delayed_corr")
    val_n = int(val_res.get("val_valid_pairs", 0) or 0)

    diff_res = diff_result if diff_result is not None else {}
    diff_warning = bool(diff_res.get("trend_warning", False))
    diff_reversed = bool(diff_res.get("direction_reversed", False))
    diff_raw_corr = diff_res.get("raw_corr")
    diff_corr = diff_res.get("diff_corr")

    # Check if the displayed full-history lag differs from the training-selected lag.
    lag_differs = False
    if full_lag is not None and train_lag is not None:
        if int(full_lag) != int(train_lag):
            lag_differs = True

    full_lag_text = _format_weeks_phrase(full_lag)
    train_lag_text = _format_weeks_phrase(train_lag)
    p_title = primary_cat.title()
    s_title = secondary_cat.title()

    # ------------------------------------------------------------------
    # 1. Same-week baseline comparison indicator
    # ------------------------------------------------------------------
    has_matched_baseline = (
        full_lag is not None
        and matched_base is not None
        and matched_peak is not None
        and improvement is not None
        and matched_n >= config.LEAD_LAG_MIN_WEEKS
        and comp_type == "Matched Target Weeks"
    )

    if not has_matched_baseline:
        base_tone = "grey"
        base_status = "Insufficient observations"
        base_detail = "Not enough overlapping weeks to compare."
    elif improvement <= 0:
        base_tone = "amber"
        base_status = "No improvement"
        base_detail = (
            f"Same week ({matched_base:.2f}) matches or exceeds "
            f"{full_lag_text} ({matched_peak:.2f})."
        )
    elif is_sparse:
        base_tone = "amber"
        base_status = "Sparse activity"
        base_detail = (
            f"Higher by {improvement:+.2f}, but sparse weeks may distort this gap."
        )
    elif matched_peak < min_corr:
        base_tone = "amber"
        base_status = "Weaker than target"
        base_detail = (
            f"{full_lag_text} ({matched_peak:.2f}) is stronger than same week "
            f"({matched_base:.2f}), below {min_corr:.2f}."
        )
    else:
        base_tone = "green"
        base_status = "Stronger than same-week"
        base_detail = (
            f"{full_lag_text} ({matched_peak:.2f}) is stronger than same week "
            f"({matched_base:.2f}) by {improvement:+.2f}."
        )

    # ------------------------------------------------------------------
    # 2. Historical consistency evaluation indicator
    # ------------------------------------------------------------------
    val_reversed = bool(val_flags.get("direction_reversal", False))
    val_insufficient = (
        val_outcome == "Insufficient Data"
        or bool(val_flags.get("insufficient_data", False))
    )
    val_no_train = (
        val_outcome == "No Qualifying Training Pattern"
        or bool(val_flags.get("training_did_not_qualify", False))
    )
    val_sparse = bool(val_flags.get("sparse_data", False))

    if full_lag is None or matched_n < config.LEAD_LAG_MIN_WEEKS:
        cons_tone = "grey"
        cons_status = "Insufficient observations"
        cons_detail = "Not enough valid weeks to check consistency."
    elif val_reversed:
        cons_tone = "amber"
        cons_status = "Direction reversal"
        if val_corr is not None and train_lag is not None:
            if lag_differs:
                cons_detail = (
                    f"Reversed in later weeks (r = {val_corr:.2f} at {train_lag_text}; "
                    f"chart shows {full_lag_text})."
                )
            else:
                cons_detail = (
                    f"Positive earlier, reversed in later weeks "
                    f"(r = {val_corr:.2f} at {train_lag_text})."
                )
        else:
            cons_detail = "Moved in the opposite direction in later weeks."
    elif diff_reversed:
        cons_tone = "amber"
        cons_status = "Direction reversal"
        if lag_differs:
            cons_detail = (
                f"Reversed on weekly changes (chart: {full_lag_text}; "
                f"validation tested {train_lag_text})."
            )
        else:
            cons_detail = "Reversed direction on week-to-week changes."
    elif is_sparse:
        cons_tone = "amber"
        cons_status = "Sparse activity"
        if lag_differs:
            cons_detail = (
                f"Too many quiet weeks (chart: {full_lag_text}; "
                f"validation tested {train_lag_text})."
            )
        else:
            cons_detail = "Too many zero-complaint weeks for reliable validation."
    elif improvement is not None and improvement <= 0:
        cons_tone = "amber"
        cons_status = "No improvement"
        if lag_differs:
            cons_detail = (
                f"Same-week is stronger (validation checked {train_lag_text}, "
                f"not {full_lag_text})."
            )
        else:
            cons_detail = "Delayed pattern did not beat the same-week baseline."
    elif val_insufficient:
        cons_tone = "grey"
        cons_status = "Insufficient validation history"
        if lag_differs:
            cons_detail = (
                f"Too few later-period weeks (training picked {train_lag_text}; "
                f"chart shows {full_lag_text})."
            )
        else:
            cons_detail = "Not enough later-period weeks to test consistency."
    elif val_no_train:
        cons_tone = "grey"
        cons_status = "No qualifying training pattern"
        if lag_differs:
            cons_detail = (
                f"Earlier history did not qualify (training peak: {train_lag_text}; "
                f"chart shows {full_lag_text})."
            )
        else:
            cons_detail = "No delayed pattern qualified in earlier history."
    elif val_outcome == "No Delayed Improvement":
        cons_tone = "amber"
        cons_status = "Weaker in validation"
        if val_corr is not None and train_lag is not None:
            if lag_differs:
                cons_detail = (
                    f"Tested {train_lag_text} (r = {val_corr:.2f}), not {full_lag_text}; "
                    "no gain over same week."
                )
            else:
                cons_detail = (
                    f"Did not beat same week in later weeks "
                    f"(r = {val_corr:.2f} at {train_lag_text})."
                )
        else:
            cons_detail = "Did not improve over same week in later history."
    elif val_outcome == "Weaker in Validation":
        cons_tone = "amber"
        cons_status = "Weaker in validation"
        if val_corr is not None and train_lag is not None:
            if lag_differs:
                cons_detail = (
                    f"Validation tested {train_lag_text} (r = {val_corr:.2f}), "
                    f"not displayed {full_lag_text}."
                )
            elif train_corr is not None:
                cons_detail = (
                    f"Dropped from {train_corr:.2f} to {val_corr:.2f} "
                    f"in later weeks ({train_lag_text})."
                )
            else:
                cons_detail = (
                    f"Weakened in later weeks (r = {val_corr:.2f} at {train_lag_text})."
                )
        else:
            cons_detail = "Weakened in the later historical period."
    elif val_outcome == "Historically Consistent" and lag_differs:
        # Never mark green if a different lag was evaluated in validation.
        cons_tone = "amber"
        if val_sparse:
            cons_status = "Sparse activity"
            cons_detail = (
                f"Tested {train_lag_text} (r = {val_corr:.2f}), not {full_lag_text}; "
                "sparse weeks present."
            )
        elif diff_warning:
            cons_status = "Trend-sensitive"
            cons_detail = (
                f"Tested {train_lag_text} (r = {val_corr:.2f}), not {full_lag_text}; "
                "drops on weekly changes."
            )
        else:
            cons_status = "Different lag validated"
            cons_detail = (
                f"Validation passed at {train_lag_text} (r = {val_corr:.2f}), "
                f"not displayed {full_lag_text}."
            )
    elif val_outcome == "Historically Consistent" and val_sparse:
        cons_tone = "amber"
        cons_status = "Sparse activity"
        if val_corr is not None and train_lag is not None:
            cons_detail = (
                f"Held up at {train_lag_text} (r = {val_corr:.2f}), "
                "but sparse in part of history."
            )
        else:
            cons_detail = "Sparse weeks found in training or validation."
    elif val_outcome == "Historically Consistent" and diff_warning:
        cons_tone = "amber"
        cons_status = "Trend-sensitive"
        if (
            val_corr is not None
            and diff_raw_corr is not None
            and diff_corr is not None
        ):
            cons_detail = (
                f"Held up at {train_lag_text} (r = {val_corr:.2f}), "
                f"drops on weekly changes ({diff_raw_corr:.2f} → {diff_corr:.2f})."
            )
        else:
            cons_detail = "Held up in later weeks, but drops on weekly changes."
    elif (
        val_outcome == "Historically Consistent"
        and not lag_differs
        and not diff_warning
        and not is_sparse
        and is_candidate
    ):
        cons_tone = "green"
        cons_status = "Historically consistent"
        if val_corr is not None and train_lag is not None:
            cons_detail = (
                f"Held up in later weeks at {train_lag_text} "
                f"(r = {val_corr:.2f}, {val_n} weeks)."
            )
        else:
            cons_detail = "Held up in the later historical period."
    elif diff_warning:
        cons_tone = "amber"
        cons_status = "Trend-sensitive"
        cons_detail = "Weakens sharply when comparing week-to-week changes."
    else:
        cons_tone = "grey"
        cons_status = "Insufficient validation history"
        cons_detail = "Validation could not confirm this displayed pattern."

    # ------------------------------------------------------------------
    # 3. Compact warnings (autocorrelation + non-duplicated trend warning)
    # ------------------------------------------------------------------
    warnings = []
    ac_p = autocorr_primary if autocorr_primary is not None else {}
    ac_s = autocorr_secondary if autocorr_secondary is not None else {}
    ac_p_strong = bool(ac_p.get("is_strong", False))
    ac_s_strong = bool(ac_s.get("is_strong", False))

    if ac_p_strong and ac_s_strong:
        warnings.append(
            "Both categories strongly repeat their prior week's level (high autocorrelation)."
        )
    elif ac_p_strong:
        ac_val = ac_p.get("autocorrelation")
        if ac_val is not None:
            warnings.append(
                f"{p_title} strongly repeats its prior week's level (autocorrelation {ac_val:.2f})."
            )
        else:
            warnings.append(f"{p_title} shows strong week-to-week persistence (autocorrelation).")
    elif ac_s_strong:
        ac_val = ac_s.get("autocorrelation")
        if ac_val is not None:
            warnings.append(
                f"{s_title} strongly repeats its prior week's level (autocorrelation {ac_val:.2f})."
            )
        else:
            warnings.append(f"{s_title} shows strong week-to-week persistence (autocorrelation).")

    if diff_warning and cons_status not in ("Trend-sensitive", "Direction reversal"):
        if diff_raw_corr is not None and diff_corr is not None:
            warnings.append(
                f"Trend warning: drops on weekly changes ({diff_raw_corr:.2f} → {diff_corr:.2f})."
            )
        else:
            warnings.append(
                "Trend warning: shared trends may drive part of this association."
            )

    # ------------------------------------------------------------------
    # 4. Short plain-English takeaway (no KPI repetition, non-causal)
    # ------------------------------------------------------------------
    if cons_status == "Historically consistent":
        takeaway = "Pattern stayed positive in later weeks. Worth field checks."
    elif cons_status == "Different lag validated":
        takeaway = (
            f"Chart shows {full_lag_text}, but later-history check tested {train_lag_text}."
        )
    elif cons_status == "Weaker in validation":
        if lag_differs and train_lag is not None:
            takeaway = (
                f"Later-history check tested {train_lag_text} (not {full_lag_text}) and weakened."
            )
        elif val_outcome == "No Delayed Improvement":
            takeaway = "Later weeks did not beat the same-week comparison."
        else:
            takeaway = "Pattern weakened in later weeks. Avoid fixed-delay planning."
    elif cons_status == "Trend-sensitive":
        if lag_differs and train_lag is not None:
            takeaway = (
                f"Sensitive to shared trends; validation tested {train_lag_text}, "
                f"not {full_lag_text}."
            )
        else:
            takeaway = "Drops sharply on weekly changes; shared trends may drive it."
    elif cons_status == "Direction reversal":
        if val_reversed:
            takeaway = "Direction flipped in later weeks. Not a reliable signal."
        else:
            takeaway = "Direction flipped on weekly changes. Likely shared trends."
    elif cons_status == "No improvement":
        takeaway = "Same-week movement is as strong as the delayed pattern."
    elif cons_status == "Sparse activity":
        takeaway = "Too many zero-complaint weeks for reliable timing checks."
    elif cons_status == "No qualifying training pattern":
        if lag_differs and train_lag is not None:
            takeaway = (
                f"No pattern qualified earlier (tested {train_lag_text}, not {full_lag_text})."
            )
        else:
            takeaway = "No pattern qualified in earlier history for validation."
    elif cons_status == "Insufficient validation history":
        if lag_differs and train_lag is not None:
            takeaway = (
                f"Too few later weeks to check (earlier pick: {train_lag_text}; "
                f"chart: {full_lag_text})."
            )
        else:
            takeaway = "Too few later weeks to test consistency."
    else:
        takeaway = "Not enough overlapping weeks to compare these categories."

    return {
        "baseline": {
            "label": "Same-week baseline",
            "status": base_status,
            "tone": base_tone,
            "detail": base_detail,
        },
        "consistency": {
            "label": "Historical consistency",
            "status": cons_status,
            "tone": cons_tone,
            "detail": cons_detail,
        },
        "warnings": warnings,
        "has_autocorr_warning": bool(ac_p_strong or ac_s_strong),
        "has_trend_warning": bool(diff_warning),
        "takeaway": takeaway,
        "strip_status": cons_status,
        "strip_tone": cons_tone,
        "lag_differs": lag_differs,
        "full_lag": full_lag,
        "train_lag": train_lag,
        "val_corr": val_corr,
        "val_outcome": val_outcome,
    }


def _build_executive_recommended_action(
    evidence: dict = None,
    is_insufficient_history: bool = False,
    is_full_pending: bool = False,
    no_qualifying_pair: bool = False,
) -> dict:
    """Return one short recommended action derived strictly from evidence and warnings.

    Warnings (trend, autocorrelation, sparsity, lag mismatch) always override
    overly confident recommendations.
    """
    if is_insufficient_history:
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Gather more weekly history before checking delayed links.",
            "evidence": f"Requires at least {config.LEAD_LAG_MIN_WEEKS} observed weeks.",
        }

    if is_full_pending:
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Run Full Discovery in Filters before drawing conclusions.",
            "evidence": "Full scan results are not ready yet.",
        }

    if no_qualifying_pair or evidence is None:
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Gather more evidence or select two categories manually in Filters.",
            "evidence": "No qualifying delayed pair found in this scope.",
        }

    base_status = evidence["baseline"]["status"]
    cons_status = evidence["consistency"]["status"]
    has_autocorr = bool(evidence.get("has_autocorr_warning", False))
    has_trend = bool(evidence.get("has_trend_warning", False))
    lag_differs = bool(evidence.get("lag_differs", False))

    if cons_status in ("Direction reversal", "No improvement") or base_status == "No improvement":
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Avoid relying on this delay for operational planning.",
            "evidence": "Direction reversed or no gain over same week.",
        }

    if cons_status in (
        "Insufficient observations",
        "Insufficient validation history",
        "No qualifying training pattern",
    ):
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Gather more historical data before acting on this pair.",
            "evidence": f"Check status: {cons_status}.",
        }

    if cons_status == "Weaker in validation" and (has_trend or has_autocorr):
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Monitor independently and review shared trends before acting.",
            "evidence": "Weakened in later weeks with shared-trend or repeat-pattern caution.",
        }

    if has_trend or has_autocorr or cons_status == "Trend-sensitive":
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Review shared seasonal or long-term trends before acting.",
            "evidence": "Shared-trend or repeat-pattern warning overrides delayed signal.",
        }

    if cons_status == "Sparse activity" or base_status == "Sparse activity":
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Gather more active weeks before relying on this link.",
            "evidence": "Sparse weekly activity limits reliability.",
        }

    if lag_differs or cons_status == "Different lag validated":
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Treat the displayed delay as unconfirmed and monitor independently.",
            "evidence": "Validation tested a different delay than the chart.",
        }

    if cons_status == "Weaker in validation" or base_status == "Weaker than target":
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Monitor both categories independently rather than using a fixed delay.",
            "evidence": "Relationship weakened in validation or fell below target.",
        }

    if cons_status == "Historically consistent" and base_status == "Stronger than same-week":
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Investigate shared factors with targeted field checks.",
            "evidence": "Passed same-week and later-history checks (non-causal).",
        }

    return {
        "label": "RECOMMENDED ACTION",
        "action": "Gather more evidence before operational use.",
        "evidence": "Relationship could not be confirmed.",
    }


def _render_evidence_indicators(evidence: dict) -> None:
    """Render two compact Green/Amber/Grey evidence indicators, warnings, and takeaway."""
    base = evidence["baseline"]
    cons = evidence["consistency"]
    warnings = evidence.get("warnings", [])
    takeaway = evidence.get("takeaway", "")

    warning_html = ""
    if warnings:
        warning_text = " ".join(warnings)
        warning_html = f'<div class="ca-ev-warn">Caution: {escape(warning_text)}</div>'

    st.html(
        _compact_html(
            f"""
            <div class="ca-ev-grid">
                <div class="ca-ev-item ca-ev-{base['tone']}">
                    <div class="ca-ev-label">{escape(base['label'])}</div>
                    <div class="ca-ev-status">
                        <span class="ca-ev-dot ca-ev-dot-{base['tone']}"></span>
                        {escape(base['status'])}
                    </div>
                    <div class="ca-ev-detail">{escape(base['detail'])}</div>
                </div>
                <div class="ca-ev-item ca-ev-{cons['tone']}">
                    <div class="ca-ev-label">{escape(cons['label'])}</div>
                    <div class="ca-ev-status">
                        <span class="ca-ev-dot ca-ev-dot-{cons['tone']}"></span>
                        {escape(cons['status'])}
                    </div>
                    <div class="ca-ev-detail">{escape(cons['detail'])}</div>
                </div>
            </div>
            <div class="ca-ev-takeaway">{escape(takeaway)}</div>
            {warning_html}
            <div class="ca-ev-limit">Historical association does not establish causation.</div>
            """
        )
    )


def _build_matched_comparison_chart(best_lag: dict):
    """Build a compact horizontal bar chart comparing matched same-week vs delayed correlation.

    Uses only matched_baseline_corr and matched_peak_corr computed on identical target weeks.
    Never plots unmatched correlations or converts correlations into percentages.
    """
    lag_w = best_lag.get("lag_weeks")
    matched_base = best_lag.get("matched_baseline_corr")
    matched_delayed = best_lag.get("matched_peak_corr")
    matched_n = int(best_lag.get("matched_weeks_used", 0) or 0)
    comparison_type = best_lag.get("baseline_comparison_type")

    if (
        go is None
        or lag_w is None
        or matched_base is None
        or matched_delayed is None
        or matched_n <= 0
        or comparison_type != "Matched Target Weeks"
    ):
        return None

    base_val = float(matched_base)
    delay_val = float(matched_delayed)
    lag_num = int(lag_w)
    delay_label = f"After {lag_num} {'week' if lag_num == 1 else 'weeks'}"

    has_negative = base_val < 0.0 or delay_val < 0.0
    x_range = [-1.0, 1.0] if has_negative else [0.0, 1.0]
    x_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0] if has_negative else [0.0, 0.25, 0.5, 0.75, 1.0]

    labels = ["Same week", delay_label]
    values = [base_val, delay_val]
    colors = [THEME["text_secondary"], THEME["accent"]]
    texts = [f"{base_val:.2f}", f"{delay_val:.2f}"]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=values,
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=texts,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=12, color=THEME["text_primary"]),
                customdata=[[matched_n], [matched_n]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Correlation: %{x:.2f}<br>"
                    "Matched weeks: %{customdata[0]:,}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        height=160,
        margin=dict(l=8, r=44, t=12, b=28),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font=dict(size=12, color=THEME["text_secondary"]),
        showlegend=False,
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        range=x_range,
        tickvals=x_ticks,
        tickformat=".2f",
        showgrid=True,
        gridcolor=THEME["border"],
        zeroline=True,
        zerolinewidth=1.5 if has_negative else 1.0,
        zerolinecolor=THEME["text_secondary"],
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickfont=dict(size=12, color=THEME["text_primary"]),
    )
    return fig


def _build_lag_profile_figure(
    lag_results: pd.DataFrame,
    best_lag: dict,
    is_consistent: bool,
    min_corr: float,
    height: int = 290,
):
    """Build the Lag Correlation Profile bar chart with baseline and threshold lines."""
    lag_chart_df = _build_lag_chart_data(lag_results, best_lag, is_consistent)
    lag_fig = build_bar_chart(
        lag_chart_df,
        x_col="Lag Label",
        y_col="Correlation",
        color_col="Bar Type",
        color_map={
            "candidate": THEME["risk_low"],
            "exploratory_peak": THEME["risk_moderate"],
            "baseline": THEME["text_muted"],
            "positive": THEME["accent"],
            "negative": THEME["risk_critical"],
        },
        height=height,
        x_title="Lag Offset (Weeks)",
        y_title="Pearson Correlation (r)",
        y_hover_format=".4f",
    )
    if lag_fig is not None:
        lag_fig.add_hline(y=0, line_width=1, line_color=THEME["text_secondary"])

        baseline_line_val = best_lag.get("matched_baseline_corr")
        baseline_line_label = "Matched Baseline"
        if baseline_line_val is None:
            baseline_line_val = best_lag.get("overall_baseline_corr")
            baseline_line_label = "Baseline (Lag 0w)"
        if baseline_line_val is not None:
            lag_fig.add_hline(
                y=float(baseline_line_val),
                line_width=1.5,
                line_dash="dash",
                line_color=THEME["risk_moderate"],
                annotation_text=f"{baseline_line_label}: {float(baseline_line_val):.2f}",
                annotation_position="top right",
                annotation_font=dict(size=10, color=THEME["risk_moderate"]),
            )

        lag_fig.add_hline(
            y=float(min_corr),
            line_width=1.5,
            line_dash="dot",
            line_color=THEME["accent"],
            annotation_text=f"Threshold: {float(min_corr):.2f}",
            annotation_position="bottom right",
            annotation_font=dict(size=10, color=THEME["accent"]),
        )
    return lag_fig


def _compute_exec_connect_summary(
    matrix_summary: dict,
    active_pairs: pd.DataFrame,
    discovery_meta: dict,
    is_full_mode: bool,
    is_full_pending: bool,
    focus_category: str = None,
) -> tuple:
    """Compute the 3 Executive KPIs and a dynamic non-causal conclusion."""
    avail_weeks = int(matrix_summary.get("available_weeks", 0))
    missing_weeks = int(matrix_summary.get("missing_weeks", 0))
    period_label = _format_period_label(matrix_summary)
    mode_short = "Full Discovery" if is_full_mode else "Quick Discovery"
    insufficient_history = avail_weeks < config.LEAD_LAG_MIN_WEEKS

    if missing_weeks > 0:
        weeks_caption = f"{period_label} ({missing_weeks} missing)"
    elif insufficient_history:
        weeks_caption = f"Below {config.LEAD_LAG_MIN_WEEKS}-week minimum"
    else:
        weeks_caption = period_label

    weeks_severity = "moderate" if insufficient_history else "info"

    # Case 1: Insufficient historical weeks (e.g. Demo mode ~5 weeks).
    if insufficient_history:
        subtitle = (
            f"Only {avail_weeks} weeks of history are available — at least "
            f"{config.LEAD_LAG_MIN_WEEKS} weeks are needed to test delayed patterns."
        )
        kpis = [
            {"label": "Historical Weeks", "value": f"{avail_weeks:,}", "caption": weeks_caption, "severity": weeks_severity},
            {"label": "Patterns Retained", "value": "N/A", "caption": "Insufficient history", "severity": "neutral"},
            {"label": "Consistent Links", "value": "N/A", "caption": "Insufficient history", "severity": "neutral"},
        ]
        return kpis, subtitle, {"insufficient_history": True, "retained": 0, "consistent": 0, "outgoing": 0, "incoming": 0}

    # Case 2: Full Discovery selected, waiting for user click (never substitute Quick counts).
    if is_full_pending:
        subtitle = (
            f"Full Discovery is selected across {avail_weeks:,} weeks. "
            "Open Filters and run Full Discovery to scan all categories."
        )
        kpis = [
            {"label": "Historical Weeks", "value": f"{avail_weeks:,}", "caption": weeks_caption, "severity": weeks_severity},
            {"label": "Patterns Retained", "value": "—", "caption": "Run Full Discovery", "severity": "neutral"},
            {"label": "Consistent Links", "value": "—", "caption": "Run Full Discovery", "severity": "neutral"},
        ]
        return kpis, subtitle, {"insufficient_history": False, "pending": True, "retained": 0, "consistent": 0, "outgoing": 0, "incoming": 0}

    # Case 3: Genuine discovery results (scoped to primary category during investigation).
    cats_n = int(discovery_meta.get("categories_considered", 0)) if discovery_meta else 0
    if active_pairs is None or active_pairs.empty:
        scoped_df = pd.DataFrame()
        outgoing_df = pd.DataFrame()
        incoming_df = pd.DataFrame()
    elif focus_category:
        target_low = str(focus_category).strip().lower()
        out_mask = active_pairs["Leading Category"].astype(str).str.strip().str.lower() == target_low
        in_mask = active_pairs["Following Category"].astype(str).str.strip().str.lower() == target_low
        outgoing_df = active_pairs[out_mask]
        incoming_df = active_pairs[in_mask]
        scoped_df = active_pairs[out_mask | in_mask]
    else:
        outgoing_df = pd.DataFrame()
        incoming_df = pd.DataFrame()
        scoped_df = active_pairs

    retained_n = int(len(scoped_df))
    if retained_n > 0:
        cons_mask = scoped_df["Relationship Status"].astype(str) == "Historically Consistent Candidate"
        consistent_n = int(cons_mask.sum())
    else:
        consistent_n = 0

    if focus_category:
        out_n = int(len(outgoing_df))
        in_n = int(len(incoming_df))
        out_cons = (
            int((outgoing_df["Relationship Status"].astype(str) == "Historically Consistent Candidate").sum())
            if out_n > 0
            else 0
        )
        in_cons = (
            int((incoming_df["Relationship Status"].astype(str) == "Historically Consistent Candidate").sum())
            if in_n > 0
            else 0
        )
        retained_cap = f"{out_n:,} earlier · {in_n:,} later"
        cons_cap = f"{out_cons:,} earlier · {in_cons:,} later"
        focus_title = focus_category.title()
        if retained_n == 0:
            subtitle = (
                f"No delayed patterns involving {focus_title} met the current thresholds "
                f"in {mode_short} across {avail_weeks:,} weeks."
            )
        elif consistent_n == 0:
            subtitle = (
                f"{retained_n:,} exploratory patterns involved {focus_title} "
                f"({out_n:,} earlier, {in_n:,} later). None passed all historical consistency checks."
            )
        else:
            subtitle = (
                f"{consistent_n:,} of {retained_n:,} patterns involving {focus_title} "
                "passed all historical consistency checks (association only, not causation)."
            )
    else:
        out_n = 0
        in_n = 0
        retained_cap = f"{mode_short} · {cats_n} categories" if cats_n > 0 else mode_short
        cons_cap = "Passed consistency checks" if consistent_n > 0 else "None passed all checks"
        if retained_n == 0:
            subtitle = (
                f"No delayed patterns met the current thresholds in {mode_short} "
                f"across {avail_weeks:,} weeks."
            )
        elif consistent_n == 0:
            subtitle = (
                f"{retained_n:,} exploratory patterns met the initial threshold in {mode_short}. "
                "None passed all historical consistency checks."
            )
        else:
            subtitle = (
                f"{consistent_n:,} of {retained_n:,} patterns in {mode_short} "
                "passed all historical consistency checks (association only, not causation)."
            )

    kpis = [
        {
            "label": "Historical Weeks",
            "value": f"{avail_weeks:,}",
            "caption": weeks_caption,
            "severity": weeks_severity,
        },
        {
            "label": "Patterns Retained",
            "value": f"{retained_n:,}",
            "caption": retained_cap,
            "severity": "info" if retained_n > 0 else "neutral",
        },
        {
            "label": "Consistent Links",
            "value": f"{consistent_n:,}",
            "caption": cons_cap,
            "severity": "low" if consistent_n > 0 else "moderate",
        },
    ]
    stats = {
        "insufficient_history": False,
        "pending": False,
        "retained": retained_n,
        "consistent": consistent_n,
        "outgoing": out_n,
        "incoming": in_n,
    }
    return kpis, subtitle, stats


def _render_executive_connect(df: pd.DataFrame, is_demo: bool) -> None:
    """Render the minimal, story-driven Executive view for 03 Connect."""
    required_cols = [
        config.COL_WEEK_START,
        config.COL_WARD,
        config.COL_CATEGORY,
        config.COL_ZONE,
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        render_story_header("03 / 05 · CONNECT", "Do other civic problems follow this pattern?")
        render_simple_empty_state(f"Dataset is missing required column(s): {missing_cols}.")
        render_investigation_transition("lead_lag")
        return

    unique_zones = sorted(df[config.COL_ZONE].dropna().astype(str).unique().tolist())
    zones = ["All Zones"] + unique_zones
    cats = sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())

    if len(cats) < 2:
        render_story_header("03 / 05 · CONNECT", "Do other civic problems follow this pattern?")
        render_simple_empty_state("At least 2 distinct complaint categories are required for comparison.")
        render_investigation_transition("lead_lag")
        return

    # Initialize defaults cleanly before rendering widgets (prevents Streamlit policy warnings).
    if "ll_max_lag" not in st.session_state:
        st.session_state["ll_max_lag"] = config.LEAD_LAG_MAX_LAG_WEEKS
    if "ll_min_corr" not in st.session_state:
        st.session_state["ll_min_corr"] = config.LEAD_LAG_MIN_ABS_CORR
    if "ll_discovery_mode" not in st.session_state:
        st.session_state["ll_discovery_mode"] = "Quick Discovery (Top 10 Active Categories)"

    max_lag_preview = int(st.session_state["ll_max_lag"])
    min_corr_preview = float(st.session_state["ll_min_corr"])

    if st.session_state.get("ll_zone") not in zones:
        st.session_state["ll_zone"] = "All Zones"
    zone_preview = str(st.session_state["ll_zone"])

    ward_options = ["All Wards"]
    if zone_preview != "All Zones":
        zone_df = df[df[config.COL_ZONE].astype(str) == zone_preview]
        ward_options = ward_options + sorted(
            zone_df[config.COL_WARD].dropna().astype(str).unique().tolist()
        )
    if zone_preview == "All Zones" or st.session_state.get("ll_scope") not in ward_options:
        st.session_state["ll_scope"] = "All Wards"
    ward_preview = str(st.session_state["ll_scope"])

    weekly_matrix, matrix_summary = _get_cached_weekly(df, is_demo, zone_preview, ward_preview)
    quick_res = _get_cached_quick_discovery(
        df=df,
        is_demo=is_demo,
        zone=zone_preview,
        ward=ward_preview,
        weekly=weekly_matrix,
        max_lag_weeks=max_lag_preview,
        min_corr=min_corr_preview,
    )
    quick_pairs = quick_res["pairs_df"]

    inv_active = is_investigation_active()
    inv_ctx = get_investigation_context() if inv_active else {}
    inv_zone = str(inv_ctx.get("zone", "")).strip().lower()
    inv_ward = str(inv_ctx.get("ward", "")).strip().lower()
    inv_cat = str(inv_ctx.get("category", "")).strip().lower()
    inv_matches_location = (
        inv_active
        and zone_preview.strip().lower() == inv_zone
        and ward_preview.strip().lower() == inv_ward
    )

    default_scope_key = (
        "demo" if is_demo else "real",
        zone_preview,
        ward_preview,
        bool(inv_matches_location),
        inv_cat if inv_matches_location else "",
    )
    if st.session_state.get("_ll_default_scope") != default_scope_key:
        required_primary = None
        if inv_matches_location:
            for c_name in cats:
                if c_name.strip().lower() == inv_cat:
                    required_primary = c_name
                    break
            if required_primary:
                st.session_state["ll_primary"] = required_primary

        sel_lead, sel_follow, _, sel_reason = _select_default_pair(
            quick_pairs,
            required_primary=required_primary,
        )
        if sel_lead and sel_follow and sel_lead in cats and sel_follow in cats and sel_lead != sel_follow:
            if not inv_matches_location:
                st.session_state["ll_primary"] = sel_lead
            st.session_state["ll_secondary"] = sel_follow
            st.session_state["_ll_auto_pair"] = (sel_lead, sel_follow)
            st.session_state["_ll_auto_reason"] = sel_reason
            st.session_state["_ll_auto_no_match"] = False
        else:
            if not inv_matches_location and st.session_state.get("ll_primary") not in cats:
                st.session_state["ll_primary"] = cats[0]
            st.session_state["ll_secondary"] = None
            st.session_state["_ll_auto_pair"] = None
            st.session_state["_ll_auto_reason"] = sel_reason
            st.session_state["_ll_auto_no_match"] = True
        st.session_state["_ll_default_scope"] = default_scope_key

    if st.session_state.get("ll_primary") not in cats:
        st.session_state["ll_primary"] = cats[0]
    current_primary = st.session_state["ll_primary"]
    if "ll_secondary" not in st.session_state:
        st.session_state["ll_secondary"] = None
    elif st.session_state["ll_secondary"] == current_primary:
        st.session_state["ll_secondary"] = None
    elif st.session_state["ll_secondary"] is not None and st.session_state["ll_secondary"] not in cats:
        st.session_state["ll_secondary"] = None

    header_slot = st.empty()
    meta_left, meta_right = st.columns([5.0, 1.3], gap="small", vertical_alignment="center")
    full_btn_clicked = False
    with meta_right:
        with st.popover("Filters", help="Filter location, categories, discovery mode, or thresholds", width="stretch"):
            zone = st.selectbox("Select Zone", zones, key="ll_zone")
            ward = st.selectbox(
                "Select Ward",
                ward_options,
                key="ll_scope",
                disabled=(zone == "All Zones"),
            )
            primary_cat = st.selectbox("Primary (Lead) Category", cats, key="ll_primary")
            secondary_options = [c_name for c_name in cats if c_name != primary_cat]
            secondary_cat = st.selectbox(
                "Secondary (Lag) Category",
                secondary_options,
                placeholder="Select a category to compare...",
                key="ll_secondary",
            )
            discovery_choice = st.radio(
                "Discovery Mode",
                options=[
                    "Quick Discovery (Top 10 Active Categories)",
                    "Full Discovery (All Available Categories)",
                ],
                key="ll_discovery_mode",
            )
            if discovery_choice.startswith("Full Discovery"):
                full_btn_clicked = st.button(
                    "Run Full Discovery",
                    type="primary",
                    width="stretch",
                    key="ll_run_full_btn",
                )
            max_lag_weeks = st.slider(
                "Max Lag (Weeks)",
                min_value=1,
                max_value=12,
                step=1,
                key="ll_max_lag",
            )
            min_corr = st.slider(
                "Minimum Correlation Threshold (r)",
                min_value=0.05,
                max_value=0.90,
                step=0.05,
                key="ll_min_corr",
            )
            st.button("Reset", key="ll_reset", on_click=_reset_lead_lag_filters, width="stretch")

    # Refresh weekly/Quick cache only if widget changes altered scope or thresholds.
    if (zone, ward) != (zone_preview, ward_preview):
        weekly_matrix, matrix_summary = _get_cached_weekly(df, is_demo, zone, ward)
    if (
        (zone, ward) != (zone_preview, ward_preview)
        or int(max_lag_weeks) != max_lag_preview
        or round(float(min_corr), 4) != round(min_corr_preview, 4)
    ):
        quick_res = _get_cached_quick_discovery(
            df=df,
            is_demo=is_demo,
            zone=zone,
            ward=ward,
            weekly=weekly_matrix,
            max_lag_weeks=max_lag_weeks,
            min_corr=min_corr,
        )
        quick_pairs = quick_res["pairs_df"]

    is_full_mode = discovery_choice.startswith("Full Discovery")
    cache_key = (
        "demo" if is_demo else "real",
        zone,
        ward,
        int(max_lag_weeks),
        round(float(min_corr), 4),
    )

    # Strictly separate Quick Discovery and Full Discovery (never mix results).
    is_full_pending = False
    if is_full_mode:
        if full_btn_clicked:
            with st.spinner("Scanning all category pairs..."):
                full_res = _run_full_discovery(weekly_matrix, max_lag_weeks, min_corr, cache_key)
            discovery_pairs = full_res["pairs_df"]
            discovery_meta = full_res["metadata"]
        else:
            stored_cache = st.session_state.get("ll_full_discovery_cache")
            if stored_cache is not None and stored_cache.get("cache_key") == cache_key:
                discovery_pairs = stored_cache["result"]["pairs_df"]
                discovery_meta = stored_cache["result"]["metadata"]
            else:
                discovery_pairs = pd.DataFrame()
                discovery_meta = None
                is_full_pending = True
    else:
        discovery_pairs = quick_pairs
        discovery_meta = quick_res["metadata"]

    inv_focus_cat = None
    if inv_active and zone.strip().lower() == inv_zone and ward.strip().lower() == inv_ward:
        if primary_cat.strip().lower() == inv_cat:
            inv_focus_cat = primary_cat

    kpis, subtitle_text, exec_stats = _compute_exec_connect_summary(
        matrix_summary=matrix_summary,
        active_pairs=discovery_pairs,
        discovery_meta=discovery_meta,
        is_full_mode=is_full_mode,
        is_full_pending=is_full_pending,
        focus_category=inv_focus_cat,
    )

    with header_slot:
        render_story_header(
            "03 / 05 · CONNECT",
            "Do these issues move together?",
            subtitle_text,
        )

    period_label = _format_period_label(matrix_summary)
    loc_label = _format_location_label(zone, ward)
    mode_label = "Full Discovery" if is_full_mode else "Quick Discovery (Top 10)"
    with meta_left:
        st.html(
            f'<div class="ca-find-period">{period_label} · {loc_label} · '
            f'All comparison categories · {mode_label}</div>'
        )

    if is_demo:
        st.info(
            "Demo mode contains ~5 weeks of synthetic data. Switch off Demo Mode to inspect "
            "full historical Lead-Lag findings."
        )

    if inv_active:
        render_filter_mismatch_notice(current_zone=zone, current_ward=ward, current_category=primary_cat)
        st.caption(
            f"Scope widened: Uses full history ({config.LEAD_LAG_MIN_WEEKS}+ weeks required) "
            "and retains all categories for cross-category comparison."
        )

    # Three minimal KPIs
    render_minimal_kpi_row(kpis)

    # Primary selected-pair relationship visualization
    auto_pair = st.session_state.get("_ll_auto_pair")
    auto_reason = st.session_state.get("_ll_auto_reason")
    sorted_pairs = _sort_discovery_pairs(discovery_pairs)
    exec_pairs = _filter_non_sparse_pairs(sorted_pairs)
    is_insufficient_history = bool(exec_stats.get("insufficient_history", False))

    # Hide meaningless diagrams and evidence indicators for insufficient history,
    # pending Full Discovery, or when no qualifying pair exists.
    if is_insufficient_history or is_full_pending or secondary_cat is None:
        if is_insufficient_history:
            avail_w = int(matrix_summary.get("available_weeks", 0))
            render_simple_empty_state(
                f"Only {avail_w} weeks of history are available — at least "
                f"{config.LEAD_LAG_MIN_WEEKS} weeks are needed to display comparisons and consistency checks."
            )
        elif is_full_pending:
            render_simple_empty_state(
                "Full Discovery is selected. Open Filters and click Run Full Discovery to scan all categories."
            )
        else:
            reason_msg = auto_reason or "No suitable delayed relationship met the current thresholds."
            render_simple_empty_state(
                f"{reason_msg} No unrelated category was substituted automatically. Open Filters to compare categories manually."
            )
        st.caption("Historical association does not establish causation.")
        empty_rec = _build_executive_recommended_action(
            is_insufficient_history=is_insufficient_history,
            is_full_pending=is_full_pending,
            no_qualifying_pair=(secondary_cat is None and not is_insufficient_history and not is_full_pending),
        )
        render_recommended_action(
            action=empty_rec["action"],
            evidence=empty_rec["evidence"],
            label=empty_rec["label"],
            severity="neutral",
        )
        render_investigation_transition("lead_lag")
        with st.expander("Explore other category relationships", expanded=False):
            if is_full_pending:
                st.info("Open Filters and click **Run Full Discovery** to scan all category pairs.")
            else:
                render_data_table(
                    _build_top5_discovery_table(exec_pairs),
                    empty_title="No qualifying delayed patterns to show",
                    empty_message="Try broadening the location filter or switching off Demo Mode.",
                    height=220,
                )
        with st.expander("How are relationships evaluated?", expanded=False):
            st.markdown(
                "- **Same-week baseline:** Compares same-week overlap and delayed overlap on identical target weeks.\n"
                "- **Historical consistency:** Selects a delay using the first 80% of history and tests it on the latest 20%.\n"
                "- **Warnings:** Highlights strong week-to-week persistence (autocorrelation), sharp drops on weekly changes, sparse weeks, or different delays.\n\n"
                "Historical association does not establish causation. Switch to **Analyst View** for full diagnostics and the category heatmap."
            )
        return

    heatmap_lag = st.session_state.get("ll_heatmap_lag", 0)
    if heatmap_lag > max_lag_weeks:
        heatmap_lag = 0
        st.session_state["ll_heatmap_lag"] = 0

    data = _compute_live_lead_lag(
        df=df,
        zone=zone,
        ward=ward,
        primary_cat=primary_cat,
        secondary_cat=secondary_cat,
        max_lag_weeks=max_lag_weeks,
        min_corr=min_corr,
        heatmap_lag=heatmap_lag,
        weekly=weekly_matrix,
        matrix_summary=matrix_summary,
    )
    best_lag = data["best_lag"]
    is_consistent = data["is_consistent"]
    val_res = data["validation_result"]
    diff_res = data["diff_result"]

    evidence = _evaluate_executive_evidence(
        primary_cat=primary_cat,
        secondary_cat=secondary_cat,
        best_lag=best_lag,
        validation_result=val_res,
        diff_result=diff_res,
        autocorr_primary=data["autocorr_primary"],
        autocorr_secondary=data["autocorr_secondary"],
        min_corr=min_corr,
    )

    st.html('<div class="ca-section-label">SELECTED PAIR</div>')
    with st.container(border=True):
        if auto_pair and (primary_cat, secondary_cat) == tuple(auto_pair) and auto_reason:
            st.caption(auto_reason)
        _render_relationship_strip(
            primary_cat=primary_cat,
            secondary_cat=secondary_cat,
            best_lag=best_lag,
            is_consistent=is_consistent,
            status_label_override=evidence["strip_status"],
            tone_override=evidence["strip_tone"],
        )

        head_col, info_col = st.columns([6.0, 0.55], gap="small", vertical_alignment="center")
        with head_col:
            st.markdown("**Same week vs. delayed link**")
        with info_col:
            with st.popover("i", help="How this comparison works"):
                matched_info_n = int(best_lag.get("matched_weeks_used", 0) or 0)
                lag_info_w = best_lag.get("lag_weeks")
                lag_phrase = (
                    f"{int(lag_info_w)} {'week' if int(lag_info_w) == 1 else 'weeks'} later"
                    if lag_info_w is not None
                    else "later weeks"
                )
                st.markdown(
                    f"Both bars compare the **exact same set of weeks** ({matched_info_n:,} matched weeks).\n\n"
                    "- **Same week** checks whether both categories rise and fall together in the same week.\n"
                    f"- **After the delay** checks whether the earlier category matches the later category {lag_phrase}.\n\n"
                    "Values measure association strength from `-1.00` to `+1.00` (not percentages). "
                    "A higher bar shows a stronger historical association, not proof of causation. "
                    "Full statistical details are inside **Analyst View**."
                )

        comp_fig = _build_matched_comparison_chart(best_lag)
        if comp_fig is not None:
            render_chart_or_empty(comp_fig, empty_title="Comparison unavailable", height_px=160)
            matched_n = int(best_lag.get("matched_weeks_used", 0) or 0)
            st.caption(
                f"Based on {matched_n:,} identical comparison weeks · Association score (-1 to +1)."
            )
        else:
            render_simple_empty_state(
                "Matched comparison is unavailable for this pair (not enough overlapping weeks or no eligible positive delay)."
            )

        _render_evidence_indicators(evidence)

    # One compact evidence-based recommended action before guided navigation
    exec_rec = _build_executive_recommended_action(evidence=evidence)
    if exec_rec["action"].startswith(("Investigate shared",)):
        ll_rec_sev = "info"
    elif exec_rec["action"].startswith(("Gather more", "Run Full")):
        ll_rec_sev = "neutral"
    else:
        ll_rec_sev = "caution"
    render_recommended_action(
        action=exec_rec["action"],
        evidence=exec_rec["evidence"],
        label=exec_rec["label"],
        severity=ll_rec_sev,
    )

    # Guided transition before collapsed expanders
    render_investigation_transition("lead_lag")

    # Four flat collapsed Executive expanders (no nested expanders)
    with st.expander("Explore other category relationships", expanded=False):
        if is_full_pending:
            st.info("Open Filters and click **Run Full Discovery** to scan all category pairs.")
        else:
            if not sorted_pairs.empty and len(exec_pairs) < len(sorted_pairs):
                excluded_n = len(sorted_pairs) - len(exec_pairs)
                st.caption(
                    f"Excluded {excluded_n} sparse candidate(s) from Executive Top 5. "
                    "Switch to Analyst View to inspect all rows."
                )
            render_data_table(
                _build_top5_discovery_table(exec_pairs),
                empty_title="No qualifying delayed patterns to show",
                empty_message="Try broadening the location filter or running Full Discovery.",
                height=220,
            )

    compare_standardized = False
    with st.expander("Compare weekly complaint trends", expanded=False):
        compare_standardized = st.checkbox(
            "Compare Standardized Trends",
            value=False,
            key="ll_standardize_trends",
            help="Z-score standardizes each category for display only (mean = 0, std = 1).",
        )
        if compare_standardized:
            dual_plot_df, dual_warnings = _standardize_two_series(
                data["dual_df"], "Primary", "Secondary"
            )
        else:
            dual_plot_df = data["dual_df"]
            dual_warnings = []
        for msg in dual_warnings:
            st.caption(f"Note: {msg}")
        dual_fig = build_dual_series_chart(
            dual_plot_df,
            x_col="Period",
            y1_col="Primary",
            y2_col="Secondary",
            name1=primary_cat,
            name2=secondary_cat,
            height=275,
            x_title="Week Start Date",
            y_title="Z-score" if compare_standardized else "Weekly Complaints",
        )
        if dual_fig is not None and compare_standardized:
            dual_fig.update_yaxes(title_text="Z-score (Std Dev)")
            dual_fig.add_hline(y=0, line_width=1, line_color=THEME["text_secondary"])
        render_chart_or_empty(
            dual_fig,
            empty_title="Historical comparison unavailable",
            empty_message="No overlapping weekly data for the selected filters.",
        )

    with st.expander("Explore different time delays", expanded=False):
        lag_fig = _build_lag_profile_figure(
            data["lag_results"], best_lag, is_consistent, min_corr, height=265
        )
        render_chart_or_empty(
            lag_fig,
            empty_title="Lag profile unavailable",
            empty_message=f"Requires at least {config.LEAD_LAG_MIN_WEEKS} valid weekly pairs.",
        )
        if best_lag["lag_weeks"] is not None:
            lag_w = best_lag["lag_weeks"]
            st.caption(
                f"Peak delay shown: {lag_w} week(s) · {primary_cat.title()} shifted forward "
                f"against {secondary_cat.title()}."
            )
            aligned_fig = build_dual_series_chart(
                data["aligned_df"],
                x_col="Period",
                y1_col="Primary_Shifted",
                y2_col="Secondary",
                name1=f"{primary_cat} (+{lag_w}w)",
                name2=secondary_cat,
                height=240,
                x_title="Week Start Date",
                y_title="Weekly Complaints",
            )
            render_chart_or_empty(
                aligned_fig,
                empty_title="Shifted comparison unavailable",
                empty_message="Not enough overlapping weeks to align.",
                height_px=180,
            )

    with st.expander("How are relationships evaluated?", expanded=False):
        st.markdown(
            "- **Same-week baseline:** Compares same-week overlap and delayed overlap on identical target weeks.\n"
            "- **Historical consistency:** Selects a delay from the first 80% of history and evaluates that exact delay on the latest 20%.\n"
            "- **Warnings:** Flags strong week-to-week persistence (autocorrelation), sharp drops on weekly changes, sparse weeks, or different training vs. chart delays.\n"
            "- **Discovery modes:** Quick Discovery scans the top 10 active categories; Full Discovery scans all categories. Results are never mixed.\n\n"
            "Historical association does not establish causation. Shared events such as monsoon rain can move two categories together. "
            "Switch to **Analyst View** for full diagnostics, statistical tables, and the category correlation heatmap."
        )


def render(df=None) -> None:
    """Route 03 Connect between minimal Executive view (default) and full Analyst view."""
    if get_view_mode() != "Analyst":
        is_demo = bool(st.session_state.get("use_demo_dataset", False))
        if df is None or df.empty:
            render_story_header("03 / 05 · CONNECT", "Do other civic problems follow this pattern?")
            render_simple_empty_state(
                "Load cleaned_data.csv or toggle Demo Mode in Settings to inspect this view."
            )
            render_investigation_transition("lead_lag")
            return
        _render_executive_connect(df, is_demo=is_demo)
        return

    _render_analyst_connect(df)


def _render_analyst_connect(df=None) -> None:
    """Render the full Analyst Lead-Lag Cross-Category Engine page."""
    spec = PAGE_MAP["lead_lag"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty

    if not is_live and not is_demo:
        render_page_header(
            spec.title,
            spec.subtitle,
            status_tag="Dataset Unavailable",
            module_num=spec.module_num,
            icon_key=spec.icon_key,
        )
        render_error_state(
            "Processed dataset is not available",
            f"Ensure `{config.PROCESSED_GRIEVANCES_PATH}` is present and valid.",
        )
        return

    tag_label = "Synthetic Demo Mode" if is_demo else "Real Historical Data"
    badge_label = "Synthetic Demo" if is_demo else "Live Engine"

    # 1. Page title and short description
    render_page_header(
        spec.title,
        "Helps departments test whether a rise in one complaint category tends to precede another by a few weeks (historical correlation only, not causation).",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    if is_live:
        required_cols = [
            config.COL_WEEK_START,
            config.COL_WARD,
            config.COL_CATEGORY,
            config.COL_ZONE,
        ]
        missing_cols = []
        for col in required_cols:
            if col not in df.columns:
                missing_cols.append(col)
        if missing_cols:
            render_error_state(
                "Dataset missing required columns for Lead-Lag analysis",
                f"Missing column(s): {missing_cols}",
            )
            return

    # Populate dropdowns from the actual active dataset (works identically for Real & Demo).
    unique_zones = (
        sorted(df[config.COL_ZONE].dropna().astype(str).unique().tolist())
        if config.COL_ZONE in df.columns
        else []
    )
    zones = ["All Zones"] + unique_zones
    cats = sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())

    if len(cats) < 2:
        st.warning("At least 2 distinct complaint categories are required for comparison.")
        return

    # Read current threshold values without mutating widget keys before rendering.
    max_lag_preview = int(st.session_state.get("ll_max_lag", config.LEAD_LAG_MAX_LAG_WEEKS))
    min_corr_preview = float(st.session_state.get("ll_min_corr", config.LEAD_LAG_MIN_ABS_CORR))

    # Guard zone/ward values before rendering widgets (prevents stale options on dataset switch).
    if st.session_state.get("ll_zone") not in zones:
        st.session_state["ll_zone"] = "All Zones"
    zone_preview = str(st.session_state.get("ll_zone", "All Zones"))

    ward_options = ["All Wards"]
    if zone_preview != "All Zones" and config.COL_ZONE in df.columns and config.COL_WARD in df.columns:
        zone_df = df[df[config.COL_ZONE].astype(str) == zone_preview]
        ward_options = ward_options + sorted(
            zone_df[config.COL_WARD].dropna().astype(str).unique().tolist()
        )
    if zone_preview == "All Zones" or st.session_state.get("ll_scope") not in ward_options:
        st.session_state["ll_scope"] = "All Wards"
    ward_preview = str(st.session_state.get("ll_scope", "All Wards"))

    # Compute weekly matrix & cached Quick Discovery ONCE before category widgets render.
    weekly_matrix, matrix_summary = _get_cached_weekly(df, is_demo, zone_preview, ward_preview)
    quick_res = _get_cached_quick_discovery(
        df=df,
        is_demo=is_demo,
        zone=zone_preview,
        ward=ward_preview,
        weekly=weekly_matrix,
        max_lag_weeks=max_lag_preview,
        min_corr=min_corr_preview,
    )
    quick_pairs = quick_res["pairs_df"]

    # Determine whether active investigation applies to the current location scope.
    inv_active = is_investigation_active()
    inv_ctx = get_investigation_context() if inv_active else {}
    inv_zone = str(inv_ctx.get("zone", "")).strip().lower()
    inv_ward = str(inv_ctx.get("ward", "")).strip().lower()
    inv_cat = str(inv_ctx.get("category", "")).strip().lower()
    inv_matches_location = (
        inv_active
        and zone_preview.strip().lower() == inv_zone
        and ward_preview.strip().lower() == inv_ward
    )

    # Apply smart defaults ONCE per scope (never overwrite explicit manual selections on reruns).
    default_scope_key = (
        "demo" if is_demo else "real",
        zone_preview,
        ward_preview,
        bool(inv_matches_location),
        inv_cat if inv_matches_location else "",
    )
    if st.session_state.get("_ll_default_scope") != default_scope_key:
        required_primary = None
        if inv_matches_location:
            # Match transferred investigation category case-insensitively to dataset labels.
            for c_name in cats:
                if c_name.strip().lower() == inv_cat:
                    required_primary = c_name
                    break
            if required_primary:
                st.session_state["ll_primary"] = required_primary

        sel_lead, sel_follow, _, sel_reason = _select_default_pair(
            quick_pairs,
            required_primary=required_primary,
        )
        if sel_lead and sel_follow and sel_lead in cats and sel_follow in cats and sel_lead != sel_follow:
            if not inv_matches_location:
                st.session_state["ll_primary"] = sel_lead
            st.session_state["ll_secondary"] = sel_follow
            st.session_state["_ll_auto_pair"] = (sel_lead, sel_follow)
            st.session_state["_ll_auto_reason"] = sel_reason
            st.session_state["_ll_auto_no_match"] = False
        else:
            if not inv_matches_location and st.session_state.get("ll_primary") not in cats:
                st.session_state["ll_primary"] = cats[0]
            st.session_state["ll_secondary"] = None
            st.session_state["_ll_auto_pair"] = None
            st.session_state["_ll_auto_reason"] = sel_reason
            st.session_state["_ll_auto_no_match"] = True
        st.session_state["_ll_default_scope"] = default_scope_key

    # Ensure widget values remain valid options before rendering.
    if st.session_state.get("ll_primary") not in cats:
        st.session_state["ll_primary"] = cats[0]
    current_primary = st.session_state.get("ll_primary", cats[0])
    if "ll_secondary" not in st.session_state:
        st.session_state["ll_secondary"] = None
    elif st.session_state.get("ll_secondary") == current_primary:
        st.session_state["ll_secondary"] = None
    elif st.session_state.get("ll_secondary") is not None and st.session_state.get("ll_secondary") not in cats:
        st.session_state["ll_secondary"] = None

    # 2. Zone, Ward, Primary and Secondary category selectors + Reset
    with st.container(border=True):
        c0, c1, c2, c3, c4 = st.columns([0.9, 0.9, 1.05, 1.05, 0.5], gap="medium")
        with c0:
            zone = st.selectbox("Select Zone", zones, key="ll_zone")
        with c1:
            ward = st.selectbox(
                "Select Ward",
                ward_options,
                key="ll_scope",
                disabled=(zone == "All Zones"),
            )
        with c2:
            primary_cat = st.selectbox("Primary (Lead) Category", cats, key="ll_primary")
        with c3:
            secondary_options = [category_name for category_name in cats if category_name != primary_cat]
            secondary_cat = st.selectbox(
                "Secondary (Lag) Category",
                secondary_options,
                placeholder="Select a category to compare...",
                key="ll_secondary",
            )
        with c4:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="ll_reset", on_click=_reset_lead_lag_filters, width="stretch")

    # 3. Collapsed Advanced Settings
    with st.expander("Advanced Settings", expanded=False):
        s1, s2 = st.columns(2, gap="large")
        with s1:
            max_lag_weeks = st.slider(
                "Max Lag (Weeks)",
                min_value=1,
                max_value=12,
                value=config.LEAD_LAG_MAX_LAG_WEEKS,
                step=1,
                key="ll_max_lag",
            )
        with s2:
            min_corr = st.slider(
                "Minimum Correlation Threshold (r)",
                min_value=0.05,
                max_value=0.90,
                value=config.LEAD_LAG_MIN_ABS_CORR,
                step=0.05,
                key="ll_min_corr",
            )

    if is_demo:
        st.info(
            "Demo mode contains ~5 weeks of synthetic data. Switch off Demo Mode to view "
            "full historical Lead-Lag findings."
        )

    # Disclose full historical period and broader category scope clearly.
    if matrix_summary.get("start_date") is not None and matrix_summary.get("end_date") is not None:
        period_text = (
            f"{matrix_summary['start_date'].strftime('%b %Y')} – "
            f"{matrix_summary['end_date'].strftime('%b %Y')} "
            f"({matrix_summary['available_weeks']} observed weeks)"
        )
    else:
        period_text = "No weekly data available"

    if inv_active:
        render_filter_mismatch_notice(current_zone=zone, current_ward=ward, current_category=primary_cat)
        st.caption(
            f"Scope note: Uses full historical period ({period_text}; minimum {config.LEAD_LAG_MIN_WEEKS} weeks required) "
            "and retains all other categories for cross-category comparison."
        )
    else:
        st.caption(f"Analysis period: **{period_text}** · All categories retained for comparison.")

    # Reuse cached Quick Discovery if zone/ward/thresholds changed on this rerun.
    if (zone, ward) != (zone_preview, ward_preview):
        weekly_matrix, matrix_summary = _get_cached_weekly(df, is_demo, zone, ward)
    if (
        (zone, ward) != (zone_preview, ward_preview)
        or int(max_lag_weeks) != max_lag_preview
        or round(float(min_corr), 4) != round(min_corr_preview, 4)
    ):
        quick_res = _get_cached_quick_discovery(
            df=df,
            is_demo=is_demo,
            zone=zone,
            ward=ward,
            weekly=weekly_matrix,
            max_lag_weeks=max_lag_weeks,
            min_corr=min_corr,
        )
        quick_pairs = quick_res["pairs_df"]

    auto_pair = st.session_state.get("_ll_auto_pair")
    auto_reason = st.session_state.get("_ll_auto_reason")
    if auto_pair and (primary_cat, secondary_cat) == tuple(auto_pair) and auto_reason:
        st.caption(auto_reason)

    # Honest no-pattern state when no suitable Quick Discovery pair exists and user has not chosen one.
    if secondary_cat is None:
        reason_msg = auto_reason or "No suitable delayed relationship met the current thresholds."
        st.info(
            f"{reason_msg} No unrelated category was substituted automatically. "
            "You may choose any comparison category manually above to inspect it."
        )
        is_exec_mode = get_view_mode() != "Analyst"
        sorted_quick = _sort_discovery_pairs(quick_pairs)
        shown_quick = _filter_non_sparse_pairs(sorted_quick) if is_exec_mode else sorted_quick
        with st.container(border=True):
            render_panel_header(
                "Automatic Pattern Discovery",
                "Top 5 non-sparse delayed patterns (Executive)."
                if is_exec_mode
                else "Top 5 delayed complaint patterns in the selected location.",
                tag="Top 5",
            )
            render_data_table(
                _build_top5_discovery_table(shown_quick),
                empty_title="No qualifying delayed patterns to show",
                empty_message="Try broadening the location filter or switching off Demo Mode.",
                height=220,
            )
        render_investigation_transition("lead_lag")
        return

    heatmap_lag = st.session_state.get("ll_heatmap_lag", 0)
    if heatmap_lag > max_lag_weeks:
        heatmap_lag = 0
        st.session_state["ll_heatmap_lag"] = 0

    data = _compute_live_lead_lag(
        df=df,
        zone=zone,
        ward=ward,
        primary_cat=primary_cat,
        secondary_cat=secondary_cat,
        max_lag_weeks=max_lag_weeks,
        min_corr=min_corr,
        heatmap_lag=heatmap_lag,
        weekly=weekly_matrix,
        matrix_summary=matrix_summary,
    )

    best_lag = data["best_lag"]
    is_consistent = data["is_consistent"]
    val_res = data["validation_result"]
    diff_res = data["diff_result"]

    # 4. Three KPI cards
    render_kpi_row(data["main_kpis"])
    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    # 5. One consolidated Key Finding and Recommendation card
    key_finding = _build_key_finding_card(
        primary_cat=primary_cat,
        secondary_cat=secondary_cat,
        zone=zone,
        ward=ward,
        best_lag=best_lag,
        is_consistent=is_consistent,
    )
    with st.container(border=True):
        render_panel_header(
            "Key Finding & Recommendation",
            tag="Consistent" if is_consistent else _get_simple_status(best_lag, is_consistent)[0],
        )
        render_finding_card(
            title=key_finding["title"],
            severity=key_finding["severity"],
            explanation=key_finding["explanation"],
            evidence=key_finding["evidence"],
        )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    # 6. Historical Comparison and Lag Correlation Profile side by side
    compare_standardized = st.checkbox(
        "Compare Standardized Trends",
        value=False,
        key="ll_standardize_trends",
        help="Z-score standardizes each category for display only (mean = 0, std = 1).",
    )

    col_left, col_right = st.columns([1.2, 1.0], gap="medium")
    with col_left:
        with st.container(border=True):
            if compare_standardized:
                dual_plot_df, dual_warnings = _standardize_two_series(
                    data["dual_df"], "Primary", "Secondary"
                )
                hist_subtitle = "Standardized weekly trends (display only)."
            else:
                dual_plot_df = data["dual_df"]
                dual_warnings = []
                hist_subtitle = f"Weekly complaints: {primary_cat} vs. {secondary_cat}."

            render_panel_header(
                f"How do {primary_cat} and {secondary_cat} move over time?",
                hist_subtitle + " Compare shapes using the checkbox above if one category is much larger.",
                tag=badge_label,
            )
            for msg in dual_warnings:
                st.caption(f"Note: {msg}")
            dual_fig = build_dual_series_chart(
                dual_plot_df,
                x_col="Period",
                y1_col="Primary",
                y2_col="Secondary",
                name1=primary_cat,
                name2=secondary_cat,
                height=290,
                x_title="Week Start Date",
                y_title="Z-score" if compare_standardized else "Weekly Complaints",
            )
            if dual_fig is not None and compare_standardized:
                dual_fig.update_yaxes(title_text="Z-score (Std Dev)")
                dual_fig.add_hline(y=0, line_width=1, line_color=THEME["text_secondary"])
            render_chart_or_empty(
                dual_fig,
                empty_title="Historical comparison unavailable",
                empty_message="No overlapping weekly data for the selected filters.",
            )
            dh_insight, dh_helps, dh_action = _explain_dual_history(
                dual_plot_df, primary_cat, secondary_cat, compare_standardized
            )
            render_chart_explanation(dh_insight, dh_helps, dh_action)

    with col_right:
        with st.container(border=True):
            render_panel_header(
                "Can one complaint category provide an early warning for the other?",
                f"Bar height shows Pearson correlation (r) at same-week (Lag 0w) and delays of 1–{max_lag_weeks} weeks. Higher green bars mean stronger consistent delay.",
                tag=badge_label,
            )
            lag_chart_df = _build_lag_chart_data(data["lag_results"], best_lag, is_consistent)
            lag_fig = build_bar_chart(
                lag_chart_df,
                x_col="Lag Label",
                y_col="Correlation",
                color_col="Bar Type",
                color_map={
                    "candidate": THEME["risk_low"],
                    "exploratory_peak": THEME["risk_moderate"],
                    "baseline": THEME["text_muted"],
                    "positive": THEME["accent"],
                    "negative": THEME["risk_critical"],
                },
                height=290,
                x_title="Lag Offset (Weeks)",
                y_title="Pearson Correlation (r)",
                y_hover_format=".4f",
            )
            if lag_fig is not None:
                lag_fig.add_hline(y=0, line_width=1, line_color=THEME["text_secondary"])

                baseline_line_val = best_lag.get("matched_baseline_corr")
                baseline_line_label = "Matched Baseline"
                if baseline_line_val is None:
                    baseline_line_val = best_lag.get("overall_baseline_corr")
                    baseline_line_label = "Baseline (Lag 0w)"
                if baseline_line_val is not None:
                    lag_fig.add_hline(
                        y=float(baseline_line_val),
                        line_width=1.5,
                        line_dash="dash",
                        line_color=THEME["risk_moderate"],
                        annotation_text=f"{baseline_line_label}: {float(baseline_line_val):.2f}",
                        annotation_position="top right",
                        annotation_font=dict(size=10, color=THEME["risk_moderate"]),
                    )

                lag_fig.add_hline(
                    y=float(min_corr),
                    line_width=1.5,
                    line_dash="dot",
                    line_color=THEME["accent"],
                    annotation_text=f"Threshold: {float(min_corr):.2f}",
                    annotation_position="bottom right",
                    annotation_font=dict(size=10, color=THEME["accent"]),
                )

            render_chart_or_empty(
                lag_fig,
                empty_title="Lag profile unavailable",
                empty_message=f"Requires at least {config.LEAD_LAG_MIN_WEEKS} valid weekly pairs.",
            )
            lp_insight, lp_helps, lp_action = _explain_lag_profile(
                data["lag_results"], best_lag, is_consistent, primary_cat, secondary_cat
            )
            render_chart_explanation(lp_insight, lp_helps, lp_action)
            render_how_calculated(
                [
                    "A leading category comes earlier in time; a following (lagging) category is measured `k` weeks later.",
                    "Pearson `r` ranges from `-1` (moves opposite) to `+1` (moves together); `0` means no linear link.",
                    "Amber dashed line marks same-week overlap (Lag 0w baseline); blue dotted line marks your minimum threshold.",
                ],
                limitations=[
                    "**Correlation does not prove causation.** Shared triggers like monsoon rain can move two categories together.",
                ],
            )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    # 7. Automatic Pattern Discovery (top 5 only, clean columns)
    with st.container(border=True):
        render_panel_header(
            "Automatic Pattern Discovery",
            "Top 5 delayed complaint patterns in the selected location.",
            tag="Top 5",
        )

        dm_col1, dm_col2 = st.columns([2.3, 1.0], gap="medium")
        with dm_col1:
            discovery_choice = st.radio(
                "Discovery Mode",
                options=[
                    "Quick Discovery (Top 10 Active Categories)",
                    "Full Discovery (All Available Categories)",
                ],
                horizontal=True,
                key="ll_discovery_mode",
            )

        is_full_mode = discovery_choice.startswith("Full Discovery")
        cache_key = (
            "demo" if is_demo else "real",
            zone,
            ward,
            int(max_lag_weeks),
            round(float(min_corr), 4),
        )

        discovery_pairs = pd.DataFrame()
        discovery_meta = None

        with dm_col2:
            if is_full_mode:
                if st.button(
                    "Run Full Discovery",
                    type="primary",
                    width="stretch",
                    key="ll_run_full_btn",
                ):
                    with st.spinner("Scanning all category pairs..."):
                        full_res = discover_weekly_lead_lag_pairs(
                            weekly=data["weekly"],
                            discovery_mode="full",
                            max_lag=max_lag_weeks,
                            min_weeks=config.LEAD_LAG_MIN_WEEKS,
                            min_corr=min_corr,
                            quick_top_n=config.LEAD_LAG_QUICK_DISCOVERY_CATEGORIES,
                            min_nonzero_pct=config.LEAD_LAG_MIN_NONZERO_PCT,
                            fdr_alpha=config.LEAD_LAG_FDR_ALPHA,
                            autocorr_warning=config.LEAD_LAG_AUTOCORR_WARNING,
                            corr_drop_warning=config.LEAD_LAG_CORR_DROP_WARNING,
                            train_ratio=config.LEAD_LAG_TRAIN_RATIO,
                            validation_drop_warning=config.LEAD_LAG_VALIDATION_DROP_WARNING,
                        )
                    st.session_state["ll_full_discovery_cache"] = {
                        "cache_key": cache_key,
                        "result": full_res,
                    }
                    discovery_pairs = full_res["pairs_df"]
                    discovery_meta = full_res["metadata"]

        if not is_full_mode:
            discovery_pairs = quick_pairs
            discovery_meta = quick_res["metadata"]
        elif discovery_meta is None:
            stored_cache = st.session_state.get("ll_full_discovery_cache")
            if stored_cache is not None and stored_cache.get("cache_key") == cache_key:
                discovery_pairs = stored_cache["result"]["pairs_df"]
                discovery_meta = stored_cache["result"]["metadata"]
            else:
                st.info("Click **Run Full Discovery** to scan all available category pairs.")

        sorted_pairs = _sort_discovery_pairs(discovery_pairs)
        is_exec_mode = get_view_mode() != "Analyst"
        top5_source = _filter_non_sparse_pairs(sorted_pairs) if is_exec_mode else sorted_pairs
        top5_df = _build_top5_discovery_table(top5_source)
        if is_exec_mode and not sorted_pairs.empty and len(top5_source) < len(sorted_pairs):
            excluded_n = len(sorted_pairs) - len(top5_source)
            st.caption(
                f"Excluded {excluded_n} sparse candidate(s) from Executive Top 5. "
                "All technical results remain visible in View Technical Analysis."
            )
        render_data_table(
            top5_df,
            empty_title="No delayed patterns to show yet",
            empty_message="Try broadening the location filter or running Full Discovery.",
            height=220,
        )

    # Guided transition after primary discovery findings (before collapsed technical analysis)
    render_investigation_transition("lead_lag")

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # 8. Collapsed Technical Analysis (no nested expanders — simple subheadings only)
    with st.expander("View Technical Analysis", expanded=False):
        st.markdown("#### Remaining Metrics")
        render_kpi_row(data["tech_kpis"])

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Do the shifted peaks actually line up week by week?")
        if best_lag["lag_weeks"] is not None:
            lag_w = best_lag["lag_weeks"]
            label_mode = "Historically consistent lag" if is_consistent else "Exploratory peak"
            aligned_subtitle = (
                f"{label_mode}: {primary_cat} shifted +{lag_w} week(s) vs. {secondary_cat} "
                f"(r = {best_lag['peak_correlation']:.4f})."
            )
            aligned_name_1 = f"{primary_cat} (shifted +{lag_w}w)"
        else:
            aligned_subtitle = "No eligible positive lag available for shifted alignment."
            aligned_name_1 = f"{primary_cat} (shifted)"

        if compare_standardized:
            aligned_plot_df, aligned_warnings = _standardize_two_series(
                data["aligned_df"], "Primary_Shifted", "Secondary"
            )
            aligned_subtitle = aligned_subtitle + " (Z-score standardized)"
        else:
            aligned_plot_df = data["aligned_df"]
            aligned_warnings = []

        st.caption(aligned_subtitle)
        for msg in aligned_warnings:
            st.caption(f"Note: {msg}")
        aligned_fig = build_dual_series_chart(
            aligned_plot_df,
            x_col="Period",
            y1_col="Primary_Shifted",
            y2_col="Secondary",
            name1=aligned_name_1,
            name2=secondary_cat,
            height=265,
            x_title="Week Start Date",
            y_title="Z-score" if compare_standardized else "Weekly Complaints",
        )
        if aligned_fig is not None and compare_standardized:
            aligned_fig.update_yaxes(title_text="Z-score (Std Dev)")
            aligned_fig.add_hline(y=0, line_width=1, line_color=THEME["text_secondary"])
        render_chart_or_empty(
            aligned_fig,
            empty_title="Lag-aligned comparison unavailable",
            empty_message="Not enough eligible positive-lag weeks to align.",
            height_px=190,
        )
        al_insight, al_helps, al_action = _explain_lag_aligned(
            aligned_plot_df,
            primary_cat,
            secondary_cat,
            best_lag.get("lag_weeks"),
            best_lag.get("peak_correlation"),
            is_consistent,
        )
        render_chart_explanation(al_insight, al_helps, al_action)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Which pairs across the top 10 categories show the strongest link at this lag?")
        lag_options = list(range(0, max_lag_weeks + 1))
        st.selectbox(
            "Heatmap Lag (Weeks)",
            options=lag_options,
            index=lag_options.index(heatmap_lag),
            key="ll_heatmap_lag",
            help="Lag 0 = same week. Lag 2 compares each row 2 weeks earlier against each column.",
        )
        hm_fig = build_heatmap(
            data["corr_matrix"],
            height=500,
            zmin=-1.0,
            zmax=1.0,
            diverging=True,
            x_title="Following (Lag) Category",
            y_title="Leading Category",
        )
        if hm_fig is not None:
            hm_fig.update_traces(
                colorscale=[
                    [0.0, THEME["risk_critical"]],
                    [0.5, THEME["bg_surface"]],
                    [1.0, THEME["accent"]],
                ],
                zmid=0.0,
                zmin=-1.0,
                zmax=1.0,
            )
            hm_fig.update_layout(margin=dict(l=170, r=20, t=20, b=120))
            hm_fig.update_xaxes(
                title_text="Following (Lag) Category",
                tickangle=-30,
                tickfont=dict(size=10.5, color=THEME["text_secondary"]),
            )
            hm_fig.update_yaxes(
                title_text="Leading Category",
                tickfont=dict(size=10.5, color=THEME["text_secondary"]),
            )
        render_chart_or_empty(
            hm_fig,
            empty_title="Correlation heatmap unavailable",
            empty_message="Not enough active categories or valid weeks in this scope.",
        )
        hm_insight, hm_helps, hm_action = _explain_corr_heatmap(data["corr_matrix"], heatmap_lag)
        render_chart_explanation(hm_insight, hm_helps, hm_action)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Lag-1 Autocorrelation Screening")
        ac_p = data["autocorr_primary"]
        ac_s = data["autocorr_secondary"]
        ac1, ac2 = st.columns(2, gap="large")
        with ac1:
            if ac_p["autocorrelation"] is not None:
                st.markdown(f"- **{primary_cat}:** `{ac_p['autocorrelation']:+.4f}` (`{ac_p['valid_pairs']}` pairs) — **{ac_p['status']}**")
            else:
                st.markdown(f"- **{primary_cat}:** `Unavailable` — {ac_p['message']}")
            if ac_p["is_strong"]:
                st.warning(ac_p["message"])
        with ac2:
            if ac_s["autocorrelation"] is not None:
                st.markdown(f"- **{secondary_cat}:** `{ac_s['autocorrelation']:+.4f}` (`{ac_s['valid_pairs']}` pairs) — **{ac_s['status']}**")
            else:
                st.markdown(f"- **{secondary_cat}:** `Unavailable` — {ac_s['message']}")
            if ac_s["is_strong"]:
                st.warning(ac_s["message"])

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Trend Sensitivity (First-Order Differencing)")
        trend_table_df = pd.DataFrame(
            [
                {"Metric": "Selected Lag", "Value": f"{diff_res['lag_weeks']} week(s)" if diff_res["lag_weeks"] is not None else "Unavailable"},
                {"Metric": "Raw Correlation", "Value": f"{diff_res['raw_corr']:.4f}" if diff_res["raw_corr"] is not None else "Unavailable"},
                {"Metric": "Differenced Correlation", "Value": f"{diff_res['diff_corr']:.4f}" if diff_res["diff_corr"] is not None else "Unavailable"},
                {"Metric": "Correlation Change", "Value": f"{diff_res['corr_change']:+.4f}" if diff_res["corr_change"] is not None else "Unavailable"},
                {"Metric": "Valid Pairs", "Value": str(diff_res["valid_pairs"])},
                {"Metric": "Interpretation", "Value": diff_res["interpretation"]},
            ]
        )
        render_data_table(trend_table_df, height=245)
        if diff_res["trend_warning"]:
            st.warning(diff_res["interpretation"])

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Historical Validation (Chronological Split)")
        train_lag_text = f"{val_res['train_lag']} week(s) (Training Only)" if val_res["train_lag"] is not None else "None Qualified"
        val_lag_text = f"{val_res['train_lag']} week(s) (Same Training Lag)" if val_res["train_lag"] is not None else "Not Evaluated"
        full_lag_text = f"{best_lag['lag_weeks']} week(s)" if best_lag["lag_weeks"] is not None else "None"
        st.caption(
            f"Full-history exploratory lag: **{full_lag_text}** · Training-selected lag: **{train_lag_text}** "
            f"(first {int(config.LEAD_LAG_TRAIN_RATIO * 100)}% = Training, last {int((1 - config.LEAD_LAG_TRAIN_RATIO) * 100)}% = Validation)."
        )
        val_table_df = pd.DataFrame(
            [
                {"Metric": "Date Range", "Training": val_res["train_range"], "Validation": val_res["val_range"]},
                {"Metric": "Evaluated Lag", "Training": train_lag_text, "Validation": val_lag_text},
                {
                    "Metric": "Delayed Correlation",
                    "Training": f"{val_res['train_delayed_corr']:.4f}" if val_res["train_delayed_corr"] is not None else "Unavailable",
                    "Validation": f"{val_res['val_delayed_corr']:.4f}" if val_res["val_delayed_corr"] is not None else "Unavailable",
                },
                {
                    "Metric": "Matched Baseline",
                    "Training": f"{val_res['train_matched_baseline']:.4f}" if val_res["train_matched_baseline"] is not None else "Unavailable",
                    "Validation": f"{val_res['val_matched_baseline']:.4f}" if val_res["val_matched_baseline"] is not None else "Unavailable",
                },
                {
                    "Metric": "Improvement",
                    "Training": f"{val_res['train_improvement']:+.4f}" if val_res["train_improvement"] is not None else "Unavailable",
                    "Validation": f"{val_res['val_improvement']:+.4f}" if val_res["val_improvement"] is not None else "Unavailable",
                },
                {"Metric": "Valid Pairs", "Training": str(val_res["train_valid_pairs"]), "Validation": str(val_res["val_valid_pairs"])},
            ]
        )
        render_data_table(val_table_df, height=245)
        if val_res["outcome_label"] == "Historically Consistent":
            st.success(f"**{val_res['outcome_label']}:** {val_res['primary_status']}")
        else:
            st.warning(f"**{val_res['outcome_label']}:** {val_res['primary_status']}")

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Statistical Details (Exploratory)")
        p_sparse = data["primary_sparsity"]
        s_sparse = data["secondary_sparsity"]
        summary = data["matrix_summary"]
        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.markdown(f"- **Observed weeks:** `{summary['available_weeks']}` (`{summary['missing_weeks']}` missing as `NaN`)")
            st.markdown(f"- **Raw Pearson p-value (exploratory) — Peak lag:** `{_format_raw_p_value(best_lag.get('raw_p_value'))}`")
            st.markdown(f"- **Raw Pearson p-value (exploratory) — Matched baseline:** `{_format_raw_p_value(best_lag.get('matched_baseline_p_value'))}`")
            st.markdown(f"- **Comparison basis:** {best_lag['baseline_comparison_type']}")
        with d2:
            st.markdown(f"- **{primary_cat}:** `{p_sparse['nonzero_weeks']} / {p_sparse['observed_weeks']}` non-zero weeks (`{p_sparse['nonzero_pct']:.1f}%`)")
            st.markdown(f"- **{secondary_cat}:** `{s_sparse['nonzero_weeks']} / {s_sparse['observed_weeks']}` non-zero weeks (`{s_sparse['nonzero_pct']:.1f}%`)")
            st.caption(
                "Raw Pearson and BH-adjusted p-values are exploratory only and do not fix "
                "autocorrelation or seasonality. They are not reliability percentages."
            )

        render_data_table(_format_lag_table_for_display(data["lag_results"]), height=240)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Detailed Discovery Results")
        if discovery_meta is not None:
            st.caption(
                f"Mode: **{discovery_meta['discovery_mode'].title()}** · "
                f"Pairs: **{discovery_meta['valid_ordered_pairs']}/{discovery_meta['total_ordered_pairs']} valid** · "
                f"BH family: **{discovery_meta['valid_pvalue_tests']:,}** tests "
                f"(p < {discovery_meta['fdr_alpha']:.2f}: **{discovery_meta['bh_below_alpha_count']:,}**) · "
                f"Stage 4/5 checked: **{discovery_meta['promising_candidates_checked']}** · "
                "Validation scope: **Retrospective Diagnostic**"
            )
        render_data_table(
            _format_pairs_for_display(sorted_pairs.head(100)),
            empty_title="No detailed discovery rows available",
            empty_message="Run Quick or Full Discovery above to view complete statistical results.",
            height=380,
        )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    # 9. Collapsed Methodology and Limitations
    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Filters by **Zone Name** first and then **Ward Name** because 163 ward names appear in more than one zone.",
            "Uses Monday-aligned weekly counts (`0` for absent category in active weeks, `NaN` for missing calendar weeks).",
            "Selects positive delayed correlations (`Lag > 0`, `r > 0`, `>= 26` valid pairs) and compares against a matched same-week baseline.",
            "Applies Benjamini-Hochberg correction, autocorrelation screening, first-order differencing, and chronological historical validation inside Technical Analysis.",
        ],
        limitations=[
            "**Correlation is not causation:** Shared events like rainfall, festivals, or reporting drives can cause lagged correlations without direct causation.",
            "**Retrospective prototype:** Historical validation on discovery-screened pairs is retrospective, not independent predictive validation.",
            "**Exploratory p-values:** Ordinary Pearson and BH-adjusted p-values may be affected by autocorrelation and seasonality.",
            "**No verified GPS or causal logs:** Confirm signals with local field teams before operational action.",
        ],
    )
