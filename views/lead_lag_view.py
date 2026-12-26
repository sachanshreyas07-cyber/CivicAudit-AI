"""Module 03: Lead-Lag Cross-Category Engine page view.

Simplified hackathon view for municipal officers:
1. Key decision KPIs and one plain-English recommendation appear at the top.
2. Two visual charts and the top 5 discovered patterns sit directly below.
3. All technical diagnostics live inside one collapsed "View Technical Analysis" expander.
"""

import pandas as pd
import streamlit as st

import config
from components.cards import render_finding_card, render_kpi_row, render_panel_header
from components.charts import (
    build_bar_chart,
    build_dual_series_chart,
    build_heatmap,
    render_chart_or_empty,
)
from components.demo_data import DEMO_CATEGORIES, DEMO_WARDS
from components.explain import render_chart_explanation, render_how_calculated
from components.layout import render_page_header
from components.placeholders import (
    render_data_table,
    render_error_state,
    render_methodology_section,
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
    """Reset Lead-Lag filters to safe defaults."""
    st.session_state["ll_zone"] = "All Zones"
    st.session_state["ll_scope"] = "All Wards"
    st.session_state["ll_max_lag"] = config.LEAD_LAG_MAX_LAG_WEEKS
    st.session_state["ll_min_corr"] = config.LEAD_LAG_MIN_ABS_CORR
    st.session_state["ll_heatmap_lag"] = 0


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
        "closely. Dark blue means positive association; dark red means negative; white means near zero."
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
) -> dict:
    """Run all pair-level calculations and diagnostics for the selected filters."""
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


def render(df=None) -> None:
    """Render the simplified Lead-Lag Cross-Category Engine page."""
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

    if is_live:
        unique_zones = sorted(df[config.COL_ZONE].dropna().astype(str).unique().tolist())
        zones = ["All Zones"] + unique_zones
        cats = sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())
    else:
        zones = ["All Zones"]
        cats = list(DEMO_CATEGORIES)

    if len(cats) < 2:
        st.warning("At least 2 distinct complaint categories are required for comparison.")
        return

    # 2. Zone, Ward, Primary and Secondary category selectors + Reset
    with st.container(border=True):
        c0, c1, c2, c3, c4 = st.columns([0.9, 0.9, 1.05, 1.05, 0.5], gap="medium")
        with c0:
            zone = st.selectbox("Select Zone", zones, key="ll_zone")

        ward_options = ["All Wards"]
        if is_live and zone != "All Zones":
            zone_df = df[df[config.COL_ZONE].astype(str) == zone]
            ward_options = ward_options + sorted(
                zone_df[config.COL_WARD].dropna().astype(str).unique().tolist()
            )
        elif not is_live:
            ward_options = list(DEMO_WARDS)

        with c1:
            ward = st.selectbox(
                "Select Ward",
                ward_options,
                key="ll_scope",
                disabled=(zone == "All Zones"),
            )
        with c2:
            primary_cat = st.selectbox("Primary (Lead) Category", cats, index=0, key="ll_primary")
        with c3:
            secondary_options = []
            for category_name in cats:
                if category_name != primary_cat:
                    secondary_options.append(category_name)
            secondary_cat = st.selectbox(
                "Secondary (Lag) Category",
                secondary_options,
                index=0,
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
                dual_fig.add_hline(y=0, line_width=1, line_color="#94A3B8")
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
                lag_fig.add_hline(y=0, line_width=1, line_color="#94A3B8")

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
            quick_res = discover_weekly_lead_lag_pairs(
                weekly=data["weekly"],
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
            discovery_pairs = quick_res["pairs_df"]
            discovery_meta = quick_res["metadata"]
        elif discovery_meta is None:
            stored_cache = st.session_state.get("ll_full_discovery_cache")
            if stored_cache is not None and stored_cache.get("cache_key") == cache_key:
                discovery_pairs = stored_cache["result"]["pairs_df"]
                discovery_meta = stored_cache["result"]["metadata"]
            else:
                st.info("Click **Run Full Discovery** to scan all available category pairs.")

        sorted_pairs = _sort_discovery_pairs(discovery_pairs)
        top5_df = _build_top5_discovery_table(sorted_pairs)
        render_data_table(
            top5_df,
            empty_title="No delayed patterns to show yet",
            empty_message="Try broadening the location filter or running Full Discovery.",
            height=220,
        )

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
            aligned_fig.add_hline(y=0, line_width=1, line_color="#94A3B8")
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
                    [0.0, "#DC2626"],
                    [0.5, "#F8FAFC"],
                    [1.0, "#2563EB"],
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
