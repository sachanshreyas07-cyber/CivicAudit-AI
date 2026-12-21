"""Module 3: Lead-Lag Cross-Category Engine.

Identifies whether weekly complaint increases in one category are historically
followed by increases in another category after a certain number of weeks.

NOTE: This module measures statistical association, NOT proven causation.
Raw Pearson p-values are exploratory only because weekly complaint data can
have autocorrelation, seasonality, and repeated comparisons.
"""

import numpy as np
import pandas as pd
from scipy import stats

import config


# ---------------------------------------------------------------------------
# Existing daily functions (kept intact for backward compatibility & tests)
# ---------------------------------------------------------------------------

def build_daily_category_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot grievance timestamps into a daily count matrix per category."""
    required = {config.COL_CREATED_AT, config.COL_CATEGORY}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for lead-lag matrix: {sorted(missing)}")

    if df.empty:
        return pd.DataFrame()

    work = df[[config.COL_CREATED_AT, config.COL_CATEGORY]].dropna().copy()
    work["date"] = work[config.COL_CREATED_AT].dt.floor("D")
    daily = (
        work.groupby(["date", config.COL_CATEGORY])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    return daily


def compute_lead_lag_correlations(
    daily_counts: pd.DataFrame,
    max_lag_days: int = config.LEAD_LAG_MAX_LAG_DAYS,
    min_corr: float = 0.3,
) -> pd.DataFrame:
    """Compute lagged Pearson correlations across pairs of categories using daily counts."""
    columns = ["lead_category", "lag_category", "best_lag_days", "correlation", "p_value"]
    if daily_counts.empty or daily_counts.shape[1] < 2:
        return pd.DataFrame(columns=columns)

    results = []
    categories = list(daily_counts.columns)

    for lead_cat in categories:
        for lag_cat in categories:
            if lead_cat == lag_cat:
                continue

            best_lag = 0
            best_corr = -np.inf
            best_p = 1.0

            for lag in range(1, max_lag_days + 1):
                shifted_lead = daily_counts[lead_cat].shift(lag)
                aligned = pd.concat([shifted_lead, daily_counts[lag_cat]], axis=1).dropna()
                if len(aligned) < 5:
                    continue
                if aligned.iloc[:, 0].std() == 0 or aligned.iloc[:, 1].std() == 0:
                    continue

                corr, p_val = stats.pearsonr(aligned.iloc[:, 0], aligned.iloc[:, 1])
                if corr > best_corr:
                    best_corr = float(corr)
                    best_lag = lag
                    best_p = float(p_val)

            if best_corr >= min_corr:
                results.append(
                    {
                        "lead_category": lead_cat,
                        "lag_category": lag_cat,
                        "best_lag_days": best_lag,
                        "correlation": round(best_corr, 4),
                        "p_value": round(best_p, 6),
                    }
                )

    if not results:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(results).sort_values(by="correlation", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Phase 1: Location Filtering & Weekly Data Preparation
# ---------------------------------------------------------------------------

def check_duplicate_wards(df: pd.DataFrame) -> pd.Series:
    """Find ward names that appear in more than one zone."""
    if df.empty:
        return pd.Series(dtype="int64")

    ward_col = config.COL_WARD
    zone_col = config.COL_ZONE
    wards = df.groupby(ward_col)[zone_col].nunique()
    duplicate_wards = wards[wards > 1]
    return duplicate_wards


def filter_by_location(df: pd.DataFrame, zone: str, ward: str) -> pd.DataFrame:
    """Filter complaints by zone first and then ward.

    Filtering by zone first matters because many ward names exist in more than
    one zone in the BBMP dataset.
    """
    if df.empty:
        return df

    if zone == "All Zones":
        return df

    zone_col = config.COL_ZONE
    ward_col = config.COL_WARD

    zone_match = df[zone_col].astype(str) == str(zone)
    filtered = df[zone_match]

    if ward == "All Wards":
        return filtered

    ward_match = filtered[ward_col].astype(str) == str(ward)
    filtered = filtered[ward_match]
    return filtered


def build_weekly_category_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Build a weekly complaint count matrix (rows = Monday weeks, columns = categories).

    - Categories with no complaints during an active week get 0 (legitimate zero).
    - Completely missing calendar weeks (no complaints in any category) are kept as NaN
      so missing data is not mistakenly treated as zero activity.
    """
    if df.empty:
        return pd.DataFrame()

    week_col = config.COL_WEEK_START
    cat_col = config.COL_CATEGORY

    if week_col not in df.columns or cat_col not in df.columns:
        return pd.DataFrame()

    weekly = df[[week_col, cat_col]].copy()
    weekly = weekly.dropna()

    if weekly.empty:
        return pd.DataFrame()

    # Ensure week_start is a proper datetime set to midnight (00:00:00)
    # so reindexing against W-MON matches every calendar week cleanly.
    weekly[week_col] = pd.to_datetime(weekly[week_col], errors="coerce")
    weekly = weekly.dropna()
    weekly[week_col] = weekly[week_col].dt.normalize()

    if weekly.empty:
        return pd.DataFrame()

    # Align any non-Monday date to its week's Monday just in case.
    days_since_monday = weekly[week_col].dt.day_of_week
    weekly[week_col] = weekly[week_col] - pd.to_timedelta(days_since_monday, unit="D")

    grouped_counts = weekly.groupby([week_col, cat_col]).size()
    matrix = grouped_counts.unstack(fill_value=0)
    matrix = matrix.sort_index()

    if matrix.empty:
        return matrix

    start_date = matrix.index.min()
    end_date = matrix.index.max()

    # Create a complete chronological list of every Monday between first and last week.
    all_weeks = pd.date_range(start=start_date, end=end_date, freq="W-MON")

    # Reindex inserts NaN for completely missing calendar weeks while keeping 0
    # for categories that were absent during an active week.
    matrix = matrix.reindex(all_weeks)
    matrix.index.name = week_col

    return matrix


def get_weekly_matrix_summary(weekly: pd.DataFrame) -> dict:
    """Return simple coverage counts for a weekly category matrix."""
    if weekly.empty:
        return {
            "total_expected_weeks": 0,
            "available_weeks": 0,
            "missing_weeks": 0,
            "start_date": None,
            "end_date": None,
        }

    total_expected = len(weekly)
    # A week is considered observed if at least one category has a non-NaN value.
    available_mask = weekly.notna().any(axis=1)
    available_count = int(available_mask.sum())
    missing_count = total_expected - available_count

    return {
        "total_expected_weeks": int(total_expected),
        "available_weeks": available_count,
        "missing_weeks": missing_count,
        "start_date": weekly.index.min(),
        "end_date": weekly.index.max(),
    }


def check_category_sparsity(
    weekly: pd.DataFrame,
    category_name: str,
    min_nonzero_pct: float = config.LEAD_LAG_MIN_NONZERO_PCT,
) -> dict:
    """Check whether a complaint category has too many zero-complaint weeks.

    Legitimate zero weeks are preserved and NOT replaced with NaN.
    Missing calendar weeks (NaN) are excluded when counting observed weeks.
    """
    if weekly.empty or category_name not in weekly.columns:
        return {
            "category": category_name,
            "observed_weeks": 0,
            "nonzero_weeks": 0,
            "nonzero_pct": 0.0,
            "min_nonzero_pct": float(min_nonzero_pct),
            "is_sparse": True,
        }

    observed_series = weekly[category_name].dropna()
    observed_weeks = int(len(observed_series))

    if observed_weeks == 0:
        return {
            "category": category_name,
            "observed_weeks": 0,
            "nonzero_weeks": 0,
            "nonzero_pct": 0.0,
            "min_nonzero_pct": float(min_nonzero_pct),
            "is_sparse": True,
        }

    nonzero_weeks = int((observed_series > 0).sum())
    # Percentage of observed weeks that had at least one complaint.
    nonzero_pct = (nonzero_weeks / observed_weeks) * 100.0
    is_sparse = nonzero_pct < min_nonzero_pct

    return {
        "category": category_name,
        "observed_weeks": observed_weeks,
        "nonzero_weeks": nonzero_weeks,
        "nonzero_pct": float(nonzero_pct),
        "min_nonzero_pct": float(min_nonzero_pct),
        "is_sparse": bool(is_sparse),
    }


def build_historical_series(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
) -> pd.DataFrame:
    """Build a simple comparison table of weekly counts for two categories."""
    if weekly.empty:
        return pd.DataFrame()

    if primary_cat not in weekly.columns:
        return pd.DataFrame()

    if secondary_cat not in weekly.columns:
        return pd.DataFrame()

    historical = pd.DataFrame()
    historical["Period"] = weekly.index
    historical["Primary"] = weekly[primary_cat].values
    historical["Secondary"] = weekly[secondary_cat].values

    return historical


def build_lag_aligned_series(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
    lag_weeks: int,
) -> pd.DataFrame:
    """Shift the primary category forward by lag_weeks to align with the secondary category.

    Example: If lag_weeks = 2, the Primary count from Week 1 is placed at Week 3
    so it can be visually compared with Secondary in Week 3.
    """
    if weekly.empty or lag_weeks < 1:
        return pd.DataFrame()

    if primary_cat not in weekly.columns or secondary_cat not in weekly.columns:
        return pd.DataFrame()

    shifted_primary = weekly[primary_cat].shift(lag_weeks)

    aligned = pd.DataFrame()
    aligned["Period"] = weekly.index
    aligned["Primary_Shifted"] = shifted_primary.values
    aligned["Secondary"] = weekly[secondary_cat].values

    return aligned


# ---------------------------------------------------------------------------
# Phase 2: Weekly Statistical Lag Analysis & Baseline Comparison
# ---------------------------------------------------------------------------

def classify_correlation_strength(corr_value: float) -> str:
    """Convert a Pearson correlation coefficient into a simple readable label."""
    abs_corr = abs(corr_value)

    if abs_corr >= 0.70:
        return "Strong"
    if abs_corr >= 0.40:
        return "Moderate"
    if abs_corr >= 0.30:
        return "Weak"
    return "Negligible"


def calculate_lag_correlation(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
    max_lag: int = config.LEAD_LAG_MAX_LAG_WEEKS,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    include_lag_zero: bool = True,
) -> pd.DataFrame:
    """Compute unrounded Pearson correlations and raw exploratory p-values across weekly lags.

    - Lag 0 is the same-week baseline correlation.
    - Lag > 0 shifts the primary category forward, checking whether primary in
      week (t - lag) correlates with secondary in week t.
    - Correlation values are NOT rounded here so later comparisons stay exact.
    """
    columns = [
        "Lag (Weeks)",
        "Correlation",
        "Raw Pearson p-value (exploratory)",
        "Weeks Used",
        "Strength",
        "Direction",
    ]

    if weekly.empty or max_lag < 0:
        return pd.DataFrame(columns=columns)

    if primary_cat not in weekly.columns or secondary_cat not in weekly.columns:
        return pd.DataFrame(columns=columns)

    if primary_cat == secondary_cat:
        return pd.DataFrame(columns=columns)

    primary_series = weekly[primary_cat]
    secondary_series = weekly[secondary_cat]

    if include_lag_zero:
        start_lag = 0
    else:
        start_lag = 1

    results = []

    for lag in range(start_lag, max_lag + 1):
        # Shift primary forward so Week (t - lag) aligns with Secondary at Week t.
        shifted_primary = primary_series.shift(lag)

        pair_df = pd.DataFrame(
            {
                "primary": shifted_primary,
                "secondary": secondary_series,
            }
        )
        # Drop any week where either value is NaN (missing week or shifted edge).
        valid_pairs = pair_df.dropna()
        weeks_used = int(len(valid_pairs))

        # Require enough overlapping weeks to avoid unstable correlations.
        if weeks_used < min_weeks:
            continue

        primary_std = valid_pairs["primary"].std()
        secondary_std = valid_pairs["secondary"].std()

        # Pearson correlation is undefined when either series is constant.
        if primary_std == 0 or secondary_std == 0:
            continue

        corr, p_value = stats.pearsonr(valid_pairs["primary"], valid_pairs["secondary"])

        if not np.isfinite(corr) or not np.isfinite(p_value):
            continue

        corr_float = float(corr)
        p_float = float(p_value)

        if corr_float > 0:
            direction = "Positive (+)"
        elif corr_float < 0:
            direction = "Negative (-)"
        else:
            direction = "Zero (0)"

        results.append(
            {
                "Lag (Weeks)": int(lag),
                "Correlation": corr_float,
                "Raw Pearson p-value (exploratory)": p_float,
                "Weeks Used": weeks_used,
                "Strength": classify_correlation_strength(corr_float),
                "Direction": direction,
            }
        )

    if not results:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(results)


def _calculate_matched_baseline(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
    lag_weeks: int,
    min_weeks: int,
) -> dict:
    """Calculate delayed and same-week correlations on the exact same target weeks.

    Using only target weeks t where ALL three values exist:
        primary(t - lag), primary(t), and secondary(t)
    makes the comparison:
        Correlation Improvement = Peak Correlation - Matched Baseline Correlation
    strictly fair (no mismatch from missing weeks or shifted edges).
    """
    empty_result = {
        "matched_peak_corr": None,
        "matched_peak_p_value": None,
        "matched_baseline_corr": None,
        "matched_baseline_p_value": None,
        "matched_weeks_used": 0,
    }

    if weekly is None or weekly.empty or lag_weeks < 1:
        return empty_result

    if primary_cat not in weekly.columns or secondary_cat not in weekly.columns:
        return empty_result

    primary_series = weekly[primary_cat]
    secondary_series = weekly[secondary_cat]

    comparison_df = pd.DataFrame(
        {
            "primary_lagged": primary_series.shift(lag_weeks),
            "primary_same_week": primary_series,
            "secondary_target": secondary_series,
        }
    )
    # Keep only complete target weeks available for both calculations.
    common_df = comparison_df.dropna()
    matched_weeks = int(len(common_df))

    if matched_weeks < min_weeks:
        return {
            "matched_peak_corr": None,
            "matched_peak_p_value": None,
            "matched_baseline_corr": None,
            "matched_baseline_p_value": None,
            "matched_weeks_used": matched_weeks,
        }

    # Cannot compute correlation if any required series is constant on matched weeks.
    if common_df["secondary_target"].std() == 0:
        return {
            "matched_peak_corr": None,
            "matched_peak_p_value": None,
            "matched_baseline_corr": None,
            "matched_baseline_p_value": None,
            "matched_weeks_used": matched_weeks,
        }

    matched_peak_corr = None
    matched_peak_p = None
    if common_df["primary_lagged"].std() != 0:
        p_corr, p_pval = stats.pearsonr(
            common_df["primary_lagged"], common_df["secondary_target"]
        )
        if np.isfinite(p_corr) and np.isfinite(p_pval):
            matched_peak_corr = float(p_corr)
            matched_peak_p = float(p_pval)

    matched_base_corr = None
    matched_base_p = None
    if common_df["primary_same_week"].std() != 0:
        b_corr, b_pval = stats.pearsonr(
            common_df["primary_same_week"], common_df["secondary_target"]
        )
        if np.isfinite(b_corr) and np.isfinite(b_pval):
            matched_base_corr = float(b_corr)
            matched_base_p = float(b_pval)

    return {
        "matched_peak_corr": matched_peak_corr,
        "matched_peak_p_value": matched_peak_p,
        "matched_baseline_corr": matched_base_corr,
        "matched_baseline_p_value": matched_base_p,
        "matched_weeks_used": matched_weeks,
    }


def find_best_lag(
    lag_results: pd.DataFrame,
    weekly: pd.DataFrame = None,
    primary_cat: str = None,
    secondary_cat: str = None,
    min_corr: float = config.LEAD_LAG_MIN_ABS_CORR,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    primary_sparsity: dict = None,
    secondary_sparsity: dict = None,
) -> dict:
    """Select the highest positive delayed correlation (Lag > 0) and compare to baseline.

    Selection rules:
    - Consider ONLY lag > 0, positive correlation (> 0), valid finite values,
      and at least min_weeks valid overlapping pairs.
    - Do NOT use abs(correlation) to select an early-warning relationship.
    - If two lags have the exact same correlation, choose the smaller lag.
    - Compare unrounded peak correlation against matched same-week baseline.
    """
    overall_baseline_corr = None
    overall_baseline_p = None
    overall_baseline_weeks = 0

    if lag_results is not None and not lag_results.empty:
        # 1. Preserve zero-lag (same-week) correlation as overall baseline.
        zero_rows = lag_results[lag_results["Lag (Weeks)"] == 0]
        if not zero_rows.empty:
            zero_row = zero_rows.iloc[0]
            zero_corr = float(zero_row["Correlation"])
            zero_p = float(zero_row["Raw Pearson p-value (exploratory)"])
            zero_weeks = int(zero_row["Weeks Used"])
            if np.isfinite(zero_corr) and zero_weeks >= min_weeks:
                overall_baseline_corr = zero_corr
                overall_baseline_p = zero_p if np.isfinite(zero_p) else None
                overall_baseline_weeks = zero_weeks

    # 2. Check eligible positive lags (Lag > 0, r > 0, finite, >= min_weeks).
    best_lag_num = None
    best_corr = None
    best_p = None
    best_weeks = 0
    best_strength = None

    if lag_results is not None and not lag_results.empty:
        for _, row in lag_results.iterrows():
            lag_num = int(row["Lag (Weeks)"])
            corr_val = float(row["Correlation"])
            p_val = float(row["Raw Pearson p-value (exploratory)"])
            weeks_used = int(row["Weeks Used"])

            # Skip same-week baseline and negative/zero correlations.
            if lag_num <= 0:
                continue
            if not np.isfinite(corr_val) or corr_val <= 0:
                continue
            if weeks_used < min_weeks:
                continue

            is_better = False
            if best_corr is None:
                is_better = True
            elif corr_val > best_corr:
                is_better = True
            elif corr_val == best_corr and lag_num < best_lag_num:
                # Tie-breaker: prefer the smaller lag when correlations are equal.
                is_better = True

            if is_better:
                best_lag_num = lag_num
                best_corr = corr_val
                best_p = p_val if np.isfinite(p_val) else None
                best_weeks = weeks_used
                best_strength = classify_correlation_strength(corr_val)

    has_sparse_input = False
    if primary_sparsity is not None and primary_sparsity.get("is_sparse", False):
        has_sparse_input = True
    if secondary_sparsity is not None and secondary_sparsity.get("is_sparse", False):
        has_sparse_input = True

    # 3. Handle case where no eligible positive lag exists.
    if best_lag_num is None:
        return {
            "lag_weeks": None,
            "peak_correlation": None,
            "raw_p_value": None,
            "weeks_used": 0,
            "strength": "None",
            "overall_baseline_corr": overall_baseline_corr,
            "overall_baseline_p_value": overall_baseline_p,
            "overall_baseline_weeks": overall_baseline_weeks,
            "matched_baseline_corr": None,
            "matched_baseline_p_value": None,
            "matched_peak_corr": None,
            "matched_peak_p_value": None,
            "matched_weeks_used": 0,
            "correlation_improvement": None,
            "baseline_comparison_type": "Unavailable",
            "is_candidate": False,
            "is_exploratory": True,
            "is_sparse_pair": has_sparse_input,
            "relationship_status": "No sufficiently strong delayed association detected.",
        }

    # 4. Calculate matched baseline on the exact same target weeks when weekly matrix is available.
    matched_baseline_corr = None
    matched_baseline_p = None
    matched_peak_corr = None
    matched_peak_p = None
    matched_weeks = 0
    comparison_type = "Unavailable"

    if weekly is not None and primary_cat is not None and secondary_cat is not None:
        matched = _calculate_matched_baseline(
            weekly=weekly,
            primary_cat=primary_cat,
            secondary_cat=secondary_cat,
            lag_weeks=best_lag_num,
            min_weeks=min_weeks,
        )
        matched_peak_corr = matched["matched_peak_corr"]
        matched_peak_p = matched["matched_peak_p_value"]
        matched_baseline_corr = matched["matched_baseline_corr"]
        matched_baseline_p = matched["matched_baseline_p_value"]
        matched_weeks = matched["matched_weeks_used"]

        if matched_peak_corr is not None and matched_baseline_corr is not None:
            comparison_type = "Matched Target Weeks"
        else:
            comparison_type = "Unavailable"
    elif overall_baseline_corr is not None:
        # Fallback only if caller did not supply weekly matrix (e.g. unit test on lag_df alone).
        matched_peak_corr = best_corr
        matched_peak_p = best_p
        matched_baseline_corr = overall_baseline_corr
        matched_baseline_p = overall_baseline_p
        matched_weeks = min(best_weeks, overall_baseline_weeks)
        comparison_type = "Overall Zero-Lag (Fallback)"

    # 5. Compute exact unrounded improvement = Peak Correlation - Baseline Correlation.
    correlation_improvement = None
    comparable_peak = None
    comparable_baseline = None
    if matched_peak_corr is not None and matched_baseline_corr is not None:
        comparable_peak = matched_peak_corr
        comparable_baseline = matched_baseline_corr
        correlation_improvement = comparable_peak - comparable_baseline

    # 6. Classify relationship status (strict order of checks).
    is_candidate = False
    if comparable_baseline is None or correlation_improvement is None:
        status = "Delayed association cannot be reliably compared with the baseline."
    elif best_corr < min_corr:
        status = "No sufficiently strong delayed association detected."
    elif correlation_improvement <= 0:
        status = "No stronger delayed association detected compared with the same-week relationship."
    else:
        is_candidate = True
        if has_sparse_input:
            status = "Candidate delayed association (sparse data — treat cautiously)."
        else:
            status = "Candidate early-warning pattern (exploratory — not proof of causation)."

    return {
        "lag_weeks": best_lag_num,
        "peak_correlation": best_corr,
        "raw_p_value": best_p,
        "weeks_used": best_weeks,
        "strength": best_strength,
        "overall_baseline_corr": overall_baseline_corr,
        "overall_baseline_p_value": overall_baseline_p,
        "overall_baseline_weeks": overall_baseline_weeks,
        "matched_baseline_corr": matched_baseline_corr,
        "matched_baseline_p_value": matched_baseline_p,
        "matched_peak_corr": matched_peak_corr,
        "matched_peak_p_value": matched_peak_p,
        "matched_weeks_used": matched_weeks,
        "correlation_improvement": correlation_improvement,
        "baseline_comparison_type": comparison_type,
        "is_candidate": is_candidate,
        "is_exploratory": not is_candidate,
        "is_sparse_pair": has_sparse_input,
        "relationship_status": status,
    }


def get_top_categories(weekly: pd.DataFrame, max_categories: int = 10) -> list:
    """Return the top complaint categories by total volume in the weekly matrix."""
    if weekly.empty:
        return []

    totals = weekly.sum(axis=0, skipna=True)
    sorted_totals = totals.sort_values(ascending=False)

    top_names = []
    for category_name in sorted_totals.index:
        if totals[category_name] > 0:
            top_names.append(str(category_name))
        if len(top_names) >= max_categories:
            break

    return top_names


def compute_weekly_cross_category_matrix(
    weekly: pd.DataFrame,
    lag_weeks: int = 0,
    top_n: int = 10,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
) -> pd.DataFrame:
    """Build a cross-category Pearson correlation matrix for the heatmap.

    When lag_weeks > 0:
    - Each row is the Lead category (shifted forward by lag_weeks).
    - Each column is the Lag category (observed lag_weeks later).
    """
    if weekly.empty or weekly.shape[1] < 2:
        return pd.DataFrame()

    categories = get_top_categories(weekly, max_categories=top_n)
    if len(categories) < 2:
        return pd.DataFrame()

    matrix_data = {}

    for col_cat in categories:
        col_values = []
        for row_cat in categories:
            if row_cat == col_cat and lag_weeks == 0:
                col_values.append(1.0)
                continue

            shifted_lead = weekly[row_cat].shift(lag_weeks)
            pair_df = pd.DataFrame({"lead": shifted_lead, "lag": weekly[col_cat]})
            valid_pairs = pair_df.dropna()

            if len(valid_pairs) < min_weeks:
                col_values.append(np.nan)
                continue

            if valid_pairs["lead"].std() == 0 or valid_pairs["lag"].std() == 0:
                col_values.append(np.nan)
                continue

            corr, _ = stats.pearsonr(valid_pairs["lead"], valid_pairs["lag"])
            if not np.isfinite(corr):
                col_values.append(np.nan)
                continue

            col_values.append(float(corr))

        matrix_data[col_cat] = col_values

    corr_matrix = pd.DataFrame(matrix_data, index=categories)
    return corr_matrix


def calculate_bh_adjusted_pvalues(raw_pvalues: list) -> list:
    """Apply the Benjamini-Hochberg (BH) correction to a list of raw p-values.

    Steps:
    1. Keep only valid finite p-values (between 0 and 1) and remember their original position.
    2. Sort the valid p-values from smallest to largest.
    3. Give each sorted p-value a rank starting at 1.
    4. Calculate adjusted_p = raw_p * total_valid_tests / rank.
    5. Sweep backwards (reverse cumulative minimum) so adjusted values never decrease as rank grows.
    6. Cap adjusted values at 1.0 and put them back in the original order.

    IMPORTANT: BH correction does not fix autocorrelation or seasonality.
    Adjusted p-values are exploratory multiple-testing diagnostics only.
    """
    total_items = len(raw_pvalues)
    adjusted_output = [None] * total_items

    # Collect (original_index, p_value) for valid finite p-values only.
    valid_entries = []
    for index in range(total_items):
        p_val = raw_pvalues[index]
        if p_val is None or pd.isna(p_val):
            continue
        p_float = float(p_val)
        if not np.isfinite(p_float):
            continue
        if p_float < 0.0 or p_float > 1.0:
            continue
        valid_entries.append((index, p_float))

    num_tests = len(valid_entries)
    if num_tests == 0:
        return adjusted_output

    # Sort ascending by p-value (using a simple helper function, no lambda).
    def _get_pvalue_key(entry):
        return entry[1]

    valid_entries.sort(key=_get_pvalue_key)

    # Calculate raw BH-adjusted values using rank 1..num_tests.
    bh_values = []
    for position in range(num_tests):
        rank = position + 1
        p_float = valid_entries[position][1]
        raw_adjusted = (p_float * num_tests) / rank
        bh_values.append(raw_adjusted)

    # Reverse cumulative minimum ensures monotonicity (later ranks are never smaller).
    running_min = 1.0
    for position in range(num_tests - 1, -1, -1):
        current_value = bh_values[position]
        if current_value < running_min:
            running_min = current_value
        if running_min > 1.0:
            running_min = 1.0
        bh_values[position] = running_min

    # Put adjusted p-values back into their original positions.
    for position in range(num_tests):
        original_index = valid_entries[position][0]
        adjusted_output[original_index] = float(bh_values[position])

    return adjusted_output


def classify_discovery_relationship(
    best_lag: dict,
    diff_result: dict = None,
    validation_result: dict = None,
    is_sparse_pair: bool = False,
    min_corr: float = config.LEAD_LAG_MIN_ABS_CORR,
) -> tuple:
    """Assign one clear primary status label and individual diagnostic flags.

    Does NOT create weighted confidence scores or claim verified causation.
    """
    flags = []

    if best_lag is None or best_lag.get("lag_weeks") is None:
        return "Insufficient Data", ["Insufficient valid positive-lag observations"]

    peak_corr = best_lag.get("peak_correlation")
    improvement = best_lag.get("correlation_improvement")

    if is_sparse_pair:
        flags.append("Sparse data")
    if improvement is None:
        flags.append("Baseline unavailable")
    elif improvement <= 0:
        flags.append("No baseline improvement")
    if peak_corr is None or peak_corr < min_corr:
        flags.append("Below correlation threshold")

    diff_reversed = False
    diff_warning = False
    if diff_result is not None:
        if diff_result.get("direction_reversed", False):
            diff_reversed = True
            flags.append("Differencing direction reversal")
        elif diff_result.get("trend_warning", False):
            diff_warning = True
            flags.append("Trend-sensitive (drop after differencing)")

    val_outcome = None
    val_lag_mismatch = False
    if validation_result is not None:
        val_outcome = validation_result.get("outcome_label")
        val_flags = validation_result.get("flags", {})
        if val_flags.get("direction_reversal", False):
            flags.append("Validation direction reversal")
        if val_flags.get("no_delayed_improvement", False):
            flags.append("No validation baseline improvement")
        if val_flags.get("substantial_drop", False):
            flags.append("Substantial validation drop")
        if val_flags.get("below_threshold", False):
            flags.append("Validation below threshold")
        if val_flags.get("insufficient_data", False):
            flags.append("Insufficient validation data")
        if val_flags.get("training_did_not_qualify", False):
            flags.append("No qualifying training pattern")
        if (
            validation_result.get("train_lag") is not None
            and best_lag.get("lag_weeks") != validation_result.get("train_lag")
        ):
            val_lag_mismatch = True
            flags.append("Full-history lag differs from validated lag")

    # Determine one primary status using clear priority order.
    if is_sparse_pair:
        primary_status = "Sparse Data"
    elif improvement is not None and improvement <= 0:
        primary_status = "No Baseline Improvement"
    elif diff_reversed or (validation_result is not None and validation_result.get("flags", {}).get("direction_reversal", False)):
        primary_status = "Direction Reversal"
    elif val_outcome == "Insufficient Data":
        primary_status = "Insufficient Data"
    elif val_outcome == "No Qualifying Training Pattern":
        primary_status = "No Qualifying Training Pattern"
    elif (
        val_outcome == "Historically Consistent"
        and not val_lag_mismatch
        and not diff_warning
        and best_lag.get("is_candidate", False)
    ):
        primary_status = "Historically Consistent Candidate"
    elif val_outcome in ("Weaker in Validation", "No Delayed Improvement"):
        primary_status = "Weaker in Validation"
    elif diff_warning:
        primary_status = "Trend-Sensitive Association"
    else:
        primary_status = "Exploratory Association"

    return primary_status, flags


def discover_weekly_lead_lag_pairs(
    weekly: pd.DataFrame,
    discovery_mode: str = "quick",
    max_lag: int = config.LEAD_LAG_MAX_LAG_WEEKS,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    min_corr: float = config.LEAD_LAG_MIN_ABS_CORR,
    quick_top_n: int = config.LEAD_LAG_QUICK_DISCOVERY_CATEGORIES,
    min_nonzero_pct: float = config.LEAD_LAG_MIN_NONZERO_PCT,
    fdr_alpha: float = config.LEAD_LAG_FDR_ALPHA,
    autocorr_warning: float = config.LEAD_LAG_AUTOCORR_WARNING,
    corr_drop_warning: float = config.LEAD_LAG_CORR_DROP_WARNING,
    train_ratio: float = config.LEAD_LAG_TRAIN_RATIO,
    validation_drop_warning: float = config.LEAD_LAG_VALIDATION_DROP_WARNING,
) -> dict:
    """Run the 5-stage weekly Lead-Lag discovery pipeline on the weekly matrix.

    Stages:
    1. Scan all eligible ordered category pairs across positive lags 1..max_lag.
    2. Apply Benjamini-Hochberg correction across ALL valid scanned positive-lag p-values.
    3. Screen promising delayed associations (positive, >= min_corr, beats baseline, non-sparse).
    4. Run autocorrelation and first-order differencing diagnostics on promising candidates.
    5. Run chronological historical validation (training-only lag) on promising candidates.
       Note: Because full-history screening selected which pairs reached Stage 5, this
       discovery-table validation is explicitly labeled a Retrospective Diagnostic.
    """
    columns = [
        "Leading Category",
        "Following Category",
        "Selected Lag",
        "Peak Correlation",
        "Matched Baseline",
        "Correlation Improvement",
        "Valid Observation Pairs",
        "Raw Pearson p-value",
        "BH-adjusted p-value",
        "Differenced Correlation",
        "Autocorr Warning",
        "Validation Status",
        "Validation Scope",
        "Relationship Status",
        "Sparse Flag",
        "BH < alpha (Exploratory)",
        "Diagnostic Flags",
    ]

    empty_metadata = {
        "discovery_mode": discovery_mode,
        "categories_considered": 0,
        "total_ordered_pairs": 0,
        "valid_ordered_pairs": 0,
        "unavailable_ordered_pairs": 0,
        "total_scanned_positive_lag_tests": 0,
        "valid_pvalue_tests": 0,
        "invalid_lag_tests": 0,
        "bh_below_alpha_count": 0,
        "promising_candidates_checked": 0,
        "fdr_alpha": float(fdr_alpha),
        "validation_scope_note": (
            "Full-history discovery is exploratory. Any Stage 5 validation shown in the "
            "discovery table is a Retrospective Diagnostic (not an untouched independent holdout)."
        ),
    }

    if weekly.empty or weekly.shape[1] < 2:
        return {"pairs_df": pd.DataFrame(columns=columns), "metadata": empty_metadata}

    if discovery_mode == "full":
        categories = get_top_categories(weekly, max_categories=len(weekly.columns))
    else:
        categories = get_top_categories(weekly, max_categories=quick_top_n)

    if len(categories) < 2:
        return {"pairs_df": pd.DataFrame(columns=columns), "metadata": empty_metadata}

    # Precompute sparsity and lag-1 autocorrelation once per category to avoid duplicate work.
    sparsity_map = {}
    autocorr_map = {}
    for cat in categories:
        sparsity_map[cat] = check_category_sparsity(
            weekly, cat, min_nonzero_pct=min_nonzero_pct
        )
        autocorr_map[cat] = calculate_autocorrelation(
            weekly,
            cat,
            lag=1,
            min_weeks=min_weeks,
            warning_threshold=autocorr_warning,
        )

    # ------------------------------------------------------------------
    # Stage 1: Scan all ordered pairs and collect EVERY valid positive-lag p-value
    # ------------------------------------------------------------------
    total_ordered_pairs = 0
    valid_ordered_pairs = 0
    unavailable_ordered_pairs = 0
    total_scanned_tests = 0
    invalid_lag_tests = 0

    pair_lag_tables = {}
    pvalue_keys = []
    raw_pvalues_family = []

    for lead_cat in categories:
        for lag_cat in categories:
            if lead_cat == lag_cat:
                continue

            total_ordered_pairs += 1
            total_scanned_tests += max_lag

            lag_df = calculate_lag_correlation(
                weekly,
                lead_cat,
                lag_cat,
                max_lag=max_lag,
                min_weeks=min_weeks,
                include_lag_zero=True,
            )
            pair_lag_tables[(lead_cat, lag_cat)] = lag_df

            positive_rows = lag_df[lag_df["Lag (Weeks)"] >= 1] if not lag_df.empty else pd.DataFrame()
            valid_for_this_pair = len(positive_rows)
            invalid_lag_tests += max(0, max_lag - valid_for_this_pair)

            if valid_for_this_pair == 0:
                unavailable_ordered_pairs += 1
                continue

            valid_ordered_pairs += 1

            # Collect BOTH positive and negative two-sided Pearson p-values into one BH family.
            for _, row in positive_rows.iterrows():
                lag_num = int(row["Lag (Weeks)"])
                p_val = row["Raw Pearson p-value (exploratory)"]
                pvalue_keys.append((lead_cat, lag_cat, lag_num))
                raw_pvalues_family.append(p_val)

    # ------------------------------------------------------------------
    # Stage 2: Apply Benjamini-Hochberg correction across the entire scanned family
    # ------------------------------------------------------------------
    adjusted_family = calculate_bh_adjusted_pvalues(raw_pvalues_family)
    adjusted_pvalue_map = {}
    bh_below_alpha_count = 0

    for idx in range(len(pvalue_keys)):
        key = pvalue_keys[idx]
        adj_p = adjusted_family[idx]
        adjusted_pvalue_map[key] = adj_p
        if adj_p is not None and adj_p < fdr_alpha:
            bh_below_alpha_count += 1

    # ------------------------------------------------------------------
    # Stage 3, 4 & 5: Screen pairs, run reliability diagnostics on promising candidates
    # ------------------------------------------------------------------
    ranked_rows = []
    promising_checked = 0

    for lead_cat in categories:
        for lag_cat in categories:
            if lead_cat == lag_cat:
                continue

            lag_df = pair_lag_tables.get((lead_cat, lag_cat), pd.DataFrame())
            best = find_best_lag(
                lag_results=lag_df,
                weekly=weekly,
                primary_cat=lead_cat,
                secondary_cat=lag_cat,
                min_corr=min_corr,
                min_weeks=min_weeks,
                primary_sparsity=sparsity_map[lead_cat],
                secondary_sparsity=sparsity_map[lag_cat],
            )
            if best["lag_weeks"] is None:
                continue

            # Keep pairs meeting the minimum positive correlation threshold visible in results.
            if best["peak_correlation"] < min_corr:
                continue

            selected_lag = int(best["lag_weeks"])
            raw_p = best["raw_p_value"]
            bh_p = adjusted_pvalue_map.get((lead_cat, lag_cat, selected_lag), None)
            matched_base = best["matched_baseline_corr"]
            improvement = best["correlation_improvement"]
            is_sparse_pair = bool(best["is_sparse_pair"])

            is_promising = (
                best["is_candidate"]
                and not is_sparse_pair
                and improvement is not None
                and improvement > 0
            )

            diff_res = None
            val_res = None
            validation_status_text = "Not Run (Exploratory Only)"
            validation_scope_text = "—"
            diff_corr_value = np.nan

            lead_ac_strong = autocorr_map[lead_cat]["is_strong"]
            follow_ac_strong = autocorr_map[lag_cat]["is_strong"]
            if lead_ac_strong and follow_ac_strong:
                ac_label = "Both Strong"
            elif lead_ac_strong:
                ac_label = "Lead Strong"
            elif follow_ac_strong:
                ac_label = "Follow Strong"
            else:
                ac_label = "No"

            if is_promising:
                promising_checked += 1
                # Stage 4: First-order differencing diagnostic on promising candidate.
                diff_res = analyze_differenced_correlation(
                    weekly=weekly,
                    primary_cat=lead_cat,
                    secondary_cat=lag_cat,
                    lag_weeks=selected_lag,
                    min_weeks=min_weeks,
                    drop_warning=corr_drop_warning,
                )
                if diff_res["diff_corr"] is not None:
                    diff_corr_value = float(diff_res["diff_corr"])

                # Stage 5: Chronological historical validation (training-only lag).
                val_res = validate_historical_relationship(
                    weekly=weekly,
                    primary_cat=lead_cat,
                    secondary_cat=lag_cat,
                    max_lag=max_lag,
                    min_corr=min_corr,
                    min_weeks=min_weeks,
                    train_ratio=train_ratio,
                    drop_warning=validation_drop_warning,
                    min_nonzero_pct=min_nonzero_pct,
                )
                validation_status_text = val_res["outcome_label"]
                validation_scope_text = "Retrospective Diagnostic"

            primary_status, diag_flags = classify_discovery_relationship(
                best_lag=best,
                diff_result=diff_res,
                validation_result=val_res,
                is_sparse_pair=is_sparse_pair,
                min_corr=min_corr,
            )

            if lead_ac_strong or follow_ac_strong:
                diag_flags.append("Strong autocorrelation")

            bh_flag_text = "Yes" if (bh_p is not None and bh_p < fdr_alpha) else "No"

            ranked_rows.append(
                {
                    "Leading Category": lead_cat,
                    "Following Category": lag_cat,
                    "Selected Lag": selected_lag,
                    "Peak Correlation": float(best["peak_correlation"]),
                    "Matched Baseline": float(matched_base) if matched_base is not None else np.nan,
                    "Correlation Improvement": float(improvement) if improvement is not None else np.nan,
                    "Valid Observation Pairs": int(best["matched_weeks_used"] or best["weeks_used"]),
                    "Raw Pearson p-value": float(raw_p) if raw_p is not None else np.nan,
                    "BH-adjusted p-value": float(bh_p) if bh_p is not None else np.nan,
                    "Differenced Correlation": diff_corr_value,
                    "Autocorr Warning": ac_label,
                    "Validation Status": validation_status_text,
                    "Validation Scope": validation_scope_text,
                    "Relationship Status": primary_status,
                    "Sparse Flag": "Yes" if is_sparse_pair else "No",
                    "BH < alpha (Exploratory)": bh_flag_text,
                    "Diagnostic Flags": "; ".join(diag_flags) if diag_flags else "None",
                }
            )

    metadata = {
        "discovery_mode": discovery_mode,
        "categories_considered": len(categories),
        "total_ordered_pairs": total_ordered_pairs,
        "valid_ordered_pairs": valid_ordered_pairs,
        "unavailable_ordered_pairs": unavailable_ordered_pairs,
        "total_scanned_positive_lag_tests": total_scanned_tests,
        "valid_pvalue_tests": len(raw_pvalues_family),
        "invalid_lag_tests": invalid_lag_tests,
        "bh_below_alpha_count": bh_below_alpha_count,
        "promising_candidates_checked": promising_checked,
        "fdr_alpha": float(fdr_alpha),
        "validation_scope_note": (
            "Full-history discovery is exploratory. Any Stage 5 validation shown in the "
            "discovery table is a Retrospective Diagnostic (not an untouched independent holdout)."
        ),
    }

    if not ranked_rows:
        return {"pairs_df": pd.DataFrame(columns=columns), "metadata": metadata}

    ranked_df = pd.DataFrame(ranked_rows)
    ranked_df = ranked_df.sort_values(
        by=["Correlation Improvement", "Peak Correlation"],
        ascending=[False, False],
        na_position="last",
    )
    ranked_df = ranked_df.reset_index(drop=True)
    return {"pairs_df": ranked_df, "metadata": metadata}


def compute_all_weekly_lead_lag_pairs(
    weekly: pd.DataFrame,
    max_lag: int = config.LEAD_LAG_MAX_LAG_WEEKS,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    min_corr: float = config.LEAD_LAG_MIN_ABS_CORR,
    max_categories: int = config.LEAD_LAG_QUICK_DISCOVERY_CATEGORIES,
    min_nonzero_pct: float = config.LEAD_LAG_MIN_NONZERO_PCT,
) -> pd.DataFrame:
    """Backward-compatible wrapper returning the ranked pairs DataFrame."""
    mode = "full" if (not weekly.empty and max_categories >= len(weekly.columns)) else "quick"
    result = discover_weekly_lead_lag_pairs(
        weekly=weekly,
        discovery_mode=mode,
        max_lag=max_lag,
        min_weeks=min_weeks,
        min_corr=min_corr,
        quick_top_n=max_categories,
        min_nonzero_pct=min_nonzero_pct,
    )
    return result["pairs_df"]


# ---------------------------------------------------------------------------
# Phase A: Lag-1 Autocorrelation Check
# ---------------------------------------------------------------------------

def calculate_autocorrelation(
    weekly: pd.DataFrame,
    category_name: str,
    lag: int = 1,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    warning_threshold: float = config.LEAD_LAG_AUTOCORR_WARNING,
) -> dict:
    """Measure how strongly a category's weekly count relates to its own past value.

    For lag = 1, we compare X(t) with X(t - 1).
    Missing calendar weeks (NaN) are kept in place BEFORE shifting so that we do
    not accidentally compare weeks separated by a missing gap.
    """
    if weekly.empty or category_name not in weekly.columns or lag < 1:
        return {
            "category": category_name,
            "lag": lag,
            "autocorrelation": None,
            "valid_pairs": 0,
            "is_strong": False,
            "status": "Unavailable",
            "message": "Autocorrelation is unavailable because the category series is empty.",
        }

    # Shift BEFORE dropping NaN so missing calendar weeks stay as real gaps.
    current_values = weekly[category_name]
    past_values = current_values.shift(lag)

    pair_df = pd.DataFrame({"current": current_values, "past": past_values})
    valid_df = pair_df.dropna()
    valid_count = int(len(valid_df))

    if valid_count < min_weeks:
        return {
            "category": category_name,
            "lag": lag,
            "autocorrelation": None,
            "valid_pairs": valid_count,
            "is_strong": False,
            "status": "Unavailable",
            "message": (
                f"Autocorrelation is unavailable: only {valid_count} valid pairs "
                f"(minimum required: {min_weeks})."
            ),
        }

    # Constant series has zero variation, so correlation is undefined.
    if valid_df["current"].std() == 0 or valid_df["past"].std() == 0:
        return {
            "category": category_name,
            "lag": lag,
            "autocorrelation": None,
            "valid_pairs": valid_count,
            "is_strong": False,
            "status": "Unavailable",
            "message": "Autocorrelation is undefined because the series is constant.",
        }

    autocorr = valid_df["current"].corr(valid_df["past"])
    if pd.isna(autocorr) or not np.isfinite(autocorr):
        return {
            "category": category_name,
            "lag": lag,
            "autocorrelation": None,
            "valid_pairs": valid_count,
            "is_strong": False,
            "status": "Unavailable",
            "message": "Autocorrelation could not be calculated (non-finite result).",
        }

    autocorr_float = float(autocorr)
    is_strong = abs(autocorr_float) >= warning_threshold

    if is_strong:
        status = "Strong Autocorrelation Warning"
        message = (
            "Strong autocorrelation detected. Weekly complaint counts are associated with "
            "their previous values. Ordinary Pearson p-values may overstate statistical evidence."
        )
    else:
        status = "Below Screening Threshold"
        message = (
            "Lag-1 autocorrelation is below the screening threshold. "
            "Ordinary Pearson p-values should still be treated as exploratory."
        )

    return {
        "category": category_name,
        "lag": lag,
        "autocorrelation": autocorr_float,
        "valid_pairs": valid_count,
        "is_strong": bool(is_strong),
        "status": status,
        "message": message,
    }


# ---------------------------------------------------------------------------
# Phase B: First-Order Differencing (Trend Sensitivity Check)
# ---------------------------------------------------------------------------

def build_weekly_differences(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
) -> pd.DataFrame:
    """Calculate week-to-week complaint changes: Change(t) = Complaints(t) - Complaints(t - 1).

    Why we do this:
    Raw complaint counts can rise together simply because both categories share an
    overall upward or seasonal trend. Looking at week-to-week changes helps check
    whether jumps in one category are still followed by jumps in the other.

    Notes:
    - Does NOT modify the original dataframe.
    - Preserves negative changes and initial NaN.
    - Because missing calendar weeks are NaN rows, diff() produces NaN around gaps
      and never calculates changes across missing weeks.
    """
    if weekly.empty or primary_cat not in weekly.columns or secondary_cat not in weekly.columns:
        return pd.DataFrame(columns=["primary_diff", "secondary_diff"])

    primary_diff = weekly[primary_cat].diff()
    secondary_diff = weekly[secondary_cat].diff()

    diff_df = pd.DataFrame(
        {
            "primary_diff": primary_diff,
            "secondary_diff": secondary_diff,
        },
        index=weekly.index,
    )
    return diff_df


def analyze_differenced_correlation(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
    lag_weeks,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    drop_warning: float = config.LEAD_LAG_CORR_DROP_WARNING,
) -> dict:
    """Compare raw vs first-order differenced correlation using the SAME lag and target weeks.

    This is a diagnostic check for shared trends — it does not prove or disprove
    causation and does not completely remove seasonality.
    """
    if (
        weekly.empty
        or lag_weeks is None
        or lag_weeks < 1
        or primary_cat not in weekly.columns
        or secondary_cat not in weekly.columns
    ):
        return {
            "lag_weeks": lag_weeks,
            "raw_corr": None,
            "diff_corr": None,
            "corr_change": None,
            "valid_pairs": 0,
            "trend_warning": False,
            "direction_reversed": False,
            "interpretation": "Trend sensitivity check is unavailable because no eligible lag was selected.",
        }

    diff_df = build_weekly_differences(weekly, primary_cat, secondary_cat)

    # Align raw and differenced series on the exact same target weeks t for a fair comparison.
    comparison_df = pd.DataFrame(
        {
            "raw_primary_lagged": weekly[primary_cat].shift(lag_weeks),
            "raw_secondary": weekly[secondary_cat],
            "diff_primary_lagged": diff_df["primary_diff"].shift(lag_weeks),
            "diff_secondary": diff_df["secondary_diff"],
        }
    )
    common_df = comparison_df.dropna()
    valid_pairs = int(len(common_df))

    if valid_pairs < min_weeks:
        return {
            "lag_weeks": int(lag_weeks),
            "raw_corr": None,
            "diff_corr": None,
            "corr_change": None,
            "valid_pairs": valid_pairs,
            "trend_warning": False,
            "direction_reversed": False,
            "interpretation": (
                f"Unavailable: only {valid_pairs} valid comparable target weeks "
                f"(minimum required: {min_weeks})."
            ),
        }

    # Check raw series variation.
    raw_corr = None
    if common_df["raw_primary_lagged"].std() != 0 and common_df["raw_secondary"].std() != 0:
        r_val = common_df["raw_primary_lagged"].corr(common_df["raw_secondary"])
        if pd.notna(r_val) and np.isfinite(r_val):
            raw_corr = float(r_val)

    # Check differenced series variation.
    # For example, a straight-line trend produces constant differences, making correlation undefined.
    diff_corr = None
    if common_df["diff_primary_lagged"].std() != 0 and common_df["diff_secondary"].std() != 0:
        d_val = common_df["diff_primary_lagged"].corr(common_df["diff_secondary"])
        if pd.notna(d_val) and np.isfinite(d_val):
            diff_corr = float(d_val)

    if raw_corr is None or diff_corr is None:
        return {
            "lag_weeks": int(lag_weeks),
            "raw_corr": raw_corr,
            "diff_corr": diff_corr,
            "corr_change": None,
            "valid_pairs": valid_pairs,
            "trend_warning": False,
            "direction_reversed": False,
            "interpretation": (
                "Correlation on weekly changes is undefined because raw counts or weekly "
                "changes are constant (for example, a perfectly linear trend)."
            ),
        }

    # Signed change = differenced correlation minus raw correlation (negative means a drop).
    corr_change = diff_corr - raw_corr
    direction_reversed = raw_corr > 0 and diff_corr < 0
    corr_drop = raw_corr - diff_corr

    if direction_reversed:
        trend_warning = True
        interpretation = (
            "Direction reversal: the positive association becomes negative when weekly changes "
            "are analysed. Shared trends may contribute to the original correlation."
        )
    elif raw_corr > 0 and corr_drop >= drop_warning:
        trend_warning = True
        interpretation = (
            "The association becomes substantially weaker when weekly changes are analysed. "
            "Shared trends may contribute to the original correlation."
        )
    else:
        trend_warning = False
        interpretation = "The association remains present when weekly changes are analysed."

    return {
        "lag_weeks": int(lag_weeks),
        "raw_corr": raw_corr,
        "diff_corr": diff_corr,
        "corr_change": float(corr_change),
        "valid_pairs": valid_pairs,
        "trend_warning": trend_warning,
        "direction_reversed": direction_reversed,
        "interpretation": interpretation,
    }


# ---------------------------------------------------------------------------
# Phase C: Chronological Historical Validation (No Data Leakage)
# ---------------------------------------------------------------------------

def _format_date_range(start_ts, end_ts) -> str:
    """Format a pair of timestamps into a simple YYYY-MM-DD to YYYY-MM-DD label."""
    if start_ts is None or end_ts is None:
        return "Unavailable"
    return f"{start_ts.strftime('%Y-%m-%d')} to {end_ts.strftime('%Y-%m-%d')}"


def validate_historical_relationship(
    weekly: pd.DataFrame,
    primary_cat: str,
    secondary_cat: str,
    max_lag: int = config.LEAD_LAG_MAX_LAG_WEEKS,
    min_corr: float = config.LEAD_LAG_MIN_ABS_CORR,
    min_weeks: int = config.LEAD_LAG_MIN_WEEKS,
    train_ratio: float = config.LEAD_LAG_TRAIN_RATIO,
    drop_warning: float = config.LEAD_LAG_VALIDATION_DROP_WARNING,
    min_nonzero_pct: float = config.LEAD_LAG_MIN_NONZERO_PCT,
) -> dict:
    """Test whether a training-period lag association still holds in a later period.

    Leakage prevention:
    - Split chronologically (first train_ratio of calendar weeks = training, rest = validation).
    - Select the optimal lag using ONLY training-period observations.
    - Evaluate that EXACT training-selected lag on the validation target weeks.
    - Initial validation target weeks may read already-known primary counts from the
      end of the training period for lag alignment, while every evaluated secondary
      target observation belongs strictly to the validation period.
    """
    base_flags = {
        "insufficient_data": False,
        "training_did_not_qualify": False,
        "direction_reversal": False,
        "no_delayed_improvement": False,
        "substantial_drop": False,
        "below_threshold": False,
        "sparse_data": False,
    }

    if weekly.empty or primary_cat not in weekly.columns or secondary_cat not in weekly.columns:
        base_flags["insufficient_data"] = True
        return {
            "primary_status": "Insufficient historical data for validation.",
            "outcome_label": "Insufficient Data",
            "train_range": "Unavailable",
            "val_range": "Unavailable",
            "train_total_weeks": 0,
            "val_total_weeks": 0,
            "train_lag": None,
            "train_delayed_corr": None,
            "train_matched_baseline": None,
            "train_improvement": None,
            "train_valid_pairs": 0,
            "val_delayed_corr": None,
            "val_matched_baseline": None,
            "val_improvement": None,
            "val_valid_pairs": 0,
            "direction_consistent": None,
            "train_vs_val_diff": None,
            "flags": base_flags,
        }

    # Sort chronologically and keep missing calendar weeks (NaN rows) in place.
    sorted_weekly = weekly.sort_index()
    total_weeks = len(sorted_weekly)
    split_index = int(total_weeks * train_ratio)

    train_weekly = sorted_weekly.iloc[:split_index]
    val_weekly = sorted_weekly.iloc[split_index:]

    train_range = (
        _format_date_range(train_weekly.index.min(), train_weekly.index.max())
        if not train_weekly.empty
        else "Unavailable"
    )
    val_range = (
        _format_date_range(val_weekly.index.min(), val_weekly.index.max())
        if not val_weekly.empty
        else "Unavailable"
    )

    # Check minimum calendar length before trying to fit training or validation.
    if len(train_weekly) < min_weeks or len(val_weekly) < min_weeks:
        base_flags["insufficient_data"] = True
        return {
            "primary_status": "Insufficient historical data for validation.",
            "outcome_label": "Insufficient Data",
            "train_range": train_range,
            "val_range": val_range,
            "train_total_weeks": int(len(train_weekly)),
            "val_total_weeks": int(len(val_weekly)),
            "train_lag": None,
            "train_delayed_corr": None,
            "train_matched_baseline": None,
            "train_improvement": None,
            "train_valid_pairs": 0,
            "val_delayed_corr": None,
            "val_matched_baseline": None,
            "val_improvement": None,
            "val_valid_pairs": 0,
            "direction_consistent": None,
            "train_vs_val_diff": None,
            "flags": base_flags,
        }

    # Step 1: Select optimal lag using TRAINING data only (no future data!).
    train_primary_sparse = check_category_sparsity(
        train_weekly, primary_cat, min_nonzero_pct=min_nonzero_pct
    )
    train_secondary_sparse = check_category_sparsity(
        train_weekly, secondary_cat, min_nonzero_pct=min_nonzero_pct
    )
    val_primary_sparse = check_category_sparsity(
        val_weekly, primary_cat, min_nonzero_pct=min_nonzero_pct
    )
    val_secondary_sparse = check_category_sparsity(
        val_weekly, secondary_cat, min_nonzero_pct=min_nonzero_pct
    )

    is_sparse_any = (
        train_primary_sparse["is_sparse"]
        or train_secondary_sparse["is_sparse"]
        or val_primary_sparse["is_sparse"]
        or val_secondary_sparse["is_sparse"]
    )
    base_flags["sparse_data"] = bool(is_sparse_any)

    train_lag_df = calculate_lag_correlation(
        train_weekly,
        primary_cat,
        secondary_cat,
        max_lag=max_lag,
        min_weeks=min_weeks,
        include_lag_zero=True,
    )
    train_best = find_best_lag(
        lag_results=train_lag_df,
        weekly=train_weekly,
        primary_cat=primary_cat,
        secondary_cat=secondary_cat,
        min_corr=min_corr,
        min_weeks=min_weeks,
        primary_sparsity=train_primary_sparse,
        secondary_sparsity=train_secondary_sparse,
    )

    train_lag = train_best["lag_weeks"]
    train_corr = train_best["matched_peak_corr"]
    train_base = train_best["matched_baseline_corr"]
    train_imp = train_best["correlation_improvement"]
    train_pairs = int(train_best["matched_weeks_used"] or train_best["weeks_used"])

    # If training did not produce a qualifying relationship, do NOT search validation data.
    if train_lag is None or not train_best["is_candidate"] or train_corr is None or train_base is None:
        base_flags["training_did_not_qualify"] = True
        if train_pairs < min_weeks and train_lag is None:
            base_flags["insufficient_data"] = True
        return {
            "primary_status": "No qualifying relationship was identified during the training period.",
            "outcome_label": "No Qualifying Training Pattern",
            "train_range": train_range,
            "val_range": val_range,
            "train_total_weeks": int(len(train_weekly)),
            "val_total_weeks": int(len(val_weekly)),
            "train_lag": train_lag,
            "train_delayed_corr": train_corr if train_corr is not None else train_best["peak_correlation"],
            "train_matched_baseline": train_base,
            "train_improvement": train_imp,
            "train_valid_pairs": train_pairs,
            "val_delayed_corr": None,
            "val_matched_baseline": None,
            "val_improvement": None,
            "val_valid_pairs": 0,
            "direction_consistent": None,
            "train_vs_val_diff": None,
            "flags": base_flags,
        }

    # Step 2: Evaluate the EXACT training-selected lag on validation target weeks.
    # Shift across sorted_weekly so early validation weeks can look back at historical
    # training primary values, then slice strictly to validation target weeks.
    val_comparison = pd.DataFrame(
        {
            "primary_lagged": sorted_weekly[primary_cat].shift(train_lag).iloc[split_index:],
            "primary_same_week": sorted_weekly[primary_cat].iloc[split_index:],
            "secondary_target": sorted_weekly[secondary_cat].iloc[split_index:],
        }
    )
    val_common = val_comparison.dropna()
    val_pairs = int(len(val_common))

    if (
        val_pairs < min_weeks
        or val_common["primary_lagged"].std() == 0
        or val_common["primary_same_week"].std() == 0
        or val_common["secondary_target"].std() == 0
    ):
        base_flags["insufficient_data"] = True
        return {
            "primary_status": "Insufficient historical data for validation.",
            "outcome_label": "Insufficient Data",
            "train_range": train_range,
            "val_range": val_range,
            "train_total_weeks": int(len(train_weekly)),
            "val_total_weeks": int(len(val_weekly)),
            "train_lag": int(train_lag),
            "train_delayed_corr": float(train_corr),
            "train_matched_baseline": float(train_base),
            "train_improvement": float(train_imp),
            "train_valid_pairs": train_pairs,
            "val_delayed_corr": None,
            "val_matched_baseline": None,
            "val_improvement": None,
            "val_valid_pairs": val_pairs,
            "direction_consistent": None,
            "train_vs_val_diff": None,
            "flags": base_flags,
        }

    val_corr_raw = val_common["primary_lagged"].corr(val_common["secondary_target"])
    val_base_raw = val_common["primary_same_week"].corr(val_common["secondary_target"])

    if (
        pd.isna(val_corr_raw)
        or pd.isna(val_base_raw)
        or not np.isfinite(val_corr_raw)
        or not np.isfinite(val_base_raw)
    ):
        base_flags["insufficient_data"] = True
        return {
            "primary_status": "Insufficient historical data for validation.",
            "outcome_label": "Insufficient Data",
            "train_range": train_range,
            "val_range": val_range,
            "train_total_weeks": int(len(train_weekly)),
            "val_total_weeks": int(len(val_weekly)),
            "train_lag": int(train_lag),
            "train_delayed_corr": float(train_corr),
            "train_matched_baseline": float(train_base),
            "train_improvement": float(train_imp),
            "train_valid_pairs": train_pairs,
            "val_delayed_corr": None,
            "val_matched_baseline": None,
            "val_improvement": None,
            "val_valid_pairs": val_pairs,
            "direction_consistent": None,
            "train_vs_val_diff": None,
            "flags": base_flags,
        }

    val_corr = float(val_corr_raw)
    val_base = float(val_base_raw)
    val_imp = val_corr - val_base
    train_vs_val_diff = val_corr - float(train_corr)
    direction_consistent = val_corr > 0

    # Set individual diagnostic flags clearly.
    if train_corr > 0 and val_corr < 0:
        base_flags["direction_reversal"] = True
    if val_imp <= 0:
        base_flags["no_delayed_improvement"] = True
    if (float(train_corr) - val_corr) >= drop_warning:
        base_flags["substantial_drop"] = True
    if val_corr < min_corr:
        base_flags["below_threshold"] = True

    # Classify primary outcome clearly using the transparent screening rules.
    if base_flags["direction_reversal"]:
        outcome_label = "Direction Reversal"
        primary_status = "The relationship reverses direction during validation."
    elif (
        val_corr > 0
        and not base_flags["below_threshold"]
        and not base_flags["no_delayed_improvement"]
        and not base_flags["substantial_drop"]
        and not base_flags["sparse_data"]
    ):
        outcome_label = "Historically Consistent"
        primary_status = "The delayed association remains present in a later historical period."
    elif base_flags["no_delayed_improvement"] and not base_flags["substantial_drop"] and not base_flags["below_threshold"]:
        outcome_label = "No Delayed Improvement"
        primary_status = (
            "The historical relationship becomes weaker during validation and should be "
            "interpreted cautiously (validation correlation did not improve over its matched baseline)."
        )
    else:
        outcome_label = "Weaker in Validation"
        primary_status = (
            "The historical relationship becomes weaker during validation and should be "
            "interpreted cautiously."
        )

    return {
        "primary_status": primary_status,
        "outcome_label": outcome_label,
        "train_range": train_range,
        "val_range": val_range,
        "train_total_weeks": int(len(train_weekly)),
        "val_total_weeks": int(len(val_weekly)),
        "train_lag": int(train_lag),
        "train_delayed_corr": float(train_corr),
        "train_matched_baseline": float(train_base),
        "train_improvement": float(train_imp),
        "train_valid_pairs": train_pairs,
        "val_delayed_corr": val_corr,
        "val_matched_baseline": val_base,
        "val_improvement": float(val_imp),
        "val_valid_pairs": val_pairs,
        "direction_consistent": bool(direction_consistent),
        "train_vs_val_diff": float(train_vs_val_diff),
        "flags": base_flags,
    }


# ---------------------------------------------------------------------------
# Phase 3: Plain-Language Insights & Careful Recommendations
# ---------------------------------------------------------------------------

def generate_lead_lag_insights(
    primary_cat: str,
    secondary_cat: str,
    best_lag: dict,
    ranked_pairs: pd.DataFrame,
    matrix_summary: dict,
    primary_sparsity: dict,
    secondary_sparsity: dict,
    zone: str,
    ward: str,
    min_corr: float = config.LEAD_LAG_MIN_ABS_CORR,
    autocorr_primary: dict = None,
    autocorr_secondary: dict = None,
    diff_result: dict = None,
    validation_result: dict = None,
) -> list:
    """Create readable findings based strictly on threshold and baseline comparison."""
    findings = []

    if zone == "All Zones":
        scope_label = "Citywide (All Zones)"
    elif ward == "All Wards":
        scope_label = f"Zone: {zone}"
    else:
        scope_label = f"Zone: {zone} · Ward: {ward}"

    # 1. Selected pair statistical summary
    if best_lag["lag_weeks"] is None:
        findings.append(
            {
                "title": f"No Eligible Positive Delayed Association: {primary_cat} → {secondary_cat}",
                "severity": "info",
                "explanation": (
                    f"{best_lag['relationship_status']} In {scope_label}, no positive lag "
                    f"(Lag >= 1 week) had enough valid non-constant observations (>= "
                    f"{config.LEAD_LAG_MIN_WEEKS} weeks) with positive correlation."
                ),
                "evidence": (
                    f"Active weeks in scope: {matrix_summary['available_weeks']} / "
                    f"{matrix_summary['total_expected_weeks']} | "
                    f"Threshold: r >= {min_corr:.2f}"
                ),
            }
        )
    else:
        lag_w = best_lag["lag_weeks"]
        peak_r = best_lag["peak_correlation"]
        base_r = best_lag["matched_baseline_corr"]
        overall_base_r = best_lag["overall_baseline_corr"]
        improvement = best_lag["correlation_improvement"]
        valid_n = best_lag["matched_weeks_used"] if best_lag["matched_weeks_used"] > 0 else best_lag["weeks_used"]
        strength = best_lag["strength"]
        week_word = "week" if lag_w == 1 else "weeks"

        if base_r is not None:
            base_text = f"{base_r:.4f} (matched target weeks)"
        else:
            base_text = "Unavailable"

        if overall_base_r is not None:
            overall_text = f"{overall_base_r:.4f} (all valid same-week pairs)"
        else:
            overall_text = "Unavailable"

        if improvement is not None:
            imp_text = f"{improvement:+.4f}"
            improves_text = "Yes — peak delayed correlation is higher than the matched same-week baseline." if improvement > 0 else "No — the delayed correlation does not improve over the matched same-week baseline."
        else:
            imp_text = "N/A"
            improves_text = "Cannot compare — baseline correlation is unavailable."

        if best_lag["is_candidate"] and not best_lag["is_sparse_pair"]:
            severity = "moderate"
        elif best_lag["is_candidate"] and best_lag["is_sparse_pair"]:
            severity = "info"
        else:
            severity = "low"

        findings.append(
            {
                "title": best_lag["relationship_status"],
                "severity": severity,
                "explanation": (
                    f"For {primary_cat} → {secondary_cat} in {scope_label}, the highest eligible "
                    f"positive lag is {lag_w} {week_word} with a {strength.lower()} Pearson "
                    f"correlation of {peak_r:.4f} (threshold: {min_corr:.2f}). "
                    f"Matched baseline correlation (Lag 0 on the same target weeks) is {base_text}, "
                    f"giving a correlation improvement of {imp_text}. "
                    f"Improves over baseline: {improves_text}"
                ),
                "evidence": (
                    f"Peak lag = {lag_w} {week_word} | Peak r = {peak_r:.4f} | "
                    f"Matched baseline r = {base_text} | Overall baseline r = {overall_text} | "
                    f"Improvement = {imp_text} | Valid observation pairs = {valid_n}"
                ),
            }
        )

        # 2. Strict reliability gate for preventive monitoring recommendations.
        # ALL conditions must pass before presenting a relationship as a historically
        # consistent preventive monitoring signal. Weak/unvalidated pairs stay visible
        # in the findings above as exploratory associations.
        can_recommend = True
        suppression_reasons = []

        if not best_lag.get("is_candidate", False):
            can_recommend = False
            suppression_reasons.append("full-history association did not qualify as a candidate")
        if best_lag.get("is_sparse_pair", False):
            can_recommend = False
            suppression_reasons.append("one or both categories are sparse")
        if diff_result is not None and diff_result.get("direction_reversed", False):
            can_recommend = False
            suppression_reasons.append("direction reversed after first-order differencing")

        if validation_result is None:
            can_recommend = False
            suppression_reasons.append("historical validation is unavailable")
        else:
            val_flags = validation_result.get("flags", {})
            val_outcome = validation_result.get("outcome_label")
            if val_outcome != "Historically Consistent":
                can_recommend = False
                suppression_reasons.append(f"historical validation status is '{val_outcome}'")
            if val_flags.get("below_threshold", False):
                can_recommend = False
                suppression_reasons.append("validation correlation fell below threshold")
            if val_flags.get("substantial_drop", False):
                can_recommend = False
                suppression_reasons.append("validation correlation declined beyond warning threshold")
            if val_flags.get("no_delayed_improvement", False):
                can_recommend = False
                suppression_reasons.append("validation did not improve over matched baseline")
            if val_flags.get("direction_reversal", False):
                can_recommend = False
                suppression_reasons.append("relationship reversed direction in validation")
            if val_flags.get("insufficient_data", False):
                can_recommend = False
                suppression_reasons.append("insufficient data for historical validation")
            if val_flags.get("sparse_data", False):
                can_recommend = False
                suppression_reasons.append("data is sparse in training or validation")
            if (
                validation_result.get("train_lag") is not None
                and validation_result.get("train_lag") != best_lag.get("lag_weeks")
            ):
                can_recommend = False
                suppression_reasons.append(
                    f"full-history lag ({best_lag.get('lag_weeks')}w) differs from validated training lag ({validation_result.get('train_lag')}w)"
                )

        if can_recommend:
            findings.append(
                {
                    "title": "Historically Consistent Preventive Monitoring Signal (Non-Causal)",
                    "severity": "moderate",
                    "explanation": (
                        f"{primary_cat} → {secondary_cat} passed the threshold, matched baseline "
                        f"improvement, sparsity check, and chronological validation at {lag_w} "
                        f"{week_word} in {scope_label}. Local teams may consider exploratory "
                        f"monitoring of {secondary_cat} after spikes in {primary_cat}, alongside "
                        f"field verification (not proof of causation)."
                    ),
                    "evidence": (
                        f"Full-history improvement = {imp_text} | Valid pairs = {valid_n} | "
                        f"Validation outcome = Historically Consistent"
                    ),
                }
            )
        else:
            findings.append(
                {
                    "title": "Preventive Recommendation Withheld (Exploratory Only)",
                    "severity": "info",
                    "explanation": (
                        f"This pair remains visible for exploration, but it is NOT presented as a "
                        f"historically consistent preventive signal because: "
                        + "; ".join(suppression_reasons)
                        + "."
                    ),
                    "evidence": f"Peak lag = {lag_w} {week_word} | Peak r = {peak_r:.4f} | Improvement = {imp_text}",
                }
            )

    # 3. Sparse data screening warning if either category is sparse
    sparse_messages = []
    if primary_sparsity["is_sparse"]:
        sparse_messages.append(
            f"{primary_cat} has complaints in only {primary_sparsity['nonzero_weeks']} / "
            f"{primary_sparsity['observed_weeks']} observed weeks ({primary_sparsity['nonzero_pct']:.1f}%)."
        )
    if secondary_sparsity["is_sparse"]:
        sparse_messages.append(
            f"{secondary_cat} has complaints in only {secondary_sparsity['nonzero_weeks']} / "
            f"{secondary_sparsity['observed_weeks']} observed weeks ({secondary_sparsity['nonzero_pct']:.1f}%)."
        )

    if sparse_messages:
        findings.append(
            {
                "title": "Sparse Category Warning",
                "severity": "moderate",
                "explanation": (
                    "One or both selected categories fall below the configured non-zero week "
                    f"screening threshold ({config.LEAD_LAG_MIN_NONZERO_PCT:.0f}%). "
                    "A few isolated spikes can distort Pearson correlation, so strong preventive "
                    "recommendations are withheld. " + " ".join(sparse_messages)
                ),
                "evidence": "Legitimate zero-complaint weeks are kept as 0 (not replaced with NaN).",
            }
        )

    # 4. Top improving candidate pair in scope (only if one actually beats baseline!)
    if ranked_pairs is not None and not ranked_pairs.empty:
        improving_rows = ranked_pairs[ranked_pairs["Correlation Improvement"] > 0]
        if not improving_rows.empty:
            top_row = improving_rows.iloc[0]
            findings.append(
                {
                    "title": (
                        f"Top Baseline-Improving Pair in Scope: "
                        f"{top_row['Leading Category']} → {top_row['Following Category']}"
                    ),
                    "severity": "info",
                    "explanation": (
                        f"Among scanned categories meeting r >= {min_corr:.2f}, "
                        f"{top_row['Leading Category']} → {top_row['Following Category']} at "
                        f"{int(top_row['Selected Lag'])} week(s) showed the largest improvement "
                        f"over its matched same-week baseline "
                        f"({float(top_row['Correlation Improvement']):+.4f}). "
                        f"Status: {top_row['Relationship Status']}."
                    ),
                    "evidence": (
                        f"Peak r = {float(top_row['Peak Correlation']):.4f} | "
                        f"Matched baseline r = {float(top_row['Matched Baseline']):.4f} | "
                        f"Valid pairs = {int(top_row['Valid Observation Pairs'])} | "
                        f"Sparse: {top_row['Sparse Flag']}"
                    ),
                }
            )

    # 4b. Statistical reliability warnings (autocorrelation, trend sensitivity, validation)
    reliability_notes = []
    reliability_evidence = []
    if autocorr_primary is not None and autocorr_primary.get("is_strong", False):
        reliability_notes.append(
            f"{primary_cat} shows strong lag-1 autocorrelation ({autocorr_primary['autocorrelation']:+.4f})."
        )
    if autocorr_secondary is not None and autocorr_secondary.get("is_strong", False):
        reliability_notes.append(
            f"{secondary_cat} shows strong lag-1 autocorrelation ({autocorr_secondary['autocorrelation']:+.4f})."
        )
    if diff_result is not None and diff_result.get("trend_warning", False):
        reliability_notes.append(diff_result["interpretation"])
        if diff_result.get("corr_change") is not None:
            reliability_evidence.append(
                f"Differenced change = {diff_result['corr_change']:+.4f} "
                f"(raw {diff_result['raw_corr']:.4f} → diff {diff_result['diff_corr']:.4f})"
            )
    if validation_result is not None:
        reliability_notes.append(
            f"Historical validation ({validation_result['outcome_label']}): "
            f"{validation_result['primary_status']}"
        )
        if validation_result.get("val_delayed_corr") is not None:
            reliability_evidence.append(
                f"Validation lag = {validation_result['train_lag']}w | "
                f"Train r = {validation_result['train_delayed_corr']:.4f} | "
                f"Val r = {validation_result['val_delayed_corr']:.4f}"
            )

    if reliability_notes:
        val_flags = validation_result.get("flags", {}) if validation_result else {}
        if val_flags.get("direction_reversal", False) or (diff_result and diff_result.get("direction_reversed", False)):
            rel_severity = "critical"
        elif reliability_notes and validation_result and validation_result.get("outcome_label") == "Historically Consistent" and not (diff_result and diff_result.get("trend_warning", False)):
            rel_severity = "info"
        else:
            rel_severity = "moderate"

        findings.append(
            {
                "title": "Statistical Reliability Summary",
                "severity": rel_severity,
                "explanation": " ".join(reliability_notes),
                "evidence": " | ".join(reliability_evidence) if reliability_evidence else "See Statistical Reliability Checks above.",
            }
        )

    # 5. Correlation vs. Causation disclaimer (always shown)
    findings.append(
        {
            "title": "Guardrail: Statistical Association ≠ Proven Causation",
            "severity": "info",
            "explanation": (
                "Lead-lag analysis only measures whether two weekly complaint series move together "
                "across time. Ordinary Pearson correlations and raw exploratory p-values can be "
                "inflated by autocorrelation, seasonality (such as monsoons), shared reporting "
                "events, and repeated comparisons. This dataset also lacks reliable GPS coordinates "
                "and physical inspection logs."
            ),
            "evidence": (
                f"Coverage in scope: {matrix_summary['available_weeks']} observed week(s), "
                f"{matrix_summary['missing_weeks']} missing calendar week(s) preserved as NaN."
            ),
        }
    )

    return findings
