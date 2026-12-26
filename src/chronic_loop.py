"""Module 1 (Hero): Chronic Loop & Waste Estimator.

Detects recurring grievance patterns using simple, beginner-friendly Pandas
operations and calculates assumption-based exposure scenarios.

Important:
- Similar complaints do not prove the same physical defect or failed repair.
- Exposure estimates are configurable planning proxies, NOT verified financial
  waste or confirmed repair expense.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config

GROUP_COLUMNS: List[str] = [
    config.COL_ZONE,
    config.COL_WARD,
    config.COL_CATEGORY,
    config.COL_SUBCATEGORY,
]

RANKING_COLUMNS: List[str] = [
    "rank",
    config.COL_ZONE,
    config.COL_WARD,
    config.COL_CATEGORY,
    config.COL_SUBCATEGORY,
    "total_complaints",
    "unique_days",
    "first_date",
    "last_date",
    "active_months",
    "recurring_months",
    "monthly_chronicity_index",
    "mean_gap_days",
    "median_gap_days",
    "burst_days",
    "location_active_months",
    "limited_history",
    "possible_restructuring",
    "exposure_basis_count",
    "estimated_exposure_inr",
]

TREND_COLUMNS: List[str] = [
    "year_month",
    "total_complaints",
    "unique_combo_days",
    "active_groups",
    "recurring_groups",
    "burst_days",
]

EXPOSURE_DISCLAIMER: str = (
    "Assumption-based scenario exposure estimate only. Not verified financial "
    "waste, audited spend, or confirmed repair expense. Similar complaints do "
    "not necessarily represent the same physical defect or a failed repair."
)


def _is_active_filter(value: Optional[str]) -> bool:
    """Return True if a filter string represents a specific value (not empty or 'All ...')."""
    if value is None:
        return False
    cleaned = str(value).strip().lower()
    if cleaned == "" or cleaned.startswith("all "):
        return False
    return True


def _validate_unit_cost(unit_cost_inr: float) -> float:
    """Validate that the assumed unit cost is a finite non-negative number."""
    if isinstance(unit_cost_inr, bool):
        raise ValueError("unit_cost_inr must be a non-negative number, not a boolean.")
    try:
        cost = float(unit_cost_inr)
    except (TypeError, ValueError) as exc:
        raise ValueError("unit_cost_inr must be a non-negative number.") from exc
    if math.isnan(cost) or math.isinf(cost) or cost < 0:
        raise ValueError("unit_cost_inr must be a finite number >= 0.")
    return cost


def _empty_result(
    exposure_basis: str,
    unit_cost_inr: float,
    dataset_min_date: Optional[str] = None,
    dataset_max_date: Optional[str] = None,
    excluded_boundary_months: Optional[List[str]] = None,
    available_complete_months: int = 0,
    selected_months: Optional[List[pd.Period]] = None,
    excluded_location_rows: int = 0,
) -> Dict[str, Any]:
    """Build a consistent empty output dictionary."""
    sel_months = selected_months or []
    trend_df = pd.DataFrame(columns=TREND_COLUMNS)
    if sel_months:
        trend_df = pd.DataFrame(
            {
                "year_month": [str(m) for m in sel_months],
                "total_complaints": [0] * len(sel_months),
                "unique_combo_days": [0] * len(sel_months),
                "active_groups": [0] * len(sel_months),
                "recurring_groups": [0] * len(sel_months),
                "burst_days": [0] * len(sel_months),
            }
        )

    summary = {
        "dataset_min_date": dataset_min_date,
        "dataset_max_date": dataset_max_date,
        "excluded_boundary_months": list(excluded_boundary_months or []),
        "available_complete_months": int(available_complete_months),
        "selected_complete_months": len(sel_months),
        "selected_start_month": str(sel_months[0]) if sel_months else None,
        "selected_end_month": str(sel_months[-1]) if sel_months else None,
        "excluded_location_rows": int(excluded_location_rows),
        "total_complaints": 0,
        "total_groups": 0,
        "recurring_groups": 0,
        "total_unique_days": 0,
        "total_burst_days": 0,
        "mean_chronicity_index": 0.0,
        "max_chronicity_index": 0.0,
        "limited_history_groups": 0,
        "possible_restructuring_groups": 0,
        "exposure_basis": exposure_basis,
        "unit_cost_inr": float(unit_cost_inr),
        "total_exposure_units": 0,
        "estimated_exposure_inr": 0.0,
        "disclaimer": EXPOSURE_DISCLAIMER,
    }
    return {
        "ranking_df": pd.DataFrame(columns=RANKING_COLUMNS),
        "monthly_trend_df": trend_df,
        "summary": summary,
    }


def _get_complete_months(
    dates: pd.Series,
) -> Tuple[List[pd.Period], List[str]]:
    """Find complete calendar months between dataset min and max dates.

    A boundary month is considered incomplete if the dataset does not start on
    day 1 of the first month or does not reach the final day of the last month.
    """
    min_day = dates.min()
    max_day = dates.max()
    first_month = min_day.to_period("M")
    last_month = max_day.to_period("M")

    excluded: List[str] = []
    start_month = first_month
    end_month = last_month

    if min_day.day != 1:
        excluded.append(str(first_month))
        start_month = first_month + 1

    if max_day.day != max_day.days_in_month:
        if str(last_month) not in excluded:
            excluded.append(str(last_month))
        end_month = last_month - 1

    if start_month > end_month:
        return [], excluded

    complete = list(pd.period_range(start=start_month, end=end_month, freq="M"))
    return complete, excluded


def _select_months(
    complete_months: List[pd.Period],
    months: Optional[int],
    start_month: Optional[str],
    end_month: Optional[str],
) -> List[pd.Period]:
    """Select which complete calendar months to analyze."""
    if not complete_months:
        return []

    if start_month is not None or end_month is not None:
        selected = complete_months
        if start_month is not None and str(start_month).strip() != "":
            start_p = pd.Period(str(start_month).strip(), freq="M")
            selected = [m for m in selected if m >= start_p]
        if end_month is not None and str(end_month).strip() != "":
            end_p = pd.Period(str(end_month).strip(), freq="M")
            selected = [m for m in selected if m <= end_p]
        return selected

    if months is None:
        return list(complete_months)

    if isinstance(months, bool) or not isinstance(months, int) or months < 1:
        raise ValueError("months must be a positive integer or None.")

    return complete_months[-months:]


def simulate_chronic_exposure(
    ranking_df: pd.DataFrame,
    unit_cost_inr: float = config.DEFAULT_UNIT_COST_INR,
    basis: str = "unique_days",
) -> Dict[str, Any]:
    """Calculate assumption-based scenario exposure from a ranking DataFrame.

    Args:
        ranking_df: Output ranking table containing unique_days and total_complaints.
        unit_cost_inr: Configurable non-negative assumed cost per repeat unit (INR).
        basis: 'unique_days' for max(unique_days - 1, 0) or
               'total_complaints' for max(total_complaints - 1, 0).

    Returns:
        Dictionary with basis units, estimated scenario exposure, and disclaimer.
    """
    cost = _validate_unit_cost(unit_cost_inr)
    if basis not in ("unique_days", "total_complaints"):
        raise ValueError("basis must be 'unique_days' or 'total_complaints'.")

    if ranking_df is None or ranking_df.empty:
        return {
            "basis": basis,
            "unit_cost_inr": cost,
            "total_exposure_units": 0,
            "estimated_exposure_inr": 0.0,
            "disclaimer": EXPOSURE_DISCLAIMER,
        }

    col = "unique_days" if basis == "unique_days" else "total_complaints"
    if col not in ranking_df.columns:
        raise ValueError(f"Missing required column '{col}' for exposure simulation.")

    units = (ranking_df[col] - 1).clip(lower=0).sum()
    units_int = int(units)
    return {
        "basis": basis,
        "unit_cost_inr": cost,
        "total_exposure_units": units_int,
        "estimated_exposure_inr": float(units_int * cost),
        "disclaimer": EXPOSURE_DISCLAIMER,
    }


def analyze_chronic_loops(
    df: pd.DataFrame,
    months: Optional[int] = config.CHRONIC_DEFAULT_MONTHS,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    zone: Optional[str] = None,
    ward: Optional[str] = None,
    category: Optional[str] = None,
    subcategory: Optional[str] = None,
    min_days_per_month: int = config.CHRONIC_RECURRING_MIN_DAYS_PER_MONTH,
    burst_threshold: int = config.CHRONIC_BURST_DAY_THRESHOLD,
    limited_history_months: int = config.CHRONIC_LIMITED_HISTORY_MONTHS,
    unit_cost_inr: float = config.DEFAULT_UNIT_COST_INR,
    exposure_basis: str = "unique_days",
) -> Dict[str, Any]:
    """Analyze recurring complaints grouped by Zone + Ward + Category + Sub Category.

    Never mutates the input DataFrame. Determines dataset boundaries before
    filtering, defaults to the latest 12 complete calendar months, excludes
    incomplete boundary months, excludes bbmp ho/non ward and unknown zones,
    and never merges historical zones automatically.
    """
    cost = _validate_unit_cost(unit_cost_inr)
    if exposure_basis not in ("unique_days", "total_complaints"):
        raise ValueError("exposure_basis must be 'unique_days' or 'total_complaints'.")
    if isinstance(min_days_per_month, bool) or min_days_per_month < 1:
        raise ValueError("min_days_per_month must be an integer >= 1.")
    if isinstance(burst_threshold, bool) or burst_threshold < 1:
        raise ValueError("burst_threshold must be an integer >= 1.")

    required = set(GROUP_COLUMNS) | {config.COL_CREATED_AT}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for chronic loop analysis: {sorted(missing)}")

    if df.empty:
        return _empty_result(exposure_basis=exposure_basis, unit_cost_inr=cost)

    # Copy only needed columns so original df is never mutated.
    cols_to_read = GROUP_COLUMNS + [config.COL_CREATED_AT]
    work = df[cols_to_read].copy()
    work[config.COL_CREATED_AT] = pd.to_datetime(work[config.COL_CREATED_AT], errors="coerce")
    work = work.dropna(subset=cols_to_read)

    if work.empty:
        return _empty_result(exposure_basis=exposure_basis, unit_cost_inr=cost)

    # Determine dataset boundaries BEFORE any exclusions or filters.
    work["complaint_day"] = work[config.COL_CREATED_AT].dt.floor("D")
    dataset_min_date = str(work["complaint_day"].min().date())
    dataset_max_date = str(work["complaint_day"].max().date())
    complete_months, excluded_boundary = _get_complete_months(work["complaint_day"])
    selected_months = _select_months(
        complete_months, months=months, start_month=start_month, end_month=end_month
    )

    # Normalize grouping text safely without mutating caller data.
    for col in GROUP_COLUMNS:
        work[col] = work[col].astype(str).str.strip().str.lower()

    # Exclude bbmp ho / non ward and unknown zones.
    excluded_zones = {z.strip().lower() for z in config.CHRONIC_EXCLUDED_ZONES}
    excluded_pairs = {
        (z.strip().lower(), w.strip().lower()) for z, w in config.CHRONIC_EXCLUDED_LOCATIONS
    }
    bad_zone = work[config.COL_ZONE].isin(excluded_zones)
    bad_pair = pd.Series(False, index=work.index)
    for ex_zone, ex_ward in excluded_pairs:
        bad_pair = bad_pair | (
            (work[config.COL_ZONE] == ex_zone) & (work[config.COL_WARD] == ex_ward)
        )
    excluded_mask = bad_zone | bad_pair
    excluded_location_rows = int(excluded_mask.sum())
    work = work[~excluded_mask].copy()

    if work.empty or not selected_months:
        return _empty_result(
            exposure_basis=exposure_basis,
            unit_cost_inr=cost,
            dataset_min_date=dataset_min_date,
            dataset_max_date=dataset_max_date,
            excluded_boundary_months=excluded_boundary,
            available_complete_months=len(complete_months),
            selected_months=selected_months,
            excluded_location_rows=excluded_location_rows,
        )

    # Restrict to selected complete calendar months.
    work["year_month"] = work["complaint_day"].dt.to_period("M")
    selected_set = set(selected_months)
    work = work[work["year_month"].isin(selected_set)].copy()

    if work.empty:
        return _empty_result(
            exposure_basis=exposure_basis,
            unit_cost_inr=cost,
            dataset_min_date=dataset_min_date,
            dataset_max_date=dataset_max_date,
            excluded_boundary_months=excluded_boundary,
            available_complete_months=len(complete_months),
            selected_months=selected_months,
            excluded_location_rows=excluded_location_rows,
        )

    # Compute location history and possible restructuring flags across the
    # selected complete-month window BEFORE category/location filtering.
    loc_months = (
        work.groupby([config.COL_ZONE, config.COL_WARD], as_index=False)["year_month"]
        .nunique()
        .rename(columns={"year_month": "location_active_months"})
    )
    history_cutoff = min(int(limited_history_months), len(selected_months))
    loc_months["limited_history"] = loc_months["location_active_months"] < history_cutoff

    first_sel = selected_months[0]
    last_sel = selected_months[-1]
    zone_span = (
        work.groupby(config.COL_ZONE, as_index=False)["year_month"]
        .agg(zone_first="min", zone_last="max")
    )
    zone_span["zone_incomplete_span"] = (
        (zone_span["zone_first"] > first_sel) | (zone_span["zone_last"] < last_sel)
    )
    ward_zone_counts = work.groupby(config.COL_WARD)[config.COL_ZONE].nunique()
    shared_wards = set(ward_zone_counts[ward_zone_counts > 1].index)

    # Apply optional user filters.
    if _is_active_filter(zone):
        work = work[work[config.COL_ZONE] == str(zone).strip().lower()]
    if _is_active_filter(ward):
        work = work[work[config.COL_WARD] == str(ward).strip().lower()]
    if _is_active_filter(category):
        work = work[work[config.COL_CATEGORY] == str(category).strip().lower()]
    if _is_active_filter(subcategory):
        work = work[work[config.COL_SUBCATEGORY] == str(subcategory).strip().lower()]

    if work.empty:
        return _empty_result(
            exposure_basis=exposure_basis,
            unit_cost_inr=cost,
            dataset_min_date=dataset_min_date,
            dataset_max_date=dataset_max_date,
            excluded_boundary_months=excluded_boundary,
            available_complete_months=len(complete_months),
            selected_months=selected_months,
            excluded_location_rows=excluded_location_rows,
        )

    # Core per-group counts and date range.
    ranking = (
        work.groupby(GROUP_COLUMNS, as_index=False)
        .agg(
            total_complaints=("complaint_day", "size"),
            unique_days=("complaint_day", "nunique"),
            first_date=("complaint_day", "min"),
            last_date=("complaint_day", "max"),
            active_months=("year_month", "nunique"),
        )
    )

    # Distinct complaint days per group-month -> recurring months.
    group_month_days = (
        work.groupby(GROUP_COLUMNS + ["year_month"], as_index=False)["complaint_day"]
        .nunique()
        .rename(columns={"complaint_day": "days_in_month"})
    )
    recurring_per_group = (
        group_month_days[group_month_days["days_in_month"] >= min_days_per_month]
        .groupby(GROUP_COLUMNS, as_index=False)
        .size()
        .rename(columns={"size": "recurring_months"})
    )
    ranking = ranking.merge(recurring_per_group, on=GROUP_COLUMNS, how="left")
    ranking["recurring_months"] = ranking["recurring_months"].fillna(0).astype(int)

    # Mean and median calendar-day gaps between DISTINCT complaint days.
    unique_days_df = (
        work[GROUP_COLUMNS + ["complaint_day"]]
        .drop_duplicates()
        .sort_values(GROUP_COLUMNS + ["complaint_day"])
    )
    unique_days_df["gap_days"] = (
        unique_days_df.groupby(GROUP_COLUMNS)["complaint_day"].diff().dt.days
    )
    gap_stats = (
        unique_days_df.dropna(subset=["gap_days"])
        .groupby(GROUP_COLUMNS, as_index=False)["gap_days"]
        .agg(mean_gap_days="mean", median_gap_days="median")
    )
    ranking = ranking.merge(gap_stats, on=GROUP_COLUMNS, how="left")

    # Same-day burst count: distinct days with >= burst_threshold tickets.
    group_day_counts = (
        work.groupby(GROUP_COLUMNS + ["complaint_day"], as_index=False)
        .size()
        .rename(columns={"size": "tickets_on_day"})
    )
    burst_per_group = (
        group_day_counts[group_day_counts["tickets_on_day"] >= burst_threshold]
        .groupby(GROUP_COLUMNS, as_index=False)
        .size()
        .rename(columns={"size": "burst_days"})
    )
    ranking = ranking.merge(burst_per_group, on=GROUP_COLUMNS, how="left")
    ranking["burst_days"] = ranking["burst_days"].fillna(0).astype(int)

    # Monthly Chronicity Index (includes zero-report months in denominator).
    denom_months = len(selected_months)
    ranking["monthly_chronicity_index"] = (
        100.0 * ranking["recurring_months"] / denom_months
    ).round(2)

    # Attach limited history and restructuring flags.
    ranking = ranking.merge(loc_months, on=[config.COL_ZONE, config.COL_WARD], how="left")
    ranking = ranking.merge(
        zone_span[[config.COL_ZONE, "zone_incomplete_span"]],
        on=config.COL_ZONE,
        how="left",
    )
    ranking["location_active_months"] = ranking["location_active_months"].fillna(0).astype(int)
    ranking["limited_history"] = ranking["limited_history"].fillna(True).astype(bool)
    ranking["possible_restructuring"] = (
        ranking["zone_incomplete_span"].fillna(False).astype(bool)
        | ranking[config.COL_WARD].isin(shared_wards)
    )

    # Exposure simulator per group (assumption-based proxy only).
    basis_col = "unique_days" if exposure_basis == "unique_days" else "total_complaints"
    ranking["exposure_basis_count"] = (ranking[basis_col] - 1).clip(lower=0).astype(int)
    ranking["estimated_exposure_inr"] = (ranking["exposure_basis_count"] * cost).astype(float)

    # Deterministic ranking: recurring months, unique days, total complaints (desc).
    ranking = ranking.sort_values(
        by=["recurring_months", "unique_days", "total_complaints"] + GROUP_COLUMNS,
        ascending=[False, False, False, True, True, True, True],
    ).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))

    # Format dates as YYYY-MM-DD strings for clean display.
    ranking["first_date"] = ranking["first_date"].dt.strftime("%Y-%m-%d")
    ranking["last_date"] = ranking["last_date"].dt.strftime("%Y-%m-%d")
    ranking = ranking[RANKING_COLUMNS]

    # Monthly trend table across ALL selected complete months (zeros included).
    m_total = work.groupby("year_month").size().rename("total_complaints")
    m_active = group_month_days.groupby("year_month").size().rename("active_groups")
    m_recurring = (
        group_month_days[group_month_days["days_in_month"] >= min_days_per_month]
        .groupby("year_month")
        .size()
        .rename("recurring_groups")
    )
    group_day_counts["year_month"] = group_day_counts["complaint_day"].dt.to_period("M")
    m_combo_days = group_day_counts.groupby("year_month").size().rename("unique_combo_days")
    m_burst = (
        group_day_counts[group_day_counts["tickets_on_day"] >= burst_threshold]
        .groupby("year_month")
        .size()
        .rename("burst_days")
    )

    trend_df = pd.DataFrame(index=pd.PeriodIndex(selected_months, freq="M"))
    trend_df = (
        trend_df.join(m_total)
        .join(m_combo_days)
        .join(m_active)
        .join(m_recurring)
        .join(m_burst)
        .fillna(0)
    )
    for col in ["total_complaints", "unique_combo_days", "active_groups", "recurring_groups", "burst_days"]:
        trend_df[col] = trend_df[col].astype(int)
    trend_df = trend_df.reset_index().rename(columns={"index": "year_month"})
    trend_df["year_month"] = trend_df["year_month"].astype(str)
    trend_df = trend_df[TREND_COLUMNS]

    # Summary metrics.
    total_exposure_units = int(ranking["exposure_basis_count"].sum())
    summary = {
        "dataset_min_date": dataset_min_date,
        "dataset_max_date": dataset_max_date,
        "excluded_boundary_months": excluded_boundary,
        "available_complete_months": len(complete_months),
        "selected_complete_months": len(selected_months),
        "selected_start_month": str(selected_months[0]),
        "selected_end_month": str(selected_months[-1]),
        "excluded_location_rows": excluded_location_rows,
        "total_complaints": int(ranking["total_complaints"].sum()),
        "total_groups": int(len(ranking)),
        "recurring_groups": int((ranking["recurring_months"] >= 1).sum()),
        "total_unique_days": int(ranking["unique_days"].sum()),
        "total_burst_days": int(ranking["burst_days"].sum()),
        "mean_chronicity_index": round(float(ranking["monthly_chronicity_index"].mean()), 2),
        "max_chronicity_index": round(float(ranking["monthly_chronicity_index"].max()), 2),
        "limited_history_groups": int(ranking["limited_history"].sum()),
        "possible_restructuring_groups": int(ranking["possible_restructuring"].sum()),
        "exposure_basis": exposure_basis,
        "unit_cost_inr": cost,
        "total_exposure_units": total_exposure_units,
        "estimated_exposure_inr": float(total_exposure_units * cost),
        "disclaimer": EXPOSURE_DISCLAIMER,
    }

    return {
        "ranking_df": ranking,
        "monthly_trend_df": trend_df,
        "summary": summary,
    }


def detect_chronic_loops(
    df: pd.DataFrame,
    window_days: int = config.CHRONIC_LOOP_WINDOW_DAYS,
    min_repeats: int = config.CHRONIC_MIN_REPEATS,
) -> pd.DataFrame:
    """Backward-compatible wrapper for Overview and existing Chronic Loop view.

    Identify ward-category pairs exhibiting repeat complaints inside rolling
    fixed-day buckets.
    """
    required = {config.COL_WARD, config.COL_CATEGORY, config.COL_CREATED_AT}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for chronic loop detection: {sorted(missing)}")

    if df.empty:
        return pd.DataFrame(
            columns=[config.COL_WARD, config.COL_CATEGORY, "window_start", "repeat_count"]
        )

    work = df[[config.COL_WARD, config.COL_CATEGORY, config.COL_CREATED_AT]].dropna().copy()
    created_days = work[config.COL_CREATED_AT].dt.floor("D")
    min_day = created_days.min()
    bucket_idx = (created_days - min_day).dt.days // max(1, int(window_days))
    work["window_start"] = min_day + pd.to_timedelta(
        bucket_idx * max(1, int(window_days)), unit="D"
    )

    grouped = (
        work.groupby([config.COL_WARD, config.COL_CATEGORY, "window_start"], as_index=False)
        .size()
        .rename(columns={"size": "repeat_count"})
    )
    loops = grouped[grouped["repeat_count"] >= min_repeats].sort_values(
        by="repeat_count", ascending=False
    )
    return loops.reset_index(drop=True)


def estimate_loop_waste(
    loops_df: pd.DataFrame,
    unit_cost_inr: float = config.DEFAULT_UNIT_COST_INR,
) -> Dict[str, float]:
    """Backward-compatible exposure estimate for existing Overview and view callers.

    Assumes one initial ticket is baseline and computes scenario-based exposure
    from repeat tickets beyond it. Not verified financial waste.
    """
    if loops_df.empty:
        return {
            "total_loops": 0.0,
            "avoidable_tickets": 0.0,
            "estimated_waste_inr": 0.0,
        }

    avoidable = (loops_df["repeat_count"] - 1).clip(lower=0).sum()
    return {
        "total_loops": float(len(loops_df)),
        "avoidable_tickets": float(avoidable),
        "estimated_waste_inr": float(avoidable * unit_cost_inr),
    }
