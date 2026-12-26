"""Module 5: Anti-Waste Resource Optimizer.

Scores Zone-Ward locations using pending backlog, capped median pending age,
and recent 7-day complaint inflow, then allocates integer field crews with the
Largest Remainder Method.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config

RESULT_COLUMNS: List[str] = [
    "Zone",
    "Ward",
    "Pending Complaints",
    "Median Age",
    "Pending Over 90 Days",
    "Seven-Day Inflow",
    "Last Complaint Date",
    "Priority Score",
    "Eligibility Status",
    "Allocated Crews",
]


def _empty_result(
    total_crews: int = 0,
    reference_date: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Return an empty optimizer output with zeroed summary metrics."""
    empty_df = pd.DataFrame(columns=RESULT_COLUMNS)
    summary = {
        "reference_date": reference_date.strftime("%Y-%m-%d") if reference_date is not None else None,
        "total_locations": 0,
        "total_pending": 0,
        "eligible_locations": 0,
        "review_required_locations": 0,
        "zero_backlog_locations": 0,
        "allocation_pool_locations": 0,
        "allocated_crews": 0,
        "unallocated_crews": int(total_crews),
        "requested_crews": int(total_crews),
    }
    return {"plan_df": empty_df, "summary": summary}


def _validate_total_crews(total_crews: int) -> int:
    """Validate that total_crews is a non-negative integer."""
    if isinstance(total_crews, bool) or not isinstance(total_crews, int):
        raise ValueError("total_crews must be a non-negative integer.")
    if total_crews < 0:
        raise ValueError("total_crews must be non-negative.")
    return total_crews


def resolve_reference_date(
    dates: pd.Series,
    reference_date: Optional[Any] = None,
) -> Optional[pd.Timestamp]:
    """Determine the calendar-day reference date before filtering.

    If reference_date is provided, use it directly.
    Otherwise, use December 5, 2026 when the dataset ends on the known
    incomplete December 6, 2026 cutoff day; for other datasets, use the
    latest valid complaint calendar day.
    """
    if reference_date is not None:
        ts = pd.to_datetime(reference_date, errors="coerce")
        if pd.isna(ts):
            raise ValueError(f"Invalid reference_date: {reference_date!r}")
        return ts.floor("D")

    valid_dates = dates.dropna()
    if valid_dates.empty:
        return None

    max_day = valid_dates.max().floor("D")
    incomplete_day = pd.Timestamp(config.OPTIMIZER_INCOMPLETE_CUTOFF_DATE).floor("D")
    if max_day == incomplete_day:
        return pd.Timestamp(config.OPTIMIZER_DEFAULT_REFERENCE_DATE).floor("D")
    return max_day


def allocate_crews_largest_remainder(
    df: pd.DataFrame,
    total_crews: int,
    eligible_mask: pd.Series,
) -> Tuple[pd.Series, int]:
    """Allocate integer crews using the Largest Remainder Method.

    Rules:
    - Never allocate to ineligible locations.
    - Never allocate more crews than Pending Complaints.
    - Redistribute excess crews among eligible locations with remaining capacity.
    - Tie-break remainders by higher Priority Score, higher Pending Complaints,
      then alphabetical Zone and Ward.
    """
    total_crews = _validate_total_crews(total_crews)
    allocated = pd.Series(0, index=df.index, dtype=int)

    if df.empty or total_crews == 0:
        return allocated, total_crews

    remaining = total_crews
    capacity = df["Pending Complaints"].astype(int)
    scores = df["Priority Score"].astype(float)
    zone_keys = df["Zone"].astype(str).str.strip().str.lower()
    ward_keys = df["Ward"].astype(str).str.strip().str.lower()

    while remaining > 0:
        active_indices = [
            idx
            for idx in df.index
            if bool(eligible_mask.loc[idx])
            and int(allocated.loc[idx]) < int(capacity.loc[idx])
            and float(scores.loc[idx]) > 0.0
        ]
        if not active_indices:
            break

        score_sum = sum(float(scores.loc[idx]) for idx in active_indices)
        if score_sum <= 0.0:
            break

        # Step 1: Calculate exact quotas and apply capped floor allocations.
        remainders = []
        capped_any = False

        for idx in active_indices:
            room = int(capacity.loc[idx]) - int(allocated.loc[idx])
            quota = (float(scores.loc[idx]) / score_sum) * remaining
            if abs(quota - round(quota)) < 1e-12:
                quota = float(round(quota))

            floor_val = int(math.floor(quota))
            add_val = min(floor_val, room)
            allocated.loc[idx] = int(allocated.loc[idx]) + add_val
            remaining -= add_val

            if floor_val >= room:
                capped_any = True
            else:
                remainder = round(quota - floor_val, 12)
                remainders.append(
                    (
                        -remainder,
                        -float(scores.loc[idx]),
                        -int(capacity.loc[idx]),
                        zone_keys.loc[idx],
                        ward_keys.loc[idx],
                        idx,
                    )
                )

        if remaining == 0:
            break

        # If any location hit its capacity cap during floor allocation,
        # recalculate quotas on the remaining uncapped pool first.
        if capped_any:
            continue

        if not remainders:
            break

        # Step 2: Distribute remaining crews by descending fractional remainder.
        remainders.sort()
        give_count = min(remaining, len(remainders))
        for item in remainders[:give_count]:
            target_idx = item[5]
            allocated.loc[target_idx] = int(allocated.loc[target_idx]) + 1
            remaining -= 1

    return allocated, remaining


def optimize_resource_plan(
    df: pd.DataFrame,
    total_crews: int = config.OPTIMIZER_DEFAULT_CREWS,
    reference_date: Optional[Any] = None,
    zone: Optional[str] = None,
    category: Optional[str] = None,
    include_long_term: bool = False,
    include_review_required: bool = False,
) -> Dict[str, Any]:
    """Compute Zone-Ward backlog, priority scores, and integer crew allocation.

    Args:
        df: Cleaned grievance DataFrame (never mutated).
        total_crews: Non-negative integer number of crews to allocate.
        reference_date: Optional calendar-day reference date override.
        zone: Optional Zone Name filter.
        category: Optional Category filter.
        include_long_term: Include 'long term solution' in unresolved backlog.
        include_review_required: Allow 'Review Required' locations in allocation.

    Returns:
        Dictionary with:
        - "plan_df": Summary DataFrame per Zone-Ward location.
        - "summary": Dictionary of high-level optimization metrics.
    """
    total_crews = _validate_total_crews(total_crews)

    required_cols = {
        config.COL_ZONE,
        config.COL_WARD,
        config.COL_CATEGORY,
        config.COL_STATUS,
        config.COL_CREATED_AT,
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for resource optimizer: {sorted(missing)}")

    if df.empty:
        ref = resolve_reference_date(pd.Series(dtype="datetime64[ns]"), reference_date)
        return _empty_result(total_crews=total_crews, reference_date=ref)

    # Copy only needed columns so the original dataframe is never mutated.
    work = df[
        [
            config.COL_ZONE,
            config.COL_WARD,
            config.COL_CATEGORY,
            config.COL_STATUS,
            config.COL_CREATED_AT,
        ]
    ].copy()

    work["complaint_day"] = pd.to_datetime(work[config.COL_CREATED_AT], errors="coerce").dt.floor("D")
    work = work.dropna(subset=[config.COL_ZONE, config.COL_WARD, "complaint_day"])

    if work.empty:
        ref = resolve_reference_date(pd.Series(dtype="datetime64[ns]"), reference_date)
        return _empty_result(total_crews=total_crews, reference_date=ref)

    # Calculate global reference date BEFORE applying any location or category filters.
    ref_date = resolve_reference_date(work["complaint_day"], reference_date)
    work = work[work["complaint_day"] <= ref_date].copy()
    if work.empty:
        return _empty_result(total_crews=total_crews, reference_date=ref_date)

    # Clean display labels and lowercase keys for reliable matching.
    work["zone_display"] = work[config.COL_ZONE].astype(str).str.strip()
    work["ward_display"] = work[config.COL_WARD].astype(str).str.strip()
    work["zone_key"] = work["zone_display"].str.lower()
    work["ward_key"] = work["ward_display"].str.lower()
    work["category_key"] = work[config.COL_CATEGORY].astype(str).str.strip().str.lower()
    work["status_key"] = work[config.COL_STATUS].astype(str).str.strip().str.lower()

    # Exclude non-field headquarters / non-ward records (e.g., bbmp ho / non ward).
    for ex_zone, ex_ward in config.OPTIMIZER_EXCLUDED_LOCATIONS:
        is_excluded = (work["zone_key"] == ex_zone.lower()) & (work["ward_key"] == ex_ward.lower())
        work = work[~is_excluded]

    # Apply optional Zone filter.
    if zone is not None:
        zone_clean = str(zone).strip().lower()
        if zone_clean and zone_clean != "all zones":
            work = work[work["zone_key"] == zone_clean]

    if work.empty:
        return _empty_result(total_crews=total_crews, reference_date=ref_date)

    # Determine 30-day activity and last complaint date using ALL categories
    # and ALL statuses BEFORE applying the optional category filter.
    activity_start = ref_date - pd.Timedelta(days=config.OPTIMIZER_ACTIVITY_DAYS - 1)
    activity_by_zw = (
        work.groupby(["zone_key", "ward_key"], as_index=False)
        .agg(
            Zone=("zone_display", "first"),
            Ward=("ward_display", "first"),
            last_complaint_date=("complaint_day", "max"),
        )
    )
    activity_by_zw["has_30d_activity"] = activity_by_zw["last_complaint_date"] >= activity_start

    # Apply optional Category filter.
    scoped = work.copy()
    if category is not None:
        cat_clean = str(category).strip().lower()
        if cat_clean and cat_clean != "all categories":
            scoped = scoped[scoped["category_key"] == cat_clean]

    if scoped.empty:
        return _empty_result(total_crews=total_crews, reference_date=ref_date)

    # Keep all Zone-Ward pairs present after filtering.
    locations = (
        scoped[["zone_key", "ward_key"]]
        .drop_duplicates()
        .merge(activity_by_zw, on=["zone_key", "ward_key"], how="left")
    )

    # Recent 7-day inflow uses ALL complaint statuses (inclusive 7 calendar days).
    inflow_start = ref_date - pd.Timedelta(days=config.OPTIMIZER_INFLOW_DAYS - 1)
    inflow_df = (
        scoped[(scoped["complaint_day"] >= inflow_start) & (scoped["complaint_day"] <= ref_date)]
        .groupby(["zone_key", "ward_key"], as_index=False)
        .size()
        .rename(columns={"size": "Seven-Day Inflow"})
    )

    # Backlog uses unresolved statuses only.
    unresolved_statuses = list(config.OPTIMIZER_UNRESOLVED_STATUSES)
    if include_long_term:
        unresolved_statuses.append(config.OPTIMIZER_LONG_TERM_STATUS)

    unresolved = scoped[scoped["status_key"].isin(unresolved_statuses)].copy()
    if not unresolved.empty:
        unresolved["age_days"] = (ref_date - unresolved["complaint_day"]).dt.days
        backlog_df = (
            unresolved.groupby(["zone_key", "ward_key"], as_index=False)
            .agg(
                pending_complaints=("age_days", "count"),
                median_age=("age_days", "median"),
                pending_over_90=("age_days", lambda s: int((s > config.OPTIMIZER_AGE_CAP_DAYS).sum())),
            )
            .rename(
                columns={
                    "pending_complaints": "Pending Complaints",
                    "median_age": "Median Age",
                    "pending_over_90": "Pending Over 90 Days",
                }
            )
        )
    else:
        backlog_df = pd.DataFrame(
            columns=["zone_key", "ward_key", "Pending Complaints", "Median Age", "Pending Over 90 Days"]
        )

    result = locations.merge(backlog_df, on=["zone_key", "ward_key"], how="left")
    result = result.merge(inflow_df, on=["zone_key", "ward_key"], how="left")

    result["Pending Complaints"] = result["Pending Complaints"].fillna(0).astype(int)
    result["Median Age"] = result["Median Age"].fillna(0.0).astype(float)
    result["Pending Over 90 Days"] = result["Pending Over 90 Days"].fillna(0).astype(int)
    result["Seven-Day Inflow"] = result["Seven-Day Inflow"].fillna(0).astype(int)
    result["Last Complaint Date"] = result["last_complaint_date"].dt.strftime("%Y-%m-%d")

    # Determine eligibility status per Zone-Ward combination.
    eligibility_labels = []
    for _, row in result.iterrows():
        if int(row["Pending Complaints"]) == 0:
            eligibility_labels.append("Zero Backlog")
        elif not bool(row["has_30d_activity"]):
            eligibility_labels.append("Review Required")
        else:
            eligibility_labels.append("Eligible")

    result["Eligibility Status"] = eligibility_labels

    if include_review_required:
        eligible_mask = result["Pending Complaints"] > 0
    else:
        eligible_mask = result["Eligibility Status"] == "Eligible"

    # Calculate Priority Score using eligible locations only.
    result["Priority Score"] = 0.0
    eligible_df = result[eligible_mask]
    if not eligible_df.empty:
        max_backlog = float(eligible_df["Pending Complaints"].max())
        max_inflow = float(eligible_df["Seven-Day Inflow"].max())
        age_cap = float(config.OPTIMIZER_AGE_CAP_DAYS)

        b_score = (
            (eligible_df["Pending Complaints"] / max_backlog) * 100.0
            if max_backlog > 0.0
            else 0.0
        )
        if age_cap > 0.0:
            a_score = (eligible_df["Median Age"].clip(upper=age_cap) / age_cap) * 100.0
        else:
            a_score = 0.0
        i_score = (
            (eligible_df["Seven-Day Inflow"] / max_inflow) * 100.0
            if max_inflow > 0.0
            else 0.0
        )

        result.loc[eligible_mask, "Priority Score"] = (
            config.OPTIMIZER_WEIGHT_BACKLOG * b_score
            + config.OPTIMIZER_WEIGHT_AGE * a_score
            + config.OPTIMIZER_WEIGHT_INFLOW * i_score
        )

    # Allocate integer crews using Largest Remainder Method.
    allocated, unallocated_crews = allocate_crews_largest_remainder(
        result,
        total_crews=total_crews,
        eligible_mask=eligible_mask,
    )
    result["Allocated Crews"] = allocated

    summary = {
        "reference_date": ref_date.strftime("%Y-%m-%d"),
        "total_locations": int(len(result)),
        "total_pending": int(result["Pending Complaints"].sum()),
        "eligible_locations": int((result["Eligibility Status"] == "Eligible").sum()),
        "review_required_locations": int((result["Eligibility Status"] == "Review Required").sum()),
        "zero_backlog_locations": int((result["Eligibility Status"] == "Zero Backlog").sum()),
        "allocation_pool_locations": int(eligible_mask.sum()),
        "allocated_crews": int(result["Allocated Crews"].sum()),
        "unallocated_crews": int(unallocated_crews),
        "requested_crews": int(total_crews),
    }

    # Sort before rounding display columns so tie ordering uses full precision.
    result = result.sort_values(
        by=["Allocated Crews", "Priority Score", "Pending Complaints", "zone_key", "ward_key"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)

    result["Median Age"] = result["Median Age"].round(2)
    result["Priority Score"] = result["Priority Score"].round(2)

    plan_df = result[RESULT_COLUMNS].copy()
    return {"plan_df": plan_df, "summary": summary}


def optimize_crew_allocation(
    ward_metrics_df: pd.DataFrame,
    total_crews: int = 50,
    score_col: str = "neglect_score",
) -> pd.DataFrame:
    """Legacy wrapper retained for current views/optimizer_view.py compatibility."""
    if ward_metrics_df.empty:
        return pd.DataFrame(
            columns=[config.COL_WARD, score_col, "allocated_crews", "allocation_share_pct"]
        )

    if total_crews < 0:
        raise ValueError("total_crews must be non-negative.")

    plan = ward_metrics_df.copy()
    weights = plan[score_col].clip(lower=0.0)
    weight_sum = float(weights.sum())

    if weight_sum == 0.0:
        equal_share = 1.0 / len(plan)
        plan["allocation_share_pct"] = round(equal_share * 100.0, 2)
        plan["allocated_crews"] = (total_crews * equal_share)
        plan["allocated_crews"] = plan["allocated_crews"].round().astype(int)
    else:
        shares = weights / weight_sum
        plan["allocation_share_pct"] = (shares * 100.0).round(2)
        plan["allocated_crews"] = (shares * total_crews).round().astype(int)

    return plan.sort_values(by="allocated_crews", ascending=False).reset_index(drop=True)
