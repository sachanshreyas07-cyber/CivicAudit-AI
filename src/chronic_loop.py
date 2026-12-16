"""Module 1 (Hero): Chronic Loop & Waste Estimator.

Detects recurring grievance loops within the same ward and category over short
time windows and estimates avoidable municipal expenditure from repeat tickets.
"""

from typing import Dict

import pandas as pd

import config


def detect_chronic_loops(
    df: pd.DataFrame,
    window_days: int = config.CHRONIC_LOOP_WINDOW_DAYS,
    min_repeats: int = config.CHRONIC_MIN_REPEATS,
) -> pd.DataFrame:
    """Identify ward-category pairs exhibiting chronic repeat complaints.

    Args:
        df: Cleaned grievance DataFrame containing ward, category, and timestamp columns.
        window_days: Rolling time window in days to group repeat complaints.
        min_repeats: Minimum complaint count inside a window to flag as a chronic loop.

    Returns:
        Summary DataFrame of flagged ward-category loops sorted by repeat volume.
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
    work["window_start"] = min_day + pd.to_timedelta(bucket_idx * max(1, int(window_days)), unit="D")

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
    """Estimate avoidable financial waste caused by repeat chronic loop tickets.

    Assumes one initial ticket is legitimate and every repeat beyond it represents
    avoidable rework cost.

    Args:
        loops_df: Output DataFrame from `detect_chronic_loops`.
        unit_cost_inr: Estimated cost per grievance handling cycle in INR.

    Returns:
        Dictionary with loop count, avoidable repeat tickets, and estimated waste in INR.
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
