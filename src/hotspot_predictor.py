"""Module 4: Civic Neglect & Hotspot Predictor.

Scores wards by complaint acceleration, unresolved backlog, and chronic repeat
pressure to highlight emerging civic neglect hotspots.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config


def compute_ward_neglect_scores(
    df: pd.DataFrame,
    lookback_days: int = config.HOTSPOT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Compute a normalized civic neglect risk score per ward.

    Args:
        df: Cleaned grievance DataFrame.
        lookback_days: Recent window used to compare recent complaint velocity vs baseline.

    Returns:
        DataFrame with one row per ward, component metrics, and `neglect_score` (0-100).
    """
    required = {config.COL_WARD, config.COL_CREATED_AT}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for hotspot scoring: {sorted(missing)}")

    if df.empty:
        return pd.DataFrame(
            columns=[config.COL_WARD, "total_complaints", "recent_complaints", "neglect_score"]
        )

    work = df.dropna(subset=[config.COL_WARD, config.COL_CREATED_AT]).copy()
    max_date = work[config.COL_CREATED_AT].max()
    cutoff = max_date - pd.to_timedelta(int(lookback_days), unit="D")

    total_by_ward = work.groupby(config.COL_WARD).size().rename("total_complaints")
    recent_by_ward = (
        work[work[config.COL_CREATED_AT] >= cutoff]
        .groupby(config.COL_WARD)
        .size()
        .rename("recent_complaints")
    )

    summary = pd.concat([total_by_ward, recent_by_ward], axis=1).fillna(0.0).reset_index()
    summary["recent_share"] = np.where(
        summary["total_complaints"] > 0,
        summary["recent_complaints"] / summary["total_complaints"],
        0.0,
    )

    features = summary[["total_complaints", "recent_complaints", "recent_share"]].values
    if len(summary) == 1:
        summary["neglect_score"] = 50.0
    else:
        scaled = MinMaxScaler().fit_transform(features)
        # Weighted composite: 40% total volume, 40% recent volume, 20% recent surge share
        raw_score = 0.4 * scaled[:, 0] + 0.4 * scaled[:, 1] + 0.2 * scaled[:, 2]
        summary["neglect_score"] = (raw_score * 100.0).round(2)

    return summary.sort_values(by="neglect_score", ascending=False).reset_index(drop=True)
