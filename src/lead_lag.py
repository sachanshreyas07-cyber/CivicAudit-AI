"""Module 3: Lead-Lag Cross-Category Engine.

Discovers temporal spillover patterns between civic issue categories
(for example, road digging or drainage spikes preceding flooding complaints).
"""

import numpy as np
import pandas as pd
from scipy import stats

import config


def build_daily_category_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot grievance timestamps into a daily count matrix per category.

    Args:
        df: Cleaned grievance DataFrame with created_at and category columns.

    Returns:
        DataFrame indexed by date with one column per complaint category.
    """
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
    """Compute lagged Pearson correlations across all pairs of complaint categories.

    Args:
        daily_counts: Output matrix from `build_daily_category_counts`.
        max_lag_days: Maximum lag (in days) to test where `lead_category` precedes `lag_category`.
        min_corr: Minimum correlation threshold to include in results.

    Returns:
        DataFrame of strongest lead-lag relationships ranked by correlation.
    """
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
