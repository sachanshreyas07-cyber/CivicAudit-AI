"""Module 5: Anti-Waste Resource Optimizer.

Allocates limited municipal budget and field crew capacity across wards to
maximize expected reduction in chronic repeat grievances.
"""

import pandas as pd

import config


def optimize_crew_allocation(
    ward_metrics_df: pd.DataFrame,
    total_crews: int = 50,
    score_col: str = "neglect_score",
) -> pd.DataFrame:
    """Allocate field crews proportionally to ward neglect risk and volume.

    Args:
        ward_metrics_df: Ward-level summary DataFrame (e.g., from `compute_ward_neglect_scores`).
        total_crews: Total field crews or budget units available for allocation.
        score_col: Column name representing priority weight per ward.

    Returns:
        DataFrame with recommended `allocated_crews` and `allocation_share_pct` per ward.
    """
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
