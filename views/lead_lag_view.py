"""UI view for Module 3: Lead-Lag Cross-Category Engine."""

from typing import Optional

import pandas as pd
import streamlit as st

import config
from src.lead_lag import build_daily_category_counts, compute_lead_lag_correlations


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Lead-Lag Cross-Category Engine page."""
    st.header("Lead-Lag Cross-Category Engine")
    st.caption("Uncovers time-lagged spillover effects across municipal grievance categories.")

    if df is None or df.empty:
        st.info("Load a grievance dataset to compute cross-category lead-lag correlations.")
        return

    col_a, col_b = st.columns(2)
    max_lag = col_a.slider("Max Lag Window (Days)", 3, 30, config.LEAD_LAG_MAX_LAG_DAYS)
    min_corr = col_b.slider("Minimum Correlation", 0.1, 0.9, 0.3, step=0.05)

    daily_counts = build_daily_category_counts(df)
    corr_df = compute_lead_lag_correlations(
        daily_counts,
        max_lag_days=max_lag,
        min_corr=min_corr,
    )

    if corr_df.empty:
        st.warning("No category pairs exceeded the selected correlation threshold.")
        return

    st.subheader("Strongest Lead-Lag Relationships")
    st.dataframe(corr_df, use_container_width=True)
