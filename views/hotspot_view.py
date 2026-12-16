"""UI view for Module 4: Civic Neglect & Hotspot Predictor."""

from typing import Optional

import pandas as pd
import streamlit as st

import config
from src.hotspot_predictor import compute_ward_neglect_scores


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Civic Neglect & Hotspot Predictor page."""
    st.header("Civic Neglect & Hotspot Predictor")
    st.caption("Ranks wards by complaint volume and recent surge momentum.")

    if df is None or df.empty:
        st.info("Load a grievance dataset to score ward-level neglect hotspots.")
        return

    lookback = st.slider("Recent Surge Lookback (Days)", 7, 90, config.HOTSPOT_LOOKBACK_DAYS)
    scores_df = compute_ward_neglect_scores(df, lookback_days=lookback)

    st.subheader("Ward Neglect Risk Rankings")
    st.dataframe(scores_df, use_container_width=True)

    if not scores_df.empty:
        top_wards = scores_df.head(15).set_index(config.COL_WARD)["neglect_score"]
        st.bar_chart(top_wards)
