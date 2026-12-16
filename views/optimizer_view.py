"""UI view for Module 5: Anti-Waste Resource Optimizer."""

from typing import Optional

import pandas as pd
import streamlit as st

import config
from src.hotspot_predictor import compute_ward_neglect_scores
from src.resource_optimizer import optimize_crew_allocation


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Anti-Waste Resource Optimizer page."""
    st.header("Anti-Waste Resource Optimizer")
    st.caption("Distributes municipal field crews proportionally to ward neglect risk.")

    if df is None or df.empty:
        st.info("Load a grievance dataset to run crew allocation optimization.")
        return

    total_crews = st.slider("Available Field Crews", 5, 200, 50, step=5)
    ward_scores = compute_ward_neglect_scores(df)
    plan_df = optimize_crew_allocation(ward_scores, total_crews=total_crews)

    st.subheader("Recommended Ward Allocation Plan")
    st.dataframe(plan_df, use_container_width=True)

    if not plan_df.empty:
        chart_data = plan_df.head(15).set_index(config.COL_WARD)["allocated_crews"]
        st.bar_chart(chart_data)
