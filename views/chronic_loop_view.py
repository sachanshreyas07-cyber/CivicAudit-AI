"""UI view for Module 1 (Hero): Chronic Loop & Waste Estimator."""

from typing import Optional

import pandas as pd
import streamlit as st

import config
from src.chronic_loop import detect_chronic_loops, estimate_loop_waste


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Chronic Loop & Waste Estimator page."""
    st.header("Chronic Loop & Waste Estimator")
    st.caption("Detects recurring ward-category complaint loops and estimates avoidable rework cost.")

    if df is None or df.empty:
        st.info("Load a grievance dataset to inspect chronic complaint loops.")
        return

    col_a, col_b, col_c = st.columns(3)
    window_days = col_a.slider("Rolling Window (Days)", 7, 90, config.CHRONIC_LOOP_WINDOW_DAYS)
    min_repeats = col_b.slider("Min Repeats to Flag", 2, 20, config.CHRONIC_MIN_REPEATS)
    unit_cost = col_c.number_input(
        "Unit Handling Cost (INR)", min_value=100.0, value=config.DEFAULT_UNIT_COST_INR, step=250.0
    )

    loops_df = detect_chronic_loops(df, window_days=window_days, min_repeats=min_repeats)
    waste = estimate_loop_waste(loops_df, unit_cost_inr=unit_cost)

    m1, m2, m3 = st.columns(3)
    m1.metric("Flagged Loops", f"{int(waste['total_loops']):,}")
    m2.metric("Avoidable Repeat Tickets", f"{int(waste['avoidable_tickets']):,}")
    m3.metric("Estimated Avoidable Waste", f"₹{waste['estimated_waste_inr']:,.0f}")

    st.subheader("Top Chronic Loops")
    st.dataframe(loops_df.head(50), use_container_width=True)
