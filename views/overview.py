"""Overview dashboard view for CivicAudit AI."""

from typing import Optional

import pandas as pd
import streamlit as st

import config
from src.chronic_loop import detect_chronic_loops, estimate_loop_waste
from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the executive overview dashboard.

    Args:
        df: Cleaned grievance DataFrame, or None if no dataset is loaded yet.
    """
    st.header("Executive Overview")
    st.caption(
        f"Tracking BBMP municipal grievances across wards "
        f"(target dataset: {config.EXPECTED_RECORD_COUNT:,} records)."
    )

    if df is None or df.empty:
        st.info(
            f"No dataset loaded yet. Place raw data at `{config.RAW_GRIEVANCES_PATH}` "
            "or enable demo mode in the sidebar to preview the dashboard."
        )
        return

    loops_df = detect_chronic_loops(df)
    waste_summary = estimate_loop_waste(loops_df)
    audited_df = audit_resolution_remarks(df)
    audit_summary = summarize_audit_results(audited_df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Grievances", f"{len(df):,}")
    col2.metric("Chronic Loops Detected", f"{int(waste_summary['total_loops']):,}")
    col3.metric("Estimated Waste (INR)", f"₹{waste_summary['estimated_waste_inr']:,.0f}")
    col4.metric("Audit Flag Rate", f"{audit_summary['flag_rate_pct']:.1f}%")

    if config.COL_CATEGORY in df.columns:
        st.subheader("Top Grievance Categories")
        top_cats = (
            df[config.COL_CATEGORY]
            .value_counts()
            .head(10)
            .rename_axis("Category")
            .reset_index(name="Complaints")
        )
        st.bar_chart(top_cats.set_index("Category"))
