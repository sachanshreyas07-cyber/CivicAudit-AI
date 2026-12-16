"""UI view for Module 2: Resolution Quality & Remarks Auditor."""

from typing import Optional

import pandas as pd
import streamlit as st

from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Resolution Quality & Remarks Auditor page."""
    st.header("Resolution Quality & Remarks Auditor")
    st.caption("Identifies generic closure remarks, empty notes, and suspiciously fast closures.")

    if df is None or df.empty:
        st.info("Load a grievance dataset to audit closure remarks.")
        return

    col_a, col_b = st.columns(2)
    min_len = col_a.slider("Minimum Remark Length (chars)", 3, 30, 8)
    min_hours = col_b.slider("Instant Closure Threshold (hours)", 0.1, 6.0, 0.5, step=0.1)

    audited_df = audit_resolution_remarks(
        df,
        min_remark_length=min_len,
        min_resolution_hours=min_hours,
    )
    summary = summarize_audit_results(audited_df)

    m1, m2, m3 = st.columns(3)
    m1.metric("Audited Records", f"{int(summary['total_records']):,}")
    m2.metric("Flagged Records", f"{int(summary['flagged_records']):,}")
    m3.metric("Flag Rate", f"{summary['flag_rate_pct']:.2f}%")

    flagged_only = audited_df[audited_df["audit_flag"]]
    st.subheader("Sample Flagged Tickets")
    st.dataframe(flagged_only.head(50), use_container_width=True)
