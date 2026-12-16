"""Main Streamlit entry point for CivicAudit AI."""

from typing import Callable, Dict, Optional

import pandas as pd
import streamlit as st

import config
from src.preprocessing import clean_grievances, load_processed_grievances, load_raw_grievances
from views import (
    chronic_loop_view,
    gis_map,
    hotspot_view,
    lead_lag_view,
    optimizer_view,
    overview,
    resolution_audit_view,
)

PAGES: Dict[str, Callable[[Optional[pd.DataFrame]], None]] = {
    "Overview": overview.render,
    "Chronic Loop & Waste (Hero)": chronic_loop_view.render,
    "Resolution Quality Auditor": resolution_audit_view.render,
    "Lead-Lag Engine": lead_lag_view.render,
    "Hotspot Predictor": hotspot_view.render,
    "Resource Optimizer": optimizer_view.render,
    "Ward GIS Map": gis_map.render,
}


@st.cache_data(show_spinner="Loading BBMP grievance dataset...")
def load_dataset(use_demo: bool) -> Optional[pd.DataFrame]:
    """Load processed or raw grievance data, or generate a small demo sample."""
    if use_demo:
        return _build_demo_sample()

    if config.PROCESSED_GRIEVANCES_PATH.exists():
        return load_processed_grievances()

    if config.RAW_GRIEVANCES_PATH.exists():
        raw_df = load_raw_grievances()
        return clean_grievances(raw_df)

    return None


def _build_demo_sample() -> pd.DataFrame:
    """Create a tiny synthetic sample so UI pages can be tested before raw data is added."""
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    rows = []
    wards = ["Koramangala", "Indiranagar", "Whitefield", "Jayanagar"]
    categories = ["Garbage", "Potholes", "Drainage", "Streetlights"]
    remarks = ["resolved", "Cleared blocked storm drain and inspected", "done", "Patched road surface"]

    for i in range(60):
        created = dates[i % len(dates)]
        rows.append(
            {
                config.COL_COMPLAINT_ID: f"BBMP-{1000 + i}",
                config.COL_CREATED_AT: created,
                config.COL_CLOSED_AT: created + pd.Timedelta(hours=0.2 if i % 3 == 0 else 18),
                config.COL_WARD: wards[i % len(wards)],
                config.COL_CATEGORY: categories[i % len(categories)],
                config.COL_STATUS: "Closed",
                config.COL_REMARKS: remarks[i % len(remarks)],
            }
        )
    return clean_grievances(pd.DataFrame(rows))


def main() -> None:
    """Configure Streamlit page and route to the selected view."""
    st.set_page_config(page_title=config.APP_TITLE, layout="wide")
    st.sidebar.title(config.APP_TITLE)
    st.sidebar.caption(config.APP_SUBTITLE)

    use_demo = st.sidebar.checkbox("Use synthetic demo dataset", value=False)
    selected_page = st.sidebar.radio("Navigation", list(PAGES.keys()))

    df = load_dataset(use_demo=use_demo)
    PAGES[selected_page](df)


if __name__ == "__main__":
    main()
