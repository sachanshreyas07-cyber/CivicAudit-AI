"""Main Streamlit entrypoint for CivicAudit AI — Municipal Intelligence Platform."""

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import pandas as pd
import streamlit as st

import config
from components.layout import (
    apply_investigation_filters_for_page,
    end_investigation,
    get_investigation_context,
    is_investigation_active,
    load_css,
    navigate_investigation,
    render_brand,
    render_dataset_badge,
    render_footer,
    render_investigation_banner,
    render_top_nav,
    render_view_mode_selector,
)
from components.placeholders import render_error_state
from src.preprocessing import get_processed_file_signature, load_processed_grievances
from views import (
    chronic_loop_view,
    gis_map,
    hotspot_view,
    lead_lag_view,
    optimizer_view,
    overview,
    resolution_audit_view,
)


VIEW_DISPATCH: Dict[str, Callable[[Optional[pd.DataFrame]], None]] = {
    "overview": overview.render,
    "chronic_loop": chronic_loop_view.render,
    "resolution_audit": resolution_audit_view.render,
    "lead_lag": lead_lag_view.render,
    "hotspot_risk": hotspot_view.render,
    "resource_optimizer": optimizer_view.render,
    "gis_map": gis_map.render,
}


@st.cache_resource(show_spinner="Loading cleaned BBMP grievance dataset...")
def load_real_dataset(file_path: str, mtime_ns: int, file_size: int) -> pd.DataFrame:
    
    _ = (mtime_ns, file_size)
    return load_processed_grievances(Path(file_path))


@st.cache_data(show_spinner=False)
def _build_demo_sample() -> pd.DataFrame:
    """Create a tiny synthetic sample matching the processed schema for explicit demo mode only."""
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    rows = []
    zones = ["east", "south", "mahadevapura", "bommanahalli"]
    wards = ["Koramangala (Demo)", "Indiranagar (Demo)", "Whitefield (Demo)", "Jayanagar (Demo)"]
    categories = ["Garbage (Demo)", "Potholes (Demo)", "Drainage (Demo)", "Streetlights (Demo)"]
    subcategories = ["Uncollected Waste (Demo)", "Road Damage (Demo)", "Blocked Drain (Demo)", "Lamp Outage (Demo)"]
    remarks = ["resolved", "Cleared blocked storm drain and inspected", "done", "Patched road surface"]

    for i in range(60):
        created = dates[i % len(dates)]
        week_start = created - pd.Timedelta(days=created.weekday())
        rows.append(
            {
                config.COL_COMPLAINT_ID: f"DEMO-{1000 + i}",
                config.COL_CATEGORY: categories[i % len(categories)],
                config.COL_SUBCATEGORY: subcategories[i % len(subcategories)],
                config.COL_CREATED_AT: created,
                config.COL_ZONE: zones[i % len(zones)],
                config.COL_WARD: wards[i % len(wards)],
                config.COL_MODE: "demo mode",
                config.COL_STATUS: "closed",
                config.COL_REMARKS: remarks[i % len(remarks)] if i % 5 != 0 else None,
                config.COL_STAFF_NAME: "Demo Staff",
                config.COL_STAFF_DESIGNATION: "demo",
                config.COL_RATING: float((i % 5) + 1) if i % 3 == 0 else None,
                config.COL_YEAR: created.year,
                config.COL_MONTH: created.month,
                config.COL_YEAR_MONTH: created.to_period("M"),
                config.COL_WEEK_START: week_start,
                config.COL_DAY_OF_WEEK: created.day_name(),
                config.COL_HOUR: created.hour,
            }
        )
    demo_df = pd.DataFrame(rows)
    demo_df[config.COL_COMPLAINT_ID] = demo_df[config.COL_COMPLAINT_ID].astype("string")
    demo_df[config.COL_YEAR_MONTH] = pd.PeriodIndex(demo_df[config.COL_YEAR_MONTH], freq="M")
    return demo_df


def load_dataset(use_demo: bool) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
    
    if use_demo:
        return _build_demo_sample(), "demo", None

    try:
        file_path, mtime_ns, file_size = get_processed_file_signature()
        df = load_real_dataset(file_path, mtime_ns, file_size)
        return df, "real", None
    except Exception as exc:
        return None, "error", f"{type(exc).__name__}: {exc}"


def _resolve_active_page() -> str:
    """Resolve active page key from session state or query parameters."""
    if "active_page" not in st.session_state:
        qp_page = st.query_params.get("page", config.DEFAULT_PAGE_KEY)
        if isinstance(qp_page, list):
            qp_page = qp_page[0] if qp_page else config.DEFAULT_PAGE_KEY
        st.session_state["active_page"] = (
            qp_page if qp_page in config.PAGE_MAP else config.DEFAULT_PAGE_KEY
        )
    return str(st.session_state["active_page"])


def main() -> None:
    """Configure page, render persistent chrome, and route to the active view."""
    st.set_page_config(
        page_title=f"{config.APP_NAME} — {config.APP_SUBTITLE}",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    load_css()

    active_page = _resolve_active_page()

    # Keep viewing mode persistent across every navigation route (default: Executive).
    if "view_mode" not in st.session_state:
        st.session_state["view_mode"] = "Executive"

    # Compact persistent header: Brand on left; Dataset pill, Viewing Mode, Settings on right.
    with st.container(key="ca_header_bar"):
        brand_col, badge_col, mode_col, settings_col = st.columns(
            [4.0, 1.55, 1.85, 1.05],
            gap="small",
            vertical_alignment="center",
        )
        with brand_col:
            render_brand()
        with badge_col:
            badge_slot = st.empty()
        with mode_col:
            render_view_mode_selector()
        with settings_col:
            with st.container(key="ca_settings_btn"):
                with st.popover("Settings", help="Dataset and display preferences", width="stretch"):
                    use_demo = st.toggle(
                        "Demo Mode (Synthetic)",
                        value=False,
                        key="use_demo_dataset",
                        help="Preview with synthetic sample rows instead of historical records.",
                    )
                    dataset_info_slot = st.empty()

    # Slim underline top navigation bar (secondary GIS Map sits under More).
    selected_page = render_top_nav(config.PAGES, active_page)

    if selected_page != active_page:
        navigate_investigation(selected_page)

    df, source_mode, load_error = load_dataset(use_demo=use_demo)

    # End any active investigation when switching datasets so stale filters never persist.
    if is_investigation_active():
        active_ctx = get_investigation_context()
        if active_ctx.get("dataset_mode") and active_ctx.get("dataset_mode") != source_mode:
            end_investigation()

    # Pre-fill the active page's transferred filters once upon arriving in investigation mode,
    # before its widgets render (prevents Streamlit widget-modification errors and preserves user edits).
    if is_investigation_active() and df is not None:
        if st.session_state.get("_investigation_synced_page") != active_page:
            apply_investigation_filters_for_page(active_page, get_investigation_context(), df=df)
            st.session_state["_investigation_synced_page"] = active_page

    # Compact horizontal banner immediately below primary navigation during active investigation.
    render_investigation_banner(active_page)

    # Fill header dataset badge and Settings popover info with the active data state.
    with badge_slot:
        render_dataset_badge(source_mode)

    with dataset_info_slot:
        if source_mode == "real" and df is not None:
            st.caption(
                f"**Historical Records** · `{config.PROCESSED_GRIEVANCES_PATH.name}` · "
                f"{len(df):,} rows × {df.shape[1]} columns"
            )
        elif source_mode == "demo" and df is not None:
            st.caption(
                f"**Synthetic Demo** (not real data) · {len(df):,} sample rows"
            )
        else:
            st.caption("**Dataset Unavailable** — real dataset failed to load.")

    if source_mode == "error" or df is None:
        render_error_state(
            "Unable to load processed dataset",
            (
                f"{load_error or 'Dataset returned empty.'} "
                f"Expected file: `{config.PROCESSED_GRIEVANCES_PATH}`. "
                "Real-data mode does not substitute synthetic data on failure; "
                "toggle **Demo Mode (Synthetic)** above only if you intentionally want a preview."
            ),
        )
        render_footer()
        return

    render_fn = VIEW_DISPATCH.get(active_page, overview.render)
    try:
        render_fn(df)
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        render_error_state(
            "Unable to render module view",
            f"{type(exc).__name__}: {exc}",
        )

    render_footer()


if __name__ == "__main__":
    main()
