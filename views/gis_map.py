"""GIS Ward Map page view."""

import json
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from components.cards import render_findings_list, render_panel_header
from components.demo_data import DEMO_CATEGORIES, get_gis_demo_data
from components.layout import render_page_header
from components.placeholders import (
    render_data_table,
    render_empty_state,
    render_gis_placeholder,
    render_methodology_section,
    render_risk_legend,
)
from config import PAGE_MAP
from src.hotspot_predictor import compute_ward_neglect_scores

try:
    import folium
    from streamlit_folium import st_folium
except ImportError:  # pragma: no cover
    folium = None  # type: ignore[assignment]
    st_folium = None  # type: ignore[assignment]


GIS_METRICS = [
    "Complaint Volume",
    "Chronicity Index",
    "Resolution Audit Risk",
    "Predicted Hotspot Risk",
    "Intervention Priority",
]


def _render_folium_map(geojson_data: Dict[str, Any], selected_metric: str) -> None:
    """Render a Folium map only when verified GeoJSON boundaries are supplied."""
    if folium is None or st_folium is None:
        render_empty_state(
            "Folium dependencies not installed",
            "Install `folium` and `streamlit-folium` to render interactive ward boundaries.",
            integration_hint="pip install folium streamlit-folium",
            min_height_px=420,
        )
        return

    fmap = folium.Map(tiles="CartoDB dark_matter", zoom_start=11)
    folium.GeoJson(
        geojson_data,
        name=selected_metric,
        style_function=lambda _: {
            "fillColor": "#1E4E79",
            "color": "#38BDF8",
            "weight": 1,
            "fillOpacity": 0.45,
        },
    ).add_to(fmap)
    bounds = fmap.get_bounds()
    if bounds:
        fmap.fit_bounds(bounds)
    st_folium(fmap, width="stretch", height=440)


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the GIS Ward Map page."""
    spec = PAGE_MAP["gis_map"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    geojson_exists = config.WARD_GEOJSON_PATH.exists()
    geojson_data = None
    if geojson_exists:
        with config.WARD_GEOJSON_PATH.open("r", encoding="utf-8") as f:
            geojson_data = json.load(f)

    is_live = df is not None and not df.empty
    data = get_gis_demo_data() if is_demo else {"table_df": pd.DataFrame(), "findings": []}
    tag_label = "GeoJSON Connected" if geojson_data else ("Synthetic Demo Mode" if is_demo else "Pending GeoJSON")

    render_page_header(
        spec.title,
        spec.subtitle,
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    categories = (
        ["All Categories"] + sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())
        if is_live and config.COL_CATEGORY in df.columns
        else DEMO_CATEGORIES
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.1, 1.1], gap="medium")
        with c1:
            selected_metric = st.selectbox("Map Layer / Metric", GIS_METRICS, key="gis_metric")
        with c2:
            st.selectbox("Category", categories, key="gis_category")
        with c3:
            st.multiselect(
                "Risk Level",
                ["Critical", "Moderate", "Low"],
                default=["Critical", "Moderate", "Low"],
                key="gis_risk_filter",
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    table_df = data.get("table_df")
    if is_live:
        scores_df = compute_ward_neglect_scores(df)
        if not scores_df.empty:
            table_df = scores_df.copy()
            table_df["Boundary Status"] = "Connected" if geojson_data else "Pending GeoJSON"
        if not is_demo:
            data["findings"] = [
                {
                    "title": "Spatial Boundaries Pending Verification",
                    "severity": "info",
                    "explanation": (
                        f"Computed ward-level neglect scores for {len(scores_df):,} wards from the real "
                        "dataset. Latitude, longitude, and ward boundary GeoJSON are not present in "
                        "cleaned_data.csv, so map polygons are intentionally omitted."
                    ),
                    "evidence": f"Pending: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}",
                }
            ]

    map_col, detail_col = st.columns([7, 3], gap="medium")

    with map_col:
        with st.container(border=True):
            render_panel_header(
                f"Ward Intelligence Layer — {selected_metric}",
                "Choropleth spatial view driven exclusively by verified ward boundary polygons.",
                tag="Folium Layer" if geojson_data else "GeoJSON Required",
            )
            if geojson_data:
                _render_folium_map(geojson_data, selected_metric)
            else:
                render_gis_placeholder(
                    title="Ward Geographical Boundary File Not Available",
                    message=(
                        "No GeoJSON ward boundary file is currently integrated. CivicAudit AI "
                        "does not fabricate GPS coordinates, ward polygons, or risk overlays."
                    ),
                    integration_hint=f"Expected file: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}",
                    min_height_px=420,
                )
            render_risk_legend(include_unmapped=True)

    with detail_col:
        with st.container(border=True):
            render_panel_header(
                "Ward Details Panel",
                "Selected ward diagnostics and layer summary.",
                tag="Awaiting Selection",
            )
            render_empty_state(
                "No ward selected",
                (
                    "Once verified ward boundaries and spatial metrics are connected, "
                    "selecting a ward on the map will populate its diagnostics here."
                ),
                integration_hint="Layer: " + selected_metric,
                min_height_px=385,
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Ranked Geographical Findings",
            "Ward-level metric ranking aligned with the active GIS layer.",
            tag="Live Metrics" if is_live else "Pending Data",
        )
        render_data_table(
            table_df,
            empty_title="No spatial ward metrics loaded",
            empty_message="Load dataset and verified ward GeoJSON to populate geographical rankings.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header("Intelligence Findings", "Spatial coverage and integration status.")
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Map rendering uses `folium` and `streamlit-folium` once a verified GeoJSON boundary file is provided at `data/geojson/bbmp_wards.geojson`.",
        ],
        limitations=[
            "No synthetic coordinates, centroids, or boundary approximations are generated by this interface.",
        ],
    )
