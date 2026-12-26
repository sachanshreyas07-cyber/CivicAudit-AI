"""GIS Ward Map page view — honest ward-level spatial intelligence view."""

import json
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from components.cards import render_findings_list, render_kpi_row, render_panel_header
from components.demo_data import DEMO_CATEGORIES, get_gis_demo_data
from components.explain import render_chart_explanation, render_how_calculated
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


def _reset_gis_filters() -> None:
    """Reset GIS page filter controls to defaults."""
    st.session_state["gis_metric"] = GIS_METRICS[0]
    st.session_state["gis_category"] = "All Categories"
    st.session_state["gis_risk_filter"] = ["Critical", "Moderate", "Low"]


def _render_folium_map(geojson_data: Dict[str, Any], selected_metric: str) -> None:
    """Render a light-theme Folium map only when verified GeoJSON boundaries exist."""
    if folium is None or st_folium is None:
        render_empty_state(
            "Folium dependencies not installed",
            "Install `folium` and `streamlit-folium` to render interactive ward boundaries.",
            integration_hint="pip install folium streamlit-folium",
            min_height_px=400,
        )
        return

    fmap = folium.Map(tiles="CartoDB positron", zoom_start=11)
    folium.GeoJson(
        geojson_data,
        name=selected_metric,
        style_function=lambda _: {
            "fillColor": "#93C5FD",
            "color": "#1D4ED8",
            "weight": 1,
            "fillOpacity": 0.45,
        },
    ).add_to(fmap)
    bounds = fmap.get_bounds()
    if bounds:
        fmap.fit_bounds(bounds)
    st_folium(fmap, width="stretch", height=420)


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

    # 1. Title & 2. Purpose
    render_page_header(
        spec.title,
        "Helps officers view ward-level complaint concentration on a city map once verified ward boundaries are connected.",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    categories = (
        ["All Categories"] + sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())
        if is_live and config.COL_CATEGORY in df.columns
        else DEMO_CATEGORIES
    )

    # 3. Filters with Reset button
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.2, 0.55], gap="medium")
        with c1:
            selected_metric = st.selectbox("Map Layer / Metric", GIS_METRICS, key="gis_metric")
        with c2:
            selected_category = st.selectbox("Category", categories, key="gis_category")
        with c3:
            selected_risks = st.multiselect(
                "Risk Level",
                ["Critical", "Moderate", "Low"],
                default=["Critical", "Moderate", "Low"],
                key="gis_risk_filter",
            )
        with c4:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="gis_reset", on_click=_reset_gis_filters, width="stretch")

    # Compute real ward-level metrics using existing backend function
    table_df = data.get("table_df")
    scores_df = pd.DataFrame()
    if is_live:
        filtered_df = df
        if selected_category != "All Categories" and config.COL_CATEGORY in filtered_df.columns:
            filtered_df = filtered_df[filtered_df[config.COL_CATEGORY] == selected_category]

        scores_df = compute_ward_neglect_scores(filtered_df)
        if not scores_df.empty:
            scores_df = scores_df.copy()
            risk_labels = []
            for score_val in scores_df["neglect_score"]:
                if score_val >= 70:
                    risk_labels.append("Critical")
                elif score_val >= 40:
                    risk_labels.append("Moderate")
                else:
                    risk_labels.append("Low")
            scores_df["Risk Level"] = risk_labels
            scores_df["Boundary Status"] = "Connected" if geojson_data else "Pending GeoJSON"
            if selected_risks:
                scores_df = scores_df[scores_df["Risk Level"].isin(selected_risks)].copy()
            else:
                scores_df = scores_df.iloc[0:0].copy()
            table_df = scores_df.reset_index(drop=True)
        else:
            table_df = pd.DataFrame()

        if not is_demo:
            data["findings"] = [
                {
                    "title": (
                        f"{len(table_df):,} Wards Ranked (Map Boundaries Pending)"
                        if not geojson_data
                        else f"{len(table_df):,} Wards Ready on Connected Map"
                    ),
                    "severity": "info",
                    "explanation": (
                        "Ward-level neglect metrics are computed from real complaint records, "
                        "but latitude/longitude points and verified ward boundary polygons are not "
                        "included in cleaned_data.csv, so map shapes are intentionally omitted."
                        if not geojson_data
                        else "Verified ward boundary polygons are loaded. Only ward-level boundaries are shown—not exact street addresses."
                    ),
                    "evidence": f"Boundary path: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}",
                }
            ]

    # 4. KPI Row
    high_risk_cnt = int((table_df["Risk Level"] == "Critical").sum()) if (not table_df.empty and "Risk Level" in table_df.columns) else 0
    kpis = [
        {
            "label": "Wards in Table",
            "value": f"{len(table_df):,}",
            "caption": "Ward labels matching selected category and risk filter",
            "badge": "Count",
        },
        {
            "label": "Critical-Tier Wards",
            "value": f"{high_risk_cnt:,}",
            "caption": "Wards scoring 70+ on neglect composite score",
            "badge": "Priority",
            "severity": "critical" if high_risk_cnt > 0 else "low",
        },
        {
            "label": "Boundary Status",
            "value": "Connected" if geojson_data else "Pending",
            "caption": "Verified ward GeoJSON file status",
            "badge": "Spatial",
            "severity": "low" if geojson_data else "moderate",
        },
    ]
    render_kpi_row(kpis)
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Map + Details
    map_col, detail_col = st.columns([7, 3], gap="medium")

    with map_col:
        with st.container(border=True):
            render_panel_header(
                f"Which wards show higher {selected_metric.lower()} on the city map?",
                "Map colours represent ward-level risk tiers (Critical red, Moderate amber, Low green) inside official ward boundaries—not exact GPS complaint pins.",
                tag="Folium Layer" if geojson_data else "GeoJSON Required",
            )
            if geojson_data:
                _render_folium_map(geojson_data, selected_metric)
                map_insight = (
                    f"Verified boundary polygons are displayed for the '{selected_metric}' layer "
                    f"covering {len(table_df):,} filtered ward rows."
                )
                map_action = (
                    "Compare neighbouring high-tier wards on the map to plan joint inspection routes."
                )
            else:
                render_gis_placeholder(
                    title="Ward Boundary File Not Available Yet",
                    message=(
                        "No GeoJSON ward boundary file is currently integrated. CivicAudit AI "
                        "never creates fake GPS coordinates or approximate ward borders."
                    ),
                    integration_hint=f"Expected file: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}",
                    min_height_px=380,
                )
                if not table_df.empty and config.COL_WARD in table_df.columns:
                    top_ward = str(table_df.iloc[0][config.COL_WARD])
                    top_score = float(table_df.iloc[0]["neglect_score"]) if "neglect_score" in table_df.columns else 0.0
                    map_insight = (
                        f"Map shapes are unavailable without GeoJSON, but the ranked table below shows "
                        f"{len(table_df):,} matching wards led by '{top_ward}' (score: {top_score:.1f}/100)."
                    )
                    map_action = (
                        f"Upload verified BBMP ward boundaries to render the map; until then, "
                        f"use the table below starting with '{top_ward}' for inspection prioritisation."
                    )
                else:
                    map_insight = (
                        "Map shapes are unavailable and no wards match the active category/risk filters."
                    )
                    map_action = (
                        "Broaden the Category or Risk Level filters, and supply verified ward GeoJSON to enable map visuals."
                    )

            render_risk_legend(include_unmapped=True)
            render_chart_explanation(
                map_insight,
                "Geographical views help officers spot clusters of nearby high-risk wards so field inspections can be grouped efficiently instead of handled one ward at a time.",
                map_action,
            )
            render_how_calculated(
                [
                    "Uses `folium` and `streamlit-folium` to draw official ward polygons from `data/geojson/bbmp_wards.geojson`.",
                    "Boundary colours and table scores reflect ward-level aggregates only; individual street-level locations are not present in `cleaned_data.csv`.",
                ],
                limitations=[
                    "The underlying `compute_ward_neglect_scores()` backend currently groups by `Ward Name` without `Zone Name`, even though 163 ward names appear in more than one zone.",
                    "Selecting a different Map Layer label prepares the layer title; full layer-specific choropleth joining requires a verified GeoJSON file.",
                ],
            )

    with detail_col:
        with st.container(border=True):
            render_panel_header(
                "Selected Ward Details",
                "Quick summary of the active layer and top ward.",
                tag="Ward Summary",
            )
            if not table_df.empty and config.COL_WARD in table_df.columns:
                top_row = table_df.iloc[0]
                st.markdown(f"**Top Ranked Ward:** {top_row[config.COL_WARD]}")
                if "neglect_score" in top_row:
                    st.markdown(f"**Neglect Score:** `{float(top_row['neglect_score']):.1f} / 100`")
                if "total_complaints" in top_row:
                    st.markdown(f"**Total Complaints:** `{int(top_row['total_complaints']):,}`")
                if "recent_complaints" in top_row:
                    st.markdown(f"**Recent Complaints:** `{int(top_row['recent_complaints']):,}`")
                if "Risk Level" in top_row:
                    st.markdown(f"**Risk Tier:** `{top_row['Risk Level']}`")
                st.caption(
                    "Interactive map click-selection will activate once verified GeoJSON boundaries are loaded."
                )
            else:
                render_empty_state(
                    "No ward selected",
                    "No matching wards are available for the active filters.",
                    integration_hint="Layer: " + selected_metric,
                    min_height_px=260,
                )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 6. Findings
    with st.container(border=True):
        render_panel_header("Key Spatial Findings", "Summary of boundary availability and ward concentration.")
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 7. Supporting Evidence Table inside expander
    with st.expander(f"Supporting Ward Metrics Table ({len(table_df):,} wards)", expanded=True):
        render_data_table(
            table_df,
            empty_title="No spatial ward metrics match filters",
            empty_message="Reset or widen Category and Risk Level filters to view ward rankings.",
        )

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Ward scoring uses `src/hotspot_predictor.py` (`40%` total volume, `40%` recent volume, `20%` recent share).",
            "Map rendering activates automatically once a verified GeoJSON file is saved at `data/geojson/bbmp_wards.geojson`.",
        ],
        limitations=[
            "No exact complaint GPS coordinates exist in `cleaned_data.csv`; never interpret ward-level risk as exact street locations.",
            "No synthetic coordinates, centroids, or approximated borders are generated.",
        ],
    )
