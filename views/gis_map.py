"""Interactive ward-level GIS map view for CivicAudit AI."""

import json
from typing import Optional

import pandas as pd
import streamlit as st

import config
from src.hotspot_predictor import compute_ward_neglect_scores


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the interactive ward-level GIS map using Folium."""
    st.header("Ward-Level GIS Map")
    st.caption("Spatial distribution of BBMP civic neglect hotspots across Bengaluru wards.")

    try:
        import folium
        from streamlit_folium import st_folium
    except ImportError:
        st.warning(
            "Folium or streamlit-folium is not installed yet. "
            "Run `pip install -r requirements.txt` to enable the GIS map."
        )
        return

    # Center map on Bengaluru
    ward_map = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="CartoDB positron")

    if config.WARD_GEOJSON_PATH.exists():
        with config.WARD_GEOJSON_PATH.open("r", encoding="utf-8") as f:
            geojson_data = json.load(f)

        if df is not None and not df.empty:
            scores_df = compute_ward_neglect_scores(df)
            st.caption(f"Loaded GeoJSON boundaries and scored {len(scores_df)} wards.")

        folium.GeoJson(geojson_data, name="BBMP Wards").add_to(ward_map)
    else:
        st.info(
            f"Place a BBMP ward boundary file at `{config.WARD_GEOJSON_PATH}` "
            "to overlay choropleth ward polygons."
        )

    if df is not None and not df.empty and {config.COL_LAT, config.COL_LON}.issubset(df.columns):
        sample_points = df[[config.COL_LAT, config.COL_LON, config.COL_WARD]].dropna().head(200)
        for _, row in sample_points.iterrows():
            folium.CircleMarker(
                location=[row[config.COL_LAT], row[config.COL_LON]],
                radius=3,
                popup=str(row[config.COL_WARD]),
                fill=True,
            ).add_to(ward_map)

    st_folium(ward_map, width=900, height=550)
