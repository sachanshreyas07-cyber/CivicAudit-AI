"""GIS Ward Map page view — minimal, honest ward-level Folium map.

Reuses existing calculated results from:
- Recorded Complaints: exact (Zone, Ward) row counts on the filtered DataFrame
- Pending Complaints: src/resource_optimizer.py (optimize_resource_plan)
- Historical Pressure Score: src/hotspot_predictor.py (compute_ward_neglect_scores)

Never invents GPS coordinates, centroids, or ward boundary polygons.
Never silently merges ambiguous ward names across zones.
"""

from html import escape
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

import config
from components.cards import render_kpi_row, render_panel_header
from components.explain import render_chart_explanation, render_how_calculated
from components.layout import render_page_header
from components.placeholders import (
    render_data_table,
    render_empty_state,
    render_gis_placeholder,
    render_methodology_section,
)
from config import PAGE_MAP, THEME
from src.hotspot_predictor import compute_ward_neglect_scores
from src.resource_optimizer import optimize_resource_plan

try:
    import folium
    from streamlit_folium import st_folium
except ImportError:  # pragma: no cover
    folium = None  # type: ignore[assignment]
    st_folium = None  # type: ignore[assignment]


GIS_METRICS: List[str] = [
    "Recorded Complaints",
    "Pending Complaints",
    "Historical Pressure Score",
]

# Ordered candidate property names checked inside verified GeoJSON files.
WARD_NAME_KEYS: Tuple[str, ...] = (
    "ward_name",
    "Ward Name",
    "WARD_NAME",
    "KGISWardName",
    "ward",
    "Ward",
    "WARDNAME",
    "name",
    "NAME",
)
ZONE_NAME_KEYS: Tuple[str, ...] = (
    "zone_name",
    "Zone Name",
    "ZONE_NAME",
    "KGISZoneName",
    "zone",
    "Zone",
    "ZONENAME",
)
WARD_ID_KEYS: Tuple[str, ...] = (
    "ward_no",
    "WARD_NO",
    "ward_id",
    "WARD_ID",
    "KGISWardCode",
    "KGISWardNo",
    "ward_code",
)

ZERO_VALUE_FILL = "#1E3A5F"
ZERO_VALUE_BORDER = "#38BDF8"
UNMATCHED_FILL = "#334155"
UNMATCHED_BORDER = "#94A3B8"

BOUNDARY_SOURCE_NAME = "Greater Bengaluru Authority (GBA) 369 Wards — Nov 2025 Delimitation"
BOUNDARY_SOURCE_CREDIT = "OpenCity / Oorvani Foundation (via Bharatlas) · License: CC0-1.0"
BOUNDARY_SOURCE_URL = "https://data.opencity.in/dataset/gba-wards-delimitation-2025"


def _display_geojson_path(path: Path) -> str:
    """Format GeoJSON path cleanly relative to BASE_DIR when possible."""
    try:
        return str(path.relative_to(config.BASE_DIR))
    except ValueError:
        return str(path)


def _normalize_label(value: Any) -> str:
    """Normalize text for exact matching (trim, lowercase, single spaces)."""
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().lower().split())


def _normalize_series(series: pd.Series) -> pd.Series:
    """Vectorized label normalization matching _normalize_label for large DataFrames."""
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def _first_property(props: Dict[str, Any], keys: Tuple[str, ...]) -> str:
    """Return the first non-empty string value matching candidate GeoJSON keys."""
    for key in keys:
        if key in props and props[key] is not None:
            text = str(props[key]).strip()
            if text:
                return text
    return ""


def _has_valid_geometry(geometry: Any) -> bool:
    """Return True when a GeoJSON geometry object has a type and coordinates."""
    if not isinstance(geometry, dict):
        return False
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates")
    return isinstance(geom_type, str) and bool(geom_type) and isinstance(coords, list) and len(coords) > 0


def _load_geojson(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Safely load and validate a GeoJSON FeatureCollection file."""
    if not path.exists():
        return None, None

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return None, f"Could not read GeoJSON file: {exc}"

    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        return None, "GeoJSON file must be a valid FeatureCollection."

    features = data.get("features")
    if not isinstance(features, list) or len(features) == 0:
        return None, "GeoJSON FeatureCollection contains no boundary features."

    return data, None


def _extract_feature_identity(feature: Dict[str, Any]) -> Dict[str, Any]:
    """Extract ward name, zone name, ward ID, and geometry status from one feature."""
    props = feature.get("properties") if isinstance(feature, dict) else None
    if not isinstance(props, dict):
        props = {}
    geometry = feature.get("geometry") if isinstance(feature, dict) else None

    ward_display = _first_property(props, WARD_NAME_KEYS)
    zone_display = _first_property(props, ZONE_NAME_KEYS)
    ward_id = _first_property(props, WARD_ID_KEYS)

    return {
        "ward_display": ward_display,
        "ward_key": _normalize_label(ward_display),
        "zone_display": zone_display,
        "zone_key": _normalize_label(zone_display),
        "ward_id": ward_id,
        "has_geometry": _has_valid_geometry(geometry),
    }


def _empty_metrics_df() -> pd.DataFrame:
    """Return an empty DataFrame with the standard GIS metrics schema."""
    return pd.DataFrame(
        columns=[
            "zone_key",
            "ward_key",
            "Zone",
            "Ward",
            "Recorded Complaints",
            "Pending Complaints",
            "Historical Pressure Score",
            "Zones Sharing Name",
            "Pressure Status",
            "pressure_ambiguous",
        ]
    )


def _build_ward_metrics(
    df: Optional[pd.DataFrame],
    selected_zone: str = "All Zones",
    selected_category: str = "All Categories",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build ward-level metrics by reusing existing CivicAudit AI calculations."""
    meta: Dict[str, Any] = {
        "reference_date": None,
        "excluded_non_ward_rows": 0,
        "unknown_zone_rows": 0,
        "duplicate_ward_names_count": 0,
        "pressure_can_compare": False,
    }
    if df is None or df.empty:
        return _empty_metrics_df(), meta

    required = {config.COL_ZONE, config.COL_WARD, config.COL_CREATED_AT}
    if not required.issubset(df.columns):
        return _empty_metrics_df(), meta

    # Keep only needed columns; never mutate caller DataFrame.
    keep_cols = [c for c in [config.COL_ZONE, config.COL_WARD, config.COL_CATEGORY, config.COL_STATUS, config.COL_CREATED_AT] if c in df.columns]
    work = df[keep_cols].copy()
    work["zone_display"] = work[config.COL_ZONE].fillna("").astype(str).str.strip()
    work["ward_display"] = work[config.COL_WARD].fillna("").astype(str).str.strip()
    work["zone_key"] = _normalize_series(work[config.COL_ZONE])
    work["ward_key"] = _normalize_series(work[config.COL_WARD])
    work = work[(work["zone_key"] != "") & (work["ward_key"] != "")]

    if work.empty:
        return _empty_metrics_df(), meta

    meta["unknown_zone_rows"] = int((work["zone_key"] == "unknown").sum())

    # Exclude non-field HQ rows consistently with Module 05.
    excluded_mask = pd.Series(False, index=work.index)
    for ex_zone, ex_ward in config.OPTIMIZER_EXCLUDED_LOCATIONS:
        excluded_mask |= (work["zone_key"] == _normalize_label(ex_zone)) & (
            work["ward_key"] == _normalize_label(ex_ward)
        )
    meta["excluded_non_ward_rows"] = int(excluded_mask.sum())
    work = work[~excluded_mask].copy()

    # Apply Zone filter.
    zone_arg: Optional[str] = None
    if selected_zone != "All Zones":
        zone_key_filter = _normalize_label(selected_zone)
        zone_arg = selected_zone
        work = work[work["zone_key"] == zone_key_filter].copy()

    # Apply Category filter.
    cat_arg: Optional[str] = None
    if selected_category != "All Categories" and config.COL_CATEGORY in work.columns:
        cat_key_filter = _normalize_label(selected_category)
        cat_arg = selected_category
        work = work[_normalize_series(work[config.COL_CATEGORY]) == cat_key_filter].copy()

    if work.empty:
        return _empty_metrics_df(), meta

    # 1. Recorded Complaints per (Zone, Ward).
    recorded_df = (
        work.groupby(["zone_key", "ward_key"], as_index=False)
        .agg(
            Zone=("zone_display", "first"),
            Ward=("ward_display", "first"),
            **{"Recorded Complaints": ("ward_key", "size")},
        )
    )

    # Count how many zones share each ward name inside the current filter.
    zone_counts = recorded_df.groupby("ward_key")["zone_key"].nunique().to_dict()
    recorded_df["Zones Sharing Name"] = recorded_df["ward_key"].map(lambda k: int(zone_counts.get(k, 1)))
    meta["duplicate_ward_names_count"] = int(sum(1 for cnt in zone_counts.values() if cnt > 1))

    # 2. Pending Complaints reused directly from Module 05 (src/resource_optimizer.py).
    if config.COL_CATEGORY in df.columns and config.COL_STATUS in df.columns:
        opt_result = optimize_resource_plan(
            df,
            total_crews=0,
            zone=zone_arg,
            category=cat_arg,
        )
        meta["reference_date"] = opt_result["summary"].get("reference_date")
        plan_df = opt_result["plan_df"]
        if not plan_df.empty:
            pending_df = plan_df[["Zone", "Ward", "Pending Complaints"]].copy()
            pending_df["zone_key"] = pending_df["Zone"].map(_normalize_label)
            pending_df["ward_key"] = pending_df["Ward"].map(_normalize_label)
            pending_df = pending_df[["zone_key", "ward_key", "Pending Complaints"]]
            merged = recorded_df.merge(pending_df, on=["zone_key", "ward_key"], how="left")
        else:
            merged = recorded_df.copy()
            merged["Pending Complaints"] = 0
    else:
        merged = recorded_df.copy()
        merged["Pending Complaints"] = 0

    merged["Pending Complaints"] = merged["Pending Complaints"].fillna(0).astype(int)

    # 3. Historical Pressure Score reused directly from Module 04 (src/hotspot_predictor.py).
    scores_df = compute_ward_neglect_scores(work)
    can_compare = len(scores_df) >= 2
    meta["pressure_can_compare"] = can_compare

    score_map: Dict[str, float] = {}
    if can_compare and not scores_df.empty:
        for _, row in scores_df.iterrows():
            w_key = _normalize_label(row[config.COL_WARD])
            score_map[w_key] = float(row["neglect_score"])

    pressure_values: List[Optional[float]] = []
    pressure_statuses: List[str] = []
    pressure_ambiguous: List[bool] = []
    for _, row in merged.iterrows():
        w_key = str(row["ward_key"])
        shared_zones = int(row["Zones Sharing Name"])
        if shared_zones > 1:
            # Module 04 groups by Ward Name only; never assign a merged score to one zone.
            pressure_values.append(None)
            pressure_statuses.append("Ambiguous (shared ward name)")
            pressure_ambiguous.append(True)
        elif not can_compare:
            # Module 04 returns a placeholder 50.0 when only 1 ward is scored.
            pressure_values.append(None)
            pressure_statuses.append("Unavailable (< 2 wards)")
            pressure_ambiguous.append(False)
        elif w_key in score_map:
            pressure_values.append(round(score_map[w_key], 2))
            pressure_statuses.append("Scored")
            pressure_ambiguous.append(False)
        else:
            pressure_values.append(None)
            pressure_statuses.append("Unavailable")
            pressure_ambiguous.append(False)

    merged["Historical Pressure Score"] = pressure_values
    merged["Pressure Status"] = pressure_statuses
    merged["pressure_ambiguous"] = pressure_ambiguous

    merged = merged.sort_values(
        by=["Recorded Complaints", "Zone", "Ward"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return merged, meta


def _compute_color_bands(values: pd.Series, selected_metric: str) -> Dict[str, Any]:
    """Compute clear Low / Moderate / High color thresholds for the selected metric."""
    if selected_metric == "Historical Pressure Score":
        return {
            "low_max": 40.0,
            "mod_max": 70.0,
            "inclusive_low": False,
            "separate_zero": False,
            "label_low": "Low (< 40)",
            "label_mod": "Moderate (40–69.9)",
            "label_high": "High (≥ 70)",
        }

    numeric = pd.to_numeric(values, errors="coerce").dropna()
    positive = numeric[numeric > 0]
    if positive.empty:
        return {
            "low_max": 0.0,
            "mod_max": 0.0,
            "inclusive_low": True,
            "separate_zero": True,
            "label_low": "Low (n/a)",
            "label_mod": "Moderate (n/a)",
            "label_high": "High (n/a)",
        }

    q_low = float(positive.quantile(1 / 3))
    q_high = float(positive.quantile(2 / 3))
    low_int = max(1, int(round(q_low)))
    high_int = max(low_int, int(round(q_high)))
    min_int = int(positive.min())
    max_int = int(positive.max())

    if high_int <= low_int:
        return {
            "low_max": float(low_int),
            "mod_max": float(low_int),
            "inclusive_low": True,
            "separate_zero": True,
            "label_low": f"Low ({min_int:,}–{low_int:,})",
            "label_mod": "Moderate (n/a)",
            "label_high": f"High (> {low_int:,})",
        }

    return {
        "low_max": float(low_int),
        "mod_max": float(high_int),
        "inclusive_low": True,
        "separate_zero": True,
        "label_low": f"Low ({min_int:,}–{low_int:,})",
        "label_mod": f"Moderate ({low_int + 1:,}–{high_int:,})",
        "label_high": f"High ({high_int + 1:,}–{max_int:,})",
    }


def _value_to_tier_and_color(value: Any, bands: Dict[str, Any]) -> Tuple[str, str]:
    """Map a numeric metric value to a tier label and theme color."""
    if value is None or pd.isna(value):
        return "Unavailable", UNMATCHED_FILL

    num = float(value)
    if bands.get("separate_zero") and num == 0.0:
        return "Zero (0)", ZERO_VALUE_FILL

    if bands["inclusive_low"]:
        if num > bands["mod_max"]:
            return "High", THEME["risk_critical"]
        if num > bands["low_max"]:
            return "Moderate", THEME["risk_moderate"]
        return "Low", THEME["risk_low"]

    if num >= bands["mod_max"]:
        return "High", THEME["risk_critical"]
    if num >= bands["low_max"]:
        return "Moderate", THEME["risk_moderate"]
    return "Low", THEME["risk_low"]


def _format_metric_value(value: Any, selected_metric: str) -> str:
    """Format a metric value cleanly for tooltips and summary cards."""
    if value is None or pd.isna(value):
        return "N/A"
    if selected_metric == "Historical Pressure Score":
        return f"{float(value):.1f} / 100"
    return f"{int(round(float(value))):,}"


def _match_geojson_to_metrics(
    geojson_data: Dict[str, Any],
    metrics_df: pd.DataFrame,
    selected_metric: str,
    bands: Dict[str, Any],
) -> Dict[str, Any]:
    """Match GeoJSON polygons to dataset wards using exact identifiers only.

    Rules:
    1. Prefer exact normalized (zone, ward) match when unique on both sides.
    2. Fall back to normalized ward name ONLY when strictly unique in both
       GeoJSON and dataset (never silently merge duplicate ward names).
    3. Mark duplicate, missing-ID, or invalid-geometry features explicitly.
    """
    features = geojson_data.get("features", [])
    identities = [_extract_feature_identity(f) for f in features]

    # Count occurrences across GeoJSON features to avoid overwriting duplicates.
    geo_zw_counts: Dict[Tuple[str, str], int] = {}
    geo_w_counts: Dict[str, int] = {}
    for ident in identities:
        if not ident["has_geometry"] or not ident["ward_key"]:
            continue
        w_key = ident["ward_key"]
        z_key = ident["zone_key"]
        geo_w_counts[w_key] = geo_w_counts.get(w_key, 0) + 1
        if z_key:
            pair = (z_key, w_key)
            geo_zw_counts[pair] = geo_zw_counts.get(pair, 0) + 1

    # Build exact lookups on the dataset metrics DataFrame.
    ds_zw_map: Dict[Tuple[str, str], List[int]] = {}
    ds_w_map: Dict[str, List[int]] = {}
    for idx, row in metrics_df.iterrows():
        pair = (str(row["zone_key"]), str(row["ward_key"]))
        w_key = str(row["ward_key"])
        ds_zw_map.setdefault(pair, []).append(int(idx))
        ds_w_map.setdefault(w_key, []).append(int(idx))

    annotated_features: List[Dict[str, Any]] = []
    matched_row_indices: set[int] = set()
    matched_method_by_row: Dict[int, str] = {}
    ambiguous_boundary_rows: List[Dict[str, Any]] = []
    unmatched_boundary_rows: List[Dict[str, Any]] = []
    matched_features_count = 0
    valid_geometry_count = 0

    for feature, ident in zip(features, identities):
        ward_label = ident["ward_display"] or "(Unnamed boundary)"
        zone_label = ident["zone_display"] or "Unspecified"
        ward_id = ident["ward_id"] or "—"

        if not ident["has_geometry"]:
            unmatched_boundary_rows.append(
                {
                    "Ward (GeoJSON)": ward_label,
                    "Zone (GeoJSON)": zone_label,
                    "Ward ID": ward_id,
                    "Reason": "Invalid or missing geometry",
                }
            )
            continue

        valid_geometry_count += 1
        w_key = ident["ward_key"]
        z_key = ident["zone_key"]

        matched_idx: Optional[int] = None
        match_status = ""

        if not w_key:
            match_status = "Unmatched (missing ward identifier)"
            unmatched_boundary_rows.append(
                {
                    "Ward (GeoJSON)": ward_label,
                    "Zone (GeoJSON)": zone_label,
                    "Ward ID": ward_id,
                    "Reason": "Missing ward name property",
                }
            )
        elif z_key:
            pair = (z_key, w_key)
            ds_hits = ds_zw_map.get(pair, [])
            if geo_zw_counts.get(pair, 0) > 1 or len(ds_hits) > 1:
                match_status = "Ambiguous (duplicate zone + ward)"
                ambiguous_boundary_rows.append(
                    {
                        "Ward (GeoJSON)": ward_label,
                        "Zone (GeoJSON)": zone_label,
                        "Ward ID": ward_id,
                        "Reason": "Duplicate (zone, ward) identifier",
                    }
                )
            elif len(ds_hits) == 1:
                matched_idx = ds_hits[0]
                match_status = "Matched (zone + ward)"
            else:
                match_status = "Unmatched (no matching dataset record)"
                unmatched_boundary_rows.append(
                    {
                        "Ward (GeoJSON)": ward_label,
                        "Zone (GeoJSON)": zone_label,
                        "Ward ID": ward_id,
                        "Reason": "No matching (zone, ward) in active filters",
                    }
                )
        else:
            ds_hits = ds_w_map.get(w_key, [])
            if geo_w_counts.get(w_key, 0) > 1:
                match_status = "Ambiguous (duplicate GeoJSON ward name)"
                ambiguous_boundary_rows.append(
                    {
                        "Ward (GeoJSON)": ward_label,
                        "Zone (GeoJSON)": zone_label,
                        "Ward ID": ward_id,
                        "Reason": "Multiple boundaries share this ward name",
                    }
                )
            elif len(ds_hits) > 1:
                match_status = "Ambiguous (ward name in multiple zones)"
                ambiguous_boundary_rows.append(
                    {
                        "Ward (GeoJSON)": ward_label,
                        "Zone (GeoJSON)": zone_label,
                        "Ward ID": ward_id,
                        "Reason": "Ward name exists in multiple dataset zones; zone missing in GeoJSON",
                    }
                )
            elif len(ds_hits) == 1:
                matched_idx = ds_hits[0]
                match_status = "Matched (unique ward name)"
            else:
                match_status = "Unmatched (no matching dataset record)"
                unmatched_boundary_rows.append(
                    {
                        "Ward (GeoJSON)": ward_label,
                        "Zone (GeoJSON)": zone_label,
                        "Ward ID": ward_id,
                        "Reason": "No matching ward in active filters",
                    }
                )

        # Build clean copy of feature properties so input GeoJSON is never mutated.
        tip_ward = ward_label
        tip_zone = zone_label
        tip_value = "N/A"
        fill_color = UNMATCHED_FILL
        border_color = UNMATCHED_BORDER
        fill_opacity = 0.22
        dash_array = "4, 4"

        if matched_idx is not None:
            row = metrics_df.loc[matched_idx]
            tip_ward = str(row["Ward"])
            tip_zone = str(row["Zone"])
            matched_row_indices.add(matched_idx)
            matched_method_by_row[matched_idx] = match_status
            matched_features_count += 1

            metric_val = row[selected_metric]
            if selected_metric == "Historical Pressure Score" and bool(row["pressure_ambiguous"]):
                tip_value = "N/A (shared across zones)"
                match_status = "Ambiguous (pressure score merged across zones)"
                fill_color = UNMATCHED_FILL
                border_color = UNMATCHED_BORDER
                fill_opacity = 0.26
                dash_array = "4, 4"
            elif metric_val is None or pd.isna(metric_val):
                tip_value = "N/A"
                fill_color = UNMATCHED_FILL
                border_color = UNMATCHED_BORDER
                fill_opacity = 0.26
                dash_array = "4, 4"
            elif bands.get("separate_zero") and float(metric_val) == 0.0:
                tip_value = "0"
                match_status = f"{match_status} · Zero complaints"
                fill_color = ZERO_VALUE_FILL
                border_color = ZERO_VALUE_BORDER
                fill_opacity = 0.50
                dash_array = ""
            else:
                tip_value = _format_metric_value(metric_val, selected_metric)
                _, fill_color = _value_to_tier_and_color(metric_val, bands)
                border_color = "#0B1120"
                fill_opacity = 0.68
                dash_array = ""

        orig_props = feature.get("properties") if isinstance(feature.get("properties"), dict) else {}
        new_props = dict(orig_props)
        new_props["_tip_ward"] = tip_ward
        new_props["_tip_zone"] = tip_zone
        new_props["_tip_metric"] = f"{tip_value}"
        new_props["_tip_status"] = match_status
        new_props["_fill_color"] = fill_color
        new_props["_border_color"] = border_color
        new_props["_fill_opacity"] = fill_opacity
        new_props["_dash_array"] = dash_array

        annotated_features.append(
            {
                "type": "Feature",
                "id": str(len(annotated_features)),
                "geometry": feature["geometry"],
                "properties": new_props,
            }
        )

    # Identify dataset wards that did not match any GeoJSON boundary.
    unmatched_ward_rows: List[Dict[str, Any]] = []
    for idx, row in metrics_df.iterrows():
        if int(idx) in matched_row_indices:
            continue
        reason = "No matching GeoJSON boundary"
        if int(row["Zones Sharing Name"]) > 1:
            reason = "No matching (zone, ward) boundary (shared ward name)"
        unmatched_ward_rows.append(
            {
                "Zone": row["Zone"],
                "Ward": row["Ward"],
                selected_metric: _format_metric_value(row[selected_metric], selected_metric),
                "Reason": reason,
            }
        )

    # Identify matched wards with zero value for the selected metric (distinct from unmatched).
    zero_value_count = 0
    if bands.get("separate_zero"):
        for idx in matched_row_indices:
            val = metrics_df.loc[idx, selected_metric]
            if pd.notna(val) and float(val) == 0.0:
                zero_value_count += 1

    # Compute share of complaints in the active filter covered by matched wards.
    total_recorded = int(metrics_df["Recorded Complaints"].sum()) if not metrics_df.empty else 0
    matched_recorded = (
        int(metrics_df.loc[list(matched_row_indices), "Recorded Complaints"].sum())
        if matched_row_indices
        else 0
    )

    return {
        "annotated_geojson": {
            "type": "FeatureCollection",
            "features": annotated_features,
        },
        "total_features": len(features),
        "valid_geometry_features": valid_geometry_count,
        "matched_count": len(matched_row_indices),
        "matched_features_count": matched_features_count,
        "zero_value_count": zero_value_count,
        "matched_recorded": matched_recorded,
        "total_recorded": total_recorded,
        "matched_method_by_row": matched_method_by_row,
        "ambiguous_boundaries_df": pd.DataFrame(ambiguous_boundary_rows),
        "unmatched_boundaries_df": pd.DataFrame(unmatched_boundary_rows),
        "unmatched_wards_df": pd.DataFrame(unmatched_ward_rows),
    }


def _build_folium_map(
    annotated_geojson: Dict[str, Any],
    selected_metric: str,
) -> Optional[Any]:
    """Create a dark-theme Folium choropleth map on OpenStreetMap tiles with tooltips."""
    if folium is None:
        return None

    features = annotated_geojson.get("features", [])
    if not features:
        return None

    # OpenStreetMap requires no API key and includes standard contributor attribution.
    fmap = folium.Map(
        tiles="OpenStreetMap",
        zoom_start=11,
        control_scale=True,
    )

    # Darken ONLY the raster basemap tile pane so vector polygon colors remain exact.
    dark_tile_css = folium.Element(
        "<style>"
        f".leaflet-container {{ background: {THEME['bg_main']}; }}"
        ".leaflet-tile-pane { filter: invert(100%) hue-rotate(180deg) brightness(0.88) contrast(0.92); }"
        "</style>"
    )
    fmap.get_root().header.add_child(dark_tile_css)

    tooltip = folium.GeoJsonTooltip(
        fields=["_tip_ward", "_tip_zone", "_tip_metric", "_tip_status"],
        aliases=["Ward:", "Zone:", f"{selected_metric}:", "Status:"],
        localize=False,
        sticky=False,
        labels=True,
        style=(
            f"background-color: {THEME['bg_main']}; "
            f"color: {THEME['text_primary']}; "
            f"border: 1px solid {THEME['border_hover']}; "
            "border-radius: 6px; "
            "font-size: 12px; "
            "padding: 6px 8px;"
        ),
    )

    folium.GeoJson(
        annotated_geojson,
        name=selected_metric,
        style_function=lambda feat: {
            "fillColor": feat.get("properties", {}).get("_fill_color", UNMATCHED_FILL),
            "color": feat.get("properties", {}).get("_border_color", UNMATCHED_BORDER),
            "weight": 1.1,
            "fillOpacity": feat.get("properties", {}).get("_fill_opacity", 0.22),
            "dashArray": feat.get("properties", {}).get("_dash_array", ""),
        },
        highlight_function=lambda _: {
            "color": THEME["accent"],
            "weight": 2.2,
            "fillOpacity": 0.85,
        },
        tooltip=tooltip,
    ).add_to(fmap)

    bounds = fmap.get_bounds()
    if bounds:
        fmap.fit_bounds(bounds)
    return fmap


def _render_metric_legend(bands: Dict[str, Any]) -> None:
    """Render a compact dark-theme legend matching the selected metric thresholds."""
    items = [
        (bands["label_high"], THEME["risk_critical"]),
        (bands["label_mod"], THEME["risk_moderate"]),
        (bands["label_low"], THEME["risk_low"]),
    ]
    if bands.get("separate_zero"):
        items.append(("Zero (0, matched)", ZERO_VALUE_FILL))
    items.append(("Unmatched / Ambiguous (dashed)", UNMATCHED_FILL))
    spans = "".join(
        f'<span class="ca-legend-item">'
        f'<span class="ca-sev-dot" style="background-color: {color}; margin-right: 0;"></span>'
        f"{escape(label)}</span>"
        for label, color in items
    )
    st.html(f'<div class="ca-legend">{spans}</div>')


def _reset_gis_filters() -> None:
    """Reset GIS filter controls to defaults."""
    st.session_state["gis_zone"] = "All Zones"
    st.session_state["gis_category"] = "All Categories"
    st.session_state["gis_metric"] = GIS_METRICS[0]


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the GIS Ward Map page."""
    spec = PAGE_MAP["gis_map"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty

    geojson_data, geojson_error = _load_geojson(config.WARD_GEOJSON_PATH)
    geojson_ready = geojson_data is not None and not is_demo

    if is_demo:
        tag_label = "Synthetic Demo Mode"
    elif geojson_error:
        tag_label = "Invalid GeoJSON"
    elif geojson_ready:
        tag_label = "GeoJSON Connected"
    else:
        tag_label = "Pending GeoJSON"

    # 1. Page header
    render_page_header(
        spec.title,
        "Minimal ward-level map reusing existing complaint counts, pending backlogs, and historical pressure scores.",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    # Build filter options from loaded dataset.
    zones = ["All Zones"]
    categories = ["All Categories"]
    if is_live and config.COL_ZONE in df.columns:
        raw_zones = sorted(
            {
                str(z).strip()
                for z in df[config.COL_ZONE].dropna().unique().tolist()
                if str(z).strip() and _normalize_label(z) != "bbmp ho"
            }
        )
        zones += raw_zones
    if is_live and config.COL_CATEGORY in df.columns:
        categories += sorted(
            {
                str(c).strip()
                for c in df[config.COL_CATEGORY].dropna().unique().tolist()
                if str(c).strip()
            }
        )

    # Guard stale selections when switching between real and demo datasets.
    if st.session_state.get("gis_zone") not in zones:
        st.session_state["gis_zone"] = "All Zones"
    if st.session_state.get("gis_category") not in categories:
        st.session_state["gis_category"] = "All Categories"
    if st.session_state.get("gis_metric") not in GIS_METRICS:
        st.session_state["gis_metric"] = GIS_METRICS[0]

    # 2. Filters: Zone, Category, Metric, Reset
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.0, 1.2, 1.2, 0.55], gap="medium")
        with c1:
            selected_zone = st.selectbox("Zone", zones, key="gis_zone")
        with c2:
            selected_category = st.selectbox("Category", categories, key="gis_category")
        with c3:
            selected_metric = st.selectbox("Metric", GIS_METRICS, key="gis_metric")
        with c4:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="gis_reset", on_click=_reset_gis_filters, width="stretch")

    if is_demo:
        st.info(
            "Demo Mode is active with synthetic ward labels. Real GeoJSON boundaries are never "
            "filled with synthetic demo complaints."
        )

    # 3. Reuse existing calculations
    metrics_df, meta = _build_ward_metrics(
        df,
        selected_zone=selected_zone,
        selected_category=selected_category,
    )
    bands = _compute_color_bands(
        metrics_df[selected_metric] if not metrics_df.empty else pd.Series(dtype=float),
        selected_metric,
    )

    # Warn honestly about Historical Pressure Score comparability scope.
    if selected_metric == "Historical Pressure Score" and not metrics_df.empty:
        if selected_zone == "All Zones" and meta["duplicate_ward_names_count"] > 0:
            st.warning(
                f"Historical Pressure Score is relative across the mixed citywide dataset, including "
                f"{meta['duplicate_ward_names_count']:,} duplicate ward names merged across zones in Module 04 "
                "(marked N/A on the map). Select a single Zone for clean, comparable within-zone scores."
            )
        elif not meta["pressure_can_compare"]:
            st.info(
                "At least 2 wards with complaints are required inside the selected filters to compute "
                "relative Historical Pressure Scores. All scores are shown as N/A."
            )
        else:
            valid_scores = metrics_df["Historical Pressure Score"].dropna()
            if not valid_scores.empty and float(valid_scores.max()) == float(valid_scores.min()):
                st.info(
                    "All wards in the active filter have identical complaint patterns, so relative "
                    f"Historical Pressure Scores are all {float(valid_scores.iloc[0]):.1f}."
                )

    # Match GeoJSON boundaries only when a valid file is loaded and Demo Mode is off.
    match_result: Optional[Dict[str, Any]] = None
    if geojson_ready and geojson_data is not None:
        match_result = _match_geojson_to_metrics(geojson_data, metrics_df, selected_metric, bands)

    # 4. KPI Row
    total_wards = len(metrics_df)
    if match_result is not None:
        matched_cnt = match_result["matched_count"]
        unmatched_ds_cnt = len(match_result["unmatched_wards_df"])
        unmatched_geo_cnt = len(match_result["unmatched_boundaries_df"])
        ambig_geo_cnt = len(match_result["ambiguous_boundaries_df"])
        unmatched_label = f"{unmatched_ds_cnt:,} / {unmatched_geo_cnt + ambig_geo_cnt:,}"
        unmatched_caption = "Unmatched dataset wards / unmatched or ambiguous boundaries"
        boundary_status = "Connected"
        boundary_sev = "low"
    else:
        matched_cnt = 0
        unmatched_label = f"{total_wards:,} / —"
        unmatched_caption = "Dataset wards awaiting verified GeoJSON boundaries"
        boundary_status = "Demo Mode" if is_demo else ("Invalid File" if geojson_error else "Pending")
        boundary_sev = "moderate"

    geojson_path_label = _display_geojson_path(config.WARD_GEOJSON_PATH)
    render_kpi_row(
        [
            {
                "label": "Wards in Filter",
                "value": f"{total_wards:,}",
                "caption": "Distinct (Zone, Ward) locations matching active filters",
                "badge": "Dataset",
            },
            {
                "label": "Matched Wards",
                "value": f"{matched_cnt:,}" if match_result is not None else "—",
                "caption": "Uniquely matched to a verified GeoJSON boundary",
                "badge": "Coverage",
                "severity": "low" if (match_result is not None and matched_cnt > 0) else "neutral",
            },
            {
                "label": "Unmatched / Ambiguous",
                "value": unmatched_label,
                "caption": unmatched_caption,
                "badge": "Audit",
                "severity": "moderate" if total_wards > matched_cnt else "low",
            },
            {
                "label": "Boundary Status",
                "value": boundary_status,
                "caption": geojson_path_label,
                "badge": "GeoJSON",
                "severity": boundary_sev,
            },
        ]
    )
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Map Panel + Details Sidebar
    map_col, detail_col = st.columns([7, 3], gap="medium")

    with map_col:
        with st.container(border=True):
            render_panel_header(
                f"Ward Map — {selected_metric}",
                "Hover over a ward boundary to inspect its name, zone, selected metric, and match status.",
                tag="Folium Map" if geojson_ready else tag_label,
            )

            if is_demo:
                render_gis_placeholder(
                    title="Map Disabled in Synthetic Demo Mode",
                    message=(
                        "Demo Mode uses synthetic ward labels that do not correspond to real city "
                        "boundaries. Turn off Demo Mode and provide verified GeoJSON to view the map."
                    ),
                    integration_hint=f"Expected file: {geojson_path_label}",
                    min_height_px=380,
                )
                map_insight = f"Showing {total_wards:,} synthetic demo ward rows in the table below."
                map_action = "Switch off Demo Mode in Settings to inspect real BBMP ward records."
            elif geojson_error:
                render_gis_placeholder(
                    title="GeoJSON File Could Not Be Loaded",
                    message=geojson_error,
                    integration_hint=f"Check file: {geojson_path_label}",
                    min_height_px=380,
                )
                map_insight = "Boundary file failed validation, so no map polygons were drawn."
                map_action = "Replace the file with a valid GeoJSON FeatureCollection containing ward polygons."
            elif not geojson_ready:
                render_gis_placeholder(
                    title="Ward Boundary File Not Available Yet",
                    message=(
                        "No verified GeoJSON ward boundary file exists in data/geojson/. "
                        "CivicAudit AI never invents coordinates, centroids, or approximate ward borders."
                    ),
                    integration_hint=f"Expected file: {geojson_path_label}",
                    min_height_px=380,
                )
                map_insight = (
                    f"{total_wards:,} (Zone, Ward) locations match your active filters "
                    f"({meta['duplicate_ward_names_count']:,} ward names appear in more than one zone)."
                )
                map_action = (
                    "Add a verified BBMP ward GeoJSON file with ward and zone properties to render the map."
                )
            elif metrics_df.empty:
                render_empty_state(
                    "No wards match the selected filters",
                    "The active Zone and Category filters returned zero complaint records.",
                    integration_hint="Click Reset or broaden the filters above.",
                    min_height_px=380,
                )
                map_insight = "No dataset records match the current Zone and Category filters."
                map_action = "Click Reset or choose a broader Zone / Category filter."
            elif folium is None or st_folium is None:
                render_empty_state(
                    "Folium dependencies not installed",
                    "Install `folium` and `streamlit-folium` to render interactive ward boundaries.",
                    integration_hint="pip install folium streamlit-folium",
                    min_height_px=380,
                )
                map_insight = "Verified GeoJSON is loaded, but Folium packages are missing."
                map_action = "Install folium and streamlit-folium from requirements.txt."
            elif match_result is not None:
                fmap = _build_folium_map(match_result["annotated_geojson"], selected_metric)
                if fmap is not None:
                    st_folium(fmap, width="stretch", height=440, returned_objects=[])
                    rec_total = match_result["total_recorded"]
                    rec_pct = (match_result["matched_recorded"] / rec_total * 100.0) if rec_total > 0 else 0.0
                    zero_note = (
                        f" {match_result['zero_value_count']:,} matched wards have 0 {selected_metric.lower()} (solid blue-slate)."
                        if bands.get("separate_zero")
                        else ""
                    )
                    map_insight = (
                        f"Matched {match_result['matched_count']:,} of {total_wards:,} filtered dataset wards "
                        f"({rec_pct:.1f}% of complaints in filter) across {match_result['valid_geometry_features']:,} "
                        f"valid 2025 GBA boundaries.{zero_note}"
                    )
                    map_action = (
                        "Dashed grey polygons are unmatched or ambiguous (not zero complaints). "
                        "Inspect the Mapping Coverage expander below for historical pre-2025 wards."
                    )
                else:
                    render_empty_state(
                        "No valid boundary polygons to display",
                        "The GeoJSON file contained no features with valid polygon coordinates.",
                        min_height_px=380,
                    )
                    map_insight = "No valid geometries were found in the GeoJSON file."
                    map_action = "Verify that the GeoJSON file includes valid Polygon or MultiPolygon coordinates."
            else:
                map_insight = "Map could not be initialized."
                map_action = "Check the GeoJSON file and active filters."

            _render_metric_legend(bands)
            render_chart_explanation(
                map_insight,
                "Color-coded ward boundaries help officers quickly compare recorded complaints, pending backlog, or historical pressure across zones.",
                map_action,
            )
            render_how_calculated(
                [
                    "`Recorded Complaints` counts exact `(Zone Name, Ward Name)` records in the active filters.",
                    "`Pending Complaints` reuses `optimize_resource_plan()` from `src/resource_optimizer.py`.",
                    "`Historical Pressure Score` reuses `compute_ward_neglect_scores()` from `src/hotspot_predictor.py`.",
                    "Boundary matching uses exact normalized `(zone, ward)` first, then strictly unique ward names only.",
                ],
                limitations=[
                    "No street-level GPS coordinates exist in `cleaned_data.csv`; colors represent ward-level totals only.",
                    "Ambiguous ward names shared across zones are never silently merged. Select a single Zone to view separate Historical Pressure Scores.",
                    "If only 1 ward is in the filtered scope, Historical Pressure Score is shown as N/A because Module 04 requires at least 2 wards to compare.",
                ],
            )

    with detail_col:
        with st.container(border=True):
            render_panel_header(
                "Summary",
                "Active selection and top ranked ward.",
                tag=selected_zone,
            )
            if metrics_df.empty:
                render_empty_state(
                    "No matching wards",
                    "Adjust Zone or Category filters to view ward metrics.",
                    min_height_px=240,
                )
            else:
                valid_metric_df = metrics_df.dropna(subset=[selected_metric])
                st.markdown(f"**Metric:** `{selected_metric}`")
                st.markdown(f"**Category:** `{selected_category}`")
                if meta["reference_date"]:
                    st.markdown(f"**Pending Reference Date:** `{meta['reference_date']}`")
                if selected_metric == "Historical Pressure Score" and meta["duplicate_ward_names_count"] > 0:
                    st.caption(
                        f"{meta['duplicate_ward_names_count']:,} ward names appear in multiple zones "
                        "and are marked N/A to avoid merged cross-zone pressure scores. Pick a single Zone to score them."
                    )
                if not valid_metric_df.empty:
                    top_row = valid_metric_df.sort_values(by=selected_metric, ascending=False).iloc[0]
                    top_val = _format_metric_value(top_row[selected_metric], selected_metric)
                    top_tier, _ = _value_to_tier_and_color(top_row[selected_metric], bands)
                    st.divider()
                    st.markdown(f"**Highest Ward:** {top_row['Ward']}")
                    st.markdown(f"**Zone:** {top_row['Zone']}")
                    st.markdown(f"**Value:** `{top_val}`")
                    st.markdown(f"**Band:** `{top_tier}`")
                else:
                    st.caption("No scored values available for the selected metric and filters.")

                if meta["excluded_non_ward_rows"] > 0 or meta["unknown_zone_rows"] > 0:
                    st.divider()
                    st.caption(
                        f"Excluded HQ/non-ward rows: {meta['excluded_non_ward_rows']:,} · "
                        f"Unknown zone rows: {meta['unknown_zone_rows']:,}"
                    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 6. Mapping Coverage & Unmatched Wards
    with st.expander("Mapping Coverage & Unmatched Wards", expanded=match_result is not None):
        if match_result is not None:
            rec_total = match_result["total_recorded"]
            rec_pct = (match_result["matched_recorded"] / rec_total * 100.0) if rec_total > 0 else 0.0
            st.markdown(
                f"- **Boundary source:** {BOUNDARY_SOURCE_NAME} ({BOUNDARY_SOURCE_CREDIT})\n"
                f"- **Matched dataset wards:** `{match_result['matched_count']:,}` / `{total_wards:,}`\n"
                f"- **Matched complaints in filter:** `{match_result['matched_recorded']:,}` / `{rec_total:,}` (`{rec_pct:.1f}%`)\n"
                f"- **Matched wards with zero ({selected_metric}):** `{match_result['zero_value_count']:,}`\n"
                f"- **Unmatched dataset wards:** `{len(match_result['unmatched_wards_df']):,}`\n"
                f"- **Matched GeoJSON boundaries:** `{match_result['matched_features_count']:,}` / `{match_result['total_features']:,}`\n"
                f"- **Unmatched / invalid GeoJSON boundaries:** `{len(match_result['unmatched_boundaries_df']):,}`\n"
                f"- **Ambiguous GeoJSON boundaries (not merged):** `{len(match_result['ambiguous_boundaries_df']):,}`"
            )
            st.caption(
                "Boundary-year limitation: These polygons reflect the November 2025 GBA 369-ward delimitation. "
                "Historical pre-2025 BBMP zone/ward labels in cleaned_data.csv (2020–2026) do not map 1-to-1 "
                "to 2025 boundaries and are intentionally left unmatched rather than forced onto approximate polygons."
            )
            tab1, tab2, tab3 = st.tabs(
                [
                    f"Unmatched Dataset Wards ({len(match_result['unmatched_wards_df']):,})",
                    f"Unmatched Boundaries ({len(match_result['unmatched_boundaries_df']):,})",
                    f"Ambiguous Boundaries ({len(match_result['ambiguous_boundaries_df']):,})",
                ]
            )
            with tab1:
                render_data_table(
                    match_result["unmatched_wards_df"],
                    empty_title="All dataset wards matched",
                    empty_message="Every filtered dataset ward matched a verified GeoJSON boundary.",
                )
            with tab2:
                render_data_table(
                    match_result["unmatched_boundaries_df"],
                    empty_title="No unmatched boundaries",
                    empty_message="Every GeoJSON boundary matched a filtered dataset ward.",
                )
            with tab3:
                render_data_table(
                    match_result["ambiguous_boundaries_df"],
                    empty_title="No ambiguous boundaries",
                    empty_message="No duplicate or conflicting ward identifiers were detected.",
                )
        else:
            st.markdown(
                f"- **GeoJSON file path:** `{geojson_path_label}`\n"
                f"- **Status:** `{boundary_status}`\n"
                f"- **Dataset wards in filter:** `{total_wards:,}`\n"
                f"- **Ward names shared across multiple zones:** `{meta['duplicate_ward_names_count']:,}`\n"
                f"- **Matched wards:** `0` (verified boundary file required)"
            )
            if geojson_error:
                st.warning(geojson_error)

    # 7. Supporting Ward Metrics Table
    display_df = _build_display_table(metrics_df, selected_metric, bands, match_result)
    with st.expander(f"Ward Metrics Table ({len(display_df):,} wards)", expanded=True):
        render_data_table(
            display_df,
            empty_title="No wards match filters",
            empty_message="Reset or widen Zone and Category filters to view ward metrics.",
        )

    # 8. Methodology & Limitations
    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Uses existing Folium and `streamlit-folium` components on an OpenStreetMap basemap (`© OpenStreetMap contributors`) darkened via CSS tile filter.",
            f"Boundaries: {BOUNDARY_SOURCE_NAME} — {BOUNDARY_SOURCE_CREDIT} ({BOUNDARY_SOURCE_URL}).",
            "Reuses `src/resource_optimizer.py` for Pending Complaints and `src/hotspot_predictor.py` for Historical Pressure Score.",
            "Exact matching uses normalized `(zone, ward)` first, then strictly unique ward names only.",
        ],
        limitations=[
            "Boundary-year mismatch: `cleaned_data.csv` (2020–2026) mixes pre-2025 BBMP zones/wards with 2025–2026 GBA zones/wards; only exact matches are colored.",
            "No street-level GPS coordinates exist in `cleaned_data.csv`; colors represent ward-level aggregates only.",
            "No synthetic coordinates, centroids, or approximated borders are generated.",
            "Historical Pressure Scores are relative to the active Zone & Category filter only and should not be compared across different zones or history lengths.",
            "Multiple ward names appear in more than one zone in `cleaned_data.csv`; ambiguous names are reported rather than silently merged.",
        ],
    )


def _build_display_table(
    metrics_df: pd.DataFrame,
    selected_metric: str,
    bands: Dict[str, Any],
    match_result: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """Format the supporting ward metrics table for display."""
    if metrics_df.empty:
        return pd.DataFrame()

    out = metrics_df[
        [
            "Zone",
            "Ward",
            "Recorded Complaints",
            "Pending Complaints",
            "Historical Pressure Score",
            "Zones Sharing Name",
        ]
    ].copy()

    tiers = [
        _value_to_tier_and_color(val, bands)[0]
        for val in metrics_df[selected_metric]
    ]
    out["Color Band"] = tiers

    if match_result is not None:
        method_map = match_result["matched_method_by_row"]
        out["Match Status"] = [
            method_map.get(int(idx), "Unmatched")
            for idx in metrics_df.index
        ]
    else:
        out["Match Status"] = "Pending GeoJSON"

    return out.sort_values(
        by=[selected_metric, "Zone", "Ward"],
        ascending=[False, True, True],
        na_position="last",
    ).reset_index(drop=True)
