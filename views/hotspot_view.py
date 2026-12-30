"""Module 04: Hotspot Forecast & Historical Complaint Pressure view.

Primary view: All-category next-week complaint forecast simulation powered by the
exported Ridge(alpha=10) pipeline in `models/`. Never retrains or executes notebooks.
Preserved secondary analysis: Relative historical complaint pressure scores from
`compute_ward_neglect_scores()` in `src/hotspot_predictor.py`.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover
    go = None  # type: ignore[assignment]

import config
from components.cards import (
    render_findings_list,
    render_kpi_row,
    render_minimal_kpi_row,
    render_panel_header,
    render_recommended_action,
)
from components.charts import (
    build_bar_chart,
    build_horizontal_bar_chart,
    render_chart_or_empty,
)
from components.explain import render_chart_explanation, render_how_calculated, safe_pct
from components.layout import (
    format_date_label,
    format_date_range,
    get_investigation_context,
    get_view_mode,
    is_investigation_active,
    render_investigation_transition,
    render_page_header,
    render_story_header,
)
from components.placeholders import (
    render_data_table,
    render_methodology_section,
    render_simple_empty_state,
)
from config import PAGE_MAP, THEME
from src.hotspot_predictor import (
    build_limitation_flags,
    classify_hotspot_row,
    compute_safe_pct_growth,
    compute_ward_neglect_scores,
    load_hotspot_forecast_artifacts,
    prepare_next_week_features,
)


def _reset_forecast_filters() -> None:
    """Reset ML forecast Zone+Ward selectors to defaults."""
    st.session_state["hs_fc_zone"] = "All Zones"
    st.session_state["hs_fc_ward"] = "All Wards"


def _file_mtime_ns(path: Path) -> int:
    """Return file mtime_ns for cache invalidation, or 0 if missing."""
    try:
        return int(path.stat().st_mtime_ns) if path.exists() else 0
    except OSError:
        return 0


def _dataset_cache_signature(df: pd.DataFrame) -> Tuple[Any, ...]:
    """Build a lightweight cache key that invalidates when data contents or file change."""
    n_rows = int(len(df))
    min_dt = ""
    max_dt = ""
    n_zones = 0
    n_wards = 0
    n_zone_ward_pairs = 0
    file_sig: Tuple[int, int] = (0, 0)

    if n_rows > 0:
        if config.COL_CREATED_AT in df.columns:
            valid = pd.to_datetime(df[config.COL_CREATED_AT], errors="coerce").dropna()
            if not valid.empty:
                min_dt = str(valid.min())
                max_dt = str(valid.max())
        if config.COL_ZONE in df.columns:
            n_zones = int(df[config.COL_ZONE].nunique(dropna=True))
        if config.COL_WARD in df.columns:
            n_wards = int(df[config.COL_WARD].nunique(dropna=True))
        if config.COL_ZONE in df.columns and config.COL_WARD in df.columns:
            # Lightweight content hash of first/last sample + counts avoids hashing 1.3M rows fully.
            sample_idx = [0, n_rows // 2, n_rows - 1]
            sample_vals = tuple(
                (str(df.iloc[i][config.COL_ZONE]), str(df.iloc[i][config.COL_WARD]))
                for i in sample_idx
            )
            n_zone_ward_pairs = hash(sample_vals)

    try:
        if config.PROCESSED_GRIEVANCES_PATH.exists():
            stat = config.PROCESSED_GRIEVANCES_PATH.stat()
            file_sig = (int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        file_sig = (0, 0)

    return (n_rows, min_dt, max_dt, n_zones, n_wards, n_zone_ward_pairs, file_sig)


@st.cache_resource(show_spinner=False)
def _cached_load_forecast_artifacts(
    model_path_str: str,
    model_mtime_ns: int,
    meta_path_str: str,
    meta_mtime_ns: int,
) -> Tuple[Any, Dict[str, Any]]:
    """Load saved joblib pipeline and metadata once per artifact version."""
    _ = (model_mtime_ns, meta_mtime_ns)
    return load_hotspot_forecast_artifacts(Path(model_path_str), Path(meta_path_str))


@st.cache_data(show_spinner="Running cached next-week hotspot forecast simulation...")
def _cached_run_hotspot_forecast(
    data_sig: Tuple[Any, ...],
    _df: pd.DataFrame,
    model_path_str: str,
    model_mtime_ns: int,
    meta_path_str: str,
    meta_mtime_ns: int,
) -> Dict[str, Any]:
    """Run prior-only forecast simulation using the resource-cached Ridge pipeline."""
    _ = data_sig
    pipeline, metadata = _cached_load_forecast_artifacts(
        model_path_str, model_mtime_ns, meta_path_str, meta_mtime_ns
    )
    feature_cols: List[str] = list(metadata["feature_columns"])
    thresholds: Dict[str, float] = dict(metadata["classification_thresholds"])
    low_vol_thresh = float(thresholds["low_volume_threshold"])

    features_df, status_df, info = prepare_next_week_features(_df, metadata)
    if status_df.empty:
        return {
            "error": None,
            "predictions_df": pd.DataFrame(),
            "summary": {**info, "category_counts": {}, "raw_negative_clipped": 0, "all_category_only": True},
            "metadata": metadata,
        }

    neg_clipped = 0
    if not features_df.empty:
        X_fc = features_df[feature_cols].copy()
        raw_preds = np.asarray(pipeline.predict(X_fc), dtype=float)
        neg_clipped = int((raw_preds < 0.0).sum())
        clipped_preds = np.clip(raw_preds, 0.0, None)

        pred_df = features_df[["location_id", "rolling_mean_4"]].copy()
        pred_df["predicted_complaints"] = np.round(clipped_preds, 2)
        pred_df["abs_change"] = np.round(pred_df["predicted_complaints"] - pred_df["rolling_mean_4"], 2)

        pct_vals: List[Optional[float]] = []
        zero_flags: List[bool] = []
        for _, r in pred_df.iterrows():
            pv, zf = compute_safe_pct_growth(float(r["predicted_complaints"]), float(r["rolling_mean_4"]))
            pct_vals.append(pv)
            zero_flags.append(zf)
        pred_df["pct_growth"] = pct_vals
        pred_df["from_zero_baseline"] = zero_flags

        out_df = status_df.merge(
            pred_df[["location_id", "predicted_complaints", "abs_change", "pct_growth", "from_zero_baseline"]],
            on="location_id",
            how="left",
        )
    else:
        out_df = status_df.copy()
        out_df["predicted_complaints"] = np.nan
        out_df["abs_change"] = np.nan
        out_df["pct_growth"] = np.nan
        out_df["from_zero_baseline"] = False

    out_df["from_zero_baseline"] = out_df["from_zero_baseline"].fillna(False).astype(bool)
    out_df["category"] = [classify_hotspot_row(r.to_dict(), thresholds) for _, r in out_df.iterrows()]
    out_df["is_low_volume"] = out_df["eligible"] & (out_df["rolling_mean_4"] < low_vol_thresh)
    out_df["is_short_history"] = out_df["total_history_weeks"] < 26
    out_df["limitation_flags"] = [build_limitation_flags(r.to_dict(), low_vol_thresh) for _, r in out_df.iterrows()]

    ordered_cols = [
        config.COL_ZONE,
        config.COL_WARD,
        "location_id",
        "forecast_week",
        "eligible",
        "prior_8wk_available",
        "total_history_weeks",
        "rolling_mean_4",
        "rolling_mean_8",
        "lag_1",
        "predicted_complaints",
        "abs_change",
        "pct_growth",
        "from_zero_baseline",
        "category",
        "is_low_volume",
        "is_new_zone",
        "is_new_location",
        "is_short_history",
        "limitation_flags",
    ]
    out_df = out_df[ordered_cols].sort_values(
        by=["eligible", "predicted_complaints", config.COL_ZONE, config.COL_WARD],
        ascending=[False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)

    summary = {
        **info,
        "model_name": metadata["model_name"],
        "all_category_only": True,
        "raw_negative_clipped": neg_clipped,
        "category_counts": out_df["category"].value_counts().to_dict(),
        "total_predicted_complaints": round(float(out_df["predicted_complaints"].sum()), 2),
        "total_prior_4wk_avg": round(float(out_df.loc[out_df["eligible"], "rolling_mean_4"].sum()), 2),
    }
    return {"error": None, "predictions_df": out_df, "summary": summary, "metadata": metadata}


def _get_hotspot_forecast_result(df: pd.DataFrame) -> Dict[str, Any]:
    """Safely load cached forecast artifacts and run cached all-category forecast."""
    m_path = config.HOTSPOT_MODEL_PATH
    meta_path = config.HOTSPOT_METADATA_PATH
    m_mtime = _file_mtime_ns(m_path)
    meta_mtime = _file_mtime_ns(meta_path)

    if m_mtime == 0 or meta_mtime == 0:
        missing = []
        if m_mtime == 0:
            missing.append(str(m_path.name))
        if meta_mtime == 0:
            missing.append(str(meta_path.name))
        return {
            "error": (
                f"Forecast artifact(s) missing in models/: {', '.join(missing)}. "
                "Historical complaint pressure analysis remains available."
            ),
            "predictions_df": pd.DataFrame(),
            "summary": {},
            "metadata": {},
        }

    try:
        return _cached_run_hotspot_forecast(
            data_sig=_dataset_cache_signature(df),
            _df=df,
            model_path_str=str(m_path),
            model_mtime_ns=m_mtime,
            meta_path_str=str(meta_path),
            meta_mtime_ns=meta_mtime,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        return {
            "error": f"Could not run hotspot forecast simulation: {exc}",
            "predictions_df": pd.DataFrame(),
            "summary": {},
            "metadata": {},
        }


def _format_growth_value(pct_val: Any, from_zero: bool) -> str:
    """Format percentage growth cleanly, handling zero baselines honestly."""
    if from_zero:
        return "From 0 base"
    if pct_val is None or pd.isna(pct_val):
        return "—"
    return f"{float(pct_val):+.1f}%"


def _format_forecast_table(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Format forecast rows into a clean beginner-friendly display table."""
    if sub_df is None or sub_df.empty:
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "Zone": sub_df[config.COL_ZONE].astype(str),
            "Ward": sub_df[config.COL_WARD].astype(str),
            "Prev 4-Wk Avg": sub_df["rolling_mean_4"].round(2),
            "Predicted": sub_df["predicted_complaints"].round(2),
            "Abs Change": sub_df["abs_change"].round(2),
            "Growth": [
                _format_growth_value(r["pct_growth"], bool(r["from_zero_baseline"]))
                for _, r in sub_df.iterrows()
            ],
            "Category": sub_df["category"].astype(str),
            "Flags": sub_df["limitation_flags"].astype(str),
        }
    )
    return out.reset_index(drop=True)


def _render_model_performance_expander(metadata: Dict[str, Any]) -> None:
    """Render collapsed saved held-out test metrics and baseline comparison table."""
    with st.expander("Model performance & test metrics", expanded=False):
        if not metadata or "test_metrics" not in metadata:
            render_simple_empty_state("Saved model metadata is unavailable.")
            return

        tm = metadata["test_metrics"]
        th = metadata.get("classification_thresholds", {})
        st.markdown(
            f"- **Model:** `{metadata.get('model_name', 'Ridge (alpha=10)')}` "
            "(all-category weekly complaint forecast; never retrained on request)\n"
            f"- **Training window:** `{metadata.get('training_start_week', '—')}` to `{metadata.get('training_cutoff', '—')}` "
            f"(`{int(metadata.get('training_rows', 0)):,}` eligible rows)\n"
            f"- **Held-out test window:** `{tm.get('test_window', '—')}` "
            f"(`{tm.get('test_weeks', '—')}` weeks, `{int(tm.get('test_rows', 0)):,}` rows)"
        )

        bl = tm.get("baselines", {})
        perf_rows = [
            {
                "Method": f"{metadata.get('model_name', 'Ridge (alpha=10)')} (Selected)",
                "Test MAE": tm.get("test_mae"),
                "Test RMSE": tm.get("test_rmse"),
                "Test R²": tm.get("test_r2"),
                "Top-10 Overlap (%)": tm.get("test_top10_overlap_pct"),
            },
            {
                "Method": "Baseline: Prev Week (lag_1)",
                "Test MAE": bl.get("prev_week_lag_1", {}).get("mae"),
                "Test RMSE": bl.get("prev_week_lag_1", {}).get("rmse"),
                "Test R²": bl.get("prev_week_lag_1", {}).get("r2"),
                "Top-10 Overlap (%)": bl.get("prev_week_lag_1", {}).get("top10_overlap_pct"),
            },
            {
                "Method": "Baseline: 4-Wk Avg (rolling_mean_4)",
                "Test MAE": bl.get("rolling_mean_4", {}).get("mae"),
                "Test RMSE": bl.get("rolling_mean_4", {}).get("rmse"),
                "Test R²": bl.get("rolling_mean_4", {}).get("r2"),
                "Top-10 Overlap (%)": bl.get("rolling_mean_4", {}).get("top10_overlap_pct"),
            },
            {
                "Method": "Baseline: 8-Wk Avg (rolling_mean_8)",
                "Test MAE": bl.get("rolling_mean_8", {}).get("mae"),
                "Test RMSE": bl.get("rolling_mean_8", {}).get("rmse"),
                "Test R²": bl.get("rolling_mean_8", {}).get("r2"),
                "Top-10 Overlap (%)": bl.get("rolling_mean_8", {}).get("top10_overlap_pct"),
            },
        ]
        render_data_table(pd.DataFrame(perf_rows), empty_title="No saved metrics")

        if th:
            st.caption(
                f"Thresholds (from pre-test historical distributions): "
                f"Emerging Hotspot requires ≥ +{int(th.get('abs_increase_threshold', 6))} complaints/wk "
                f"AND ≥ +{int(th.get('pct_growth_threshold', 50))}% growth; "
                f"Persistent High Demand ≥ {int(th.get('high_demand_threshold', 36))}/wk; "
                f"Small-volume Increase applies only when prev 4-wk avg < {int(th.get('low_volume_threshold', 5))}/wk."
            )
        st.caption(
            "Limitations: Outputs are historical next-week forecast simulations (not live predictions or "
            "calibrated risk probabilities). Brand-new wards and quiet weeks (≤ 9 complaints) can show "
            "slight over-prediction compared to 4-week averages."
        )


def _render_selected_forecast_card(
    pred_df: pd.DataFrame,
    selected_zone: str,
    selected_ward: str,
    source_label: str,
) -> Optional[Dict[str, Any]]:
    """Display forecast details for a specific exact Zone+Ward selection or investigation."""
    if pred_df.empty or selected_zone == "All Zones" or selected_ward == "All Wards":
        return None

    loc_key = f"{selected_zone.strip().lower()} | {selected_ward.strip().lower()}"
    match = pred_df[pred_df["location_id"] == loc_key]
    st.html(f'<div class="ca-section-label">SELECTED LOCATION FORECAST · {source_label.upper()}</div>')
    with st.container(border=True):
        if match.empty:
            render_simple_empty_state(
                f"No forecast record found for '{selected_ward}' in '{selected_zone}' zone. "
                "The ward may have no complete pre-cutoff history or may be excluded (e.g., unknown / non-ward)."
            )
            return None

        row = match.iloc[0]
        if not bool(row["eligible"]):
            st.markdown(f"**{row[config.COL_WARD].title()}** (`{row[config.COL_ZONE]}` zone) — **Insufficient History**")
            st.caption(
                f"Only **{int(row['prior_8wk_available'])}/8** contiguous prior weeks are available before "
                f"`{row['forecast_week']}`, so no ML prediction is generated. Flags: {row['limitation_flags']}."
            )
            return row.to_dict()

        growth_txt = _format_growth_value(row["pct_growth"], bool(row["from_zero_baseline"]))
        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.metric("Prev 4-Wk Avg", f"{float(row['rolling_mean_4']):.2f}")
        c2.metric("Predicted Next Wk", f"{float(row['predicted_complaints']):.2f}")
        c3.metric("Abs Change / Growth", f"{float(row['abs_change']):+.2f} ({growth_txt})")
        c4.metric("Category", str(row["category"]))
        st.caption(
            f"**{row[config.COL_WARD].title()}** (`{row[config.COL_ZONE]}` zone) · "
            f"Simulated week: `{row['forecast_week']}` · Flags: {row['limitation_flags']}."
        )
        return row.to_dict()


def _build_forecast_recommended_action(
    selected_row: Optional[Dict[str, Any]],
    summary: Dict[str, Any],
    is_demo: bool,
    has_error: bool,
) -> Dict[str, str]:
    """Return a concise, honest recommended action without implying automatic deployment."""
    if is_demo:
        return {
            "label": "DEMO MODE NOTE",
            "action": "Turn off Demo Mode in Settings to inspect real historical next-week forecast simulations.",
            "evidence": "Synthetic demo records are never passed into the trained Ridge model.",
            "severity": "neutral",
        }
    if has_error:
        return {
            "label": "MODEL UNAVAILABLE",
            "action": "Use the historical complaint pressure section below until saved model artifacts are restored.",
            "evidence": "No automatic retraining or fallback predictions are generated.",
            "severity": "caution",
        }

    if selected_row is not None:
        cat = str(selected_row.get("category", ""))
        w_label = f"{str(selected_row[config.COL_WARD]).title()} ({selected_row[config.COL_ZONE]})"
        if cat == "Emerging Hotspot":
            return {
                "label": "RECOMMENDED REVIEW",
                "action": f"Prioritize {w_label} for manual verification before considering any field action in Act.",
                "evidence": (
                    f"Predicted {float(selected_row['predicted_complaints']):.1f} vs "
                    f"prev 4-wk avg {float(selected_row['rolling_mean_4']):.1f} "
                    f"({float(selected_row['abs_change']):+.1f}). Simulation only — verify recent records first."
                ),
                "severity": "caution",
            }
        if cat == "Insufficient History":
            return {
                "label": "LIMITED HISTORY",
                "action": f"Review historical complaint records for {w_label} manually in Act or the pressure section.",
                "evidence": f"Only {int(selected_row.get('prior_8wk_available', 0))}/8 prior weeks available.",
                "severity": "neutral",
            }
        return {
            "label": "RECOMMENDED REVIEW",
            "action": f"Monitor {w_label} alongside competing wards in Act using live backlog and pending age.",
            "evidence": (
                f"Category: {cat} · Predicted {float(selected_row['predicted_complaints']):.1f} vs "
                f"prev 4-wk avg {float(selected_row['rolling_mean_4']):.1f}. Not an automatic deployment trigger."
            ),
            "severity": "info",
        }

    em_cnt = int(summary.get("category_counts", {}).get("Emerging Hotspot", 0))
    hd_cnt = int(summary.get("category_counts", {}).get("Persistent High Demand", 0))
    if em_cnt > 0:
        return {
            "label": "RECOMMENDED REVIEW",
            "action": (
                f"Review the {em_cnt:,} Emerging Hotspot and {hd_cnt:,} Persistent High-Demand ward(s), "
                "then compare them against unresolved backlog in Act before planning visits."
            ),
            "evidence": "Historical simulation only — confirm field needs with pending complaint age and staff review.",
            "severity": "caution",
        }
    return {
        "label": "RECOMMENDED REVIEW",
        "action": (
            f"Review the {hd_cnt:,} Persistent High-Demand ward(s) alongside current pending backlog in Act."
        ),
        "evidence": "No eligible wards met both Emerging Hotspot criteria for this simulated week.",
        "severity": "info",
    }


def _render_forecast_workspace(
    df: Optional[pd.DataFrame],
    is_demo: bool,
    executive_mode: bool = True,
) -> Dict[str, Any]:
    """Render the primary all-category ML next-week forecast workspace."""
    is_live = df is not None and not df.empty

    if not is_live:
        if executive_mode:
            render_story_header(
                "04 / 05 · PREDICT",
                "Which wards may see higher complaint demand next week?",
                "Load cleaned_data.csv or enable Demo Mode in Settings to view hotspot analysis.",
            )
        st.caption("Historical next-week forecast simulation only — not live predictions or calibrated risk probabilities.")
        render_simple_empty_state("No grievance dataset is loaded.")
        return {"has_forecast": False, "error": None, "metadata": {}, "summary": {}}

    # Run cached forecast only on real data (Demo Mode uses tiny synthetic sample).
    fc_res = (
        {"error": None, "predictions_df": pd.DataFrame(), "summary": {}, "metadata": {}}
        if is_demo
        else _get_hotspot_forecast_result(df)
    )
    fc_error = fc_res.get("error")
    pred_df: pd.DataFrame = fc_res.get("predictions_df", pd.DataFrame())
    summary: Dict[str, Any] = fc_res.get("summary", {})
    metadata: Dict[str, Any] = fc_res.get("metadata", {})
    has_forecast = (not is_demo) and (fc_error is None) and (not pred_df.empty)

    # Build exact Zone + Ward filter options from forecast table (or dataset fallback).
    if has_forecast:
        fc_zones = ["All Zones"] + sorted(pred_df[config.COL_ZONE].dropna().astype(str).unique().tolist())
    elif config.COL_ZONE in df.columns:
        fc_zones = ["All Zones"] + sorted(df[config.COL_ZONE].dropna().astype(str).unique().tolist())
    else:
        fc_zones = ["All Zones"]

    if st.session_state.get("hs_fc_zone") not in fc_zones:
        st.session_state["hs_fc_zone"] = "All Zones"
    chosen_zone_preview = st.session_state.get("hs_fc_zone", "All Zones")

    if has_forecast:
        ward_source = pred_df if chosen_zone_preview == "All Zones" else pred_df[pred_df[config.COL_ZONE] == chosen_zone_preview]
        fc_wards = ["All Wards"] + sorted(ward_source[config.COL_WARD].dropna().astype(str).unique().tolist())
    elif config.COL_WARD in df.columns:
        fc_wards = ["All Wards"] + sorted(df[config.COL_WARD].dropna().astype(str).unique().tolist())
    else:
        fc_wards = ["All Wards"]

    if st.session_state.get("hs_fc_ward") not in fc_wards:
        st.session_state["hs_fc_ward"] = "All Wards"

    # Header + compact filter controls
    if executive_mode:
        if is_demo:
            headline = "ML forecast simulation is disabled in Demo Mode."
        elif fc_error:
            headline = "Saved forecast model artifacts are unavailable."
        else:
            em_cnt = int(summary.get("category_counts", {}).get("Emerging Hotspot", 0))
            hd_cnt = int(summary.get("category_counts", {}).get("Persistent High Demand", 0))
            headline = (
                f"{em_cnt:,} emerging hotspot(s) and {hd_cnt:,} persistent high-demand ward(s) "
                f"simulated for week {summary.get('forecast_week', '—')}."
            )
        render_story_header(
            "04 / 05 · PREDICT",
            "Which wards may see higher complaint demand next week?",
            headline,
        )

    meta_left, meta_right = st.columns([5.0, 1.3], gap="small", vertical_alignment="center")
    with meta_right:
        with st.popover("Forecast Filters", help="Filter ML forecast by exact Zone and Ward (All Categories only)", width="stretch"):
            sel_zone = st.selectbox("Zone (Forecast)", fc_zones, key="hs_fc_zone")
            if has_forecast:
                ward_opts = ["All Wards"] + sorted(
                    (pred_df if sel_zone == "All Zones" else pred_df[pred_df[config.COL_ZONE] == sel_zone])[config.COL_WARD]
                    .dropna().astype(str).unique().tolist()
                )
                if st.session_state.get("hs_fc_ward") not in ward_opts:
                    st.session_state["hs_fc_ward"] = "All Wards"
            else:
                ward_opts = fc_wards
            sel_ward = st.selectbox("Ward (Forecast)", ward_opts, key="hs_fc_ward")
            st.caption("ML forecasts always use **All Categories** combined.")
            st.button("Reset Forecast", key="hs_fc_reset", on_click=_reset_forecast_filters, width="stretch")

    with meta_left:
        if has_forecast:
            st.html(
                f'<div class="ca-find-period">'
                f'Simulated week: {summary.get("forecast_week", "—")} · '
                f'Prior history: {summary.get("prior_window_start", "—")} to {summary.get("prior_window_end", "—")} · '
                f'All Categories Only · {summary.get("model_name", "Ridge (alpha=10)")}</div>'
            )
        else:
            st.html('<div class="ca-find-period">All-Category ML Forecast · Historical Simulation</div>')

    st.caption(
        "Historical next-week forecast simulation only — not live predictions or calibrated risk probabilities. "
        "Category filters inside historical pressure analysis do not apply to ML forecasts."
    )

    # Graceful Demo Mode / missing artifact states
    if is_demo:
        st.info(
            "Demo Mode contains 60 synthetic rows across 4 demo wards. "
            "ML forecast simulation is disabled in Demo Mode so synthetic data is never passed to the trained Ridge model."
        )
        render_minimal_kpi_row(
            [
                {"label": "Eligible Locations", "value": "—", "caption": "Disabled in Demo Mode", "severity": "neutral"},
                {"label": "Emerging Hotspots", "value": "—", "caption": "Disabled in Demo Mode", "severity": "neutral"},
                {"label": "Persistent High Demand", "value": "—", "caption": "Disabled in Demo Mode", "severity": "neutral"},
            ]
        )
        rec = _build_forecast_recommended_action(None, {}, is_demo=True, has_error=False)
        render_recommended_action(rec["action"], evidence=rec["evidence"], label=rec["label"], severity=rec["severity"])
        return {"has_forecast": False, "error": None, "metadata": {}, "summary": {}}

    if fc_error:
        st.warning(fc_error)
        render_minimal_kpi_row(
            [
                {"label": "Eligible Locations", "value": "—", "caption": "Model unavailable", "severity": "neutral"},
                {"label": "Emerging Hotspots", "value": "—", "caption": "Model unavailable", "severity": "neutral"},
                {"label": "Persistent High Demand", "value": "—", "caption": "Model unavailable", "severity": "neutral"},
            ]
        )
        rec = _build_forecast_recommended_action(None, {}, is_demo=False, has_error=True)
        render_recommended_action(rec["action"], evidence=rec["evidence"], label=rec["label"], severity=rec["severity"])
        return {"has_forecast": False, "error": fc_error, "metadata": metadata, "summary": summary}

    # Apply optional Zone/Ward table filter (never alters predictions or thresholds!)
    filtered_fc = pred_df.copy()
    if sel_zone != "All Zones":
        filtered_fc = filtered_fc[filtered_fc[config.COL_ZONE] == sel_zone]
    if sel_ward != "All Wards":
        filtered_fc = filtered_fc[filtered_fc[config.COL_WARD] == sel_ward]

    cat_counts = summary.get("category_counts", {})
    elig_cnt = int(summary.get("eligible_locations", 0))
    total_cnt = int(summary.get("total_locations", 0))
    insuff_cnt = int(summary.get("insufficient_history_locations", 0))
    em_cnt = int(cat_counts.get("Emerging Hotspot", 0))
    hd_cnt = int(cat_counts.get("Persistent High Demand", 0))
    new_loc_cnt = int(pred_df["is_new_location"].sum())
    new_zone_cnt = int(pred_df["is_new_zone"].sum())
    low_vol_cnt = int(pred_df["is_low_volume"].sum())

    # 3 Primary KPIs (citywide eligible simulation counts)
    render_minimal_kpi_row(
        [
            {
                "label": "Eligible Locations",
                "value": f"{elig_cnt:,}",
                "caption": f"of {total_cnt:,} Zone+Ward pairs ({insuff_cnt:,} insufficient history)",
                "severity": "info",
            },
            {
                "label": "Emerging Hotspots",
                "value": f"{em_cnt:,}",
                "caption": "Cleared both abs & % growth thresholds",
                "severity": "critical" if em_cnt > 0 else "low",
            },
            {
                "label": "Persistent High Demand",
                "value": f"{hd_cnt:,}",
                "caption": "Busy before & predicted to stay busy",
                "severity": "moderate" if hd_cnt > 0 else "low",
            },
        ]
    )
    st.caption(
        f"Data notes: {insuff_cnt:,} insufficient history (< 8 prior wks) · "
        f"{low_vol_cnt:,} low-volume eligible wards · {new_loc_cnt:,} new locations (unseen in Train+Val) · "
        f"{new_zone_cnt:,} in new GBA zones."
    )

    # Determine selected / active investigation Zone+Ward card
    selected_row = None
    if sel_zone != "All Zones" and sel_ward != "All Wards":
        selected_row = _render_selected_forecast_card(pred_df, sel_zone, sel_ward, "manual filter")
    elif is_investigation_active():
        inv_ctx = get_investigation_context()
        inv_z = str(inv_ctx.get("zone", "")).strip()
        inv_w = str(inv_ctx.get("ward", "")).strip()
        if inv_z and inv_w:
            selected_row = _render_selected_forecast_card(pred_df, inv_z, inv_w, "active investigation")

    # Separate Top 10 Emerging Hotspots & Top 10 Predicted High-Demand Rankings
    em_df = (
        filtered_fc[filtered_fc["category"] == "Emerging Hotspot"]
        .sort_values(["abs_change", "pct_growth"], ascending=[False, False], na_position="last")
        .head(10)
    )
    hd_df = (
        filtered_fc[filtered_fc["eligible"]]
        .sort_values(["predicted_complaints", config.COL_ZONE, config.COL_WARD], ascending=[False, True, True])
        .head(10)
    )

    st.html('<div class="ca-section-label">TOP 10 EMERGING HOTSPOTS (ALL CATEGORIES · SIMULATION)</div>')
    with st.container(border=True):
        if em_df.empty:
            render_simple_empty_state(
                "No locations in the active filter met both the absolute increase and percentage growth thresholds for Emerging Hotspot."
            )
        else:
            actual_em_in_filter = int((filtered_fc["category"] == "Emerging Hotspot").sum())
            if actual_em_in_filter < 10:
                st.caption(f"Showing all {actual_em_in_filter:,} qualifying Emerging Hotspot(s) (never padded).")
            render_data_table(_format_forecast_table(em_df), empty_title="No emerging hotspots")

    st.html('<div class="ca-section-label">TOP 10 PREDICTED HIGH-DEMAND LOCATIONS (ALL CATEGORIES · SIMULATION)</div>')
    with st.container(border=True):
        if hd_df.empty:
            render_simple_empty_state(
                "No eligible locations matched the active Zone/Ward filter."
            )
        else:
            render_data_table(_format_forecast_table(hd_df), empty_title="No eligible high-demand locations")

    # Recommended Action (never implies automatic deployment)
    rec = _build_forecast_recommended_action(selected_row, summary, is_demo=False, has_error=False)
    render_recommended_action(rec["action"], evidence=rec["evidence"], label=rec["label"], severity=rec["severity"])

    return {
        "has_forecast": True,
        "error": None,
        "metadata": metadata,
        "summary": summary,
        "filtered_fc": filtered_fc,
        "pred_df": pred_df,
    }


def _reset_hotspot_filters() -> None:
    """Reset Hotspot filters to defaults."""
    st.session_state["hs_ward"] = "All Wards"
    st.session_state["hs_category"] = "All Categories"
    st.session_state["hs_lookback"] = config.HOTSPOT_LOOKBACK_DAYS


def _inspect_location_quality(df: pd.DataFrame) -> dict:
    """Inspect duplicate ward names, non-field rows, and date boundaries (read-only)."""
    info = {
        "has_zone": False,
        "dup_ward_count": 0,
        "ward_zones_map": {},
        "unknown_zone_rows": 0,
        "bbmp_non_ward_rows": 0,
        "min_date": None,
        "max_date": None,
        "last_day_count": 0,
        "last_day_is_partial": False,
    }
    if df is None or df.empty:
        return info

    if config.COL_CREATED_AT in df.columns:
        valid_dates = df[config.COL_CREATED_AT].dropna()
        if not valid_dates.empty:
            min_date = valid_dates.min()
            max_date = valid_dates.max()
            info["min_date"] = min_date
            info["max_date"] = max_date
            last_day = max_date.floor("D")
            last_day_count = int((valid_dates.dt.floor("D") == last_day).sum())
            info["last_day_count"] = last_day_count
            if max_date.hour < 23:
                info["last_day_is_partial"] = True

    if config.COL_ZONE in df.columns and config.COL_WARD in df.columns:
        info["has_zone"] = True
        zone_low = df[config.COL_ZONE].astype(str).str.strip().str.lower()
        ward_low = df[config.COL_WARD].astype(str).str.strip().str.lower()

        info["unknown_zone_rows"] = int((zone_low == "unknown").sum())
        info["bbmp_non_ward_rows"] = int(
            ((zone_low == "bbmp ho") & (ward_low == "non ward")).sum()
        )

        pairs_df = df[[config.COL_ZONE, config.COL_WARD]].dropna().copy()
        pairs_df["_zone_low"] = pairs_df[config.COL_ZONE].astype(str).str.strip().str.lower()
        pairs_df["_ward_low"] = pairs_df[config.COL_WARD].astype(str).str.strip().str.lower()
        unique_pairs = pairs_df[["_ward_low", "_zone_low"]].drop_duplicates()

        ward_zones_map = {}
        for _, row in unique_pairs.iterrows():
            w_key = str(row["_ward_low"])
            z_val = str(row["_zone_low"])
            if w_key not in ward_zones_map:
                ward_zones_map[w_key] = []
            ward_zones_map[w_key].append(z_val)

        dup_count = 0
        for w_key in ward_zones_map:
            ward_zones_map[w_key].sort()
            if len(ward_zones_map[w_key]) > 1:
                dup_count = dup_count + 1

        info["ward_zones_map"] = ward_zones_map
        info["dup_ward_count"] = dup_count

    return info


def _get_pressure_tier(score_value: float, can_compare: bool) -> str:
    """Convert a 0-100 score into a plain pressure tier label."""
    if not can_compare:
        return "Unavailable"
    if score_value >= 70:
        return "High"
    if score_value >= 40:
        return "Moderate"
    return "Low"


def _compute_live_hotspot(
    df: pd.DataFrame,
    selected_ward: str,
    selected_category: str,
    lookback_days: int,
    quality_info: dict,
    is_demo: bool,
) -> dict:
    """Score the full category comparison population BEFORE highlighting any ward.

    Never filters down to one ward before calling compute_ward_neglect_scores(),
    so the hardcoded single-ward score of 50.0 is never shown as meaningful.
    """
    if selected_category != "All Categories" and config.COL_CATEGORY in df.columns:
        category_df = df[df[config.COL_CATEGORY] == selected_category]
    else:
        category_df = df

    scores_raw = compute_ward_neglect_scores(category_df, lookback_days=lookback_days)
    population_size = int(len(scores_raw))
    can_compare = population_size >= 2

    # Compute exact cutoff window from the same filtered DataFrame used by the backend.
    window_start = None
    window_end = None
    if not category_df.empty and config.COL_CREATED_AT in category_df.columns:
        valid_cat_dates = category_df.dropna(subset=[config.COL_WARD, config.COL_CREATED_AT])[config.COL_CREATED_AT]
        if not valid_cat_dates.empty:
            window_end = valid_cat_dates.max()
            window_start = window_end - pd.to_timedelta(int(lookback_days), unit="D")

    ward_zones_map = quality_info.get("ward_zones_map", {})

    # Check if Demo Mode produces identical values across all wards (MinMax gives 0.0).
    all_scores_zero = False
    if is_demo and can_compare and not scores_raw.empty:
        if float(scores_raw["neglect_score"].max()) == 0.0:
            all_scores_zero = True

    display_rows = []
    high_count = 0
    moderate_count = 0
    low_count = 0
    inactive_count = 0
    recent_total = 0

    for idx in range(population_size):
        row = scores_raw.iloc[idx]
        w_name = str(row[config.COL_WARD])
        w_low = w_name.strip().lower()
        zones_list = ward_zones_map.get(w_low, [])
        zone_count = len(zones_list)
        is_merged = zone_count > 1

        total_c = int(row["total_complaints"])
        recent_c = int(row["recent_complaints"])
        share_pct = round(float(row["recent_share"]) * 100.0, 2)
        score_val = float(row["neglect_score"])
        tier = _get_pressure_tier(score_val, can_compare)

        recent_total = recent_total + recent_c
        if recent_c == 0:
            inactive_count = inactive_count + 1

        if can_compare:
            if tier == "High":
                high_count = high_count + 1
            elif tier == "Moderate":
                moderate_count = moderate_count + 1
            else:
                low_count = low_count + 1

        if is_merged:
            zone_status = f"{zone_count} zones (merged)"
            rank_display = "Merged"
        elif zone_count == 1:
            zone_status = "1 zone"
            rank_display = str(idx + 1)
        else:
            zone_status = "Unknown"
            rank_display = str(idx + 1)

        display_rows.append(
            {
                "Position": idx + 1,
                "Zone-Specific Rank": rank_display,
                "Ward Name": w_name,
                "Zones": zone_status,
                "Total Complaints": total_c,
                "Recent Complaints": recent_c,
                "Recent Share (%)": share_pct,
                "Pressure Score": score_val if can_compare else None,
                "Pressure Tier": tier,
                "Recent Status": "Active" if recent_c > 0 else "Inactive (0 recent)",
                "_is_merged": is_merged,
                "_zone_count": zone_count,
                "_zones_list": zones_list,
            }
        )

    table_full_df = pd.DataFrame(display_rows)

    # Highlighted ward lookup (manual ward selection takes priority; else active investigation ward).
    highlight_ward = None
    highlight_source = None
    if selected_ward != "All Wards":
        highlight_ward = selected_ward
        highlight_source = "manual"
    elif is_investigation_active():
        inv_ctx = get_investigation_context()
        inv_ward = str(inv_ctx.get("ward", "")).strip()
        if inv_ward:
            highlight_ward = inv_ward
            highlight_source = "investigation"

    highlight_info = None
    if highlight_ward and not table_full_df.empty:
        h_low = highlight_ward.strip().lower()
        matches = table_full_df[
            table_full_df["Ward Name"].astype(str).str.strip().str.lower() == h_low
        ]
        if not matches.empty:
            m_row = matches.iloc[0]
            highlight_info = {
                "ward_name": str(m_row["Ward Name"]),
                "source": highlight_source,
                "position": int(m_row["Position"]),
                "population_size": population_size,
                "total_complaints": int(m_row["Total Complaints"]),
                "recent_complaints": int(m_row["Recent Complaints"]),
                "recent_share_pct": float(m_row["Recent Share (%)"]),
                "score": float(m_row["Pressure Score"]) if pd.notna(m_row["Pressure Score"]) else None,
                "tier": str(m_row["Pressure Tier"]),
                "is_merged": bool(m_row["_is_merged"]),
                "zone_count": int(m_row["_zone_count"]),
                "zones_list": list(m_row["_zones_list"]),
                "can_compare": can_compare,
            }
        else:
            highlight_info = {
                "ward_name": highlight_ward,
                "source": highlight_source,
                "not_found": True,
                "population_size": population_size,
            }

    # Build KPI cards (no Forecast Horizon, no Neglect/Risk wording).
    if not can_compare:
        high_kpi_val = "N/A"
        high_kpi_cap = "Needs 2+ wards to compare"
        high_kpi_sev = "neutral"
    else:
        high_kpi_val = f"{high_count:,}"
        high_kpi_cap = f"Score ≥ 70 ({moderate_count:,} moderate)"
        high_kpi_sev = "critical" if high_count > 0 else "low"

    kpis = [
        {
            "label": "High Pressure Wards",
            "value": high_kpi_val,
            "caption": high_kpi_cap,
            "badge": "Relative",
            "severity": high_kpi_sev,
        },
        {
            "label": "Compared Wards",
            "value": f"{population_size:,}",
            "caption": f"{inactive_count:,} with no recent recorded reports",
            "badge": "Ward Labels",
        },
        {
            "label": "Recent Complaints",
            "value": f"{recent_total:,}",
            "caption": f"Last {lookback_days} days in category scope",
            "badge": "Volume",
        },
    ]

    if highlight_info is not None:
        if highlight_info.get("not_found"):
            kpis.append(
                {
                    "label": f"Selected: {highlight_info['ward_name'].title()}",
                    "value": "No records",
                    "caption": "No complaints in this category scope",
                    "badge": "Selected",
                    "severity": "neutral",
                }
            )
        elif not can_compare:
            kpis.append(
                {
                    "label": f"Selected: {highlight_info['ward_name'].title()}",
                    "value": "N/A",
                    "caption": "Needs 2+ wards for relative score",
                    "badge": "Unavailable",
                    "severity": "neutral",
                }
            )
        elif highlight_info["is_merged"]:
            kpis.append(
                {
                    "label": f"Selected: {highlight_info['ward_name'].title()}",
                    "value": f"{highlight_info['score']:.1f}",
                    "caption": f"Merged across {highlight_info['zone_count']} zones (no zone rank)",
                    "badge": "Merged",
                    "severity": "moderate",
                }
            )
        else:
            kpis.append(
                {
                    "label": f"Selected: {highlight_info['ward_name'].title()}",
                    "value": f"{highlight_info['score']:.1f}",
                    "caption": f"#{highlight_info['position']} of {population_size:,} ward labels ({highlight_info['tier']})",
                    "badge": highlight_info["tier"],
                    "severity": (
                        "critical"
                        if highlight_info["tier"] == "High"
                        else ("moderate" if highlight_info["tier"] == "Moderate" else "low")
                    ),
                }
            )

    # Ranking chart dataframe (Top 12 wards; append highlighted ward if ranked below 12).
    if can_compare and not table_full_df.empty:
        rank_slice = table_full_df.head(12).copy()
        if highlight_info is not None and not highlight_info.get("not_found"):
            h_low = highlight_info["ward_name"].strip().lower()
            already_in_top = (
                rank_slice["Ward Name"].astype(str).str.strip().str.lower() == h_low
            ).any()
            if not already_in_top:
                h_row = table_full_df[
                    table_full_df["Ward Name"].astype(str).str.strip().str.lower() == h_low
                ].head(1)
                rank_slice = pd.concat([rank_slice, h_row], ignore_index=True)

        labels = []
        for _, r in rank_slice.iterrows():
            label = str(r["Ward Name"])
            if bool(r["_is_merged"]):
                label = f"{label} ({int(r['_zone_count'])} zones)"
            if highlight_info is not None and not highlight_info.get("not_found"):
                if str(r["Ward Name"]).strip().lower() == highlight_info["ward_name"].strip().lower():
                    label = f"{label} ★"
            labels.append(label)

        ward_rank_df = pd.DataFrame(
            {
                "Ward Label": labels,
                "Pressure Score": rank_slice["Pressure Score"].astype(float).values,
            }
        )
    else:
        ward_rank_df = pd.DataFrame(columns=["Ward Label", "Pressure Score"])

    # Tier distribution dataframe.
    if can_compare and not table_full_df.empty:
        tier_dist_df = pd.DataFrame(
            {
                "Pressure Tier": ["High (≥70)", "Moderate (40–69.9)", "Low (<40)"],
                "Ward Count": [high_count, moderate_count, low_count],
            }
        )
    else:
        tier_dist_df = pd.DataFrame(columns=["Pressure Tier", "Ward Count"])

    # Build clean supporting table (drop internal helper columns).
    public_cols = [
        "Position",
        "Zone-Specific Rank",
        "Ward Name",
        "Zones",
        "Total Complaints",
        "Recent Complaints",
        "Recent Share (%)",
        "Pressure Score",
        "Pressure Tier",
        "Recent Status",
    ]
    if not table_full_df.empty:
        public_table_df = table_full_df[public_cols].copy()
    else:
        public_table_df = pd.DataFrame(columns=public_cols)

    # Key findings (concise, honest, non-causal).
    findings = []
    if all_scores_zero:
        findings.append(
            {
                "title": "Demo Mode Scores Are All 0.0",
                "severity": "info",
                "explanation": (
                    "The synthetic demo dataset assigns identical complaint counts to all 4 wards "
                    "across 30 days, so relative MinMax scaling returns 0.0 for every ward. "
                    "Switch off Demo Mode to inspect real historical pressure scores."
                ),
                "evidence": "Source: synthetic demo sample (60 rows)",
            }
        )
    elif not can_compare:
        findings.append(
            {
                "title": "Comparison Requires at Least 2 Wards",
                "severity": "info",
                "explanation": (
                    f"Only {population_size} ward label has records in the selected category scope. "
                    "A relative score cannot be interpreted without at least 2 wards to compare."
                ),
                "evidence": "Hardcoded single-ward midpoint (50.0) is intentionally hidden.",
            }
        )
    else:
        top_row = table_full_df.iloc[0]
        top_name = str(top_row["Ward Name"])
        top_score = float(top_row["Pressure Score"])
        top_merged = bool(top_row["_is_merged"])
        top_zone_note = (
            f" (combines {int(top_row['_zone_count'])} zones; exact zone-specific rank unavailable)"
            if top_merged
            else ""
        )
        findings.append(
            {
                "title": f"Highest Relative Volume Score: {top_name} ({top_score:.1f}/100)",
                "severity": "critical" if top_score >= 70 else "moderate",
                "explanation": (
                    f"Recorded {int(top_row['Recent Complaints']):,} complaints in the last "
                    f"{lookback_days} days out of {int(top_row['Total Complaints']):,} total "
                    f"complaints{top_zone_note}."
                ),
                "evidence": "Historical complaint volume only (40% total, 40% recent, 20% recent share) — not neglect or future risk.",
            }
        )

        if highlight_info is not None and not highlight_info.get("not_found"):
            h_name = highlight_info["ward_name"]
            if highlight_info["is_merged"]:
                z_names = ", ".join(z.title() for z in highlight_info["zones_list"])
                findings.append(
                    {
                        "title": f"Merged Ward Warning: {h_name.title()}",
                        "severity": "moderate",
                        "explanation": (
                            f"'{h_name}' appears in {highlight_info['zone_count']} zones ({z_names}). "
                            "The current backend combines same-named wards, so its score "
                            f"({highlight_info['score']:.1f}/100) does not represent a single zone "
                            "and no exact zone-specific rank is claimed."
                        ),
                        "evidence": f"Total: {highlight_info['total_complaints']:,} · Recent ({lookback_days}d): {highlight_info['recent_complaints']:,}",
                    }
                )

    return {
        "kpis": kpis,
        "ward_rank_df": ward_rank_df,
        "tier_dist_df": tier_dist_df,
        "table_df": public_table_df,
        "findings": findings,
        "highlight_info": highlight_info,
        "population_size": population_size,
        "can_compare": can_compare,
        "all_scores_zero": all_scores_zero,
        "inactive_count": inactive_count,
        "high_count": high_count,
        "moderate_count": moderate_count,
        "low_count": low_count,
        "window_start": window_start,
        "window_end": window_end,
    }


def _explain_ward_rank(data: dict, lookback_days: int) -> tuple:
    """Generate concise dynamic explanation for the ward pressure ranking chart."""
    how_it_helps = (
        "Ranks ward labels on a relative 0–100 historical volume scale so officers can see "
        "which labels carry higher combined total and recent complaint counts."
    )
    rank_df = data.get("ward_rank_df")
    if data.get("all_scores_zero"):
        return (
            "All synthetic demo wards have identical counts, so every relative score is 0.0.",
            how_it_helps,
            "Turn off Demo Mode to view real historical ward comparisons.",
        )
    if not data.get("can_compare") or rank_df is None or rank_df.empty:
        return (
            "At least 2 wards with complaints are needed to compute relative pressure scores.",
            how_it_helps,
            "Select 'All Categories' or broaden the data scope.",
        )

    top_label = str(rank_df.iloc[0]["Ward Label"])
    top_score = float(rank_df.iloc[0]["Pressure Score"])
    insight = (
        f"'{top_label}' has the highest relative historical complaint pressure score "
        f"({top_score:.1f}/100) using a {lookback_days}-day recent window."
    )
    action = (
        "Review recent complaint counts alongside open backlog and zone boundaries, "
        "since this score reflects volume only—not neglect or predicted demand."
    )
    return insight, how_it_helps, action


def _explain_tier_dist(data: dict) -> tuple:
    """Generate concise dynamic explanation for the pressure tier distribution chart."""
    how_it_helps = (
        "Shows how many ward labels fall into High (≥70), Moderate (40–69.9), and Low (<40) "
        "relative historical volume tiers."
    )
    dist_df = data.get("tier_dist_df")
    if not data.get("can_compare") or dist_df is None or dist_df.empty:
        return (
            "Tier counts are unavailable because fewer than 2 wards can be compared.",
            how_it_helps,
            "Select 'All Categories' to restore a multi-ward comparison.",
        )

    total_wards = int(data.get("population_size", 0))
    high_cnt = int(data.get("high_count", 0))
    mod_cnt = int(data.get("moderate_count", 0))
    high_pct = safe_pct(high_cnt, total_wards)
    insight = (
        f"Out of {total_wards:,} compared ward labels, {high_cnt:,} ({high_pct:.1f}%) "
        f"are High (≥70) and {mod_cnt:,} are Moderate (40–69.9)."
    )
    if high_cnt > 0:
        action = "Review High-tier ward labels first, checking whether records span multiple zones."
    else:
        action = "No ward labels reached High (≥70); review Moderate-tier labels and recent active counts."
    return insight, how_it_helps, action


def _build_exec_hotspot_kpis_and_headline(
    data: dict,
    selected_category: str,
    lookback_days: int,
    is_demo: bool,
) -> tuple:
    """Build exactly 3 minimal Executive KPIs and one short dynamic headline."""
    population_size = int(data.get("population_size", 0))
    can_compare = bool(data.get("can_compare", False))
    all_scores_zero = bool(data.get("all_scores_zero", False))
    inactive_count = int(data.get("inactive_count", 0))
    high_count = int(data.get("high_count", 0))
    moderate_count = int(data.get("moderate_count", 0))
    mod_plus_count = high_count + moderate_count
    highlight_info = data.get("highlight_info")

    recent_total = 0
    table_df = data.get("table_df")
    if table_df is not None and not table_df.empty:
        recent_total = int(table_df["Recent Complaints"].sum())

    # Empty category scope
    if population_size == 0:
        headline = f"No complaints matched category '{selected_category}'."
        kpis = [
            {"label": "Ward Labels Scored", "value": "0", "caption": "No records in scope", "severity": "neutral"},
            {"label": "Moderate or Higher Pressure", "value": "N/A", "caption": "No records in scope", "severity": "neutral"},
            {"label": "Recent Complaints", "value": "0", "caption": f"Last {lookback_days} days", "severity": "neutral"},
        ]
        return kpis, headline

    # Synthetic Demo Mode (all 4 wards have identical counts -> MinMax gives 0.0)
    if is_demo and all_scores_zero:
        headline = (
            "Demo mode uses identical synthetic counts across 4 wards, "
            "so relative pressure scores are all 0.0."
        )
        if highlight_info is not None:
            w_title = str(highlight_info.get("ward_name", "")).title()
            r_cnt = int(highlight_info.get("recent_complaints", 0))
            kpis = [
                {"label": "Relative Rank", "value": "N/A", "caption": "Identical demo counts", "severity": "neutral"},
                {"label": "Historical Pressure Score", "value": "0.0 / 100", "caption": "Synthetic demo only", "severity": "neutral"},
                {"label": "Recent Complaints", "value": f"{r_cnt:,}", "caption": f"{w_title} · last {lookback_days}d", "severity": "neutral"},
            ]
        else:
            kpis = [
                {"label": "Ward Labels Scored", "value": f"{population_size:,}", "caption": "Synthetic demo wards", "severity": "neutral"},
                {"label": "Moderate or Higher Pressure", "value": "0", "caption": "All demo scores are 0.0", "severity": "neutral"},
                {"label": "Recent Complaints", "value": f"{recent_total:,}", "caption": f"Last {lookback_days} days (demo)", "severity": "neutral"},
            ]
        return kpis, headline

    # Selected or investigation-highlighted ward mode (3 KPIs)
    if highlight_info is not None:
        w_name = str(highlight_info.get("ward_name", ""))
        w_title = w_name.title()
        if highlight_info.get("not_found"):
            headline = f"No complaints recorded for {w_title} in '{selected_category}'."
            kpis = [
                {"label": "Relative Rank", "value": "N/A", "caption": "No records in scope", "severity": "neutral"},
                {"label": "Historical Pressure Score", "value": "N/A", "caption": "Relative volume unavailable", "severity": "neutral"},
                {"label": "Recent Complaints", "value": "0", "caption": f"Last {lookback_days} days", "severity": "neutral"},
            ]
            return kpis, headline

        if not can_compare:
            headline = f"Only 1 ward has complaints in '{selected_category}'; relative scoring needs 2+ wards."
            r_cnt = int(highlight_info.get("recent_complaints", 0))
            t_cnt = int(highlight_info.get("total_complaints", 0))
            kpis = [
                {"label": "Relative Rank", "value": "N/A", "caption": "Needs 2+ wards", "severity": "neutral"},
                {"label": "Historical Pressure Score", "value": "N/A", "caption": "Single-ward fallback hidden", "severity": "neutral"},
                {"label": "Recent Complaints", "value": f"{r_cnt:,}", "caption": f"Last {lookback_days}d ({t_cnt:,} total)", "severity": "info"},
            ]
            return kpis, headline

        score_val = float(highlight_info["score"])
        tier = str(highlight_info["tier"])
        r_cnt = int(highlight_info["recent_complaints"])
        t_cnt = int(highlight_info["total_complaints"])
        pos = int(highlight_info["position"])
        is_merged = bool(highlight_info["is_merged"])
        z_count = int(highlight_info["zone_count"])
        tier_sev = "critical" if tier == "High" else ("moderate" if tier == "Moderate" else "low")

        if is_merged:
            headline = (
                f"{w_title} combines {z_count} zones ({score_val:.1f}/100 historical volume score); "
                "exact zone-specific rank is unavailable."
            )
            rank_kpi = {
                "label": "Relative Rank",
                "value": "Merged",
                "caption": f"Combines {z_count} zones (no zone rank)",
                "severity": "moderate",
            }
        else:
            headline = (
                f"{w_title} sits at #{pos} of {population_size:,} ward labels "
                f"with {tier.lower()} relative historical complaint volume."
            )
            rank_kpi = {
                "label": "Relative Rank",
                "value": f"#{pos} of {population_size:,}",
                "caption": "Ward labels in citywide scope",
                "severity": "info",
            }

        kpis = [
            rank_kpi,
            {
                "label": "Historical Pressure Score",
                "value": f"{score_val:.1f} / 100",
                "caption": f"{tier} tier · volume only",
                "severity": tier_sev,
            },
            {
                "label": "Recent Complaints",
                "value": f"{r_cnt:,}",
                "caption": f"Last {lookback_days}d ({t_cnt:,} total)",
                "severity": "info",
            },
        ]
        return kpis, headline

    # Citywide mode (3 KPIs)
    if not can_compare:
        headline = f"Only {population_size} ward label exists in '{selected_category}'; relative scoring needs 2+ wards."
        kpis = [
            {"label": "Ward Labels Scored", "value": f"{population_size:,}", "caption": f"{inactive_count:,} with no recent recorded reports", "severity": "neutral"},
            {"label": "Moderate or Higher Pressure", "value": "N/A", "caption": "Needs 2+ wards", "severity": "neutral"},
            {"label": "Recent Complaints", "value": f"{recent_total:,}", "caption": f"Last {lookback_days} days", "severity": "info"},
        ]
        return kpis, headline

    top_row = table_df.iloc[0]
    top_name = str(top_row["Ward Name"]).title()
    top_merged = str(top_row["Zone-Specific Rank"]) == "Merged"
    top_note = " (merged across zones)" if top_merged else ""
    if mod_plus_count == 0:
        headline = (
            f"No ward labels reached moderate or higher relative pressure in the last {lookback_days} days."
        )
    else:
        headline = (
            f"{mod_plus_count:,} of {population_size:,} ward labels show moderate or higher "
            f"historical volume pressure; {top_name}{top_note} is highest."
        )

    kpis = [
        {
            "label": "Ward Labels Scored",
            "value": f"{population_size:,}",
            "caption": f"{inactive_count:,} with no recent recorded reports",
            "severity": "info",
        },
        {
            "label": "Moderate or Higher Pressure",
            "value": f"{mod_plus_count:,}",
            "caption": f"{high_count:,} high (≥70) · {moderate_count:,} moderate",
            "severity": "critical" if high_count > 0 else ("moderate" if moderate_count > 0 else "low"),
        },
        {
            "label": "Recent Complaints",
            "value": f"{recent_total:,}",
            "caption": f"Last {lookback_days} days in category scope",
            "severity": "info",
        },
    ]
    return kpis, headline


def _build_ward_monthly_trend(
    df: pd.DataFrame,
    ward_name: str,
    selected_category: str,
    max_months: int = 6,
) -> dict:
    """Build the latest complete calendar-month complaint counts for one ward.

    Complete months are determined from the full dataset's date coverage so partial
    first/last boundary months are excluded consistently. Missing reporting periods
    (zero complaints across the whole dataset) stay None/NaN rather than 0.
    """
    empty_result = {
        "trend_df": pd.DataFrame(columns=["Month", "Month Label", "Complaints", "Is Missing"]),
        "months_shown": [],
        "excluded_months": [],
        "missing_months": [],
        "observed_count": 0,
        "latest_month": None,
        "latest_count": None,
        "prev_month": None,
        "prev_count": None,
        "earlier_avg": None,
        "has_decline": False,
        "headline": "Not enough complete monthly history to show a trend.",
    }
    if df is None or df.empty or config.COL_CREATED_AT not in df.columns:
        return empty_result

    valid_dates = df[config.COL_CREATED_AT].dropna()
    if valid_dates.empty:
        return empty_result

    min_date = valid_dates.min()
    max_date = valid_dates.max()
    first_period = min_date.to_period("M")
    last_period = max_date.to_period("M")
    all_periods = pd.period_range(start=first_period, end=last_period, freq="M")

    complete_periods = []
    excluded_months = []
    for period in all_periods:
        if period == first_period and min_date.day > 1:
            excluded_months.append(str(period))
            continue
        if period == last_period and max_date.day < period.days_in_month:
            excluded_months.append(str(period))
            continue
        complete_periods.append(period)

    if not complete_periods:
        excl_text = ", ".join(excluded_months) if excluded_months else "none"
        empty_result["excluded_months"] = excluded_months
        empty_result["headline"] = (
            f"No complete calendar months are available yet (excluded partial: {excl_text})."
        )
        return empty_result

    recent_periods = complete_periods[-max_months:]

    # Global counts per month tell us which reporting periods exist vs. are missing.
    global_period_counts = df.groupby(valid_dates.dt.to_period("M")).size()

    # Filter records for the selected ward name and category scope.
    ward_low = str(ward_name).strip().lower()
    ward_df = df[df[config.COL_WARD].astype(str).str.strip().str.lower() == ward_low]
    if selected_category != "All Categories" and config.COL_CATEGORY in ward_df.columns:
        ward_df = ward_df[ward_df[config.COL_CATEGORY] == selected_category]

    ward_dates = ward_df[config.COL_CREATED_AT].dropna()
    ward_period_counts = ward_dates.groupby(ward_dates.dt.to_period("M")).size() if not ward_dates.empty else pd.Series(dtype="int64")

    rows = []
    missing_months = []
    observed_rows = []
    for period in recent_periods:
        p_str = str(period)
        p_label = period.strftime("%b %Y")
        global_n = int(global_period_counts.get(period, 0))
        if global_n == 0:
            missing_months.append(p_str)
            rows.append(
                {
                    "Month": p_str,
                    "Month Label": p_label,
                    "Complaints": None,
                    "Is Missing": True,
                }
            )
        else:
            count_val = int(ward_period_counts.get(period, 0))
            row = {
                "Month": p_str,
                "Month Label": p_label,
                "Complaints": count_val,
                "Is Missing": False,
            }
            rows.append(row)
            observed_rows.append(row)

    trend_df = pd.DataFrame(rows)
    if not observed_rows:
        return {
            "trend_df": trend_df,
            "months_shown": [str(p) for p in recent_periods],
            "excluded_months": excluded_months,
            "missing_months": missing_months,
            "observed_count": 0,
            "latest_month": None,
            "latest_count": None,
            "prev_month": None,
            "prev_count": None,
            "earlier_avg": None,
            "has_decline": False,
            "headline": "All months in this window are missing reporting periods (no data recorded).",
        }

    latest_row = observed_rows[-1]
    latest_month = latest_row["Month Label"]
    latest_count = int(latest_row["Complaints"])

    # Previous calendar month (only if immediately before latest and not missing).
    prev_month = None
    prev_count = None
    if len(rows) >= 2:
        prev_row = rows[-2]
        if (
            prev_row["Month"] != latest_row["Month"]
            and not prev_row["Is Missing"]
            and prev_row["Complaints"] is not None
        ):
            prev_month = prev_row["Month Label"]
            prev_count = int(prev_row["Complaints"])

    # Earlier available observed months (excluding the latest month).
    earlier_rows = observed_rows[:-1]
    earlier_avg = None
    earlier_range_label = None
    if len(earlier_rows) > 0:
        total_earlier = 0
        for r in earlier_rows:
            total_earlier = total_earlier + int(r["Complaints"])
        earlier_avg = total_earlier / len(earlier_rows)
        if len(earlier_rows) == 1:
            earlier_range_label = earlier_rows[0]["Month Label"]
        else:
            earlier_range_label = (
                f"{earlier_rows[0]['Month Label'].split(' ')[0]}–"
                f"{earlier_rows[-1]['Month Label'].split(' ')[0]}"
            )

    has_decline = False
    if prev_count is not None and latest_count < prev_count:
        has_decline = True
    if earlier_avg is not None and latest_count < earlier_avg:
        has_decline = True

    # Build a short plain-English conclusion headline and a separate detailed caption.
    trend_kind = "steady"
    if len(observed_rows) == 1:
        trend_kind = "insufficient"
        headline = "Only one complete month is available to review."
        detail_caption = f"{latest_month}: {latest_count:,} complaints."
    elif prev_count is not None:
        if prev_count == 0 and latest_count == 0:
            prev_part = f"{latest_month} stayed at 0 (same as {prev_month})"
        elif prev_count == 0:
            prev_part = f"{latest_month} ({latest_count:,}) rose from 0 in {prev_month}"
        elif latest_count > prev_count:
            pct = ((latest_count - prev_count) / prev_count) * 100.0
            prev_part = f"{latest_month} ({latest_count:,}) vs {prev_month} ({prev_count:,}, +{pct:.1f}%)"
        elif latest_count < prev_count:
            pct = ((prev_count - latest_count) / prev_count) * 100.0
            prev_part = f"{latest_month} ({latest_count:,}) vs {prev_month} ({prev_count:,}, -{pct:.1f}%)"
        else:
            prev_part = f"{latest_month} ({latest_count:,}) matched {prev_month} ({prev_count:,})"

        if earlier_avg is not None and len(earlier_rows) >= 2:
            if earlier_avg == 0:
                avg_part = f"earlier ({earlier_range_label}) avg 0"
            elif latest_count < earlier_avg:
                avg_pct = ((earlier_avg - latest_count) / earlier_avg) * 100.0
                avg_part = f"{earlier_range_label} avg {earlier_avg:,.1f} (-{avg_pct:.1f}%)"
            elif latest_count > earlier_avg:
                avg_pct = ((latest_count - earlier_avg) / earlier_avg) * 100.0
                avg_part = f"{earlier_range_label} avg {earlier_avg:,.1f} (+{avg_pct:.1f}%)"
            else:
                avg_part = f"{earlier_range_label} avg {earlier_avg:,.1f} (equal)"
            detail_caption = f"{prev_part} · {avg_part}."
        else:
            detail_caption = f"{prev_part}."

        # Classify short plain-English conclusion (no ward-specific text).
        if earlier_avg is not None and latest_count > prev_count and latest_count < earlier_avg:
            trend_kind = "mixed"
            headline = "Recent complaints ticked up, though still below earlier months."
        elif earlier_avg is not None and latest_count < prev_count and latest_count > earlier_avg:
            trend_kind = "mixed"
            headline = "Recent complaints dipped, though still above earlier months."
        elif latest_count > prev_count:
            trend_kind = "increase"
            headline = "Reported complaints increased in the latest complete month."
        elif latest_count == 0 and prev_count == 0:
            trend_kind = "decline" if (earlier_avg is not None and earlier_avg > 0) else "steady"
            headline = "No complaints were recorded in the latest complete months."
        elif latest_count < prev_count:
            trend_kind = "decline"
            headline = "Reported complaints declined in the latest complete month."
        elif earlier_avg is not None and latest_count < earlier_avg:
            trend_kind = "decline"
            headline = "Recent counts held steady below earlier months."
        elif earlier_avg is not None and latest_count > earlier_avg:
            trend_kind = "increase"
            headline = "Recent counts held steady above earlier months."
        else:
            trend_kind = "steady"
            headline = "Reported complaints held steady in the latest complete month."
    else:
        # Immediately previous month was a missing reporting period.
        if earlier_avg is not None:
            detail_caption = (
                f"{latest_month}: {latest_count:,} complaints · prior month missing · "
                f"earlier avg {earlier_avg:,.1f}."
            )
            if latest_count > earlier_avg:
                trend_kind = "increase"
                headline = "Latest complete month is above earlier available months."
            elif latest_count < earlier_avg:
                trend_kind = "decline"
                headline = "Latest complete month is below earlier available months."
            else:
                trend_kind = "steady"
                headline = "Latest complete month matched earlier available months."
        else:
            trend_kind = "insufficient"
            headline = "Latest complete month recorded; prior month is missing."
            detail_caption = f"{latest_month}: {latest_count:,} complaints."

    return {
        "trend_df": trend_df,
        "months_shown": [str(p) for p in recent_periods],
        "excluded_months": excluded_months,
        "missing_months": missing_months,
        "observed_count": len(observed_rows),
        "latest_month": latest_month,
        "latest_count": latest_count,
        "prev_month": prev_month,
        "prev_count": prev_count,
        "earlier_avg": earlier_avg,
        "has_decline": has_decline,
        "trend_kind": trend_kind,
        "headline": headline,
        "detail_caption": detail_caption,
    }


def _build_exec_hotspot_recommended_action(
    data: dict,
    trend_res: dict = None,
    is_demo: bool = False,
) -> dict:
    """Return one concise evidence-based action using the strict priority order.

    Never recommends crew deployment solely from historical pressure scores.
    """
    population_size = int(data.get("population_size", 0))
    can_compare = bool(data.get("can_compare", False))
    all_scores_zero = bool(data.get("all_scores_zero", False))
    h_info = data.get("highlight_info")

    # 1. Demo / empty / unavailable comparison
    if (
        (is_demo and all_scores_zero)
        or population_size == 0
        or not can_compare
        or (h_info is not None and h_info.get("not_found"))
    ):
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Gather sufficient comparable data before prioritizing locations.",
            "evidence": "Current scope lacks comparable real records.",
        }

    # 2. Merged ward (selected / investigated)
    if h_info is not None and h_info.get("is_merged"):
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Verify exact zone and ward identity before acting on combined records.",
            "evidence": "Same-named wards across multiple zones are merged.",
        }

    # 3. Zero recent reports for selected / investigated ward
    if h_info is not None and int(h_info.get("recent_complaints", 0)) == 0:
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Verify reporting activity before assuming lower demand or resolution.",
            "evidence": "Zero recorded complaints may reflect reporting or administrative changes.",
        }

    # 4. Selected-ward trend checks
    if h_info is not None:
        observed_n = int(trend_res.get("observed_count", 0)) if trend_res is not None else 0
        if trend_res is None or observed_n < 2:
            return {
                "label": "RECOMMENDED ACTION",
                "action": "Collect more complete monthly observations before drawing trend conclusions.",
                "evidence": "At least 2 complete months are needed to compare trends.",
            }

        trend_kind = str(trend_res.get("trend_kind", "steady"))
        if trend_kind == "increase":
            return {
                "label": "RECOMMENDED ACTION",
                "action": "Monitor rising complaint demand alongside local field checks.",
                "evidence": "Based on latest complete monthly complaint trend.",
            }
        if trend_kind == "decline":
            return {
                "label": "RECOMMENDED ACTION",
                "action": "Verify whether lower counts persist before drawing conclusions.",
                "evidence": "Declining counts may reflect reporting or administrative changes.",
            }
        if trend_kind == "mixed":
            return {
                "label": "RECOMMENDED ACTION",
                "action": "Monitor recent changes closely; short-term and earlier comparisons differ.",
                "evidence": "Latest month contrasts with earlier available months.",
            }
        return {
            "label": "RECOMMENDED ACTION",
            "action": "Monitor recent complaint counts alongside historical volume.",
            "evidence": "Counts stayed steady across recent complete months.",
        }

    # 5. Citywide default
    return {
        "label": "RECOMMENDED ACTION",
        "action": "Review recent complaint demand alongside historical volume scores.",
        "evidence": "Historical volume scores alone do not justify crew deployment.",
    }


def _build_monthly_trend_chart(trend_result: dict, is_merged: bool = False):
    """Build a compact Plotly monthly complaint count trend (no forecasting)."""
    trend_df = trend_result.get("trend_df")
    if (
        go is None
        or trend_df is None
        or trend_df.empty
        or int(trend_result.get("observed_count", 0)) == 0
    ):
        return None

    x_labels = trend_df["Month Label"].tolist()
    y_values = []
    text_labels = []
    max_val = 0
    for val in trend_df["Complaints"].tolist():
        if val is None or pd.isna(val):
            y_values.append(None)
            text_labels.append("")
        else:
            iv = int(val)
            y_values.append(iv)
            text_labels.append(f"{iv:,}")
            if iv > max_val:
                max_val = iv

    line_color = THEME["risk_moderate"] if is_merged else THEME["accent"]
    y_upper = max_val * 1.24 if max_val > 0 else 1.0

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_labels,
                y=y_values,
                mode="lines+markers+text",
                connectgaps=False,
                line=dict(color=line_color, width=2.5),
                marker=dict(size=8, color=line_color, line=dict(width=1.5, color=THEME["bg_card"])),
                text=text_labels,
                textposition="top center",
                textfont=dict(size=11.5, color=THEME["text_primary"]),
                hovertemplate="<b>%{x}</b><br>Complaints: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=265,
        margin=dict(l=44, r=24, t=22, b=36),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font=dict(size=12, color=THEME["text_secondary"]),
        showlegend=False,
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        type="category",
        showgrid=False,
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        range=[0, y_upper],
        showgrid=True,
        gridcolor=THEME["border"],
        zeroline=True,
        zerolinecolor=THEME["border_hover"],
        title_text="Reported Complaints",
        title_font=dict(size=11, color=THEME["text_secondary"]),
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    return fig


def _build_citywide_top10_ranking_chart(table_df: pd.DataFrame, lookback_days: int) -> dict:
    """Build a compact horizontal Plotly bar chart for the top 10 ward labels.

    - Highest score first, fixed 0-100 axis.
    - Merged ward names get an asterisk (*) with one shared footnote.
    - Zero recent complaints use muted grey and are labeled 'No recent reports'.
    """
    empty_result = {
        "fig": None,
        "headline": "Relative ranking is unavailable for the current selection.",
        "merged_count": 0,
        "inactive_count": 0,
    }
    if go is None or table_df is None or table_df.empty:
        return empty_result

    top10 = table_df.head(10).copy()
    labels = []
    scores = []
    colors = []
    bar_texts = []
    hover_rows = []
    merged_count = 0
    inactive_count = 0

    for _, row in top10.iterrows():
        raw_name = str(row["Ward Name"]).title()
        is_merged = str(row["Zone-Specific Rank"]) == "Merged"
        if is_merged:
            label = f"{raw_name} *"
            merged_count = merged_count + 1
        else:
            label = raw_name

        score_val = float(row["Pressure Score"])
        recent_val = int(row["Recent Complaints"])
        zones_text = str(row["Zones"])

        if recent_val == 0:
            inactive_count = inactive_count + 1
            colors.append("#64748B")
            bar_texts.append(f"{score_val:.1f} · No recent reports")
            recent_hover = "No recent reports"
        else:
            colors.append(THEME["risk_moderate"])
            bar_texts.append(f"{score_val:.1f} · {recent_val:,} recent")
            recent_hover = f"{recent_val:,} complaints (last {int(lookback_days)}d)"

        labels.append(label)
        scores.append(score_val)
        hover_rows.append([recent_hover, zones_text])

    # Dynamic short headline without repeating KPI numbers
    if merged_count > 0 and inactive_count > 0:
        headline = "Top rankings include merged ward names and labels with no recent reports."
    elif merged_count > 0:
        headline = "Top rankings include merged ward names combining multiple zones."
    elif inactive_count > 0:
        headline = "Top rankings include labels with no recent reports (historical volume only)."
    else:
        headline = "Highest-scoring ward labels by combined historical and recent volume."

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=scores,
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=bar_texts,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color=THEME["text_primary"]),
                customdata=hover_rows,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Pressure score: %{x:.1f} / 100<br>"
                    "Recent: %{customdata[0]}<br>"
                    "Zones: %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        height=320,
        margin=dict(l=8, r=140, t=10, b=34),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font=dict(size=11.5, color=THEME["text_secondary"]),
        showlegend=False,
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        showgrid=True,
        gridcolor=THEME["border"],
        zeroline=True,
        zerolinecolor=THEME["border_hover"],
        title_text="Historical Complaint Pressure Score (0–100)",
        title_font=dict(size=11, color=THEME["text_secondary"]),
        tickfont=dict(size=11, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickfont=dict(size=11.5, color=THEME["text_primary"]),
    )

    return {
        "fig": fig,
        "headline": headline,
        "merged_count": merged_count,
        "inactive_count": inactive_count,
    }


def _render_executive_hotspot(df=None) -> None:
    """Render Executive View for 04 Predict: ML forecast primary, historical pressure collapsed."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    fc_ctx = _render_forecast_workspace(df=df, is_demo=is_demo, executive_mode=True)

    # Guided navigation to Act (preserves active investigation context)
    render_investigation_transition("hotspot_risk")

    if fc_ctx.get("has_forecast"):
        pred_df = fc_ctx["pred_df"]
        with st.expander(f"Explore all forecast locations ({len(pred_df):,})", expanded=False):
            full_table = pd.DataFrame(
                {
                    "Zone": pred_df[config.COL_ZONE].astype(str),
                    "Ward": pred_df[config.COL_WARD].astype(str),
                    "Eligible": pred_df["eligible"],
                    "Prior 8 Wks": pred_df["prior_8wk_available"],
                    "Prev 4-Wk Avg": pred_df["rolling_mean_4"].round(2),
                    "Predicted": pred_df["predicted_complaints"].round(2),
                    "Abs Change": pred_df["abs_change"].round(2),
                    "Growth": [
                        _format_growth_value(r["pct_growth"], bool(r["from_zero_baseline"]))
                        if bool(r["eligible"])
                        else "—"
                        for _, r in pred_df.iterrows()
                    ],
                    "Category": pred_df["category"].astype(str),
                    "Flags": pred_df["limitation_flags"].astype(str),
                }
            )
            render_data_table(full_table, empty_title="No forecast records available")

    _render_model_performance_expander(fc_ctx.get("metadata", {}))

    # Preserve complete historical pressure analysis inside a collapsed expander
    with st.expander("Explore historical complaint pressure analysis (separate from ML forecast)", expanded=False):
        _render_historical_pressure_executive(df)


def _render_historical_pressure_executive(df=None) -> None:
    """Preserved Executive Historical Complaint Pressure analysis (uses category filters)."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty

    if not is_live:
        render_simple_empty_state("No grievance dataset is loaded.")
        return

    required_cols = [config.COL_WARD, config.COL_CREATED_AT]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        render_simple_empty_state(f"Dataset is missing required column(s): {missing_cols}.")
        return

    wards = ["All Wards"] + sorted(df[config.COL_WARD].dropna().astype(str).unique().tolist())
    if config.COL_CATEGORY in df.columns:
        categories = ["All Categories"] + sorted(
            df[config.COL_CATEGORY].dropna().astype(str).unique().tolist()
        )
    else:
        categories = ["All Categories"]

    if st.session_state.get("hs_ward") not in wards:
        st.session_state["hs_ward"] = "All Wards"
    if st.session_state.get("hs_category") not in categories:
        st.session_state["hs_category"] = "All Categories"
    if "hs_lookback" not in st.session_state:
        st.session_state["hs_lookback"] = config.HOTSPOT_LOOKBACK_DAYS

    c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.3, 0.6], gap="small")
    with c1:
        ward = st.selectbox("Highlight Ward (Historical)", wards, key="hs_ward")
    with c2:
        category = st.selectbox("Category Scope (Historical Only)", categories, key="hs_category")
    with c3:
        lookback = st.slider("Recent Window (Days)", 7, 90, key="hs_lookback")
    with c4:
        st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
        st.button("Reset", key="hs_reset", on_click=_reset_hotspot_filters, width="stretch")

    st.caption(
        "Historical volume score only — separate from the all-category ML forecast above. "
        "Merged ward names combine multiple zones."
    )

    quality_info = _inspect_location_quality(df)
    data = _compute_live_hotspot(
        df=df,
        selected_ward=ward,
        selected_category=category,
        lookback_days=int(lookback),
        quality_info=quality_info,
        is_demo=is_demo,
    )
    kpis, _ = _build_exec_hotspot_kpis_and_headline(
        data=data,
        selected_category=category,
        lookback_days=int(lookback),
        is_demo=is_demo,
    )
    render_minimal_kpi_row(kpis)
    if data["population_size"] == 0:
        render_simple_empty_state("No complaints matched the selected historical category scope.")
    elif data["all_scores_zero"]:
        render_simple_empty_state("All 4 synthetic demo wards have identical counts, so relative scores are all 0.0.")
    elif not data["can_compare"]:
        render_simple_empty_state("At least 2 wards with complaints are needed to show a relative ranking.")
    else:
        top10_res = _build_citywide_top10_ranking_chart(table_df=data["table_df"], lookback_days=int(lookback))
        st.markdown(f"**{top10_res['headline']}**")
        render_chart_or_empty(top10_res["fig"], empty_title="Relative ranking unavailable", height_px=300)
    render_data_table(
        data["table_df"],
        empty_title="No ward pressure scores computed",
        empty_message="Broaden historical filters or load a grievance dataset to view scores.",
    )


def render(df=None) -> None:
    """Route 04 Predict between minimal Executive View and full Analyst View."""
    if get_view_mode() != "Analyst":
        _render_executive_hotspot(df)
        return
    _render_analyst_hotspot(df)


def _render_analyst_hotspot(df=None) -> None:
    """Render the corrected Analyst View for Historical Complaint Pressure (Module 04)."""
    spec = PAGE_MAP["hotspot_risk"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = "Synthetic Demo Mode" if is_demo else ("Real Historical Data" if is_live else "Awaiting Data")

    # 1. Title & concise honest purpose
    render_page_header(
        spec.title,
        "Simulate all-category next-week ward complaints with the saved Ridge(alpha=10) model, plus separate historical complaint pressure analysis.",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    fc_ctx = _render_forecast_workspace(df=df, is_demo=is_demo, executive_mode=False)
    if fc_ctx.get("has_forecast"):
        pred_df = fc_ctx["pred_df"]
        with st.expander(f"All Forecast Locations ({len(pred_df):,})", expanded=False):
            full_table = pd.DataFrame(
                {
                    "Zone": pred_df[config.COL_ZONE].astype(str),
                    "Ward": pred_df[config.COL_WARD].astype(str),
                    "Eligible": pred_df["eligible"],
                    "Prior 8 Wks": pred_df["prior_8wk_available"],
                    "Prev 4-Wk Avg": pred_df["rolling_mean_4"].round(2),
                    "Predicted": pred_df["predicted_complaints"].round(2),
                    "Abs Change": pred_df["abs_change"].round(2),
                    "Growth": [
                        _format_growth_value(r["pct_growth"], bool(r["from_zero_baseline"]))
                        if bool(r["eligible"])
                        else "—"
                        for _, r in pred_df.iterrows()
                    ],
                    "Category": pred_df["category"].astype(str),
                    "Flags": pred_df["limitation_flags"].astype(str),
                }
            )
            render_data_table(full_table, empty_title="No forecast records available")
    _render_model_performance_expander(fc_ctx.get("metadata", {}))

    st.divider()
    st.markdown("### Historical Complaint Pressure Analysis *(Separate from ML Forecast)*")
    st.caption(
        "The controls below apply ONLY to historical complaint pressure scores (`compute_ward_neglect_scores`). "
        "They do not filter or retrain the all-category ML forecast above."
    )

    if not is_live:
        render_simple_empty_state(
            "No grievance dataset is loaded. Load cleaned_data.csv or enable Demo Mode in Settings."
        )
        render_investigation_transition("hotspot_risk")
        return

    required_cols = [config.COL_WARD, config.COL_CREATED_AT]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        render_simple_empty_state(
            f"Dataset is missing required column(s): {missing_cols}."
        )
        render_investigation_transition("hotspot_risk")
        return

    wards = ["All Wards"] + sorted(df[config.COL_WARD].dropna().astype(str).unique().tolist())
    if config.COL_CATEGORY in df.columns:
        categories = ["All Categories"] + sorted(
            df[config.COL_CATEGORY].dropna().astype(str).unique().tolist()
        )
    else:
        categories = ["All Categories"]

    # Guard session state values safely before rendering widgets.
    if st.session_state.get("hs_ward") not in wards:
        st.session_state["hs_ward"] = "All Wards"
    if st.session_state.get("hs_category") not in categories:
        st.session_state["hs_category"] = "All Categories"
    if "hs_lookback" not in st.session_state:
        st.session_state["hs_lookback"] = config.HOTSPOT_LOOKBACK_DAYS

    # 2. Filters (Forecast Horizon removed because it did not affect calculations)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.3, 0.6], gap="medium")
        with c1:
            ward = st.selectbox("Highlight Ward", wards, key="hs_ward")
        with c2:
            category = st.selectbox("Category Scope", categories, key="hs_category")
        with c3:
            lookback = st.slider(
                "Recent Window (Days)", 7, 90, key="hs_lookback"
            )
        with c4:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="hs_reset", on_click=_reset_hotspot_filters, width="stretch")

    if is_demo:
        st.info(
            "Demo mode contains 60 synthetic rows evenly split across 4 wards (15 each across 30 days). "
            "Switch off Demo Mode to view real historical complaint pressure scores."
        )

    quality_info = _inspect_location_quality(df)
    data = _compute_live_hotspot(
        df=df,
        selected_ward=ward,
        selected_category=category,
        lookback_days=int(lookback),
        quality_info=quality_info,
        is_demo=is_demo,
    )

    # 3. Scope, comparison population, investigation & data-quality disclosures
    if data["window_start"] is not None and data["window_end"] is not None:
        recent_range_text = (
            f"{data['window_start'].strftime('%Y-%m-%d')} to "
            f"{data['window_end'].strftime('%Y-%m-%d')}"
        )
    else:
        recent_range_text = "Unavailable"

    if quality_info["min_date"] is not None and quality_info["max_date"] is not None:
        full_range_text = (
            f"{quality_info['min_date'].strftime('%Y-%m-%d')} to "
            f"{quality_info['max_date'].strftime('%Y-%m-%d')}"
        )
    else:
        full_range_text = "Unavailable"

    st.caption(
        f"**Scope:** Category = **{category}** · Recent window = **last {int(lookback)} days** "
        f"({recent_range_text}) · Full history = **{full_range_text}** · "
        f"Comparison population = **{data['population_size']:,} ward labels** (citywide)."
    )

    # Explicit investigation context & manual override disclosure
    if is_investigation_active():
        inv_ctx = get_investigation_context()
        inv_ward = str(inv_ctx.get("ward", "")).strip()
        inv_zone = str(inv_ctx.get("zone", "")).strip()
        inv_cat = str(inv_ctx.get("category", "")).strip()

        override_parts = []
        if ward != "All Wards" and ward.strip().lower() != inv_ward.lower():
            override_parts.append(f"ward = {ward.title()}")
        if category != "All Categories" and inv_cat and category.strip().lower() != inv_cat.lower():
            override_parts.append(f"category = {category.title()}")
        if override_parts:
            st.caption(
                f"Manual override ({', '.join(override_parts)}) differs from the original investigation case above."
            )

        h_info = data.get("highlight_info")
        if h_info is not None and not h_info.get("not_found"):
            if h_info["is_merged"]:
                st.caption(
                    f"Investigation ward: **{inv_ward.title()}** ({inv_zone.title()} Zone) — "
                    f"⚠ Combined across **{h_info['zone_count']} zones** "
                    f"({', '.join(z.title() for z in h_info['zones_list'])}); "
                    "exact zone-specific rank is unavailable."
                )
            elif h_info["can_compare"]:
                st.caption(
                    f"Investigation ward: **{inv_ward.title()}** ({inv_zone.title()} Zone) · "
                    f"Score **{h_info['score']:.1f}/100** · "
                    f"Rank **#{h_info['position']} of {h_info['population_size']:,}** ward labels "
                    f"(total **{h_info['total_complaints']:,}**, recent **{h_info['recent_complaints']:,}**)."
                )
    elif ward != "All Wards":
        h_info = data.get("highlight_info")
        if h_info is not None and not h_info.get("not_found") and h_info["is_merged"]:
            st.caption(
                f"⚠ **{h_info['ward_name'].title()}** appears in **{h_info['zone_count']} zones** "
                f"({', '.join(z.title() for z in h_info['zones_list'])}). Records are merged by the "
                "backend, so no exact zone-specific rank is claimed."
            )

    # Compact data-quality disclosure (duplicate wards, inactive wards, partial final day, non-field rows)
    notes = []
    if quality_info["dup_ward_count"] > 0:
        notes.append(f"{quality_info['dup_ward_count']:,} ward names appear in multiple zones (merged)")
    if data["inactive_count"] > 0:
        notes.append(f"{data['inactive_count']:,} ward labels had 0 complaints in the last {int(lookback)} days")
    if quality_info["last_day_is_partial"] and quality_info["max_date"] is not None:
        last_dt_str = quality_info["max_date"].strftime("%Y-%m-%d %H:%M")
        notes.append(
            f"Final day may be partial (ends {last_dt_str}, {quality_info['last_day_count']:,} rows)"
        )
    non_field_total = quality_info["unknown_zone_rows"] + quality_info["bbmp_non_ward_rows"]
    if non_field_total > 0:
        notes.append(
            f"Includes {quality_info['unknown_zone_rows']:,} 'unknown' zone and "
            f"{quality_info['bbmp_non_ward_rows']:,} 'bbmp ho / non ward' rows"
        )
    if notes:
        st.caption("Data notes: " + " · ".join(notes) + ".")

    # Empty category scope guard
    if data["population_size"] == 0:
        render_simple_empty_state(
            "No complaints matched the selected category scope. Try selecting 'All Categories' or click Reset."
        )
        render_investigation_transition("hotspot_risk")
        return

    # 4. KPIs
    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    render_kpi_row(data["kpis"])
    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # 5. Key Findings
    with st.container(border=True):
        render_panel_header(
            "Key Findings",
            "Historical complaint pressure summary for the selected comparison population.",
        )
        render_findings_list(data["findings"])

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # 6. Historical Complaint Pressure Charts (Forecast Trajectory removed)
    sup_left, sup_right = st.columns([3, 2], gap="medium")
    with sup_left:
        with st.container(border=True):
            render_panel_header(
                "Which ward labels show the highest historical complaint pressure?",
                "Top 12 ward labels (plus highlighted ward if ranked lower) on a relative 0–100 volume scale.",
                tag="Synthetic Demo" if is_demo else "Historical Score",
            )
            rank_fig = build_horizontal_bar_chart(
                data["ward_rank_df"],
                label_col="Ward Label",
                value_col="Pressure Score",
                bar_color=THEME["risk_moderate"],
                height=300,
                x_title="Historical Complaint Pressure Score (0–100)",
            )
            render_chart_or_empty(
                rank_fig,
                empty_title="Relative ranking unavailable",
                empty_message="At least 2 wards with complaints (and varying counts) are needed.",
            )
            rk_insight, rk_helps, rk_action = _explain_ward_rank(data, lookback_days=int(lookback))
            render_chart_explanation(rk_insight, rk_helps, rk_action)
            render_how_calculated(
                [
                    "Uses MinMax scaling across all wards in the category scope: **40% total complaints + 40% recent complaints** (last N days) **+ 20% recent share**.",
                    "A selected ward is highlighted **after** scoring all wards, so the single-ward fallback score (`50.0`) is never used as a ward ranking.",
                ],
                limitations=[
                    "Measures relative historical complaint volume only—**not** neglect, service failure, or future risk.",
                    "Inactive legacy wards can still score moderately from old total volume, and newly split wards can be boosted by high recent share.",
                    "The backend currently groups by `Ward Name` alone without `Zone Name` and does not exclude `unknown` or `bbmp ho / non ward` records.",
                ],
            )

    with sup_right:
        with st.container(border=True):
            render_panel_header(
                "How are ward labels distributed across pressure tiers?",
                "Counts of High (≥70), Moderate (40–69.9), and Low (<40) relative volume tiers.",
                tag="Synthetic Demo" if is_demo else "Historical Score",
            )
            dist_fig = build_bar_chart(
                data["tier_dist_df"],
                x_col="Pressure Tier",
                y_col="Ward Count",
                color_col="Pressure Tier",
                color_map={
                    "High (≥70)": THEME["risk_critical"],
                    "Moderate (40–69.9)": THEME["risk_moderate"],
                    "Low (<40)": THEME["risk_low"],
                },
                height=300,
                x_title="Pressure Tier",
                y_title="Number of Ward Labels",
            )
            render_chart_or_empty(
                dist_fig,
                empty_title="Tier distribution unavailable",
                empty_message="Requires at least 2 wards to compare.",
            )
            ds_insight, ds_helps, ds_action = _explain_tier_dist(data)
            render_chart_explanation(ds_insight, ds_helps, ds_action)

    # Guided navigation
    render_investigation_transition("hotspot_risk")

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

    # 7. Supporting Records & Methodology
    table_df = data["table_df"]
    with st.expander(
        f"Supporting Ward Pressure Scores Table ({len(table_df):,} ward labels)",
        expanded=False,
    ):
        st.caption(
            "Rows with `Zones = N zones (merged)` combine multiple zones under the same `Ward Name`, "
            "so `Zone-Specific Rank` shows `Merged`."
        )
        render_data_table(
            table_df,
            empty_title="No ward pressure scores computed",
            empty_message="Broaden filters or load a grievance dataset to view scores.",
        )

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "`Historical Complaint Pressure Score` is calculated in `src/hotspot_predictor.py` using MinMax scaling: 40% total complaints, 40% recent complaints (last N days), and 20% recent share.",
            "Scores are always computed across all wards in the selected category scope before highlighting a selected or investigated ward.",
            "Saved ML forecasting uses the exported `Ridge(alpha=10)` pipeline in `models/hotspot_ridge_pipeline.joblib` on all-category weekly totals (never retrained on request).",
        ],
        limitations=[
            "Scores measure relative historical complaint volume only—not neglect, resolution quality, backlog severity, or future demand.",
            "Relative scores shift whenever the category filter or recent-day window changes.",
            "Identical ward names across multiple zones are combined by the backend; exact zone-specific ranks are unavailable for merged wards.",
            "Inactive wards (0 recent complaints), partial final days, and `unknown` / `bbmp ho / non ward` records remain in the backend calculation.",
        ],
    )
