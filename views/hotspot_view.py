"""Module 04: Civic Neglect & Hotspot Predictor page view."""

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from components.cards import render_findings_list, render_kpi_row, render_panel_header
from components.charts import (
    build_bar_chart,
    build_forecast_chart,
    build_horizontal_bar_chart,
    render_chart_or_empty,
)
from components.demo_data import DEMO_CATEGORIES, DEMO_WARDS, get_hotspot_demo_data
from components.layout import render_page_header
from components.placeholders import render_data_table, render_methodology_section
from config import PAGE_MAP, THEME
from src.hotspot_predictor import compute_ward_neglect_scores


def _compute_live_hotspot(
    df: pd.DataFrame,
    ward: str,
    category: str,
    lookback_days: int,
    horizon: str,
) -> Dict[str, Any]:
    """Run src/hotspot_predictor.py on filtered grievance data without unnecessary full copies."""
    filtered = df
    if ward != "All Wards" and config.COL_WARD in filtered.columns:
        filtered = filtered[filtered[config.COL_WARD] == ward]
    if category != "All Categories" and config.COL_CATEGORY in filtered.columns:
        filtered = filtered[filtered[config.COL_CATEGORY] == category]

    scores_df = compute_ward_neglect_scores(filtered, lookback_days=lookback_days)
    if not scores_df.empty:
        scores_df = scores_df.copy()
        scores_df["Risk Level"] = scores_df["neglect_score"].apply(
            lambda s: "Critical" if s >= 70 else ("Moderate" if s >= 40 else "Low")
        )

    high_risk_count = int((scores_df["neglect_score"] >= 70).sum()) if not scores_df.empty else 0
    recent_total = int(scores_df["recent_complaints"].sum()) if not scores_df.empty else 0

    kpis = [
        {
            "label": "High-Risk Wards",
            "value": f"{high_risk_count:,}",
            "caption": "Wards scoring >= 70 on neglect composite",
            "badge": "Live Engine",
            "severity": "critical" if high_risk_count > 0 else "low",
        },
        {
            "label": "Scored Wards",
            "value": f"{len(scores_df):,}",
            "caption": "Wards evaluated across volume & surge momentum",
            "badge": "Live Engine",
        },
        {
            "label": "Recent Window Volume",
            "value": f"{recent_total:,}",
            "caption": f"Complaints in last {lookback_days} days",
            "badge": "Live Engine",
        },
        {
            "label": "Forecast Horizon",
            "value": horizon,
            "caption": "Configured outlook window",
            "badge": "Configured",
        },
    ]

    ward_rank_df = (
        scores_df[[config.COL_WARD, "neglect_score"]].head(12).rename(
            columns={config.COL_WARD: "Ward", "neglect_score": "Neglect Score"}
        )
        if not scores_df.empty
        else pd.DataFrame(columns=["Ward", "Neglect Score"])
    )

    risk_dist_df = (
        scores_df["Risk Level"]
        .value_counts()
        .reindex(["Critical", "Moderate", "Low"], fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Ward Count")
        if not scores_df.empty
        else pd.DataFrame(columns=["Risk Level", "Ward Count"])
    )

    # Do not substitute synthetic forecast data when real historical data is active.
    trajectory_df = pd.DataFrame(columns=["Period", "Historical", "Predicted"])

    findings = [
        {
            "title": (
                f"Top Neglect Score: {scores_df.iloc[0][config.COL_WARD]} ({scores_df.iloc[0]['neglect_score']:.1f})"
                if not scores_df.empty
                else "No Wards Scored"
            ),
            "severity": "moderate" if not scores_df.empty else "info",
            "explanation": (
                f"Scored {len(scores_df)} wards using {lookback_days}-day surge lookback "
                "(40% total volume, 40% recent volume, 20% surge share)."
            ),
            "evidence": "Engine: src/hotspot_predictor.py",
        }
    ]

    return {
        "kpis": kpis,
        "trajectory_df": trajectory_df,
        "ward_rank_df": ward_rank_df,
        "risk_dist_df": risk_dist_df,
        "table_df": scores_df,
        "findings": findings,
    }


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Civic Neglect & Hotspot Predictor page."""
    spec = PAGE_MAP["hotspot_risk"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = "Synthetic Demo Mode" if is_demo else ("Real Historical Data" if is_live else "Awaiting Data")

    render_page_header(
        spec.title,
        spec.subtitle,
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    wards = (
        ["All Wards"] + sorted(df[config.COL_WARD].dropna().astype(str).unique().tolist())
        if is_live and config.COL_WARD in df.columns
        else DEMO_WARDS
    )
    categories = (
        ["All Categories"] + sorted(df[config.COL_CATEGORY].dropna().astype(str).unique().tolist())
        if is_live and config.COL_CATEGORY in df.columns
        else DEMO_CATEGORIES
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            ward = st.selectbox("Ward", wards, key="hs_ward")
        with c2:
            category = st.selectbox("Category", categories, key="hs_category")
        with c3:
            horizon = st.selectbox(
                "Forecast Horizon", ["Next 7 Days", "Next 30 Days", "Next 60 Days"], key="hs_horizon"
            )
        with c4:
            lookback = st.slider(
                "Surge Lookback (Days)", 7, 90, config.HOTSPOT_LOOKBACK_DAYS, key="hs_lookback"
            )

    data = (
        _compute_live_hotspot(df, ward, category, lookback, horizon)
        if is_live
        else get_hotspot_demo_data(horizon)
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Historical vs. Projected Complaint Trajectory",
            "Illustrative forward trajectory slot alongside ward neglect scoring.",
            tag="Illustrative Slot",
        )
        traj_fig = build_forecast_chart(
            data.get("trajectory_df"),
            x_col="Period",
            actual_col="Historical",
            pred_col="Predicted",
            height=265,
        )
        render_chart_or_empty(traj_fig, empty_title="Forecast trajectory unavailable")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    sup_left, sup_right = st.columns([3, 2], gap="medium")
    with sup_left:
        with st.container(border=True):
            render_panel_header(
                "Ward Neglect Risk Ranking",
                "Composite neglect score across wards (0–100).",
                tag="Live Engine" if is_live else "Illustrative",
            )
            rank_fig = build_horizontal_bar_chart(
                data.get("ward_rank_df"),
                label_col="Ward",
                value_col="Neglect Score",
                bar_color=THEME["risk_moderate"],
                height=250,
                x_title="Neglect Score",
            )
            render_chart_or_empty(rank_fig, empty_title="Ward risk ranking unavailable")

    with sup_right:
        with st.container(border=True):
            render_panel_header(
                "Risk Level Distribution",
                "Ward counts across risk tiers.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            dist_fig = build_bar_chart(
                data.get("risk_dist_df"),
                x_col="Risk Level",
                y_col="Ward Count",
                color_col="Risk Level",
                color_map={
                    "Critical": THEME["risk_critical"],
                    "Moderate": THEME["risk_moderate"],
                    "Low": THEME["risk_low"],
                },
                height=250,
                y_title="Wards",
            )
            render_chart_or_empty(dist_fig, empty_title="Risk distribution unavailable")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Model Evaluation & Forecast Uncertainty",
            "Placeholder slots for backtest error metrics and prediction intervals.",
            tag="Pending Backtest",
        )
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Backtest MAE", "—")
        m2.metric("Backtest RMSE", "—")
        m3.metric("Uncertainty Interval", "—")
        m4.metric("Scoring Mode", "Composite Momentum" if is_live else "Not Run")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header(
            "Emerging Hotspots",
            "Ranked ward neglect risk metrics.",
            tag="Live Output" if is_live else "Pending Data",
        )
        render_data_table(
            data.get("table_df"),
            empty_title="No hotspot scores computed",
            empty_message="Load a dataset in data/ to score wards in `src/hotspot_predictor.py`.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_panel_header("Intelligence Findings", "Predicted hotspot signals.")
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Ward scoring in `src/hotspot_predictor.py` combines MinMax-scaled total volume, recent window volume, and surge share.",
        ],
        limitations=[
            "Scores depend on historical reporting consistency and do not account for sudden external shocks.",
        ],
    )
