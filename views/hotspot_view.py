"""Module 04: Civic Neglect & Hotspot Predictor page view."""

from typing import Any, Dict, Optional, Tuple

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
from components.explain import render_chart_explanation, render_how_calculated, safe_pct
from components.layout import render_page_header
from components.placeholders import render_data_table, render_methodology_section
from config import PAGE_MAP, THEME
from src.hotspot_predictor import compute_ward_neglect_scores


def _reset_hotspot_filters() -> None:
    """Reset Hotspot Predictor filters to defaults."""
    st.session_state["hs_ward"] = "All Wards"
    st.session_state["hs_category"] = "All Categories"
    st.session_state["hs_horizon"] = "Next 7 Days"
    st.session_state["hs_lookback"] = config.HOTSPOT_LOOKBACK_DAYS


def _explain_trajectory(
    trajectory_df: Optional[pd.DataFrame],
    horizon: str,
    is_live: bool,
    is_demo: bool,
) -> Tuple[str, str, str]:
    """Generate honest dynamic explanation for the trajectory chart."""
    how_it_helps = (
        "Comparing past observed complaint counts against forward predictions helps officers "
        "spot rising demand early and prepare field teams before backlogs build up."
    )
    if trajectory_df is None or trajectory_df.empty:
        return (
            "No live ML forecast trajectory is connected yet for the real dataset—only historical ward neglect risk scores are currently active.",
            how_it_helps,
            "Do not make decisions from missing forecasts. Use the Ward Neglect Risk Ranking chart below to review current complaint pressure, and connect trained Phase 4 forecasts here later.",
        )

    last_hist = trajectory_df["Historical"].dropna()
    last_pred = trajectory_df["Predicted"].dropna()
    if last_hist.empty or last_pred.empty:
        return (
            "Not enough overlapping historical and projected points to compare demand.",
            how_it_helps,
            "No forecast-based action can be recommended until valid predictions are available.",
        )

    prefix = "Illustrative preview only (not live model output): " if (is_demo or not is_live) else ""
    avg_pred = float(last_pred.mean())
    avg_hist = float(last_hist.mean())
    direction = "higher" if avg_pred > avg_hist else ("lower" if avg_pred < avg_hist else "flat compared")
    insight = (
        f"{prefix}Average projected demand over '{horizon}' is {avg_pred:,.1f}, which is "
        f"{direction} to the displayed historical average of {avg_hist:,.1f}."
    )
    action = (
        "Treat this trajectory strictly as a layout preview until backtested ML predictions are connected."
        if (is_demo or not is_live)
        else "Review staffing capacity for periods where projected demand exceeds recent history."
    )
    return insight, how_it_helps, action


def _explain_ward_rank(
    ward_rank_df: Optional[pd.DataFrame],
    lookback_days: int,
) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Ward Neglect Risk Ranking chart."""
    how_it_helps = (
        "Ranks wards on a single 0–100 score combining overall load, recent volume, and surge "
        "share so officers know which wards face the heaviest combined pressure."
    )
    if ward_rank_df is None or ward_rank_df.empty:
        return (
            "No wards matched the selected filters to compute neglect scores.",
            how_it_helps,
            "Broaden the Ward or Category filter to identify priority wards.",
        )

    sorted_df = ward_rank_df.sort_values("Neglect Score", ascending=False)
    top_ward = str(sorted_df.iloc[0]["Ward"])
    top_score = float(sorted_df.iloc[0]["Neglect Score"])
    n_shown = len(sorted_df)

    if n_shown == 1:
        insight = (
            f"Only 1 ward ('{top_ward}') is selected, so the backend assigns a neutral "
            f"midpoint score of {top_score:.1f}/100 (relative scaling requires 2+ wards)."
        )
        action = (
            "Select 'All Wards' to compare this ward fairly against other wards across the city."
        )
    else:
        second_score = float(sorted_df.iloc[1]["Neglect Score"])
        tie_note = " (tied for highest)" if abs(top_score - second_score) < 0.01 else ""
        insight = (
            f"'{top_ward}' ranks highest{tie_note} with a composite neglect score of "
            f"{top_score:.1f}/100 over the {lookback_days}-day lookback window."
        )
        action = (
            f"Review recent complaints and open backlog in '{top_ward}' first, keeping in mind "
            "that identical ward names in different zones are currently combined by the backend."
        )
    return insight, how_it_helps, action


def _explain_risk_dist(risk_dist_df: Optional[pd.DataFrame]) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Risk Level Distribution bar chart."""
    how_it_helps = (
        "Shows whether high-pressure complaints are concentrated in a small group of critical "
        "wards or spread across many wards, guiding focused vs citywide planning."
    )
    if risk_dist_df is None or risk_dist_df.empty:
        return (
            "No ward risk tier counts are available for the selected filters.",
            how_it_helps,
            "No tier-based intervention can be recommended from an empty selection.",
        )

    total_wards = int(risk_dist_df["Ward Count"].sum())
    if total_wards == 0:
        return (
            "Zero wards fall inside the selected filters.",
            how_it_helps,
            "Broaden filters to see the distribution across risk tiers.",
        )

    crit_rows = risk_dist_df[risk_dist_df["Risk Level"] == "Critical"]
    crit_cnt = int(crit_rows["Ward Count"].sum()) if not crit_rows.empty else 0
    crit_pct = safe_pct(crit_cnt, total_wards)

    top_idx = risk_dist_df["Ward Count"].idxmax()
    top_tier = str(risk_dist_df.loc[top_idx, "Risk Level"])
    top_cnt = int(risk_dist_df.loc[top_idx, "Ward Count"])

    insight = (
        f"Out of {total_wards:,} scored wards, {crit_cnt:,} ({crit_pct:.1f}%) are in the "
        f"Critical tier (score ≥ 70). The largest group is '{top_tier}' ({top_cnt:,} wards)."
    )
    if crit_cnt > 0:
        action = (
            f"Prioritise field verification for the {crit_cnt:,} Critical-tier ward(s) before "
            "addressing Moderate- and Low-tier wards."
        )
    else:
        action = (
            "No wards reached the Critical (≥ 70) tier for these filters. Monitor Moderate-tier "
            "wards for rising recent volume."
        )
    return insight, how_it_helps, action


def _compute_live_hotspot(
    df: pd.DataFrame,
    ward: str,
    category: str,
    lookback_days: int,
    horizon: str,
) -> Dict[str, Any]:
    """Run src/hotspot_predictor.py on filtered grievance data without changing scoring logic."""
    filtered = df
    if ward != "All Wards" and config.COL_WARD in filtered.columns:
        filtered = filtered[filtered[config.COL_WARD] == ward]
    if category != "All Categories" and config.COL_CATEGORY in filtered.columns:
        filtered = filtered[filtered[config.COL_CATEGORY] == category]

    scores_df = compute_ward_neglect_scores(filtered, lookback_days=lookback_days)
    if not scores_df.empty:
        scores_df = scores_df.copy()
        risk_levels = []
        for s in scores_df["neglect_score"]:
            if s >= 70:
                risk_levels.append("Critical")
            elif s >= 40:
                risk_levels.append("Moderate")
            else:
                risk_levels.append("Low")
        scores_df["Risk Level"] = risk_levels

    high_risk_count = int((scores_df["neglect_score"] >= 70).sum()) if not scores_df.empty else 0
    recent_total = int(scores_df["recent_complaints"].sum()) if not scores_df.empty else 0

    kpis = [
        {
            "label": "High-Risk Wards",
            "value": f"{high_risk_count:,}",
            "caption": "Wards scoring ≥ 70 on neglect composite (0–100)",
            "badge": "Count",
            "severity": "critical" if high_risk_count > 0 else "low",
        },
        {
            "label": "Scored Wards",
            "value": f"{len(scores_df):,}",
            "caption": "Ward labels evaluated across volume & surge share",
            "badge": "Wards",
        },
        {
            "label": "Recent Window Volume",
            "value": f"{recent_total:,}",
            "caption": f"Complaints in last {lookback_days} days",
            "badge": "Complaints",
        },
        {
            "label": "Forecast Horizon",
            "value": horizon,
            "caption": "Target outlook window (ML model pending Phase 4)",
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

    # Keep trajectory empty on real data until trained ML forecasts are integrated.
    trajectory_df = pd.DataFrame(columns=["Period", "Historical", "Predicted"])

    findings = []
    if not scores_df.empty:
        top_row = scores_df.iloc[0]
        findings.append(
            {
                "title": f"Highest Neglect Score: {top_row[config.COL_WARD]} ({top_row['neglect_score']:.1f}/100)",
                "severity": "critical" if top_row["neglect_score"] >= 70 else "moderate",
                "explanation": (
                    f"Recorded {int(top_row['recent_complaints']):,} complaints in the last "
                    f"{lookback_days} days out of {int(top_row['total_complaints']):,} total complaints."
                ),
                "evidence": "Historical composite score (40% total volume, 40% recent volume, 20% recent share)",
            }
        )
    else:
        findings.append(
            {
                "title": "No Wards Scored for Active Filters",
                "severity": "info",
                "explanation": "Try broadening the Ward or Category selection to score wards.",
                "evidence": "Engine: src/hotspot_predictor.py",
            }
        )

    findings.append(
        {
            "title": "Forward ML Predictions Not Connected Yet",
            "severity": "info",
            "explanation": (
                "No fabricated accuracy or confidence scores are shown. The current page displays "
                "historical composite risk scores while future weekly forecasting awaits Phase 4."
            ),
            "evidence": "Model evaluation metrics (MAE / RMSE / intervals) remain blank until backtesting",
        }
    )

    return {
        "kpis": kpis,
        "trajectory_df": trajectory_df,
        "ward_rank_df": ward_rank_df,
        "risk_dist_df": risk_dist_df,
        "table_df": scores_df,
        "findings": findings[:3],
    }


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the Civic Neglect & Hotspot Predictor page."""
    spec = PAGE_MAP["hotspot_risk"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = "Synthetic Demo Mode" if is_demo else ("Real Historical Data" if is_live else "Awaiting Data")

    # 1. Title & 2. Purpose
    render_page_header(
        spec.title,
        "Helps officers identify wards under heavy recent complaint pressure and clearly separates historical risk scores from future ML forecasts.",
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

    # 3. Filters with Reset
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.05, 1.15, 1.0, 1.1, 0.55], gap="medium")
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
        with c5:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", key="hs_reset", on_click=_reset_hotspot_filters, width="stretch")

    data = (
        _compute_live_hotspot(df, ward, category, lookback, horizon)
        if is_live
        else get_hotspot_demo_data(horizon)
    )

    # 4. KPIs
    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Key Findings
    with st.container(border=True):
        render_panel_header("Key Findings", "Plain-English summary of current neglect scoring and forecast readiness.")
        render_findings_list(data.get("findings"))

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 6. Visualizations with Explainability
    with st.container(border=True):
        render_panel_header(
            "How does past complaint demand compare with predicted future demand?",
            f"Shows observed history (solid navy) alongside projected demand (dashed blue) for the '{horizon}' horizon once a trained forecast model is connected.",
            tag="Forecast Pending" if (is_live and not is_demo) else "Illustrative Slot",
        )
        traj_df = data.get("trajectory_df")
        traj_fig = build_forecast_chart(
            traj_df,
            x_col="Period",
            actual_col="Historical",
            pred_col="Predicted",
            height=265,
            x_title="Period",
            y_title="Complaints",
        )
        render_chart_or_empty(
            traj_fig,
            empty_title="Live ML forecast trajectory not connected yet",
            empty_message="Real historical data is never replaced with fake predictions. Train and connect the Phase 4 model to populate this forward trajectory.",
            height_px=210,
        )
        tr_insight, tr_helps, tr_action = _explain_trajectory(
            traj_df, horizon=horizon, is_live=is_live, is_demo=is_demo
        )
        render_chart_explanation(tr_insight, tr_helps, tr_action)
        render_how_calculated(
            [
                "Historical line shows observed weekly complaints; projected line is reserved for out-of-sample ML predictions.",
                "Model accuracy (MAE, RMSE) and uncertainty intervals will only appear after backtesting is completed.",
            ],
            limitations=[
                "Forecasting models have not been trained yet in this dashboard, so no confidence scores or accuracy percentages are displayed.",
            ],
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    sup_left, sup_right = st.columns([3, 2], gap="medium")
    with sup_left:
        with st.container(border=True):
            render_panel_header(
                "Which wards currently face the highest neglect risk score?",
                "Horizontal bars rank up to 12 wards using the 0–100 historical composite score (longer bar = higher relative pressure).",
                tag="Live Engine" if is_live else "Illustrative",
            )
            rank_df = data.get("ward_rank_df")
            rank_fig = build_horizontal_bar_chart(
                rank_df,
                label_col="Ward",
                value_col="Neglect Score",
                bar_color=THEME["risk_moderate"],
                height=280,
                x_title="Composite Neglect Score (0–100)",
            )
            render_chart_or_empty(rank_fig, empty_title="Ward risk ranking unavailable")
            rk_insight, rk_helps, rk_action = _explain_ward_rank(rank_df, lookback_days=lookback)
            render_chart_explanation(rk_insight, rk_helps, rk_action)
            render_how_calculated(
                [
                    "Uses MinMax scaling across scored wards: **40% total volume + 40% recent volume** (last N days) **+ 20% recent share**.",
                    "A single selected ward always scores `50.0` because MinMax scaling needs at least 2 wards to compare.",
                ],
                limitations=[
                    "This is a historical pressure score, **not** a future forecast probability.",
                    "The backend currently groups by `Ward Name` alone without `Zone Name` and does not exclude `unknown` or `bbmp ho` records.",
                ],
            )

    with sup_right:
        with st.container(border=True):
            render_panel_header(
                "How are wards distributed across risk tiers?",
                "Counts how many wards fall into Critical (≥70), Moderate (40–69.9), and Low (<40) risk tiers.",
                tag="Live Engine" if is_live else "Illustrative",
            )
            dist_df = data.get("risk_dist_df")
            dist_fig = build_bar_chart(
                dist_df,
                x_col="Risk Level",
                y_col="Ward Count",
                color_col="Risk Level",
                color_map={
                    "Critical": THEME["risk_critical"],
                    "Moderate": THEME["risk_moderate"],
                    "Low": THEME["risk_low"],
                },
                height=280,
                x_title="Risk Tier",
                y_title="Number of Wards",
            )
            render_chart_or_empty(dist_fig, empty_title="Risk distribution unavailable")
            ds_insight, ds_helps, ds_action = _explain_risk_dist(dist_df)
            render_chart_explanation(ds_insight, ds_helps, ds_action)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 7. Supporting Evidence (Evaluation Slots + Table inside expanders)
    with st.expander("Model Evaluation & Backtest Status (Pending Phase 4)", expanded=False):
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Backtest MAE", "Not Run")
        m2.metric("Backtest RMSE", "Not Run")
        m3.metric("Uncertainty Interval", "Not Run")
        m4.metric("Current Mode", "Historical Score" if is_live else "Preview")
        st.caption(
            "Backtest error metrics will be shown only after a real ML model is trained and evaluated out-of-sample."
        )

    table_df = data.get("table_df")
    with st.expander(f"Supporting Ward Scores Table ({len(table_df) if table_df is not None else 0:,} wards)", expanded=False):
        render_data_table(
            table_df,
            empty_title="No hotspot scores computed",
            empty_message="Load a dataset in data/ to score wards in `src/hotspot_predictor.py`.",
        )

    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "Ward scoring in `src/hotspot_predictor.py` combines MinMax-scaled total volume (40%), recent window volume (40%), and recent surge share (20%).",
            "Future weekly complaint forecasting is prepared separately in `notebooks/hotspot_predictor.ipynb` (currently through Phase 3 Feature Engineering).",
        ],
        limitations=[
            "Scores are relative across the selected wards and change when filters change.",
            "No fabricated accuracy, confidence scores, or future predictions are displayed.",
            "Identical ward names appearing in different zones are currently combined inside `src/hotspot_predictor.py`.",
        ],
    )
