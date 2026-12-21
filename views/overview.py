"""Intelligence Overview page view — Hero + Asymmetric Bento Grid."""

from html import escape
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from components.cards import render_findings_list, render_kpi_row, render_panel_header
from components.charts import (
    build_heatmap,
    build_horizontal_bar_chart,
    build_line_chart,
    render_chart_or_empty,
)
from components.demo_data import get_chronic_loop_demo_data, get_overview_demo_data
from components.icons import get_icon_svg
from components.placeholders import render_gis_placeholder, render_methodology_section
from config import ANALYTICAL_MODULES, THEME
from src.chronic_loop import detect_chronic_loops, estimate_loop_waste
from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results


def _navigate_to(page_key: str) -> None:
    """Switch active page via session state and query params."""
    st.session_state["active_page"] = page_key
    st.query_params["page"] = page_key
    st.rerun()


def _build_live_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute live overview metrics and charts from cleaned grievance DataFrame."""
    loops_df = detect_chronic_loops(df)
    waste_summary = estimate_loop_waste(loops_df)
    audited_df = audit_resolution_remarks(df)
    audit_summary = summarize_audit_results(audited_df)

    ward_count = int(df[config.COL_WARD].nunique()) if config.COL_WARD in df.columns else 0
    cat_count = int(df[config.COL_CATEGORY].nunique()) if config.COL_CATEGORY in df.columns else 0
    id_count = (
        int(df[config.COL_COMPLAINT_ID].nunique())
        if config.COL_COMPLAINT_ID in df.columns
        else len(df)
    )

    kpis = [
        {
            "label": "Unique Complaint IDs",
            "value": f"{id_count:,}",
            "caption": f"Target dataset scale: {config.EXPECTED_RECORD_COUNT:,}",
            "badge": "Loaded",
        },
        {
            "label": "Ward Labels",
            "value": f"{ward_count:,}",
            "caption": "Distinct municipal wards in active dataset",
            "badge": "Loaded",
        },
        {
            "label": "Complaint Categories",
            "value": f"{cat_count:,}",
            "caption": "Primary grievance taxonomies",
            "badge": "Loaded",
        },
        {
            "label": "Audit Review Rate",
            "value": f"{audit_summary['flag_rate_pct']:.1f}%",
            "caption": f"{int(audit_summary['flagged_records']):,} closures flagged for review",
            "badge": "Live Audit",
            "severity": "moderate" if audit_summary["flag_rate_pct"] >= 10 else "low",
        },
    ]

    activity_df = pd.DataFrame(columns=["Month", "Complaints"])
    if config.COL_CREATED_AT in df.columns:
        ts = df[config.COL_CREATED_AT].dropna()
        if not ts.empty:
            activity_df = (
                ts.dt.to_period("D")
                .astype(str)
                .value_counts()
                .sort_index()
                .rename_axis("Month")
                .reset_index(name="Complaints")
            )

    categories_df = pd.DataFrame(columns=["Category", "Count"])
    if config.COL_CATEGORY in df.columns:
        categories_df = (
            df[config.COL_CATEGORY]
            .value_counts()
            .head(8)
            .rename_axis("Category")
            .reset_index(name="Count")
        )

    chronic_heatmap = pd.DataFrame()
    if not loops_df.empty:
        top_pairs = loops_df.copy()
        top_pairs["Cluster"] = (
            top_pairs[config.COL_WARD].astype(str)
            + " · "
            + top_pairs[config.COL_CATEGORY].astype(str)
        )
        top_pairs["Window"] = top_pairs["window_start"].dt.strftime("%Y-%m-%d")
        chronic_heatmap = top_pairs.pivot_table(
            index="Cluster",
            columns="Window",
            values="repeat_count",
            aggfunc="sum",
            fill_value=0,
        ).head(8)

    findings = [
        {
            "title": f"{int(waste_summary['total_loops']):,} Chronic Loops Identified",
            "severity": "moderate" if waste_summary["total_loops"] > 0 else "low",
            "explanation": (
                f"Detected {int(waste_summary['avoidable_tickets']):,} repeat tickets inside "
                f"{config.CHRONIC_LOOP_WINDOW_DAYS}-day windows across ward-category clusters."
            ),
            "evidence": f"Est. exposure: INR {waste_summary['estimated_waste_inr']:,.0f} (assumption-based)",
        },
        {
            "title": f"{int(audit_summary['flagged_records']):,} Closures Flagged for Review",
            "severity": "critical" if audit_summary["flag_rate_pct"] >= 20 else "moderate",
            "explanation": (
                "Flagged records exhibit short/generic staff remarks or near-instant closure "
                "turnaround times requiring administrative inspection."
            ),
            "evidence": f"Flag rate: {audit_summary['flag_rate_pct']:.2f}% of {int(audit_summary['total_records']):,} records",
        },
    ]

    return {
        "kpis": kpis,
        "activity_df": activity_df,
        "categories_df": categories_df,
        "findings": findings,
        "chronic_spotlight": {
            "heatmap_df": chronic_heatmap,
            "total_loops": f"{int(waste_summary['total_loops']):,}",
            "avoidable": f"{int(waste_summary['avoidable_tickets']):,}",
            "exposure": f"INR {waste_summary['estimated_waste_inr']:,.0f}",
        },
    }


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly without extra whitespace."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def _render_hero_section(is_live: bool, record_count: int) -> None:
    """Render compact technical hero banner."""
    corpus_status = f"{record_count:,} Loaded" if is_live else "Awaiting CSV"
    geo_status = "Connected" if config.WARD_GEOJSON_PATH.exists() else "Pending GeoJSON"

    st.html(
        _compact_html(
            f"""
            <section class="ca-hero">
                <div class="ca-hero-content">
                    <div class="ca-hero-eyebrow">
                        {get_icon_svg("grid", color="#38BDF8", size=13)}
                        <span>MUNICIPAL INTELLIGENCE SYSTEM</span>
                    </div>
                    <h1 class="ca-hero-title">From Grievances to Intelligence.</h1>
                    <p class="ca-hero-subtitle">
                        Identify recurring civic failures, uncover resolution risks, and prioritize municipal interventions.
                    </p>
                </div>
                <div class="ca-hero-meta">
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Target Corpus</div>
                        <div class="ca-hero-stat-val">~1.31M Records</div>
                    </div>
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Active Dataset</div>
                        <div class="ca-hero-stat-val">{corpus_status}</div>
                    </div>
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Active Engines</div>
                        <div class="ca-hero-stat-val">05 Modules</div>
                    </div>
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Spatial Layer</div>
                        <div class="ca-hero-stat-val">{geo_status}</div>
                    </div>
                </div>
            </section>
            """
        )
    )


def _render_module_previews() -> None:
    """Render compact bento previews for the five analytical modules (01-05)."""
    st.html('<div class="ca-section-label">Analytical Modules Registry · 01 — 05</div>')
    cols = st.columns(len(ANALYTICAL_MODULES), gap="small")
    for idx, mod in enumerate(ANALYTICAL_MODULES):
        card_cls = "ca-mod-card ca-mod-card--hero" if mod.is_hero_module else "ca-mod-card"
        icon_html = get_icon_svg(
            mod.icon_key, color="#38BDF8" if mod.is_hero_module else "#94A3B8", size=16
        )
        with cols[idx]:
            st.html(
                _compact_html(
                    f"""
                    <div class="{card_cls}">
                        <div class="ca-mod-top">
                            <span class="ca-mod-num">{escape(mod.module_num or '')}</span>
                            {icon_html}
                        </div>
                        <div>
                            <div class="ca-mod-title">{escape(mod.title)}</div>
                            <div class="ca-mod-desc">{escape(mod.subtitle)}</div>
                        </div>
                    </div>
                    """
                )
            )
            if st.button(
                f"Open {mod.module_num} →",
                key=f"overview_open_{mod.key}",
                type="secondary",
                width="stretch",
            ):
                _navigate_to(mod.key)


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the redesigned Intelligence Overview dashboard."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    data = _build_live_overview(df) if is_live else get_overview_demo_data()
    spotlight_tag = (
        "Synthetic Demo"
        if is_demo
        else ("Real Historical Data" if is_live else "Illustrative Preview")
    )
    chronic_spot = (
        data["chronic_spotlight"]
        if is_live
        else {
            "heatmap_df": get_chronic_loop_demo_data().get("heatmap_df"),
            "total_loops": "—",
            "avoidable": "—",
            "exposure": "—",
        }
    )

    # 1. Compact Hero Section
    _render_hero_section(is_live=is_live, record_count=len(df) if is_live else 0)

    # 2. Refined KPI Strip
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 3. Primary Asymmetric Bento Row (7 : 5)
    bento_left, bento_right = st.columns([7, 5], gap="medium")

    with bento_left:
        with st.container(border=True):
            st.html(
                _compact_html(
                    f"""
                    <div class="ca-spotlight-banner">
                        <div>
                            <div class="ca-spotlight-eyebrow">
                                {get_icon_svg("loop", color="#38BDF8", size=14)}
                                <span>MODULE 01 · HERO ENGINE SPOTLIGHT</span>
                            </div>
                            <h2 class="ca-spotlight-title">Chronic Loop &amp; Waste Estimator</h2>
                            <p class="ca-spotlight-desc">
                                Surfaces ward-category failure loops that repeatedly resurface after closure,
                                paired with configurable maintenance expenditure exposure bands.
                            </p>
                        </div>
                        <span class="ca-panel-tag">{spotlight_tag}</span>
                    </div>
                    <div class="ca-spotlight-stats">
                        <div class="ca-mini-stat">
                            <div class="ca-mini-stat-label">Flagged Loops</div>
                            <div class="ca-mini-stat-val">{escape(chronic_spot['total_loops'])}</div>
                        </div>
                        <div class="ca-mini-stat">
                            <div class="ca-mini-stat-label">Repeat Tickets</div>
                            <div class="ca-mini-stat-val">{escape(chronic_spot['avoidable'])}</div>
                        </div>
                        <div class="ca-mini-stat">
                            <div class="ca-mini-stat-label">Est. Exposure</div>
                            <div class="ca-mini-stat-val">{escape(chronic_spot['exposure'])}</div>
                        </div>
                    </div>
                    """
                )
            )
            spotlight_fig = build_heatmap(chronic_spot.get("heatmap_df"), height=330)
            render_chart_or_empty(
                spotlight_fig,
                empty_title="No chronic loops flagged in active selection",
                empty_message="Adjust window or threshold in Module 01 to inspect ward-category loops.",
                height_px=310,
            )
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            btn_col, note_col = st.columns([1.4, 2.6], gap="medium")
            with btn_col:
                if st.button(
                    "Inspect Module 01 →",
                    key="spotlight_open_chronic",
                    type="secondary",
                    width="stretch",
                ):
                    _navigate_to("chronic_loop")
            with note_col:
                st.caption(
                    "Maintenance exposure figures are assumption-based indicators, not audited municipal spending."
                )

    with bento_right:
        with st.container(border=True):
            render_panel_header(
                "Complaint Activity",
                "Grievance trajectory across the observation window.",
                tag="Aggregated" if is_live else "Illustrative",
                icon_key="lead_lag",
            )
            activity_fig = build_line_chart(
                data.get("activity_df"),
                x_col="Month",
                y_col="Complaints",
                series_name="Complaints",
                line_color=THEME["accent"],
                height=185,
                y_title="Volume",
            )
            render_chart_or_empty(
                activity_fig,
                empty_title="Complaint activity unavailable",
                empty_message="Timestamped complaint counts will render once loaded.",
                height_px=180,
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            render_panel_header(
                "Top Complaint Categories",
                "Highest-volume grievance categories.",
                tag="Aggregated" if is_live else "Illustrative",
                icon_key="grid",
            )
            cat_fig = build_horizontal_bar_chart(
                data.get("categories_df"),
                label_col="Category",
                value_col="Count",
                bar_color=THEME["accent_muted"],
                height=195,
                x_title="Complaints",
            )
            render_chart_or_empty(
                cat_fig,
                empty_title="Category distribution unavailable",
                empty_message="Category totals will render once dataset is loaded.",
                height_px=185,
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 4. Secondary Asymmetric Bento Row (5 : 7)
    sec_left, sec_right = st.columns([5, 7], gap="medium")

    with sec_left:
        with st.container(border=True):
            render_panel_header(
                "Intelligence Findings",
                "Cross-engine anomaly and signal slots.",
                tag="Live Signals" if is_live else "Placeholders",
                icon_key="audit",
            )
            render_findings_list(data.get("findings"))

    with sec_right:
        with st.container(border=True):
            render_panel_header(
                "Geospatial Intelligence",
                "Ward-level spatial intelligence layer.",
                tag="GeoJSON Ready" if config.WARD_GEOJSON_PATH.exists() else "Pending GeoJSON",
                icon_key="map",
            )
            render_gis_placeholder(
                title="Geographical Boundary Integration Pending"
                if not config.WARD_GEOJSON_PATH.exists()
                else "GeoJSON Detected — Open GIS Map",
                message=(
                    "No verified ward boundary GeoJSON is currently loaded. "
                    "Fake or approximated boundaries are intentionally omitted."
                    if not config.WARD_GEOJSON_PATH.exists()
                    else "Ward boundary GeoJSON is available. Open the GIS Map view to inspect spatial overlays."
                ),
                integration_hint=f"Path: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}",
                min_height_px=285,
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Compact Previews of the Five Analytical Modules (01-05)
    _render_module_previews()

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # 6. Methodology & Prototype Scope
    render_methodology_section(
        "Methodology & Prototype Scope",
        methodology_points=[
            "Overview bento panels consume pre-aggregated summaries or live dataset aggregations from `src/`.",
            "Modules 01–05 separate UI presentation from backend computation inside `src/`.",
        ],
        limitations=[
            "When no dataset is loaded, panels labeled 'Illustrative' communicate layout only and are not verified findings.",
            "CivicAudit AI is an independent research prototype and is not affiliated with BBMP or any government authority.",
        ],
    )
