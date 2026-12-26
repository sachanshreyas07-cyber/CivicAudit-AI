"""Intelligence Overview page view — clean municipal decision-support home."""

from html import escape
from typing import Any, Dict, Optional, Tuple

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
from components.explain import render_chart_explanation, render_how_calculated, safe_pct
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


def _explain_heatmap(heatmap_df: Optional[pd.DataFrame], is_live: bool) -> Tuple[str, str, str]:
    """Generate dynamic explanation for the Chronic Loop spotlight heatmap."""
    how_it_helps = (
        "Highlights which ward-and-category pairs repeatedly report complaints across multiple "
        "time windows so teams can spot persistent issues instead of isolated incidents."
    )
    if heatmap_df is None or heatmap_df.empty:
        return (
            "No recurring ward-category clusters were detected in the active dataset.",
            how_it_helps,
            "No targeted repeat-issue inspection can be recommended from this overview alone.",
        )

    # Find the highest single cluster total and highest single window cell
    cluster_totals = heatmap_df.sum(axis=1)
    top_cluster = str(cluster_totals.idxmax())
    top_cluster_val = int(cluster_totals.max())

    max_cell_val = int(heatmap_df.values.max())
    row_idx, col_idx = (heatmap_df == max_cell_val).stack().idxmax()

    prefix = "" if is_live else "Illustrative preview only: "
    insight = (
        f"{prefix}'{top_cluster}' shows the highest displayed repeat volume "
        f"({top_cluster_val:,} repeat tickets across shown windows), peaking at "
        f"{max_cell_val:,} in the window starting {col_idx}."
    )
    action = (
        f"Open Module 01 (Chronic Loop) to inspect '{top_cluster}' and verify whether "
        "these tickets reflect the same physical asset or separate incidents."
    )
    return insight, how_it_helps, action


def _explain_activity(activity_df: Optional[pd.DataFrame], is_live: bool) -> Tuple[str, str, str]:
    """Generate dynamic explanation for the Complaint Activity line chart."""
    how_it_helps = (
        "Helps officers see overall complaint volume changes over time, spot sudden spikes, "
        "and judge whether recent demand is unusually high or low."
    )
    if activity_df is None or activity_df.empty or "Complaints" not in activity_df.columns:
        return (
            "No timestamped complaint activity is available to display.",
            how_it_helps,
            "Load cleaned grievance data with valid dates before evaluating volume trends.",
        )

    peak_idx = activity_df["Complaints"].idxmax()
    peak_label = str(activity_df.loc[peak_idx, "Month"])
    peak_val = int(activity_df.loc[peak_idx, "Complaints"])
    avg_val = float(activity_df["Complaints"].mean())

    prefix = "" if is_live else "Illustrative preview only: "
    insight = (
        f"{prefix}Average volume is {avg_val:,.1f} complaints per shown period, peaking at "
        f"{peak_val:,} on {peak_label} across {len(activity_df):,} periods."
    )
    action = (
        f"Check what drove the spike around {peak_label} and use Module 05 (Resource Optimizer) "
        "if similar surges are still unresolved."
    )
    return insight, how_it_helps, action


def _explain_categories(
    categories_df: Optional[pd.DataFrame],
    total_records: int,
    is_live: bool,
) -> Tuple[str, str, str]:
    """Generate dynamic explanation for the Top Complaint Categories bar chart."""
    how_it_helps = (
        "Shows which civic service areas carry the largest share of citizen complaints "
        "so leadership knows which departments face the heaviest workload."
    )
    if categories_df is None or categories_df.empty or "Count" not in categories_df.columns:
        return (
            "No complaint category totals are available to display.",
            how_it_helps,
            "No department-level priority can be recommended without category data.",
        )

    sorted_df = categories_df.sort_values("Count", ascending=False)
    top_cat = str(sorted_df.iloc[0]["Category"])
    top_count = int(sorted_df.iloc[0]["Count"])
    denom = total_records if total_records > 0 else int(sorted_df["Count"].sum())
    share_pct = safe_pct(top_count, denom)

    prefix = "" if is_live else "Illustrative preview only: "
    insight = (
        f"{prefix}'{top_cat}' is the largest category with {top_count:,} complaints "
        f"({share_pct:.1f}% of the displayed total of {denom:,})."
    )
    action = (
        f"Review '{top_cat}' first inside Chronic Loop and Resolution Audit to check "
        "for repeat failures and incomplete closure remarks."
    )
    return insight, how_it_helps, action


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
            "caption": "Distinct complaints loaded in the active dataset",
            "badge": "Count",
        },
        {
            "label": "Ward Labels",
            "value": f"{ward_count:,}",
            "caption": "Distinct ward names present across zones",
            "badge": "Locations",
        },
        {
            "label": "Complaint Categories",
            "value": f"{cat_count:,}",
            "caption": "Primary municipal service categories",
            "badge": "Categories",
        },
        {
            "label": "Audit Review Rate",
            "value": f"{audit_summary['flag_rate_pct']:.1f}%",
            "caption": f"{int(audit_summary['flagged_records']):,} closures flagged for review",
            "badge": "Percent",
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
            "title": f"{int(waste_summary['total_loops']):,} Chronic Loops Flagged for Check",
            "severity": "moderate" if waste_summary["total_loops"] > 0 else "low",
            "explanation": (
                f"Detected {int(waste_summary['avoidable_tickets']):,} repeat tickets inside "
                f"{config.CHRONIC_LOOP_WINDOW_DAYS}-day windows across ward-category clusters. "
                "Next module: open Module 01 (Chronic Loop) to inspect priority locations."
            ),
            "evidence": f"Scenario exposure: INR {waste_summary['estimated_waste_inr']:,.0f} (assumption-based, not actual spend)",
        },
        {
            "title": f"{int(audit_summary['flagged_records']):,} Closures Need Documentation Review",
            "severity": "critical" if audit_summary["flag_rate_pct"] >= 20 else "moderate",
            "explanation": (
                "Flagged records show missing, short, generic, or warning-word remarks requiring verification. "
                "Next module: open Module 02 (Resolution Audit) to inspect review queues."
            ),
            "evidence": f"Flag rate: {audit_summary['flag_rate_pct']:.2f}% of {int(audit_summary['total_records']):,} records (not proof of fraud)",
        },
    ]

    if not categories_df.empty:
        top_cat = str(categories_df.iloc[0]["Category"])
        top_cat_cnt = int(categories_df.iloc[0]["Count"])
        top_cat_pct = safe_pct(top_cat_cnt, len(df))
        findings.append(
            {
                "title": f"Highest Demand Category: {top_cat}",
                "severity": "info",
                "explanation": (
                    f"Accounts for {top_cat_cnt:,} complaints ({top_cat_pct:.1f}% of loaded records). "
                    "Next module: open Module 05 (Resource Optimizer) to review unresolved backlog."
                ),
                "evidence": f"Top 1 of {cat_count:,} complaint categories in active dataset",
            }
        )

    return {
        "kpis": kpis,
        "activity_df": activity_df,
        "categories_df": categories_df,
        "findings": findings[:3],
        "total_records": len(df),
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
    """Render concise executive banner explaining what CivicAudit AI does."""
    corpus_status = f"{record_count:,} rows" if is_live else "Not loaded"
    geo_status = "Connected" if config.WARD_GEOJSON_PATH.exists() else "Pending GeoJSON"

    st.html(
        _compact_html(
            f"""
            <section class="ca-hero">
                <div class="ca-hero-content">
                    <div class="ca-hero-eyebrow">
                        {get_icon_svg("grid", color="#2563EB", size=13)}
                        <span>MUNICIPAL DECISION-SUPPORT PLATFORM</span>
                    </div>
                    <h1 class="ca-hero-title">From Citizen Grievances to Actionable Audits.</h1>
                    <p class="ca-hero-subtitle">
                        CivicAudit AI helps municipal officers spot repeating complaints, check weak closure remarks,
                        explore cross-category delays, and plan where field teams should inspect first.
                    </p>
                </div>
                <div class="ca-hero-meta">
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Active Dataset</div>
                        <div class="ca-hero-stat-val">{corpus_status}</div>
                    </div>
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Modules Available</div>
                        <div class="ca-hero-stat-val">5 Analytical Views</div>
                    </div>
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Spatial Layer</div>
                        <div class="ca-hero-stat-val">{geo_status}</div>
                    </div>
                    <div class="ca-hero-stat">
                        <div class="ca-hero-stat-label">Processing Mode</div>
                        <div class="ca-hero-stat-val">Offline / Local</div>
                    </div>
                </div>
            </section>
            """
        )
    )


def _render_module_previews() -> None:
    """Render compact cards pointing officers to the five analytical modules (01-05)."""
    st.html('<div class="ca-section-label">Where Should You Go Next? · Modules 01 — 05</div>')
    cols = st.columns(len(ANALYTICAL_MODULES), gap="small")
    for idx, mod in enumerate(ANALYTICAL_MODULES):
        card_cls = "ca-mod-card ca-mod-card--hero" if mod.is_hero_module else "ca-mod-card"
        icon_html = get_icon_svg(
            mod.icon_key, color="#2563EB" if mod.is_hero_module else "#64748B", size=16
        )
        with cols[idx]:
            st.html(
                _compact_html(
                    f"""
                    <div class="{card_cls}">
                        <div class="ca-mod-top">
                            <span class="ca-mod-num">Module {escape(mod.module_num or '')}</span>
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
                f"Open Module {mod.module_num} →",
                key=f"overview_open_{mod.key}",
                type="secondary",
                width="stretch",
            ):
                _navigate_to(mod.key)


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the clean light Intelligence Overview dashboard."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    data = _build_live_overview(df) if is_live else get_overview_demo_data()
    total_records = int(data.get("total_records", len(df) if is_live else 0))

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

    # 1. Hero Banner (What CivicAudit AI does)
    _render_hero_section(is_live=is_live, record_count=len(df) if is_live else 0)

    # 2. KPI Strip
    render_kpi_row(data.get("kpis", []))
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 3. Primary Row: Spotlight Heatmap (Left) | Activity & Top Categories (Right)
    bento_left, bento_right = st.columns([6.5, 5.5], gap="medium")

    with bento_left:
        with st.container(border=True):
            st.html(
                _compact_html(
                    f"""
                    <div class="ca-spotlight-banner">
                        <div>
                            <div class="ca-spotlight-eyebrow">
                                {get_icon_svg("loop", color="#2563EB", size=14)}
                                <span>MODULE 01 SPOTLIGHT · CHRONIC LOOPS</span>
                            </div>
                            <h2 class="ca-spotlight-title">Which ward-category issues keep coming back repeatedly?</h2>
                            <p class="ca-spotlight-desc">
                                Darker blue squares show higher repeat complaint counts inside each 30-day window.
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
                            <div class="ca-mini-stat-label">Scenario Exposure</div>
                            <div class="ca-mini-stat-val">{escape(chronic_spot['exposure'])}</div>
                        </div>
                    </div>
                    """
                )
            )
            heatmap_df = chronic_spot.get("heatmap_df")
            spotlight_fig = build_heatmap(
                heatmap_df,
                height=310,
                x_title="30-Day Window Start Date",
                y_title="Ward · Category",
            )
            render_chart_or_empty(
                spotlight_fig,
                empty_title="No chronic loops flagged in active dataset",
                empty_message="Open Module 01 (Chronic Loop) to inspect location-level patterns.",
                height_px=270,
            )
            hm_insight, hm_helps, hm_action = _explain_heatmap(heatmap_df, is_live=is_live)
            render_chart_explanation(hm_insight, hm_helps, hm_action)
            render_how_calculated(
                [
                    "Groups complaints by Ward and Category within 30-day windows using the existing Chronic Loop backend.",
                    "Scenario exposure multiplies repeat tickets by a default unit-cost assumption (not actual municipal spend).",
                ],
                limitations=[
                    "Potential repeat clusters do not confirm the exact same physical asset failed repeatedly.",
                ],
            )
            st.markdown("<div style='height: 0.3rem;'></div>", unsafe_allow_html=True)
            btn_col, note_col = st.columns([1.4, 2.6], gap="medium")
            with btn_col:
                if st.button(
                    "Open Module 01 →",
                    key="spotlight_open_chronic",
                    type="secondary",
                    width="stretch",
                ):
                    _navigate_to("chronic_loop")
            with note_col:
                st.caption("Scenario exposure is assumption-based, not audited municipal spending.")

    with bento_right:
        with st.container(border=True):
            render_panel_header(
                "When does overall complaint demand spike?",
                "Tracks complaint volume across each recorded date in the active dataset (daily counts).",
                tag="Aggregated" if is_live else "Illustrative",
                icon_key="lead_lag",
            )
            activity_df = data.get("activity_df")
            activity_fig = build_line_chart(
                activity_df,
                x_col="Month",
                y_col="Complaints",
                series_name="Complaints",
                line_color=THEME["accent"],
                height=195,
                x_title="Date (Daily)",
                y_title="Complaints",
            )
            render_chart_or_empty(
                activity_fig,
                empty_title="Complaint activity unavailable",
                empty_message="Timestamped complaint counts will render once data is loaded.",
                height_px=175,
            )
            act_insight, act_helps, act_action = _explain_activity(activity_df, is_live=is_live)
            render_chart_explanation(act_insight, act_helps, act_action)

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            render_panel_header(
                "Which service categories generate the most complaints?",
                "Ranks the top 8 complaint categories by total ticket count (horizontal bars).",
                tag="Aggregated" if is_live else "Illustrative",
                icon_key="grid",
            )
            categories_df = data.get("categories_df")
            cat_fig = build_horizontal_bar_chart(
                categories_df,
                label_col="Category",
                value_col="Count",
                bar_color=THEME["accent"],
                height=220,
                x_title="Total Complaints",
            )
            render_chart_or_empty(
                cat_fig,
                empty_title="Category distribution unavailable",
                empty_message="Category totals will render once the dataset is loaded.",
                height_px=190,
            )
            cat_insight, cat_helps, cat_action = _explain_categories(
                categories_df,
                total_records=total_records,
                is_live=is_live,
            )
            render_chart_explanation(cat_insight, cat_helps, cat_action)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 4. Secondary Row: Key Findings (Left) | Spatial Layer Status (Right)
    sec_left, sec_right = st.columns([5.5, 6.5], gap="medium")

    with sec_left:
        with st.container(border=True):
            render_panel_header(
                "Key Findings Requiring Attention",
                "Top 3 automated findings from the currently loaded dataset.",
                tag="Live Signals" if is_live else "Preview",
                icon_key="audit",
            )
            render_findings_list(data.get("findings"))

    with sec_right:
        with st.container(border=True):
            render_panel_header(
                "Where are issues concentrated across the city map?",
                "Ward-level map status — verified boundary polygons are required before drawing maps.",
                tag="GeoJSON Ready" if config.WARD_GEOJSON_PATH.exists() else "Pending GeoJSON",
                icon_key="map",
            )
            render_gis_placeholder(
                title="Ward Boundary File Not Yet Connected"
                if not config.WARD_GEOJSON_PATH.exists()
                else "GeoJSON Detected — Open GIS Map",
                message=(
                    "No verified ward boundary GeoJSON is loaded. CivicAudit AI never draws "
                    "fake or approximate city boundaries."
                    if not config.WARD_GEOJSON_PATH.exists()
                    else "Ward boundary GeoJSON is available. Open the GIS Map page to inspect ward overlays."
                ),
                integration_hint=f"Expected path: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}",
                min_height_px=210,
            )
            render_chart_explanation(
                "Spatial boundary polygons are currently missing, so ward shapes cannot be drawn yet."
                if not config.WARD_GEOJSON_PATH.exists()
                else "Verified ward boundary polygons are connected and ready in the GIS Map view.",
                "A verified map lets officers see geographic clusters across neighboring wards at a glance.",
                "Add a verified BBMP ward GeoJSON file before using maps for field planning; meanwhile, use ward tables in Modules 01, 02, and 05."
                if not config.WARD_GEOJSON_PATH.exists()
                else "Open the GIS Map page to inspect ward-level concentrations.",
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 5. Guide to Next Modules
    _render_module_previews()

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # 6. Methodology & Scope
    render_methodology_section(
        "Methodology & Prototype Scope",
        methodology_points=[
            "Overview summaries call existing analytical engines inside `src/` without changing backend calculations.",
            "Every chart insight is computed deterministically in Python from the exact data displayed in that chart.",
        ],
        limitations=[
            "Note: the daily activity trend panel currently uses an internal column named `Month` while aggregating by day; it is explicitly labeled as daily here so it is not misread.",
            "Scenario cost estimates are assumptions only, and flagged remarks indicate records worth reviewing—not confirmed fraud.",
            "CivicAudit AI is an independent hackathon prototype and is not officially affiliated with BBMP or any government authority.",
        ],
    )
