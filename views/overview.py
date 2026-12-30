"""Intelligence Overview page view — clean municipal decision-support home."""

from html import escape
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st

import config
from components.cards import (
    render_findings_list,
    render_kpi_row,
    render_minimal_kpi_row,
    render_panel_header,
)
from components.charts import (
    build_heatmap,
    build_horizontal_bar_chart,
    build_line_chart,
    render_chart_or_empty,
)
from components.demo_data import get_chronic_loop_demo_data, get_overview_demo_data
from components.explain import (
    get_issue_limitation,
    humanize_issue_label,
    render_chart_explanation,
    render_how_calculated,
    safe_pct,
)
from components.icons import get_icon_svg
from components.layout import (
    format_month_range,
    get_view_mode,
    navigate_investigation,
    start_investigation,
)
from components.placeholders import (
    render_gis_placeholder,
    render_methodology_section,
    render_simple_empty_state,
)
from config import ANALYTICAL_MODULES, THEME
from src.chronic_loop import (
    analyze_chronic_loops,
    detect_chronic_loops,
    estimate_loop_waste,
)
from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover
    go = None  # type: ignore[assignment]


def _navigate_to(page_key: str) -> None:
    """Switch active page via shared investigation-aware navigation helper."""
    navigate_investigation(page_key)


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
            "caption": f"{int(audit_summary['flagged_records']):,} records flagged for review",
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
                        {get_icon_svg("grid", color=THEME["accent"], size=13)}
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
            mod.icon_key, color=THEME["accent"] if mod.is_hero_module else THEME["text_secondary"], size=16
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


def _fmt_exec_pct(value: Any) -> str:
    """Format a percentage for Executive KPIs, or return 'Unavailable' if missing."""
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):.1f}%"


def _get_period_label(df: pd.DataFrame) -> str:
    """Return a short historical date range label from Grievance Date, or empty string."""
    if config.COL_CREATED_AT not in df.columns:
        return ""
    dates = pd.to_datetime(df[config.COL_CREATED_AT], errors="coerce").dropna()
    if dates.empty:
        return ""
    start_str = dates.min().strftime("%b %Y")
    end_str = dates.max().strftime("%b %Y")
    if start_str == end_str:
        return start_str
    return f"{start_str} – {end_str}"


def _format_month_short(ym_str: str) -> str:
    """Convert 'YYYY-MM' into a compact chart tick label like 'Dec 25'."""
    try:
        return pd.Period(str(ym_str), freq="M").strftime("%b %y")
    except Exception:
        return str(ym_str)


def _format_month_full(ym_str: str) -> str:
    """Convert 'YYYY-MM' into a readable period label like 'Dec 2025'."""
    try:
        return pd.Period(str(ym_str), freq="M").strftime("%b %Y")
    except Exception:
        return str(ym_str)


def _select_priority_issue(ranking_df: pd.DataFrame) -> Optional[pd.Series]:
    """Select the highest-ranked recurring issue with sufficient historical coverage."""
    if ranking_df is None or ranking_df.empty:
        return None
    if "recurring_months" not in ranking_df.columns:
        return None

    eligible = ranking_df[ranking_df["recurring_months"] >= 1]
    if "limited_history" in eligible.columns:
        eligible = eligible[~eligible["limited_history"].fillna(True).astype(bool)]
    if eligible.empty:
        return None
    return eligible.iloc[0]


def _build_priority_monthly_chart(monthly_trend_df: pd.DataFrame) -> Optional["go.Figure"]:
    """Build a minimal monthly bar chart (includes zero months, no gridlines/legend/titles)."""
    if go is None or monthly_trend_df is None or monthly_trend_df.empty:
        return None

    labels = [_format_month_short(m) for m in monthly_trend_df["year_month"].tolist()]
    counts = [int(v) for v in monthly_trend_df["total_complaints"].tolist()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker=dict(color=THEME["accent"], line=dict(width=0)),
                hovertemplate="<b>%{x}</b><br>%{y:,} reports<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=165,
        margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        showlegend=False,
        bargap=0.35,
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=THEME["border"],
        title="",
        tickfont=dict(size=10.5, color=THEME["text_secondary"]),
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        showticklabels=False,
        title="",
    )
    return fig


def _count_calendar_days(start_month: Optional[str], end_month: Optional[str]) -> int:
    """Count exact calendar days between two YYYY-MM months inclusive (leap-year safe)."""
    if not start_month or not end_month:
        return 0
    try:
        periods = pd.period_range(start=str(start_month), end=str(end_month), freq="M")
    except Exception:
        return 0
    return int(sum(p.days_in_month for p in periods))


def _build_priority_headline(
    ward_display: str,
    subcategory: str,
    active_months: int,
    recurring_months: int,
    sel_months: int,
) -> str:
    """Build a natural dynamic headline supported by actual recurrence data."""
    issue_phrase = humanize_issue_label(subcategory)
    if sel_months > 0 and active_months == sel_months and recurring_months == sel_months:
        return f"{ward_display} reported {issue_phrase} every month."
    if sel_months > 0 and recurring_months >= 1:
        return f"{ward_display} reported {issue_phrase} in {recurring_months} of {sel_months} months."
    return f"{ward_display} recorded repeated {issue_phrase}."


def _build_days_takeaway(
    unique_days: int,
    start_month: Optional[str],
    end_month: Optional[str],
) -> str:
    """Generate a natural takeaway from reporting days vs exact calendar days."""
    total_days = _count_calendar_days(start_month, end_month)
    if total_days <= 0:
        return "Complaints appeared repeatedly across the analysed period."

    pct = (float(unique_days) / float(total_days)) * 100.0
    if pct >= 97.0:
        return f"Complaints were recorded on {pct:.1f}% of days in this period."
    if abs(pct - 90.0) <= 3.0:
        return "Complaints were recorded on nearly 9 out of every 10 days."
    if pct >= 70.0 or pct <= 20.0:
        return f"Complaints were recorded on {pct:.0f}% of days in this period."
    tenths = round(pct / 10.0)
    if abs(pct - tenths * 10.0) <= 2.5 and 1 <= tenths <= 9:
        return f"Complaints were recorded on about {tenths} out of every 10 days."
    return f"Complaints were recorded on {pct:.0f}% of days in this period."


def _render_priority_investigation_card(df: pd.DataFrame, is_demo: bool) -> None:
    """Render the single primary Priority Investigation card on the Executive homepage."""
    analysis = analyze_chronic_loops(df)
    summary = analysis["summary"]
    ranking_df = analysis["ranking_df"]

    start_m = summary.get("selected_start_month")
    end_m = summary.get("selected_end_month")
    sel_months = int(summary.get("selected_complete_months", 0))
    period_text = format_month_range(start_m, end_m)

    top_row = _select_priority_issue(ranking_df) if sel_months > 0 else None

    with st.container(border=True):
        st.html(
            _compact_html(
                f"""
                <div class="ca-priority-top">
                    <span class="ca-priority-label">PRIORITY INVESTIGATION</span>
                    <span class="ca-priority-period">{escape(period_text)}</span>
                </div>
                """
            )
        )

        if top_row is None:
            if sel_months == 0:
                msg = (
                    "Not enough complete calendar months to identify a recurring issue."
                    + (" Switch off Demo Mode in Settings to inspect historical records." if is_demo else "")
                )
            else:
                msg = "No recurring issue met the minimum historical coverage criteria in this period."
            render_simple_empty_state(msg)
            return

        zone = str(top_row[config.COL_ZONE])
        ward = str(top_row[config.COL_WARD])
        category = str(top_row[config.COL_CATEGORY])
        subcategory = str(top_row[config.COL_SUBCATEGORY])
        total_reports = int(top_row["total_complaints"])
        unique_days = int(top_row["unique_days"])
        recurring_months = int(top_row["recurring_months"])
        active_months = int(top_row["active_months"])

        # Reuse backend for this exact group's complete monthly activity (zeros included).
        group_analysis = analyze_chronic_loops(
            df,
            zone=zone,
            ward=ward,
            category=category,
            subcategory=subcategory,
        )
        group_trend_df = group_analysis["monthly_trend_df"]

        ward_display = ward.strip().title()
        zone_display = zone.strip().title()
        cat_display = category.strip().title()
        headline = _build_priority_headline(
            ward_display=ward_display,
            subcategory=subcategory,
            active_months=active_months,
            recurring_months=recurring_months,
            sel_months=sel_months,
        )

        st.html(
            _compact_html(
                f"""
                <h2 class="ca-priority-title">{escape(headline)}</h2>
                <p class="ca-priority-loc">{escape(ward_display)} &middot; {escape(zone_display)} Zone</p>
                <div class="ca-priority-stats">
                    <span class="ca-inline-stat">
                        <span class="ca-inline-stat-val">{total_reports:,}</span>
                        <span class="ca-inline-stat-lbl">Complaints</span>
                    </span>
                    <span class="ca-inline-stat">
                        <span class="ca-inline-stat-val">{unique_days:,}</span>
                        <span class="ca-inline-stat-lbl">Days with Reports</span>
                    </span>
                    <span class="ca-inline-stat">
                        <span class="ca-inline-stat-val">{recurring_months} / {sel_months}</span>
                        <span class="ca-inline-stat-lbl">Recurring Months</span>
                    </span>
                </div>
                """
            )
        )

        bar_fig = _build_priority_monthly_chart(group_trend_df)
        render_chart_or_empty(
            bar_fig,
            empty_title="Monthly activity unavailable",
            empty_message="No complete monthly counts exist for this issue.",
            height_px=150,
        )

        takeaway = _build_days_takeaway(unique_days, start_m, end_m)
        limitation_text = get_issue_limitation(subcategory)
        st.html(
            _compact_html(
                f"""
                <p class="ca-priority-takeaway">{escape(takeaway)}</p>
                <p class="ca-priority-note">{escape(limitation_text)}</p>
                """
            )
        )

        if st.button(
            "Investigate Issue →",
            key="exec_investigate_priority",
            type="primary",
        ):
            dataset_mode = "demo" if is_demo else "real"
            start_investigation(
                zone=zone,
                ward=ward,
                category=category,
                subcategory=subcategory,
                start_month=start_m,
                end_month=end_m,
                selected_months=sel_months,
                dataset_mode=dataset_mode,
                initial_page="chronic_loop",
            )
            navigate_investigation("chronic_loop")


def _render_executive_overview(df: Optional[pd.DataFrame], is_demo: bool) -> None:
    """Render the minimal, story-driven Executive homepage (zero secondary charts or tables)."""
    if df is None or df.empty:
        st.html(
            _compact_html(
                """
                <section class="ca-exec-hook">
                    <h1 class="ca-exec-title">
                        Are we closing complaints<br>
                        or <span class="ca-hook-accent">solving problems?</span>
                    </h1>
                </section>
                """
            )
        )
        render_simple_empty_state(
            "No grievance dataset loaded. Enable Demo Mode inside Settings to preview."
        )
        return

    # Use existing Resolution Audit backend definitions directly (never hardcode metrics).
    audited_df = audit_resolution_remarks(df)
    summary = summarize_audit_results(audited_df)

    total_records = int(summary.get("total_records", 0))
    closed_count = int(summary.get("closed_records", 0))
    resolved_count = int(summary.get("resolved_records", 0))
    closed_or_resolved = closed_count + resolved_count
    insufficient_doc_count = int(summary.get("insufficient_doc_records", 0))
    rated_count = int(summary.get("rated_records", 0))

    period_label = _get_period_label(df)
    city_label = "Synthetic Demo" if is_demo else "Bengaluru"
    dataset_noun = "sample records" if is_demo else "BBMP complaints"
    subtitle_parts = [f"{total_records:,} {dataset_noun}", city_label]
    if period_label:
        subtitle_parts.append(period_label)
    subtitle_text = " · ".join(subtitle_parts)

    # Section 1 — Opening Hook
    st.html(
        _compact_html(
            f"""
            <section class="ca-exec-hook">
                <h1 class="ca-exec-title">
                    Are we closing complaints<br>
                    or <span class="ca-hook-accent">solving problems?</span>
                </h1>
                <p class="ca-exec-subtitle">{escape(subtitle_text)}</p>
            </section>
            """
        )
    )

    # Section 2 — The Contradiction (3 minimal KPIs: green, amber, blue)
    closure_pct = summary.get("closure_rate_pct")
    limited_doc_pct = summary.get("insufficient_doc_rate_pct")
    rating_cov_pct = summary.get("rating_coverage_pct")

    closure_caption = (
        f"{closed_or_resolved:,} of {total_records:,} complaints"
        if total_records > 0
        else "No complaints available"
    )
    limited_doc_caption = (
        f"{insufficient_doc_count:,} of {closed_count:,} closed tickets"
        if closed_count > 0
        else "No closed tickets available"
    )
    rating_caption = (
        f"{rated_count:,} of {total_records:,} complaints"
        if total_records > 0
        else "No complaints available"
    )

    render_minimal_kpi_row(
        [
            {
                "label": "Closed or Resolved",
                "value": _fmt_exec_pct(closure_pct),
                "caption": closure_caption,
                "severity": "low",
            },
            {
                "label": "Limited Closure Documentation",
                "value": _fmt_exec_pct(limited_doc_pct),
                "caption": limited_doc_caption,
                "severity": "moderate",
            },
            {
                "label": "Citizen Rating Coverage",
                "value": _fmt_exec_pct(rating_cov_pct),
                "caption": rating_caption,
                "severity": "info",
            },
        ]
    )

    # Subtle takeaway + methodology popover (space below reserved for future Priority Investigation)
    text_col, info_col = st.columns([11, 1], gap="small", vertical_alignment="center")
    with text_col:
        st.html(
            '<div class="ca-exec-takeaway-row">'
            "Closure statistics alone cannot verify resolution."
            "</div>"
        )
    with info_col:
        with st.popover("i", help="How these three figures are calculated"):
            st.markdown(
                "**Definitions (existing audit engine):**\n"
                "- **Closed or Resolved:** `(closed + resolved) ÷ all complaints × 100`.\n"
                "- **Limited Closure Documentation:** Closed tickets whose remark is missing, punctuation-only, generic boilerplate, or shorter than 8 characters (short Kannada-only remarks are exempt), divided by all `closed` tickets.\n"
                "- **Citizen Rating Coverage:** Complaints with a valid numeric rating divided by all complaints. Missing ratings are never treated as negative.\n\n"
                "*Limited documentation highlights records worth reviewing—it does not prove poor field work or fraud.*"
            )

    # Primary interactive element: single Priority Investigation card
    st.html('<div class="ca-exec-future-space"></div>')
    _render_priority_investigation_card(df, is_demo=is_demo)


def _render_analyst_overview(df: Optional[pd.DataFrame], is_demo: bool) -> None:
    """Render the full existing Analyst overview dashboard (all analytics preserved)."""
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
                                {get_icon_svg("loop", color=THEME["accent"], size=14)}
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
                integration_hint=(
                    f"Expected path: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}"
                    if not config.WARD_GEOJSON_PATH.exists()
                    else f"Connected file: {config.WARD_GEOJSON_PATH.relative_to(config.BASE_DIR)}"
                ),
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


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Route Overview between minimal Executive view (default) and full Analyst view."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    if get_view_mode() == "Analyst":
        _render_analyst_overview(df, is_demo=is_demo)
    else:
        _render_executive_overview(df, is_demo=is_demo)
