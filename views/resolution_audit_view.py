"""Module 02: Resolution Quality & Remarks Auditor page view."""

from html import escape
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

import config
from components.cards import (
    render_finding_card,
    render_kpi_row,
    render_minimal_kpi_row,
    render_panel_header,
    render_recommended_action,
)
from components.charts import (
    apply_civic_theme,
    build_bar_chart,
    build_horizontal_bar_chart,
    render_chart_or_empty,
)
from components.explain import render_chart_explanation, render_how_calculated, safe_pct
from components.layout import (
    format_date_range,
    get_investigation_context,
    get_view_mode,
    is_investigation_active,
    render_filter_mismatch_notice,
    render_investigation_transition,
    render_page_header,
    render_story_header,
)
from components.placeholders import (
    render_data_table,
    render_empty_state,
    render_methodology_section,
    render_simple_empty_state,
)
from config import PAGE_MAP, THEME
from src.resolution_auditor import analyze_resolution_quality

try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - surfaced cleanly if plotly is missing
    go = None  # type: ignore[assignment]

_FLAG_SELECTOR_MAP: Dict[str, str] = {
    "All Flagged Closed Tickets": "audit_flag",
    "Missing / Punctuation Only": "flag_missing_or_punct",
    "Short / Generic Remark": "flag_short_or_generic",
    "Pending Work Language": "flag_pending_work",
    "Transfer / Dept Mismatch": "flag_transfer_or_dept_mismatch",
    "Explicit Unresolved Language": "flag_explicit_unresolved",
    "Negative Feedback (Rating <= 2)": "flag_negative_feedback",
    "Mixed Signals (Informational)": "has_mixed_signal",
}

_FLAG_SHORT_LABELS: List[Tuple[str, str]] = [
    ("flag_missing_or_punct", "Missing/Punct"),
    ("flag_short_or_generic", "Short/Generic"),
    ("flag_pending_work", "Pending"),
    ("flag_transfer_or_dept_mismatch", "Transfer/Dept"),
    ("flag_explicit_unresolved", "Unresolved"),
    ("flag_negative_feedback", "Neg Rating"),
]

_TREND_METRICS: Dict[str, Tuple[str, str, str]] = {
    "Closure Rate (%)": ("closure_rate_pct", "Closure Rate (%)", THEME["risk_low"]),
    "Insufficient Doc (%)": ("insufficient_doc_pct", "Insufficient Doc (%)", THEME["risk_moderate"]),
    "Avg DQI (0–100)": ("avg_dqi", "Avg DQI", THEME["accent"]),
    "Closed Dissatisfaction (%)": ("closed_dissatisfaction_pct", "Dissatisfaction (%)", THEME["risk_critical"]),
    "Rating Coverage (%)": ("rating_coverage_pct", "Rating Coverage (%)", THEME["accent_muted"]),
    "Currently Reopened (%)": ("reopened_status_share_pct", "Reopened Share (%)", THEME["text_secondary"]),
}

_FEEDBACK_BASIS_LABEL = "50% Doc / 30% Remark Risk / 20% Feedback"
_REMARKS_ONLY_BASIS_LABEL = "62.5% Doc / 37.5% Remark Risk (Low rated sample)"
_MAX_EXPLORER_ROWS = 200
_DEFAULT_WARD_ROWS = 20

_FLAG_REASONS: List[Tuple[str, str]] = [
    ("flag_missing_or_punct", "Missing or punctuation-only remark"),
    ("flag_short_or_generic", "Short or generic boilerplate remark"),
    ("flag_pending_work", "Pending work language in closed ticket"),
    ("flag_transfer_or_dept_mismatch", "Transfer or department mismatch mention"),
    ("flag_explicit_unresolved", "Explicit unresolved wording in closed ticket"),
    ("flag_negative_feedback", "Negative citizen feedback (rating <= 2)"),
]

_EXPLORER_KEEP_COLS: List[str] = [
    config.COL_ZONE,
    config.COL_WARD,
    config.COL_CATEGORY,
    config.COL_STATUS,
    "is_closed",
    "documentation_quality_index",
    "audit_flag",
    "has_mixed_signal",
    "flag_missing_or_punct",
    "flag_short_or_generic",
    "flag_pending_work",
    "flag_transfer_or_dept_mismatch",
    "flag_explicit_unresolved",
    "flag_negative_feedback",
]


def _get_filter_metadata(df: pd.DataFrame, is_demo: bool) -> Dict[str, Any]:
    """Cache unique (Zone, Ward, Category) combos and date bounds per loaded dataset."""
    cache_key = (id(df), len(df), is_demo)
    if st.session_state.get("_ra_meta_key") == cache_key:
        cached = st.session_state.get("_ra_meta_val")
        if isinstance(cached, dict):
            return cached

    cols = [c for c in (config.COL_ZONE, config.COL_WARD, config.COL_CATEGORY) if c in df.columns]
    combos = df[cols].dropna().drop_duplicates().copy() if cols else pd.DataFrame()
    for c in cols:
        combos[c] = combos[c].astype(str).str.strip().str.lower()

    min_date = None
    max_date = None
    if config.COL_CREATED_AT in df.columns:
        dates = pd.to_datetime(df[config.COL_CREATED_AT], errors="coerce").dropna()
        if not dates.empty:
            min_date = dates.min().date()
            max_date = dates.max().date()

    meta = {"combos": combos, "min_date": min_date, "max_date": max_date}
    st.session_state["_ra_meta_key"] = cache_key
    st.session_state["_ra_meta_val"] = meta
    return meta


def _get_cached_analysis(
    df: pd.DataFrame,
    is_demo: bool,
    zone: str,
    ward: str,
    category: str,
    start_date: Optional[Any],
    end_date: Optional[Any],
    subcategory: str = "",
) -> Dict[str, Any]:
    """Run analyze_resolution_quality only when dataset or actual analysis scope changes."""
    subcat_clean = str(subcategory or "").strip().lower()
    cache_key = (
        id(df),
        len(df),
        is_demo,
        zone,
        ward,
        category,
        subcat_clean,
        str(start_date) if start_date else "",
        str(end_date) if end_date else "",
    )
    if st.session_state.get("_ra_result_key") == cache_key:
        cached = st.session_state.get("_ra_result_val")
        if isinstance(cached, dict):
            return cached

    # Apply exact subcategory filter before calling existing audit calculations.
    # Never silently fall back to a broader category when no rows match.
    analysis_df = df
    if subcat_clean:
        if config.COL_SUBCATEGORY in df.columns:
            sub_match = df[config.COL_SUBCATEGORY].astype(str).str.strip().str.lower() == subcat_clean
            analysis_df = df.loc[sub_match]
        else:
            analysis_df = df.iloc[0:0]

    result = analyze_resolution_quality(
        analysis_df,
        zone=zone,
        ward=ward,
        category=category,
        start_date=start_date,
        end_date=end_date,
    )
    # Keep only display/flag columns in session state (drops raw remarks & staff names to protect privacy and save RAM).
    audited_df = result["audited_df"]
    keep_cols = [c for c in _EXPLORER_KEEP_COLS if c in audited_df.columns]
    result["audited_df"] = audited_df[keep_cols].copy()

    st.session_state["_ra_result_key"] = cache_key
    st.session_state["_ra_result_val"] = result
    return result


def _fmt_pct(value: Any, decimals: int = 2) -> str:
    """Format percentage or return N/A when missing/NaN."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{decimals}f}%"


def _reset_audit_filters(min_date: Any, max_date: Any) -> None:
    """Reset Resolution Audit filters back to defaults."""
    st.session_state["ra_zone"] = "All Zones"
    st.session_state["ra_ward"] = "All Wards"
    st.session_state["ra_category"] = "All Categories"
    if min_date is not None and max_date is not None:
        st.session_state["ra_date_range"] = (min_date, max_date)


def _explain_flag_breakdown(indep_flags: pd.DataFrame, closed_total: int) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Audit Flag Breakdown bar chart."""
    how_it_helps = (
        "Shows which documentation or feedback warning patterns occur most often on closed "
        "tickets so audit teams can focus sample checks on the most common gap."
    )
    if indep_flags is None or indep_flags.empty or closed_total <= 0:
        return (
            "No closed-ticket review flags are available for the selected filters.",
            how_it_helps,
            "No remark verification queue can be recommended from this selection.",
        )

    sorted_flags = indep_flags.sort_values("count", ascending=False)
    top_name = str(sorted_flags.iloc[0]["flag_name"])
    top_cnt = int(sorted_flags.iloc[0]["count"])
    if top_cnt == 0:
        return (
            f"Zero closed tickets triggered any review flag across {closed_total:,} closed records.",
            how_it_helps,
            "No targeted remark audit is needed for this selection.",
        )

    share_pct = safe_pct(top_cnt, closed_total)
    insight = (
        f"'{top_name}' is the most frequent flag with {top_cnt:,} closed tickets "
        f"({share_pct:.1f}% of {closed_total:,} closed records). Note: flags overlap and do not confirm fraud."
    )
    action = (
        f"Open the Flagged Ticket Explorer below and sample '{top_name}' closures first "
        "to verify whether supporting details were simply omitted or work needs follow-up."
    )
    return insight, how_it_helps, action


def _explain_ratings(
    plot_ratings: pd.DataFrame,
    rating_mode: str,
    summary: Dict[str, float],
) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Citizen Ratings bar chart."""
    how_it_helps = (
        "Separates real citizen feedback (1–5 stars) from missing ratings so officers see "
        "whether low scores reflect broad dissatisfaction or only a small subset of respondents."
    )
    if plot_ratings is None or plot_ratings.empty or int(plot_ratings["count"].sum()) == 0:
        return (
            "No citizen ratings are recorded for the selected filters.",
            how_it_helps,
            "Do not draw satisfaction conclusions when ratings are missing; inspect remark quality instead.",
        )

    rated_only = plot_ratings[plot_ratings["rating_bucket"] != "Missing / Unrated"]
    if rating_mode == "Include Missing":
        unrated_cnt = int(summary.get("unrated_records", 0))
        total_cnt = int(summary.get("total_records", 0))
        unrated_pct = safe_pct(unrated_cnt, total_cnt)
        insight = (
            f"{unrated_cnt:,} of {total_cnt:,} complaints ({unrated_pct:.1f}%) have no citizen rating. "
            "Missing ratings are unrated—not negative feedback."
        )
        action = (
            "Switch to 'Rated (1–5)' to inspect actual citizen sentiment and remember rating "
            "coverage may come mainly from specific channels."
        )
        return insight, how_it_helps, action

    if rated_only.empty or int(rated_only["count"].sum()) == 0:
        return (
            "All tickets in this selection are unrated.",
            how_it_helps,
            "No rating-based action can be recommended without citizen scores.",
        )

    top_row = rated_only.sort_values("count", ascending=False).iloc[0]
    rated_sum = int(rated_only["count"].sum())
    neg_sum = int(rated_only[rated_only["rating_bucket"].isin(["1", "2"])]["count"].sum())
    neg_pct = safe_pct(neg_sum, rated_sum)
    insight = (
        f"Most common rating is {top_row['rating_bucket']} star(s) ({int(top_row['count']):,} tickets); "
        f"{neg_pct:.1f}% of {rated_sum:,} rated tickets are 1 or 2 stars."
    )
    if neg_pct >= 35:
        action = (
            "Review closed tickets rated 1–2 stars alongside their remarks to see whether "
            "citizens reported unresolved work."
        )
    else:
        action = (
            "Continue monitoring low-rated closures and encourage higher citizen rating response rates."
        )
    return insight, how_it_helps, action


def _explain_dqi(audited_df: pd.DataFrame, avg_dqi: float) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Documentation Quality donut chart."""
    how_it_helps = (
        "Measures how detailed closure remarks are (not field-work quality), helping supervisors "
        "spot where staff need clearer closure documentation standards."
    )
    if audited_df is None or audited_df.empty or "is_closed" not in audited_df.columns:
        return (
            "No closed tickets are available to score remark detail.",
            how_it_helps,
            "No documentation guidance can be recommended for an empty selection.",
        )

    dqi_closed = audited_df.loc[audited_df["is_closed"], "documentation_quality_index"].dropna()
    if dqi_closed.empty:
        return (
            "No closed tickets have scorable Documentation Quality Index values.",
            how_it_helps,
            "No documentation action can be recommended from this selection.",
        )

    total_c = len(dqi_closed)
    insuff_c = int((dqi_closed <= 25).sum())
    detailed_c = int((dqi_closed == 100).sum())
    insuff_pct = safe_pct(insuff_c, total_c)
    detailed_pct = safe_pct(detailed_c, total_c)

    insight = (
        f"Average DQI is {avg_dqi:.1f}/100: {insuff_pct:.1f}% ({insuff_c:,}) of closed tickets have "
        f"insufficient remarks (score ≤ 25), while {detailed_pct:.1f}% ({detailed_c:,}) are detailed (score 100)."
    )
    if insuff_pct >= 25:
        action = (
            "Consider adopting simple closure-note guidelines (location, action taken, status) "
            "instead of one-word notes like 'done' or 'ok'."
        )
    else:
        action = (
            "Maintain current documentation standards and sample-check the remaining low-detail closures."
        )
    return insight, how_it_helps, action


def _explain_audit_trend(trends_df: pd.DataFrame, metric_label: str) -> Tuple[str, str, str]:
    """Generate dynamic explanation for Monthly Audit Trends line chart."""
    how_it_helps = (
        "Tracks whether closure quality, remark detail, or dissatisfaction is improving or "
        "worsening over time so teams can evaluate process changes."
    )
    if trends_df is None or trends_df.empty:
        return (
            "No monthly trend records are available for the selected filters.",
            how_it_helps,
            "Broaden filters to inspect changes over time.",
        )

    col = _TREND_METRICS[metric_label][0]
    valid = trends_df.dropna(subset=[col]) if col in trends_df.columns else pd.DataFrame()
    if valid.empty:
        return (
            f"Not enough qualifying data to plot '{metric_label}' (e.g. months with <50 rated closed tickets are suppressed).",
            how_it_helps,
            "Choose a broader date range or switch to a different trend metric.",
        )

    peak_row = valid.loc[valid[col].idxmax()]
    latest_row = valid.iloc[-1]
    partial_note = " (partial month)" if bool(latest_row.get("is_partial_month", False)) else ""
    insight = (
        f"'{metric_label}' peaked at {float(peak_row[col]):.1f} in {peak_row['year_month']} "
        f"and stands at {float(latest_row[col]):.1f} in {latest_row['year_month']}{partial_note}."
    )
    action = (
        "Compare complete months (solid circles) rather than partial months (open diamonds) "
        "before acting on sudden end-of-period swings."
    )
    return insight, how_it_helps, action


def _build_dqi_donut(audited_df: pd.DataFrame, avg_dqi: float) -> Optional["go.Figure"]:
    """Build a donut chart of closed-ticket Documentation Quality Index tiers."""
    if go is None or audited_df.empty or "documentation_quality_index" not in audited_df.columns:
        return None

    is_closed = audited_df["is_closed"] if "is_closed" in audited_df.columns else pd.Series(False, index=audited_df.index)
    dqi_closed = audited_df.loc[is_closed, "documentation_quality_index"].dropna()
    if dqi_closed.empty:
        return None

    counts = dqi_closed.value_counts()
    tiers = [
        (0.0, "0 · Missing / Punct.", THEME["risk_critical"]),
        (25.0, "25 · Short / Generic", THEME["risk_moderate"]),
        (60.0, "60 · Moderate (8–24)", THEME["accent"]),
        (100.0, "100 · Detailed (25+)", THEME["risk_low"]),
    ]
    labels = [t[1] for t in tiers]
    values = [int(counts.get(t[0], 0)) for t in tiers]
    colors = [t[2] for t in tiers]

    center_text = f"{avg_dqi:.1f}" if pd.notna(avg_dqi) else "N/A"
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.60,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color=THEME["bg_card"], width=2)),
                textinfo="percent",
                insidetextfont=dict(size=11, color=THEME["bg_main"]),
                outsidetextfont=dict(size=11, color=THEME["text_primary"]),
                hovertemplate="<b>%{label}</b><br>Tickets: %{value:,} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=275,
        margin=dict(l=8, r=8, t=12, b=12),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font=dict(size=11, color=THEME["text_secondary"]),
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5, color=THEME["text_secondary"]),
        ),
        annotations=[
            dict(
                text=f"<b>{center_text}</b><br><span style='font-size:10px;color:{THEME['text_secondary']}'>Avg DQI</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color=THEME["text_primary"]),
                showarrow=False,
            )
        ],
    )
    return fig


def _build_trend_chart(
    trends_df: pd.DataFrame,
    metric_label: str,
) -> Optional["go.Figure"]:
    """Build interactive monthly trend line chart with partial-month markers and NaN gaps."""
    if go is None or trends_df.empty:
        return None

    col, y_title, color = _TREND_METRICS[metric_label]
    if col not in trends_df.columns:
        return None

    valid_any = trends_df[col].notna().any()
    if not valid_any:
        return None

    partial = trends_df["is_partial_month"].fillna(False).astype(bool)
    symbols = ["diamond-open" if p else "circle" for p in partial]
    sizes = [7.5 if p else 4.5 for p in partial]
    custom = trends_df[["total_count", "rated_closed_count", "is_partial_month"]].copy()
    custom["note"] = custom["is_partial_month"].map(lambda x: " (Partial Month)" if x else "")

    fig = go.Figure(
        data=[
            go.Scatter(
                x=trends_df["year_month"],
                y=trends_df[col],
                name=metric_label,
                mode="lines+markers",
                connectgaps=False,
                line=dict(color=color, width=2),
                marker=dict(
                    symbol=symbols,
                    size=sizes,
                    color=color,
                    line=dict(width=1.2, color=color),
                ),
                customdata=custom[["total_count", "rated_closed_count", "note"]].values,
                hovertemplate=(
                    "<b>%{x}%{customdata[2]}</b>"
                    f"<br>{metric_label}: <b>%{{y:.2f}}</b>"
                    "<br>Total Created: %{customdata[0]:,}"
                    "<br>Rated Closed: %{customdata[1]:,}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    return apply_civic_theme(fig, height=275, x_title="Creation Month", y_title=y_title)


def _format_ward_table(ward_df: pd.DataFrame) -> pd.DataFrame:
    """Format qualified ward ranking rows to match the compact display schema."""
    if ward_df.empty:
        return pd.DataFrame(columns=["Rank", "Zone", "Ward", "DQI", "Flags", "Priority Score"])

    flags_text = (
        "Doc "
        + ward_df["insufficient_doc_pct"].map(lambda v: f"{v:.1f}%")
        + " · Risk "
        + ward_df["remark_risk_pct"].map(lambda v: f"{v:.1f}%")
    )
    display = pd.DataFrame(
        {
            "Rank": ward_df["priority_rank"].astype(int),
            "Zone": ward_df[config.COL_ZONE].astype(str).str.title(),
            "Ward": ward_df[config.COL_WARD].astype(str).str.title(),
            "DQI": ward_df["avg_dqi"].round(2),
            "Flags": flags_text,
            "Priority Score": ward_df["priority_score"].round(2),
        }
    )
    return display


def _build_explorer_table(audited_df: pd.DataFrame, flag_col: str) -> Tuple[pd.DataFrame, int]:
    """Slice up to _MAX_EXPLORER_ROWS matching closed tickets and build safe human-readable reasons."""
    out_cols = ["Zone", "Ward", "Category", "Status", "Flag", "DQI", "Flag Reason"]
    if audited_df.empty or flag_col not in audited_df.columns:
        return pd.DataFrame(columns=out_cols), 0

    mask = audited_df[flag_col].fillna(False).astype(bool)
    total_matches = int(mask.sum())
    if total_matches == 0:
        return pd.DataFrame(columns=out_cols), 0

    sample = audited_df.loc[mask].head(_MAX_EXPLORER_ROWS)

    flag_texts: List[str] = []
    reason_texts: List[str] = []
    for _, row in sample.iterrows():
        short_labels = [lbl for col, lbl in _FLAG_SHORT_LABELS if bool(row.get(col, False))]
        reasons = [msg for col, msg in _FLAG_REASONS if bool(row.get(col, False))]
        if bool(row.get("has_mixed_signal", False)):
            short_labels.append("Mixed")
            if not reasons:
                reasons.append("Mixed completion and pending/unresolved wording")
            else:
                reasons.append("Also contains completion wording (mixed signal)")
        flag_texts.append(", ".join(short_labels) if short_labels else "Flagged")
        reason_texts.append("; ".join(reasons) if reasons else "Flagged for administrative review")

    dqi_col = (
        sample["documentation_quality_index"].round(0)
        if "documentation_quality_index" in sample.columns
        else pd.Series(float("nan"), index=sample.index)
    )

    display = pd.DataFrame(
        {
            "Zone": sample[config.COL_ZONE].astype(str).str.title() if config.COL_ZONE in sample.columns else "",
            "Ward": sample[config.COL_WARD].astype(str).str.title() if config.COL_WARD in sample.columns else "",
            "Category": sample[config.COL_CATEGORY].astype(str).str.title() if config.COL_CATEGORY in sample.columns else "",
            "Status": sample[config.COL_STATUS].astype(str).str.title() if config.COL_STATUS in sample.columns else "",
            "Flag": flag_texts,
            "DQI": dqi_col,
            "Flag Reason": reason_texts,
        }
    )
    return display, total_matches


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def _fmt_exec_pct(value: Any) -> str:
    """Format a KPI percentage cleanly or return 'N/A' when missing/NaN."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}%"


def _build_dqi_tier_counts(audited_df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], int]:
    """Compute closed-ticket counts and percentages for the 4 DQI tiers."""
    tiers = [
        (0.0, "Missing", THEME["risk_critical"]),
        (25.0, "Short or generic", THEME["risk_moderate"]),
        (60.0, "Moderate detail", THEME["accent"]),
        (100.0, "Detailed", THEME["risk_low"]),
    ]
    if audited_df is None or audited_df.empty or "is_closed" not in audited_df.columns:
        return [
            {"label": lbl, "color": col, "count": 0, "pct": 0.0}
            for _, lbl, col in tiers
        ], 0

    dqi_closed = audited_df.loc[audited_df["is_closed"], "documentation_quality_index"].dropna()
    closed_total = int(len(dqi_closed))
    counts = dqi_closed.value_counts()

    items: List[Dict[str, Any]] = []
    for score_val, lbl, col in tiers:
        cnt = int(counts.get(score_val, 0))
        items.append(
            {
                "label": lbl,
                "color": col,
                "count": cnt,
                "pct": safe_pct(cnt, closed_total),
            }
        )
    return items, closed_total


def _build_dqi_stacked_bar(tier_items: List[Dict[str, Any]], closed_total: int) -> Optional["go.Figure"]:
    """Build a compact 100% horizontal stacked bar showing exact DQI proportions."""
    if go is None or closed_total <= 0:
        return None

    fig = go.Figure()
    for item in tier_items:
        fig.add_trace(
            go.Bar(
                name=item["label"],
                x=[item["pct"]],
                y=["Notes"],
                orientation="h",
                marker=dict(color=item["color"], line=dict(width=0)),
                customdata=[[item["count"], closed_total]],
                hovertemplate=(
                    f"<b>{item['label']}</b><br>"
                    "%{x:.1f}% (%{customdata[0]:,} of %{customdata[1]:,} closed)"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="stack",
        height=68,
        margin=dict(l=0, r=0, t=8, b=8),
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        showlegend=False,
        hoverlabel=dict(
            bgcolor=THEME["bg_main"],
            bordercolor=THEME["border_hover"],
            font=dict(size=12, color=THEME["text_primary"]),
        ),
    )
    fig.update_xaxes(range=[0, 100], visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, showgrid=False, zeroline=False)
    return fig


def _render_verify_filters(
    combos: pd.DataFrame,
    zone_options: List[str],
    cat_options: List[str],
    min_date: Any,
    max_date: Any,
) -> Tuple[str, str, str, Any]:
    """Render existing ra_* filter widgets inside a popover or inline bar."""
    zone = st.selectbox("Zone", zone_options, key="ra_zone")

    if not combos.empty and config.COL_WARD in combos.columns:
        ward_pool = (
            combos[combos[config.COL_ZONE] == zone]
            if zone != "All Zones" and config.COL_ZONE in combos.columns
            else combos
        )
        ward_options = ["All Wards"] + sorted(ward_pool[config.COL_WARD].unique().tolist())
    else:
        ward_options = ["All Wards"]

    if st.session_state.get("ra_ward") not in ward_options:
        st.session_state["ra_ward"] = "All Wards"
    ward = st.selectbox("Ward", ward_options, key="ra_ward")
    category = st.selectbox("Category", cat_options, key="ra_category")

    if min_date is not None and max_date is not None:
        if "ra_date_range" not in st.session_state:
            st.session_state["ra_date_range"] = (min_date, max_date)
        date_val = st.date_input(
            "Date Range",
            min_value=min_date,
            max_value=max_date,
            key="ra_date_range",
        )
    else:
        date_val = ()

    st.button(
        "Reset",
        key="ra_reset",
        on_click=_reset_audit_filters,
        args=(min_date, max_date),
        width="stretch",
    )
    return zone, ward, category, date_val


def _parse_date_range(date_val: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Parse Streamlit date_input value into (start_date, end_date)."""
    start_date: Optional[Any] = None
    end_date: Optional[Any] = None
    if isinstance(date_val, (tuple, list)):
        if len(date_val) == 2:
            start_date, end_date = date_val[0], date_val[1]
        elif len(date_val) == 1:
            start_date = date_val[0]
            end_date = date_val[0]
    return start_date, end_date


def _resolve_active_subcategory(
    zone: str,
    ward: str,
    category: str,
    start_date: Optional[Any],
    end_date: Optional[Any],
) -> Tuple[str, Optional[str]]:
    """Return (active_subcategory_filter, disclosure_caption) for active investigations."""
    if not is_investigation_active():
        return "", None

    inv_ctx = get_investigation_context()
    ctx_zone = str(inv_ctx.get("zone", "")).strip().lower()
    ctx_ward = str(inv_ctx.get("ward", "")).strip().lower()
    ctx_cat = str(inv_ctx.get("category", "")).strip().lower()
    ctx_subcat = str(inv_ctx.get("subcategory", "")).strip()

    matches_case = (
        str(zone).strip().lower() == ctx_zone
        and str(ward).strip().lower() == ctx_ward
        and str(category).strip().lower() == ctx_cat
    )
    if not matches_case:
        render_filter_mismatch_notice(current_zone=zone, current_ward=ward, current_category=category)
        if ctx_subcat:
            return "", "Subcategory scoping is paused while manual filters differ from the active case."
        return "", None
    if ctx_subcat:
        return (
            ctx_subcat,
            f"Scope: Exact case match — **{ward.title()}** ({zone.title()} Zone) · "
            f"**{ctx_subcat.title()}** ({start_date} to {end_date}).",
        )
    return (
        "",
        f"Scope note: No subcategory in active case — auditing all **{category.title()}** complaints.",
    )


def _build_exec_recommendation(
    summary: Dict[str, float],
    flag_breakdown_df: pd.DataFrame,
    is_demo: bool = False,
) -> Tuple[str, str]:
    """Return a concise recommended action and one-line supporting evidence.

    Rules weigh flag prevalence (share of closed tickets) so isolated flags do
    not override widespread documentation gaps. Never implies documentation
    proves field resolution or fraud.
    """
    if is_demo:
        return (
            "In real data, review closed tickets with missing, generic, or unresolved wording first.",
            "Demo preview only — synthetic rows are for exploring this audit workflow, not operational action.",
        )

    closed_cnt = int(summary.get("closed_records", 0))
    insuff_cnt = int(summary.get("insufficient_doc_records", 0))
    insuff_pct = summary.get("insufficient_doc_rate_pct")
    rated_closed_cnt = int(summary.get("rated_closed_records", 0))
    neg_closed_cnt = int(summary.get("closed_negative_feedback_records", 0))
    neg_closed_pct = summary.get("closed_feedback_mismatch_pct")

    flag_counts: Dict[str, int] = {}
    if flag_breakdown_df is not None and not flag_breakdown_df.empty:
        flag_counts = dict(zip(flag_breakdown_df["flag_column"], flag_breakdown_df["count"]))
    pending_cnt = int(flag_counts.get("flag_pending_work", 0))
    unresolved_cnt = int(flag_counts.get("flag_explicit_unresolved", 0))

    if closed_cnt <= 0:
        return (
            "No closed tickets are available to audit in this selection.",
            "Expand the filters or date range to review closure documentation.",
        )

    unresolved_pct = safe_pct(unresolved_cnt, closed_cnt)
    pending_pct = safe_pct(pending_cnt, closed_cnt)
    has_high_docs_gap = pd.notna(insuff_pct) and float(insuff_pct) >= 50.0
    has_moderate_docs_gap = pd.notna(insuff_pct) and float(insuff_pct) >= 25.0
    has_neg_feedback = (
        rated_closed_cnt >= 30
        and pd.notna(neg_closed_pct)
        and float(neg_closed_pct) >= 25.0
    )

    if unresolved_pct >= 5.0:
        action = (
            "Prioritize reviewing closed tickets with unresolved wording, "
            "then sample short or generic closure notes."
            if has_high_docs_gap
            else "Prioritize reviewing closed tickets whose remarks still indicate unresolved work."
        )
    elif pending_pct >= 5.0:
        action = (
            "Prioritize reviewing closed tickets mentioning pending work, "
            "then spot-check short or generic closure notes."
            if has_high_docs_gap
            else "Prioritize reviewing closed tickets whose notes still mention pending work."
        )
    elif has_high_docs_gap:
        spot_parts: List[str] = []
        if unresolved_cnt > 0:
            spot_parts.append("unresolved wording")
        if pending_cnt > 0:
            spot_parts.append("pending wording")
        if spot_parts:
            spot_clause = " Also spot-check flagged tickets with " + " or ".join(spot_parts) + "."
        else:
            spot_clause = ""
        action = (
            "Sample closed tickets with missing or generic notes and encourage "
            "specific closure descriptions (action taken and current status)."
            + spot_clause
        )
    elif has_neg_feedback:
        action = (
            "Review low-rated closed tickets alongside their closure notes "
            "to understand why citizens rated those closures 1–2 stars."
        )
    elif unresolved_pct >= 1.0 or pending_pct >= 1.0:
        action = (
            "Spot-check closed tickets with unresolved or pending wording "
            "and monitor whether the share grows."
        )
    elif has_moderate_docs_gap:
        action = (
            "Spot-check short or generic closure notes and reinforce "
            "consistent documentation standards."
        )
    elif unresolved_cnt > 0 or pending_cnt > 0:
        flagged_n = unresolved_cnt + pending_cnt
        if flagged_n == 1:
            action = (
                "Spot-check the 1 closed ticket with unresolved or pending "
                "wording during routine reviews."
            )
        else:
            action = (
                f"Spot-check the {flagged_n:,} closed tickets with unresolved or pending "
                "wording during routine reviews."
            )
    else:
        action = "Continue periodic spot-checks of closure notes and maintain current note detail."

    evidence_parts: List[str] = []
    if unresolved_cnt > 0:
        evidence_parts.append(f"{unresolved_cnt:,} unresolved-wording ({unresolved_pct:.2f}%)")
    if pending_cnt > 0:
        evidence_parts.append(f"{pending_cnt:,} pending-wording ({pending_pct:.1f}%)")
    if insuff_cnt > 0:
        insuff_val = float(insuff_pct) if pd.notna(insuff_pct) else safe_pct(insuff_cnt, closed_cnt)
        evidence_parts.append(f"{insuff_cnt:,} limited-doc ({insuff_val:.1f}%)")
    if rated_closed_cnt >= 30 and pd.notna(neg_closed_pct):
        evidence_parts.append(
            f"{neg_closed_cnt:,} of {rated_closed_cnt:,} rated closed scored 1–2 stars"
        )
    elif rated_closed_cnt > 0:
        evidence_parts.append(f"small rated closed sample ({rated_closed_cnt:,})")
    else:
        evidence_parts.append("no rated closed tickets")

    evidence = "Based on: " + " · ".join(evidence_parts) + "."
    return action, evidence


def _render_exec_verify_subtitle(summary: Dict[str, float]) -> str:
    """Build one honest dynamic conclusion comparing closure rate and limited docs."""
    closure_pct = summary.get("closure_rate_pct")
    insuff_pct = summary.get("insufficient_doc_rate_pct")
    closed_cnt = int(summary.get("closed_records", 0))
    total_cnt = int(summary.get("total_records", 0))

    if total_cnt <= 0:
        return "No complaints match the current selection."
    if closed_cnt <= 0 or pd.isna(insuff_pct):
        return f"{_fmt_exec_pct(closure_pct)} were marked closed or resolved, with no closed tickets available to score remarks."
    return (
        f"{_fmt_exec_pct(closure_pct)} of complaints were marked closed or resolved, "
        f"yet {_fmt_exec_pct(insuff_pct)} of closed tickets had limited documentation."
    )


def _render_executive_verify(df: pd.DataFrame, is_demo: bool) -> None:
    """Render the minimal, story-driven Executive view for 02 Verify."""
    meta = _get_filter_metadata(df, is_demo=is_demo)
    combos: pd.DataFrame = meta["combos"]
    min_date = meta["min_date"]
    max_date = meta["max_date"]

    zone_options = (
        ["All Zones"] + sorted(combos[config.COL_ZONE].unique().tolist())
        if not combos.empty and config.COL_ZONE in combos.columns
        else ["All Zones"]
    )
    cat_options = (
        ["All Categories"] + sorted(combos[config.COL_CATEGORY].unique().tolist())
        if not combos.empty and config.COL_CATEGORY in combos.columns
        else ["All Categories"]
    )

    header_slot = st.empty()
    meta_left, meta_right = st.columns([5.0, 1.3], gap="small", vertical_alignment="center")
    with meta_right:
        with st.popover("Filters", help="Filter zone, ward, category, or date range", width="stretch"):
            zone, ward, category, date_val = _render_verify_filters(
                combos, zone_options, cat_options, min_date, max_date
            )

    start_date, end_date = _parse_date_range(date_val)
    if start_date is not None and end_date is not None and start_date > end_date:
        with header_slot:
            render_story_header("02 / 05 · VERIFY", "What do closure records actually tell us?")
        st.warning("Start date is after end date. Please choose a valid date range.")
        render_investigation_transition("resolution_audit")
        return

    active_subcategory, scope_caption = _resolve_active_subcategory(
        zone, ward, category, start_date, end_date
    )

    if zone == "All Zones":
        loc_scope = "Citywide"
    elif ward == "All Wards":
        loc_scope = f"{zone.title()} Zone"
    else:
        loc_scope = f"{ward.title()} ({zone.title()} Zone)"
    if active_subcategory:
        issue_scope = active_subcategory.title()
    elif category != "All Categories":
        issue_scope = category.title()
    else:
        issue_scope = "All Categories"

    with meta_left:
        if start_date and end_date:
            st.html(
                f'<div class="ca-find-period">{escape(format_date_range(start_date, end_date))} · '
                f'{escape(loc_scope)} · {escape(issue_scope)}</div>'
            )

    if scope_caption and not scope_caption.startswith("Scope: Exact case match"):
        st.caption(scope_caption)

    with st.spinner("Auditing closure remarks and feedback signals..."):
        result = _get_cached_analysis(
            df,
            is_demo=is_demo,
            zone=zone,
            ward=ward,
            category=category,
            start_date=start_date,
            end_date=end_date,
            subcategory=active_subcategory,
        )

    audited_df: pd.DataFrame = result["audited_df"]
    summary: Dict[str, float] = result["summary"]
    rating_dist_df: pd.DataFrame = result["rating_distribution_df"]
    flag_breakdown_df: pd.DataFrame = result["flag_breakdown_df"]
    ward_ranking_df: pd.DataFrame = result["ward_ranking_df"]
    monthly_trends_df: pd.DataFrame = result["monthly_trends_df"]

    with header_slot:
        render_story_header(
            "02 / 05 · VERIFY",
            "What do closure records actually tell us?",
            _render_exec_verify_subtitle(summary),
        )

    if is_demo:
        st.info(
            "Demo Mode: Showing 60 synthetic sample rows for illustration only. "
            "These closure and documentation numbers do not reflect real municipal records."
        )

    if audited_df.empty:
        if active_subcategory:
            render_simple_empty_state(
                f"No complaints matched '{active_subcategory}' for the selected filters. A broader category is not substituted."
            )
        else:
            render_simple_empty_state("No complaints match the selected filters.")
        render_investigation_transition("resolution_audit")
        return

    total_cnt = int(summary.get("total_records", 0))
    closed_cnt = int(summary.get("closed_records", 0))
    resolved_cnt = int(summary.get("resolved_records", 0))
    closed_or_resolved = closed_cnt + resolved_cnt
    insuff_cnt = int(summary.get("insufficient_doc_records", 0))
    rated_cnt = int(summary.get("rated_records", 0))

    # Three minimal KPIs: green, amber, blue
    render_minimal_kpi_row(
        [
            {
                "label": "Closed or Resolved",
                "value": _fmt_exec_pct(summary.get("closure_rate_pct")),
                "caption": f"{closed_or_resolved:,} of {total_cnt:,} complaints" if total_cnt > 0 else "No complaints",
                "severity": "low",
            },
            {
                "label": "Limited Closure Documentation",
                "value": _fmt_exec_pct(summary.get("insufficient_doc_rate_pct")),
                "caption": f"{insuff_cnt:,} of {closed_cnt:,} closed tickets" if closed_cnt > 0 else "No closed tickets",
                "severity": "moderate",
            },
            {
                "label": "Citizen Rating Coverage",
                "value": _fmt_exec_pct(summary.get("rating_coverage_pct")),
                "caption": f"{rated_cnt:,} of {total_cnt:,} complaints" if total_cnt > 0 else "No complaints",
                "severity": "info",
            },
        ]
    )

    # Primary visualization: compact 100% horizontal stacked documentation bar
    st.html('<div class="ca-section-label">HOW DETAILED WERE THE CLOSURE NOTES?</div>')
    tier_items, scored_closed = _build_dqi_tier_counts(audited_df)
    with st.container(border=True):
        if scored_closed > 0:
            dqi_bar = _build_dqi_stacked_bar(tier_items, scored_closed)
            render_chart_or_empty(dqi_bar, empty_title="No closed tickets to score", height_px=68)
            grid_items = "".join(
                f'<div class="ca-dqi-item">'
                f'<span class="ca-dqi-item-head">'
                f'<span class="ca-sev-dot" style="background-color: {item["color"]}; margin-right: 0;"></span>'
                f'{escape(item["label"])}</span>'
                f'<span class="ca-dqi-item-val">{item["count"]:,} ({item["pct"]:.1f}%)</span>'
                f"</div>"
                for item in tier_items
            )
            st.html(_compact_html(f'<div class="ca-dqi-grid">{grid_items}</div>'))
        else:
            render_simple_empty_state("No closed tickets have scorable closure notes in this selection.")

    if scored_closed > 0:
        good_cnt = tier_items[2]["count"] + tier_items[3]["count"]
        if good_cnt == 0:
            note_text = "No closed tickets included moderate or detailed notes."
        elif good_cnt == scored_closed:
            note_text = "All closed tickets included moderate or detailed notes."
        elif good_cnt < scored_closed / 2:
            note_text = f"Only {good_cnt:,} of {scored_closed:,} closed tickets included moderate or detailed notes."
        else:
            note_text = f"Most closed tickets ({good_cnt:,} of {scored_closed:,}) included moderate or detailed notes."
        st.html(f'<div class="ca-cal-note">{escape(note_text)}</div>')

        action_text, action_evidence = _build_exec_recommendation(
            summary, flag_breakdown_df, is_demo=is_demo
        )
        if is_demo or int(summary.get("closed_records", 0)) <= 0:
            rec_sev = "neutral"
        elif float(summary.get("insufficient_doc_rate_pct") or 0.0) >= 50.0:
            rec_sev = "caution"
        elif action_text.startswith(("Prioritize", "Review low-rated", "Spot-check")):
            rec_sev = "caution"
        else:
            rec_sev = "info"
        render_recommended_action(action_text, evidence=action_evidence, severity=rec_sev)
    st.html(
        '<div class="ca-find-limitation">'
        "Closure notes measure text detail only — they do not prove whether field work succeeded or failed. "
        "Missing citizen ratings are never treated as negative."
        "</div>"
    )

    # Guided transition before optional detailed sections
    render_investigation_transition("resolution_audit")

    # Secondary progressive-disclosure expanders (flat, all collapsed by default)
    rated_closed_cnt = int(summary.get("rated_closed_records", 0))
    neg_closed_cnt = int(summary.get("closed_negative_feedback_records", 0))
    neg_closed_pct = summary.get("closed_feedback_mismatch_pct")
    rating_cov_pct = summary.get("rating_coverage_pct")
    unique_flagged = int(summary.get("flagged_records", 0))
    unique_flag_pct = summary.get("flag_rate_pct")

    with st.expander("Explore citizen feedback", expanded=False):
        neg_text = (
            f"{neg_closed_cnt:,} of {rated_closed_cnt:,} ({float(neg_closed_pct):.1f}%)"
            if rated_closed_cnt > 0 and pd.notna(neg_closed_pct)
            else "0 of 0 (N/A)"
        )
        st.caption(
            f"**Rated complaints:** {rated_cnt:,} of {total_cnt:,} ({_fmt_exec_pct(rating_cov_pct)}) · "
            f"**Negative ratings (1–2 stars, rated closed):** {neg_text}"
        )
        if pd.notna(rating_cov_pct) and float(rating_cov_pct) < 25.0:
            st.caption(
                "Rating coverage is limited, so scores reflect only a small subset of citizens; "
                "missing ratings are never treated as satisfaction."
            )
        else:
            st.caption(
                "Scores reflect only rated complaints; missing ratings are never treated as satisfaction."
            )
        rating_mode = st.segmented_control(
            "Rating View",
            options=["Rated (1–5)", "Include Missing"],
            default="Rated (1–5)",
            label_visibility="collapsed",
            key="ra_rating_view",
        )
        plot_ratings = (
            rating_dist_df
            if rating_mode == "Include Missing"
            else rating_dist_df[rating_dist_df["rating_bucket"] != "Missing / Unrated"]
        )
        render_chart_or_empty(
            build_bar_chart(
                plot_ratings,
                x_col="rating_bucket",
                y_col="count",
                color_col="rating_bucket",
                color_map={
                    "5": THEME["risk_low"],
                    "4": THEME["accent"],
                    "3": THEME["text_secondary"],
                    "2": THEME["risk_moderate"],
                    "1": THEME["risk_critical"],
                    "Missing / Unrated": THEME["text_muted"],
                },
                height=240,
                x_title="Citizen Rating Bucket",
                y_title="Tickets",
            ),
            empty_title="No citizen ratings in selected scope",
        )

    with st.expander("Review closure flags", expanded=False):
        st.caption(
            f"**Unique flagged closed tickets:** {unique_flagged:,} of {closed_cnt:,} "
            f"({_fmt_exec_pct(unique_flag_pct)})."
        )
        st.caption(
            "Flags can overlap: one closed ticket can trigger multiple flags, so bar totals may exceed the unique count."
        )
        indep_flags = flag_breakdown_df[
            ~flag_breakdown_df["flag_column"].isin({"audit_flag", "has_mixed_signal"})
        ].copy()
        render_chart_or_empty(
            build_horizontal_bar_chart(
                indep_flags,
                label_col="flag_name",
                value_col="count",
                bar_color=THEME["risk_moderate"],
                height=240,
                x_title="Closed Tickets",
            ),
            empty_title="No closed-ticket flags available",
        )

    with st.expander("Track documentation over time", expanded=False):
        trend_metric = st.selectbox(
            "Trend Metric",
            options=list(_TREND_METRICS.keys()),
            index=1,
            key="ra_trend_metric",
        )
        render_chart_or_empty(
            _build_trend_chart(monthly_trends_df, trend_metric),
            empty_title="Insufficient data for selected trend",
            empty_message="Closed dissatisfaction is suppressed when fewer than 50 rated closed tickets exist in a month.",
        )

    if len(ward_ranking_df) >= 2:
        with st.expander("Compare wards", expanded=False):
            fb_wards = ward_ranking_df[ward_ranking_df["scoring_basis"] == _FEEDBACK_BASIS_LABEL]
            rm_wards = ward_ranking_df[ward_ranking_df["scoring_basis"] == _REMARKS_ONLY_BASIS_LABEL]
            basis_choice = st.segmented_control(
                "Priority Scoring Cohort",
                options=[
                    f"Feedback + Remarks ({len(fb_wards)})",
                    f"Remarks Only ({len(rm_wards)})",
                ],
                default=f"Feedback + Remarks ({len(fb_wards)})" if not fb_wards.empty else f"Remarks Only ({len(rm_wards)})",
                label_visibility="collapsed",
                key="ra_priority_cohort",
            )
            active_wards = (
                fb_wards.copy()
                if (basis_choice and basis_choice.startswith("Feedback + Remarks"))
                else rm_wards.copy()
            )
            if not active_wards.empty:
                active_wards = active_wards.reset_index(drop=True)
                active_wards["priority_rank"] = active_wards.index + 1
            render_data_table(
                _format_ward_table(active_wards.head(_DEFAULT_WARD_ROWS)),
                empty_title="No wards meet the minimum threshold in this cohort",
            )

    with st.expander("Review flagged complaints", expanded=False):
        selected_flag_label = st.selectbox(
            "Select Audit Flag",
            options=list(_FLAG_SELECTOR_MAP.keys()),
            key="ra_explorer_flag",
        )
        flag_col = _FLAG_SELECTOR_MAP[selected_flag_label]
        explorer_df, total_matches = _build_explorer_table(audited_df, flag_col)
        if total_matches > 0:
            st.caption(
                f"Showing **{len(explorer_df):,}** of **{total_matches:,}** matching closed tickets "
                "(no raw remarks or staff names shown)."
            )
        render_data_table(
            explorer_df,
            empty_title="No matching flagged tickets",
        )

    render_how_calculated(
        [
            "**Closure Rate:** `(closed + resolved) ÷ all complaints × 100`.",
            "**Documentation tiers (closed tickets only):** `0` Missing/punctuation, `25` Short or generic (<8 chars, short Kannada-only exempt), `60` Moderate (8–24 chars), `100` Detailed (25+ chars).",
            "**Rating Coverage:** Complaints with a valid 1–5 rating divided by all complaints.",
        ],
        limitations=[
            "Documentation detail measures text length/specificity only — not actual field repair quality.",
            "Citizen ratings are heavily skewed toward one mobile app and absent in Oct–Dec 2026.",
            "Flags identify records worth reviewing; they do not prove fraud or misconduct.",
        ],
        title="How is documentation assessed?",
    )


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Route 02 Verify between minimal Executive view (default) and full Analyst view."""
    if get_view_mode() != "Analyst":
        is_demo = bool(st.session_state.get("use_demo_dataset", False))
        if df is None or df.empty:
            render_story_header("02 / 05 · VERIFY", "What do closure records actually tell us?")
            render_simple_empty_state(
                "Load cleaned_data.csv or toggle Demo Mode in Settings to inspect this view."
            )
            render_investigation_transition("resolution_audit")
            return
        _render_executive_verify(df, is_demo=is_demo)
        return

    _render_analyst_verify(df)


def _render_analyst_verify(df: Optional[pd.DataFrame] = None) -> None:
    """Render the full Analyst Resolution Quality & Remarks Auditor page."""
    spec = PAGE_MAP["resolution_audit"]
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty
    tag_label = "Synthetic Demo Mode" if is_demo else ("Real Historical Data" if is_live else "Awaiting Data")

    render_page_header(
        spec.title,
        "Helps audit teams identify closed complaints with missing, generic, or warning-word remarks that deserve verification (does not prove fraud).",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    if not is_live:
        render_empty_state(
            "Awaiting processed grievance dataset",
            "Load cleaned_data.csv or toggle Demo Mode (Synthetic) to run the Resolution Quality & Remarks Auditor.",
            min_height_px=240,
        )
        return

    meta = _get_filter_metadata(df, is_demo=is_demo)
    combos: pd.DataFrame = meta["combos"]
    min_date = meta["min_date"]
    max_date = meta["max_date"]

    zone_options = (
        ["All Zones"] + sorted(combos[config.COL_ZONE].unique().tolist())
        if not combos.empty and config.COL_ZONE in combos.columns
        else ["All Zones"]
    )
    cat_options = (
        ["All Categories"] + sorted(combos[config.COL_CATEGORY].unique().tolist())
        if not combos.empty and config.COL_CATEGORY in combos.columns
        else ["All Categories"]
    )

    # Filter bar: [Zone] [Ward] [Category] [Date Range] [Reset]
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([0.95, 1.05, 1.05, 1.25, 0.5], gap="medium")
        with c1:
            zone = st.selectbox("Zone", zone_options, key="ra_zone")

        if not combos.empty and config.COL_WARD in combos.columns:
            ward_pool = (
                combos[combos[config.COL_ZONE] == zone]
                if zone != "All Zones" and config.COL_ZONE in combos.columns
                else combos
            )
            ward_options = ["All Wards"] + sorted(ward_pool[config.COL_WARD].unique().tolist())
        else:
            ward_options = ["All Wards"]

        with c2:
            if st.session_state.get("ra_ward") not in ward_options:
                st.session_state["ra_ward"] = "All Wards"
            ward = st.selectbox("Ward", ward_options, key="ra_ward")
        with c3:
            category = st.selectbox("Category", cat_options, key="ra_category")
        with c4:
            if min_date is not None and max_date is not None:
                if "ra_date_range" not in st.session_state:
                    st.session_state["ra_date_range"] = (min_date, max_date)
                date_val = st.date_input(
                    "Date Range",
                    min_value=min_date,
                    max_value=max_date,
                    key="ra_date_range",
                )
            else:
                date_val = ()
        with c5:
            st.markdown("<div style='height: 1.68rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset",
                key="ra_reset",
                on_click=_reset_audit_filters,
                args=(min_date, max_date),
                width="stretch",
            )

    start_date: Optional[Any] = None
    end_date: Optional[Any] = None
    if isinstance(date_val, (tuple, list)):
        if len(date_val) == 2:
            start_date, end_date = date_val[0], date_val[1]
        elif len(date_val) == 1:
            start_date = date_val[0]
            end_date = date_val[0]

    if start_date is not None and end_date is not None and start_date > end_date:
        st.warning("Start date is after end date. Please choose a valid date range.")
        return

    # Determine exact subcategory scope during active investigation.
    active_subcategory = ""
    if is_investigation_active():
        inv_ctx = get_investigation_context()
        ctx_zone = str(inv_ctx.get("zone", "")).strip().lower()
        ctx_ward = str(inv_ctx.get("ward", "")).strip().lower()
        ctx_cat = str(inv_ctx.get("category", "")).strip().lower()
        ctx_subcat = str(inv_ctx.get("subcategory", "")).strip()

        matches_case = (
            str(zone).strip().lower() == ctx_zone
            and str(ward).strip().lower() == ctx_ward
            and str(category).strip().lower() == ctx_cat
        )
        if not matches_case:
            render_filter_mismatch_notice(current_zone=zone, current_ward=ward, current_category=category)
            if ctx_subcat:
                st.caption("Subcategory scoping is paused while manual filters differ from the active case.")
        elif ctx_subcat:
            active_subcategory = ctx_subcat
            st.caption(
                f"Scope: Exact case match — **{ward.title()}** ({zone.title()} Zone) · "
                f"**{ctx_subcat.title()}** ({start_date} to {end_date})."
            )
        else:
            st.caption(
                f"Scope note: No subcategory in active case — auditing all **{category.title()}** complaints."
            )

    with st.spinner("Auditing closure remarks and feedback signals..."):
        result = _get_cached_analysis(
            df,
            is_demo=is_demo,
            zone=zone,
            ward=ward,
            category=category,
            start_date=start_date,
            end_date=end_date,
            subcategory=active_subcategory,
        )

    audited_df: pd.DataFrame = result["audited_df"]
    summary: Dict[str, float] = result["summary"]
    rating_dist_df: pd.DataFrame = result["rating_distribution_df"]
    flag_breakdown_df: pd.DataFrame = result["flag_breakdown_df"]
    ward_ranking_df: pd.DataFrame = result["ward_ranking_df"]
    monthly_trends_df: pd.DataFrame = result["monthly_trends_df"]

    if audited_df.empty:
        if active_subcategory:
            render_empty_state(
                "No records match the investigated subcategory",
                f"No complaints matched '{active_subcategory}' for the selected Zone, Ward, Category, and Date Range. A broader category is not substituted.",
                min_height_px=220,
            )
        else:
            render_empty_state(
                "No records match the selected filters",
                "Broaden the Zone, Ward, Category, or Date Range filters to view audit metrics.",
                min_height_px=220,
            )
        render_investigation_transition("resolution_audit")
        return

    # KPI Row
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    avg_dqi = summary.get("avg_documentation_quality_index", float("nan"))
    mismatch_pct = summary.get("closed_feedback_mismatch_pct", float("nan"))
    kpis = [
        {
            "label": "Closure Rate",
            "value": _fmt_pct(summary.get("closure_rate_pct")),
            "caption": (
                f"{int(summary['closed_records']):,} closed + {int(summary['resolved_records']):,} resolved · "
                f"{_fmt_pct(summary.get('reopened_status_share_pct'))} reopened"
            ),
            "badge": f"{int(summary['total_records']):,} total",
        },
        {
            "label": "Documentation Quality",
            "value": f"{avg_dqi:.2f}/100" if pd.notna(avg_dqi) else "N/A",
            "caption": f"{_fmt_pct(summary.get('insufficient_doc_rate_pct'), 1)} insufficient (DQI ≤ 25)",
            "badge": "Closed Only",
            "severity": "moderate" if pd.notna(avg_dqi) and avg_dqi < 60 else "low",
        },
        {
            "label": "Feedback Mismatch",
            "value": _fmt_pct(mismatch_pct),
            "caption": (
                f"{int(summary['closed_negative_feedback_records']):,} of "
                f"{int(summary['rated_closed_records']):,} rated closed (≤ 2)"
            ),
            "badge": "Rated Closed",
            "severity": "critical" if pd.notna(mismatch_pct) and mismatch_pct >= 35 else "moderate",
        },
        {
            "label": "Feedback Coverage",
            "value": _fmt_pct(summary.get("rating_coverage_pct")),
            "caption": f"{int(summary['rated_records']):,} rated · {int(summary['unrated_records']):,} missing",
            "badge": "Bias Guard",
            "severity": "info",
        },
    ]
    render_kpi_row(kpis)

    # Key Audit Findings
    flag_counts = dict(zip(flag_breakdown_df["flag_column"], flag_breakdown_df["count"]))
    pending_cnt = int(flag_counts.get("flag_pending_work", 0))
    unresolved_cnt = int(flag_counts.get("flag_explicit_unresolved", 0))
    neg_cnt = int(flag_counts.get("flag_negative_feedback", 0))
    transfer_cnt = int(flag_counts.get("flag_transfer_or_dept_mismatch", 0))
    unique_flagged = int(summary.get("flagged_records", 0))
    closed_total = int(summary.get("closed_records", 0))
    mixed_cnt = int(summary.get("mixed_signal_records", 0))

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_panel_header(
            "Key Audit Findings",
            "Neutral rule-based signals across closed complaints (each ticket counted once in overall flag total).",
            tag=f"{unique_flagged:,} Unique Flagged",
        )
        render_finding_card(
            title=f"{pending_cnt:,} closed tickets contain pending language",
            severity="moderate" if pending_cnt > 0 else "low",
            explanation=(
                "Remarks mention ongoing, upcoming, or awaiting-approval actions despite a closed status "
                "(negations such as 'not pending' are excluded)."
            ),
            evidence=(
                f"{pending_cnt / closed_total * 100:.2f}% of closed tickets"
                if closed_total > 0
                else "0 closed tickets"
            )
            + f" · {mixed_cnt:,} also contain completion wording (mixed signals)",
        )
        render_finding_card(
            title=f"{unresolved_cnt:,} closed tickets contain explicit unresolved language",
            severity="critical" if unresolved_cnt > 0 else "low",
            explanation=(
                "Remarks directly state the issue was not resolved, incomplete, or not attended "
                "(valid policy constraints like 'cannot relocate' and 'no action required' are excluded)."
            ),
            evidence=(
                f"{unresolved_cnt / closed_total * 100:.2f}% of closed tickets"
                if closed_total > 0
                else "0 closed tickets"
            )
            + f" · {transfer_cnt:,} separate transfer / department mismatch mentions",
        )
        render_finding_card(
            title=f"{neg_cnt:,} closed tickets received negative citizen feedback",
            severity="moderate" if neg_cnt > 0 else "low",
            explanation=(
                "Closed complaints rated 1 or 2 out of 5 by responding citizens. "
                "Missing ratings are excluded and never treated as negative."
            ),
            evidence=(
                f"{_fmt_pct(mismatch_pct)} of {int(summary['rated_closed_records']):,} rated closed tickets "
                f"(rating coverage: {_fmt_pct(summary.get('rating_coverage_pct'))})"
            ),
        )

    # Chart Row 1: Audit Flag Breakdown | Citizen Ratings
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    col_l1, col_r1 = st.columns(2, gap="medium")
    with col_l1:
        with st.container(border=True):
            render_panel_header(
                "Which remark or feedback gaps appear most often in closed tickets?",
                "Counts closed complaints matching each independent review flag (one ticket can trigger more than one flag).",
                tag=f"{closed_total:,} Closed",
            )
            indep_flags = flag_breakdown_df[
                ~flag_breakdown_df["flag_column"].isin({"audit_flag", "has_mixed_signal"})
            ].copy()
            flag_fig = build_horizontal_bar_chart(
                indep_flags,
                label_col="flag_name",
                value_col="count",
                bar_color=THEME["risk_moderate"],
                height=275,
                x_title="Closed Tickets",
            )
            render_chart_or_empty(flag_fig, empty_title="No closed-ticket flags available")
            fb_insight, fb_helps, fb_action = _explain_flag_breakdown(indep_flags, closed_total)
            render_chart_explanation(fb_insight, fb_helps, fb_action)
            render_how_calculated(
                [
                    "Uses simple phrase matching with negation guards (for example, `'not pending'` is ignored).",
                    "Flags identify records worth reviewing—they do **not** prove fake or fraudulent closures.",
                ],
            )

    with col_r1:
        with st.container(border=True):
            head_col, ctrl_col = st.columns([1.4, 1.0], gap="small")
            with head_col:
                render_panel_header(
                    "How do responding citizens rate complaint outcomes?",
                    "Shows counts for each 1–5 star bucket; toggle 'Include Missing' to compare against unrated records.",
                )
            with ctrl_col:
                rating_mode = st.segmented_control(
                    "Rating View",
                    options=["Rated (1–5)", "Include Missing"],
                    default="Rated (1–5)",
                    label_visibility="collapsed",
                    key="ra_rating_view",
                )
            plot_ratings = (
                rating_dist_df
                if rating_mode == "Include Missing"
                else rating_dist_df[rating_dist_df["rating_bucket"] != "Missing / Unrated"]
            )
            rating_fig = build_bar_chart(
                plot_ratings,
                x_col="rating_bucket",
                y_col="count",
                color_col="rating_bucket",
                color_map={
                    "5": THEME["risk_low"],
                    "4": THEME["accent"],
                    "3": THEME["text_secondary"],
                    "2": THEME["risk_moderate"],
                    "1": THEME["risk_critical"],
                    "Missing / Unrated": THEME["text_muted"],
                },
                height=275,
                x_title="Citizen Rating Bucket",
                y_title="Tickets",
            )
            render_chart_or_empty(rating_fig, empty_title="No citizen ratings in selected scope")
            rt_insight, rt_helps, rt_action = _explain_ratings(plot_ratings, rating_mode or "Rated (1–5)", summary)
            render_chart_explanation(rt_insight, rt_helps, rt_action)

    # Chart Row 2: Documentation Quality Donut | Monthly Audit Trends
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    col_l2, col_r2 = st.columns(2, gap="medium")
    with col_l2:
        with st.container(border=True):
            render_panel_header(
                "How detailed are the closure remarks recorded by staff?",
                "Splits closed tickets into 4 remark-detail tiers from 0 (missing) to 100 (detailed, 25+ characters).",
                tag="Measures Detail Only",
            )
            dqi_fig = _build_dqi_donut(audited_df, avg_dqi)
            render_chart_or_empty(dqi_fig, empty_title="No closed tickets to score")
            dq_insight, dq_helps, dq_action = _explain_dqi(audited_df, avg_dqi)
            render_chart_explanation(dq_insight, dq_helps, dq_action)
            render_how_calculated(
                [
                    "0 = missing/punctuation only; 25 = generic or <8 chars (Kannada-only exempt); 60 = 8–24 chars; 100 = 25+ chars.",
                    "DQI measures text detail only—not whether field repair work was actually done.",
                ],
            )

    with col_r2:
        with st.container(border=True):
            t_head, t_ctrl = st.columns([1.25, 1.05], gap="small")
            with t_head:
                render_panel_header(
                    "Is closure quality improving or worsening over time?",
                    "Tracks monthly creation cohorts; open diamonds mark incomplete partial months.",
                )
            with t_ctrl:
                trend_metric = st.selectbox(
                    "Trend Metric",
                    options=list(_TREND_METRICS.keys()),
                    index=0,
                    label_visibility="collapsed",
                    key="ra_trend_metric",
                )
            trend_fig = _build_trend_chart(monthly_trends_df, trend_metric)
            render_chart_or_empty(
                trend_fig,
                empty_title="Insufficient data for selected trend",
                empty_message="Closed dissatisfaction is suppressed (NaN) for months with fewer than 50 rated closed tickets.",
            )
            tr_insight, tr_helps, tr_action = _explain_audit_trend(monthly_trends_df, trend_metric)
            render_chart_explanation(tr_insight, tr_helps, tr_action)

    # Guided transition after primary audit charts (before ward table & ticket explorer)
    render_investigation_transition("resolution_audit")

    # Ward Investigation Priority
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_panel_header(
            "Ward Investigation Priority",
            "Qualified Zone + Ward pairs (≥100 closed tickets; excludes unknown zone and BBMP HO / non ward).",
            tag=f"{len(ward_ranking_df)} Qualified Wards",
        )
        fb_wards = ward_ranking_df[ward_ranking_df["scoring_basis"] == _FEEDBACK_BASIS_LABEL] if not ward_ranking_df.empty else ward_ranking_df
        rm_wards = ward_ranking_df[ward_ranking_df["scoring_basis"] == _REMARKS_ONLY_BASIS_LABEL] if not ward_ranking_df.empty else ward_ranking_df

        basis_choice = st.segmented_control(
            "Priority Scoring Cohort",
            options=[
                f"Feedback + Remarks ({len(fb_wards)})",
                f"Remarks Only ({len(rm_wards)})",
            ],
            default=f"Feedback + Remarks ({len(fb_wards)})" if not fb_wards.empty else f"Remarks Only ({len(rm_wards)})",
            label_visibility="collapsed",
            key="ra_priority_cohort",
        )
        if basis_choice and basis_choice.startswith("Feedback + Remarks"):
            active_wards = fb_wards.copy()
            st.caption("Basis: **50% Insufficient Doc + 30% Remark Risk + 20% Closed Dissatisfaction** (≥30 rated closed tickets).")
        else:
            active_wards = rm_wards.copy()
            st.caption("Basis: **62.5% Insufficient Doc + 37.5% Remark Risk** (fewer than 30 rated closed tickets; kept separate for fair comparison).")

        if not active_wards.empty:
            active_wards = active_wards.reset_index(drop=True)
            active_wards["priority_rank"] = active_wards.index + 1

        show_all_key = "ra_show_all_wards"
        show_all = bool(st.session_state.get(show_all_key, False))
        shown_wards = active_wards if show_all else active_wards.head(_DEFAULT_WARD_ROWS)
        render_data_table(
            _format_ward_table(shown_wards),
            empty_title="No wards meet the minimum threshold in this cohort",
            empty_message="Select a broader filter or switch scoring cohort above.",
        )

        btn_left, btn_spacer, btn_right = st.columns([1.2, 3.0, 1.3], gap="small")
        with btn_left:
            if len(active_wards) > _DEFAULT_WARD_ROWS:
                if st.button(
                    "Show Top 20" if show_all else f"Show All ({len(active_wards)})",
                    key="ra_toggle_all_wards",
                ):
                    st.session_state[show_all_key] = not show_all
                    st.rerun()
        with btn_right:
            csv_bytes = active_wards.to_csv(index=False).encode("utf-8") if not active_wards.empty else b""
            st.download_button(
                "Download CSV",
                data=csv_bytes,
                file_name="resolution_ward_priority.csv",
                mime="text/csv",
                disabled=active_wards.empty,
                width="stretch",
                key="ra_download_wards",
            )

    # Flagged Ticket Explorer
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_panel_header(
            "Flagged Ticket Explorer",
            "Sample of flagged closed complaints (up to 200 rows; no raw remarks, staff names, or personal info displayed).",
            tag="Review Queue",
        )
        selected_flag_label = st.selectbox(
            "Select Audit Flag",
            options=list(_FLAG_SELECTOR_MAP.keys()),
            key="ra_explorer_flag",
        )
        flag_col = _FLAG_SELECTOR_MAP[selected_flag_label]
        explorer_df, total_matches = _build_explorer_table(audited_df, flag_col)
        if total_matches > 0:
            st.caption(
                f"Showing **{len(explorer_df):,}** of **{total_matches:,}** matching closed tickets."
            )
        render_data_table(
            explorer_df,
            empty_title="No matching flagged tickets",
            empty_message="Try another audit flag or widen the active filters.",
        )

    # Methodology & Limitations
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    render_methodology_section(
        "Methodology & Limitations",
        methodology_points=[
            "**Closure Rate:** `(closed + resolved) / total × 100`. **Reopened Status Share** counts only tickets currently in `reopen` status.",
            "**Feedback Mismatch:** `count(closed & rating <= 2) / count(closed & rated) × 100`. Missing ratings remain `NaN` and are never treated as negative.",
            "**Closed-Ticket Flags:** Normalized generic phrases + common typos and word-boundary regex with negation guards (`not pending`, `no action required`, `not transferred`), policy-constraint safety, and `forest` category guard. Overall `audit_flag` counts each ticket once.",
            "**Documentation Quality Index (DQI):** `0` = missing/punctuation only, `25` = generic or `< 8` chars (non-Kannada), `60` = non-generic `8–24` chars (or short Kannada-only), `100` = non-generic `>= 25` chars.",
            "**Ward Ranking:** Grouped by `(Zone Name, Ward Name)` with `>= 100` closed tickets (excluding `unknown` zone and `bbmp ho / non ward`). Cohorts using `50/30/20` (`>= 30` rated closed) and `62.5/37.5` (`< 30` rated closed) are separated for fair comparison.",
            "**Monthly Trends:** Creation-cohort months with partial boundary months marked as open diamonds and dissatisfaction set to `NaN` when `< 50` rated closed.",
        ],
        limitations=[
            "No closure timestamps (`closed_at` / `resolution_hours`) or reopen-event logs exist in `cleaned_data.csv`, so turnaround time and repeat-reopen cycles cannot be measured.",
            "Citizen ratings are `96.78%` missing, heavily concentrated in one mobile app, strongly bimodal (`1` vs `5`), and drop to `0%` in Oct–Dec 2026.",
            "Repeated generic remarks reflect workflow habits and do **not** prove wrongdoing, fraud, or fake closure. DQI measures remark detail, not actual field-work quality.",
            "Keyword rules miss sarcasm, unlisted typos, and most Kannada nuances; all flags mean *worthy of administrative review* only.",
        ],
    )
