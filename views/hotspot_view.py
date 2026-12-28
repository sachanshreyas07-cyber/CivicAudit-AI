"""Module 04: Historical Complaint Pressure view (presentation & investigation handling).

NOTE: This page displays relative historical complaint pressure scores from
src/hotspot_predictor.py. It does NOT perform ML forecasting or measure neglect.
"""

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
from src.hotspot_predictor import compute_ward_neglect_scores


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
    """Render the minimal Executive View for 04 Predict (Historical Complaint Pressure)."""
    is_demo = bool(st.session_state.get("use_demo_dataset", False))
    is_live = df is not None and not df.empty

    if not is_live:
        render_story_header(
            "04 / 05 · ASSESS",
            "How much complaint pressure does this ward face?",
            "Load cleaned_data.csv or enable Demo Mode in Settings to inspect historical complaint pressure.",
        )
        st.caption("Historical volume score only — not a forecast, neglect measure, or future risk.")
        render_simple_empty_state("No grievance dataset is loaded.")
        render_investigation_transition("hotspot_risk")
        return

    required_cols = [config.COL_WARD, config.COL_CREATED_AT]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        render_story_header(
            "04 / 05 · ASSESS",
            "How much complaint pressure does this ward face?",
        )
        st.caption("Historical volume score only — not a forecast, neglect measure, or future risk.")
        render_simple_empty_state(f"Dataset is missing required column(s): {missing_cols}.")
        render_investigation_transition("hotspot_risk")
        return

    wards = ["All Wards"] + sorted(df[config.COL_WARD].dropna().astype(str).unique().tolist())
    if config.COL_CATEGORY in df.columns:
        categories = ["All Categories"] + sorted(
            df[config.COL_CATEGORY].dropna().astype(str).unique().tolist()
        )
    else:
        categories = ["All Categories"]

    # Guard session state values cleanly before rendering widgets.
    if st.session_state.get("hs_ward") not in wards:
        st.session_state["hs_ward"] = "All Wards"
    if st.session_state.get("hs_category") not in categories:
        st.session_state["hs_category"] = "All Categories"
    if "hs_lookback" not in st.session_state:
        st.session_state["hs_lookback"] = config.HOTSPOT_LOOKBACK_DAYS

    header_slot = st.empty()
    meta_left, meta_right = st.columns([5.0, 1.3], gap="small", vertical_alignment="center")
    with meta_right:
        with st.popover("Filters", help="Filter highlighted ward, category scope, or recent window", width="stretch"):
            ward = st.selectbox("Highlight Ward", wards, key="hs_ward")
            category = st.selectbox("Category Scope", categories, key="hs_category")
            lookback = st.slider("Recent Window (Days)", 7, 90, key="hs_lookback")
            st.button("Reset", key="hs_reset", on_click=_reset_hotspot_filters, width="stretch")

    quality_info = _inspect_location_quality(df)
    data = _compute_live_hotspot(
        df=df,
        selected_ward=ward,
        selected_category=category,
        lookback_days=int(lookback),
        quality_info=quality_info,
        is_demo=is_demo,
    )
    kpis, headline = _build_exec_hotspot_kpis_and_headline(
        data=data,
        selected_category=category,
        lookback_days=int(lookback),
        is_demo=is_demo,
    )

    with header_slot:
        render_story_header(
            "04 / 05 · ASSESS",
            "How much complaint pressure does this ward face?",
            headline,
        )

    if data["window_start"] is not None and data["window_end"] is not None:
        recent_range_text = format_date_range(data["window_start"], data["window_end"])
    else:
        recent_range_text = "Unavailable"
    with meta_left:
        st.html(
            f'<div class="ca-find-period">'
            f'{recent_range_text} ({int(lookback)}d) · {category} · '
            f'{data["population_size"]:,} ward labels (citywide)</div>'
        )

    # Single compact scope + historical-scoring disclosure
    scope_prefix = ""
    if is_investigation_active():
        inv_ctx_scope = get_investigation_context()
        inv_cat_scope = str(inv_ctx_scope.get("category", "")).strip()
        if category == "All Categories" and inv_cat_scope:
            scope_prefix = "Scope widened to All Categories for fair citywide comparison. "
    st.caption(
        f"{scope_prefix}Historical volume score only — not a forecast, neglect measure, or future risk. "
        "Merged ward names combine multiple zones, so zone-specific ranks are unavailable for merged labels."
    )

    if is_demo:
        st.info(
            "Demo mode contains 60 synthetic rows evenly split across 4 wards (15 each). "
            "Switch off Demo Mode to view real historical complaint pressure scores."
        )

    # Investigation & manual override disclosures
    h_info = data.get("highlight_info")
    if is_investigation_active():
        inv_ctx = get_investigation_context()
        inv_ward = str(inv_ctx.get("ward", "")).strip()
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

    # Relevant data-quality warnings (hide irrelevant notes in Demo empty states)
    notes = []
    show_data_notes = not (is_demo and data["all_scores_zero"])
    if show_data_notes:
        if quality_info["dup_ward_count"] > 0 and not (
            h_info is not None and not h_info.get("not_found") and h_info.get("is_merged")
        ):
            notes.append(f"{quality_info['dup_ward_count']:,} merged ward names")
        if data["inactive_count"] > 0:
            notes.append(f"{data['inactive_count']:,} with no recent recorded reports ({int(lookback)}d)")
        if quality_info["last_day_is_partial"] and quality_info["max_date"] is not None:
            last_dt_str = f"{format_date_label(quality_info['max_date'])} {quality_info['max_date'].strftime('%H:%M')}"
            notes.append(
                f"partial final day included in {int(lookback)}d count "
                f"({last_dt_str}, {quality_info['last_day_count']:,} rows; excluded from monthly trend)"
            )
        if quality_info["unknown_zone_rows"] > 0 or quality_info["bbmp_non_ward_rows"] > 0:
            notes.append(
                f"includes {quality_info['unknown_zone_rows']:,} 'unknown' and "
                f"{quality_info['bbmp_non_ward_rows']:,} 'bbmp ho / non ward' rows"
            )
    if notes:
        st.caption("Data notes: " + " · ".join(notes) + ".")

    # Exactly three minimal KPIs
    render_minimal_kpi_row(kpis)

    # Primary visualization: monthly complaint trend for selected ward; Top 10 ranking for citywide
    trend_res = None
    if h_info is not None:
        is_merged_ward = bool(not h_info.get("not_found") and h_info.get("is_merged"))
        section_title = "COMBINED MONTHLY COMPLAINT TREND" if is_merged_ward else "MONTHLY COMPLAINT TREND"
        st.html(f'<div class="ca-section-label">{section_title}</div>')
        with st.container(border=True):
            trend_res = _build_ward_monthly_trend(
                df=df,
                ward_name=h_info["ward_name"],
                selected_category=category,
                max_months=6,
            )
            st.markdown(f"**{trend_res['headline']}**")
            if is_merged_ward:
                z_names = ", ".join(z.title() for z in h_info["zones_list"])
                st.caption(
                    f"⚠ Combined across {h_info['zone_count']} zones ({z_names}) — "
                    "not zone-specific."
                )

            trend_fig = _build_monthly_trend_chart(trend_res, is_merged=is_merged_ward)
            if trend_fig is not None:
                render_chart_or_empty(trend_fig, empty_title="Monthly trend unavailable", height_px=265)
            else:
                excl_note = ""
                if trend_res["excluded_months"]:
                    excl_note = f" Excluded partial month(s): {', '.join(trend_res['excluded_months'])}."
                render_simple_empty_state(
                    f"Not enough complete calendar months to display a monthly trend.{excl_note}"
                )

            if trend_res.get("detail_caption"):
                st.caption(trend_res["detail_caption"].rstrip(".") + ".")
            short_notes = []
            if trend_res["months_shown"]:
                short_notes.append(
                    f"Months shown: {trend_res['months_shown'][0]} to {trend_res['months_shown'][-1]}"
                )
            if trend_res["excluded_months"]:
                short_notes.append(
                    f"Partial excluded: {', '.join(trend_res['excluded_months'])}"
                )
            if trend_res["missing_months"]:
                short_notes.append(
                    f"Missing kept blank: {', '.join(trend_res['missing_months'])}"
                )
            if trend_res["has_decline"] or int(h_info.get("recent_complaints", 0)) == 0:
                short_notes.append(
                    "Lower counts may reflect reporting changes, not confirmed improvement"
                )
            if short_notes:
                st.caption(" · ".join(short_notes) + ".")
    else:
        st.html('<div class="ca-section-label">TOP 10 WARD LABELS</div>')
        with st.container(border=True):
            if data["population_size"] == 0:
                render_simple_empty_state(
                    "No complaints matched the selected category scope. Open Filters to reset."
                )
            elif data["all_scores_zero"]:
                render_simple_empty_state(
                    "All 4 synthetic demo wards have identical complaint counts, so relative scores are all 0.0."
                )
            elif not data["can_compare"]:
                render_simple_empty_state(
                    "At least 2 wards with complaints are needed to show a relative ranking (single-ward fallback 50.0 is hidden)."
                )
            else:
                top10_res = _build_citywide_top10_ranking_chart(
                    table_df=data["table_df"],
                    lookback_days=int(lookback),
                )
                st.markdown(f"**{top10_res['headline']}**")
                render_chart_or_empty(top10_res["fig"], empty_title="Relative ranking unavailable", height_px=320)
                chart_notes = []
                if top10_res["merged_count"] > 0:
                    chart_notes.append("* Combined across multiple zones; not a zone-specific ranking")
                if top10_res["inactive_count"] > 0:
                    chart_notes.append(
                        "Grey bars had no recent reports (may reflect reporting or administrative changes, not resolution)"
                    )
                if chart_notes:
                    st.caption(" · ".join(chart_notes) + ".")

    # One compact evidence-based recommended action BEFORE guided navigation
    exec_rec = _build_exec_hotspot_recommended_action(
        data=data,
        trend_res=trend_res,
        is_demo=is_demo,
    )
    if exec_rec["action"].startswith(("Gather sufficient", "Collect more")):
        hs_rec_sev = "neutral"
    elif exec_rec["action"].startswith(("Verify", "Monitor rising")):
        hs_rec_sev = "caution"
    else:
        hs_rec_sev = "info"
    render_recommended_action(
        action=exec_rec["action"],
        evidence=exec_rec["evidence"],
        label=exec_rec["label"],
        severity=hs_rec_sev,
    )

    # Guided navigation BEFORE the three flat collapsed expanders
    render_investigation_transition("hotspot_risk")

    # Three flat collapsed Executive expanders
    table_df = data["table_df"]
    with st.expander("Explore ward pressure scores", expanded=False):
        # When a ward is selected, keep the historical pressure ranking chart here.
        if h_info is not None:
            if data["population_size"] == 0:
                render_simple_empty_state("No complaints matched the selected category scope.")
            elif data["all_scores_zero"]:
                render_simple_empty_state(
                    "All 4 synthetic demo wards have identical counts, so relative scores are all 0.0."
                )
            elif not data["can_compare"]:
                render_simple_empty_state(
                    "At least 2 wards are needed to show a relative ranking (single-ward fallback 50.0 is hidden)."
                )
            else:
                rank_fig = build_horizontal_bar_chart(
                    data["ward_rank_df"],
                    label_col="Ward Label",
                    value_col="Pressure Score",
                    bar_color=THEME["risk_moderate"],
                    height=280,
                    x_title="Historical Complaint Pressure Score (0–100)",
                )
                render_chart_or_empty(rank_fig, empty_title="Relative ranking unavailable")
                if not h_info.get("not_found"):
                    st.caption(
                        f"★ marks **{h_info['ward_name'].title()}** against the top 12 ward labels "
                        f"(0–100 relative historical volume scale)."
                    )
        if quality_info["dup_ward_count"] > 0 and not (is_demo and data["all_scores_zero"]):
            st.caption(
                "Rows with `Zones = N zones (merged)` combine multiple zones under one `Ward Name`, "
                "so `Zone-Specific Rank` shows `Merged`."
            )
        render_data_table(
            table_df,
            empty_title="No ward pressure scores computed",
            empty_message="Broaden filters or load a grievance dataset to view scores.",
        )

    with st.expander("Explore pressure distribution", expanded=False):
        if data["all_scores_zero"] or not data["can_compare"]:
            render_simple_empty_state(
                "Pressure tier distribution is unavailable for the current selection."
            )
        else:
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
                height=260,
                x_title="Pressure Tier",
                y_title="Number of Ward Labels",
            )
            render_chart_or_empty(dist_fig, empty_title="Tier distribution unavailable")
            st.caption(
                f"High (≥70): {data['high_count']:,} · Moderate (40–69.9): "
                f"{data['moderate_count']:,} · Low (<40): {data['low_count']:,}."
            )

    with st.expander("How is pressure calculated?", expanded=False):
        st.markdown(
            "- **Formula:** MinMax scaling across all ward labels in the selected category scope: "
            "**40% total complaints + 40% recent complaints** (last N days) **+ 20% recent share**.\n"
            "- **Full-population comparison:** Scores are always calculated across all wards before "
            "highlighting a selected ward. The single-ward fallback (`50.0`) is never displayed as meaningful.\n"
            "- **Merged wards:** The backend currently groups by `Ward Name` alone without `Zone Name`, "
            "so exact zone-specific ranks are unavailable for merged names.\n"
            "- **Limitations:** Measures relative historical complaint volume only—not neglect, "
            "service failure, or future risk. Inactive legacy wards can stay elevated from old total "
            "volume, and newly split wards can be boosted by high recent share.\n\n"
            "Switch to **Analyst View** for full explanations and data-quality diagnostics."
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
        "Historical Complaint Pressure",
        "Shows relative historical complaint volume per ward label. This is not a measure of neglect or a future forecast.",
        status_tag=tag_label,
        module_num=spec.module_num,
        icon_key=spec.icon_key,
    )

    # Compact single forecasting disclosure
    st.caption(
        "Forecasting is not connected. Scores reflect historical complaint volume only."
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
            "No ML forecasting model is currently connected to this page (`notebooks/hotspot_predictor.ipynb` is prepared through Phase 3 Feature Engineering).",
        ],
        limitations=[
            "Scores measure relative historical complaint volume only—not neglect, resolution quality, backlog severity, or future demand.",
            "Relative scores shift whenever the category filter or recent-day window changes.",
            "Identical ward names across multiple zones are combined by the backend; exact zone-specific ranks are unavailable for merged wards.",
            "Inactive wards (0 recent complaints), partial final days, and `unknown` / `bbmp ho / non ward` records remain in the backend calculation.",
        ],
    )
