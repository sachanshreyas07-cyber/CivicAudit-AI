"""Global layout components: CSS injection, compact header, underline navigation, page headers, and footer."""

from html import escape
from pathlib import Path
from typing import List, Optional

import streamlit as st

from components.explain import humanize_issue_label
from components.icons import get_icon_svg
from config import (
    APP_NAME,
    APP_STATUS_LABEL,
    APP_SUBTITLE,
    COL_CATEGORY,
    COL_SUBCATEGORY,
    COL_WARD,
    COL_ZONE,
    DATASET_LABEL,
    DEFAULT_PAGE_KEY,
    PAGE_MAP,
    PageSpec,
)

VIEW_MODES: List[str] = ["Executive", "Analyst"]


def format_date_label(value) -> str:
    """Format a date or timestamp as 'Dec 1, 2025' safely (Windows-friendly)."""
    if value is None:
        return "Unavailable"
    try:
        import pandas as pd

        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            return "Unavailable"
        return f"{ts.strftime('%b')} {ts.day}, {ts.year}"
    except Exception:
        return "Unavailable"


def format_date_range(start_val, end_val) -> str:
    """Format start and end dates as 'Dec 1, 2025 – Nov 30, 2026'."""
    if start_val is None or end_val is None:
        return "Period unavailable"
    start_txt = format_date_label(start_val)
    end_txt = format_date_label(end_val)
    if start_txt == "Unavailable" or end_txt == "Unavailable":
        return "Period unavailable"
    if start_txt == end_txt:
        return start_txt
    return f"{start_txt} – {end_txt}"


def format_month_label(ym) -> str:
    """Format a YYYY-MM string or date as 'Dec 2025' safely."""
    if ym is None:
        return "Unavailable"
    try:
        import pandas as pd

        text = str(ym).strip()
        if not text:
            return "Unavailable"
        if len(text) == 7 and text[4] == "-":
            return pd.Period(text, freq="M").strftime("%b %Y")
        ts = pd.to_datetime(ym, errors="coerce")
        if pd.isna(ts):
            return "Unavailable"
        return ts.strftime("%b %Y")
    except Exception:
        return "Unavailable"


def format_month_range(start_ym, end_ym) -> str:
    """Format start and end months as 'Dec 2025 – Nov 2026'."""
    if not start_ym or not end_ym:
        return "Period unavailable"
    start_txt = format_month_label(start_ym)
    end_txt = format_month_label(end_ym)
    if start_txt == "Unavailable" or end_txt == "Unavailable":
        return "Period unavailable"
    if start_txt == end_txt:
        return start_txt
    return f"{start_txt} – {end_txt}"


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly without extra whitespace."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def load_css(css_path: Optional[Path] = None) -> None:
    """Inject the centralized application stylesheet cleanly via st.html."""
    target = css_path or (Path(__file__).resolve().parent.parent / "assets" / "styles.css")
    if target.exists():
        st.html(target)


def get_view_mode() -> str:
    """Return the active viewing mode ('Executive' or 'Analyst')."""
    mode = st.session_state.get("view_mode", "Executive")
    if mode not in VIEW_MODES:
        return "Executive"
    return str(mode)


def render_brand() -> None:
    """Render the compact CivicAudit AI brand lockup."""
    logo_svg = get_icon_svg("brand")
    st.html(
        _compact_html(
            f"""
            <div class="ca-brand">
                <div class="ca-logo">{logo_svg}</div>
                <div class="ca-brand-text">
                    <span class="ca-brand-title">CivicAudit <span class="ca-ai-accent">AI</span></span>
                    <span class="ca-brand-subtitle">{escape(APP_SUBTITLE)}</span>
                </div>
            </div>
            """
        )
    )


def render_header() -> None:
    """Render the standalone persistent CivicAudit AI header."""
    st.html(
        _compact_html(
            f"""
            <div class="ca-header">
                <div class="ca-brand">
                    <div class="ca-logo">{get_icon_svg("brand")}</div>
                    <div class="ca-brand-text">
                        <span class="ca-brand-title">CivicAudit <span class="ca-ai-accent">AI</span></span>
                        <span class="ca-brand-subtitle">{escape(APP_SUBTITLE)}</span>
                    </div>
                </div>
            </div>
            """
        )
    )


def render_dataset_badge(source_mode: str) -> None:
    """Render a compact dataset status pill for the right side of the header."""
    if source_mode == "real":
        label = "Historical Records"
        dot_color = "#34D399"
    elif source_mode == "demo":
        label = "Synthetic Demo"
        dot_color = "#FBBF24"
    else:
        label = "Unavailable"
        dot_color = "#F87171"

    st.html(
        _compact_html(
            f"""
            <div class="ca-badge-wrap">
                <span class="ca-status-chip">
                    <span class="ca-pulse-dot" style="background-color: {dot_color};"></span>
                    {label}
                </span>
            </div>
            """
        )
    )


def render_view_mode_selector() -> str:
    """Render the compact Executive | Analyst segmented control backed by session_state."""
    if "view_mode" not in st.session_state or st.session_state["view_mode"] not in VIEW_MODES:
        st.session_state["view_mode"] = "Executive"

    current_mode = st.session_state["view_mode"]
    with st.container(key="ca_view_mode"):
        chosen = st.segmented_control(
            "Viewing Mode",
            options=VIEW_MODES,
            default=current_mode,
            label_visibility="collapsed",
            key="view_mode_control",
            help="Switch between Executive summary focus and Analyst detail focus.",
        )

    # Guard against clicking an already-selected segment (Streamlit can return None).
    if chosen in VIEW_MODES and chosen != current_mode:
        st.session_state["view_mode"] = chosen
    elif chosen is None:
        st.session_state["view_mode"] = current_mode

    return get_view_mode()


def render_top_nav(pages: List[PageSpec], active_key: str) -> str:
    """Render slim underline top navigation with subtle visited indicators and More menu."""
    selected_key = active_key
    primary_pages = [page for page in pages if not page.in_more_menu]
    more_pages = [page for page in pages if page.in_more_menu]
    more_is_active = any(page.key == active_key for page in more_pages)

    inv_active = is_investigation_active()
    visited_set = set(st.session_state.get("visited_investigation_stages", [])) if inv_active else set()

    with st.container(key="ca_top_nav", horizontal=True, gap="small"):
        for page in primary_pages:
            is_active = page.key == active_key
            is_visited = inv_active and (not is_active) and (page.key in visited_set)
            btn_label = (
                f"{page.module_num} {page.label}" if page.module_num else page.label
            )
            help_text = page.tooltip or page.subtitle
            if is_visited:
                help_text = f"{help_text} (visited — not verified)"

            if is_visited:
                with st.container(key=f"ca_nav_visited_{page.key}"):
                    if st.button(
                        btn_label,
                        key=f"top_nav_{page.key}",
                        type="secondary",
                        help=help_text,
                    ):
                        selected_key = page.key
            else:
                if st.button(
                    btn_label,
                    key=f"top_nav_{page.key}",
                    type="primary" if is_active else "secondary",
                    help=help_text,
                ):
                    selected_key = page.key

        if more_pages:
            more_label = "More · GIS Map" if more_is_active else "More"
            more_key = "ca_nav_more_active" if more_is_active else "ca_nav_more"
            with st.container(key=more_key):
                with st.popover(more_label, help="Additional tools and views"):
                    for page in more_pages:
                        is_active = page.key == active_key
                        if st.button(
                            page.label,
                            key=f"top_nav_{page.key}",
                            type="primary" if is_active else "secondary",
                            help=page.tooltip or page.subtitle,
                            width="stretch",
                        ):
                            selected_key = page.key

    return selected_key


def render_investigation_banner(active_page: str) -> None:
    """Render a compact horizontal banner below primary nav during active investigation.

    Hidden on Homepage, GIS Map, and independent browsing.
    """
    if not is_investigation_active() or active_page not in _INVESTIGATION_STAGE_KEYS:
        return

    ctx = get_investigation_context()
    ward_display = str(ctx.get("ward", "")).strip().title()
    zone_display = str(ctx.get("zone", "")).strip().title()
    subcat_raw = str(ctx.get("subcategory", "")).strip()
    issue_text = humanize_issue_label(subcat_raw) if subcat_raw else str(ctx.get("category", "")).strip().lower()
    if issue_text:
        issue_display = issue_text[0].upper() + issue_text[1:]
    else:
        issue_display = "Selected issue"

    zone_html = (
        f'<span class="ca-inv-zone">{escape(zone_display)} Zone</span>'
        if zone_display
        else ""
    )

    with st.container(key="ca_inv_banner"):
        info_col, change_col, end_col = st.columns(
            [6.2, 1.35, 1.6],
            gap="small",
            vertical_alignment="center",
        )
        with info_col:
            st.html(
                _compact_html(
                    f"""
                    <div class="ca-inv-text" title="{escape(zone_display)} Zone">
                        <span class="ca-inv-prefix">Investigating:</span>
                        <span class="ca-inv-case">{escape(ward_display)} &middot; {escape(issue_display)}</span>
                        {zone_html}
                    </div>
                    """
                )
            )
        with change_col:
            if st.button(
                "Change Case",
                key="inv_banner_change_case",
                type="secondary",
                help="End this case and pick a different issue in 01 Find",
                width="stretch",
            ):
                end_investigation()
                navigate_investigation("chronic_loop")
        with end_col:
            if st.button(
                "End Investigation",
                key="inv_banner_end",
                type="secondary",
                help="Clear active case and keep browsing this page",
                width="stretch",
            ):
                end_investigation()
                st.rerun()


def render_page_header(
    title: str,
    subtitle: str,
    status_tag: Optional[str] = None,
    module_num: Optional[str] = None,
    icon_key: str = "grid",
) -> None:
    """Render a consistent module-aware page header with outline icon and numerical identity."""
    eyebrow_label = (
        f"MODULE {module_num}"
        if module_num
        else ("SPATIAL LAYER" if icon_key == "map" else "SYSTEM OVERVIEW")
    )
    icon_html = get_icon_svg(icon_key, color="#38BDF8", size=14)
    tag_html = f'<span class="ca-data-tag">{escape(status_tag)}</span>' if status_tag else ""

    st.html(
        _compact_html(
            f"""
            <div class="ca-page-header">
                <div>
                    <div class="ca-page-eyebrow">{icon_html}<span>{escape(eyebrow_label)}</span></div>
                    <h1 class="ca-page-title">{escape(title)}</h1>
                    <p class="ca-page-subtitle">{escape(subtitle)}</p>
                </div>
                {tag_html}
            </div>
            """
        )
    )


INVESTIGATION_STAGES: List[tuple] = [
    ("chronic_loop", "Find"),
    ("resolution_audit", "Verify"),
    ("lead_lag", "Connect"),
    ("hotspot_risk", "Predict"),
    ("resource_optimizer", "Act"),
]

_INVESTIGATION_STAGE_KEYS = {key for key, _ in INVESTIGATION_STAGES}

# Existing filter widget keys used across the five analytical modules.
_TRANSFERRED_FILTER_KEYS: List[str] = [
    "cl_zone",
    "cl_ward",
    "cl_category",
    "cl_subcategory",
    "ra_zone",
    "ra_ward",
    "ra_category",
    "ra_date_range",
    "ll_zone",
    "ll_scope",
    "ll_primary",
    "hs_ward",
    "hs_category",
    "opt_zone",
    "opt_category",
]


def _empty_investigation_context() -> dict:
    """Return a clean inactive investigation context dictionary."""
    return {
        "active": False,
        "zone": "",
        "ward": "",
        "category": "",
        "subcategory": "",
        "start_month": None,
        "end_month": None,
        "selected_months": 0,
        "dataset_mode": "",
    }


def _match_df_value(df, col_name: str, target_value: str) -> str:
    """Match a target label case-insensitively to an exact value in df[col_name]."""
    cleaned = str(target_value or "").strip()
    if df is None or col_name not in df.columns or not cleaned:
        return cleaned
    target_low = cleaned.lower()
    for val in df[col_name].dropna().astype(str).unique():
        if val.strip().lower() == target_low:
            return val
    return cleaned


def _has_zone_ward(df, zone: str, ward: str) -> bool:
    """Return True if the exact Zone + Ward pair exists in df."""
    if df is None or df.empty or COL_ZONE not in df.columns or COL_WARD not in df.columns:
        return True
    z_low = str(zone or "").strip().lower()
    w_low = str(ward or "").strip().lower()
    if not z_low or not w_low:
        return False
    z_match = df[COL_ZONE].astype(str).str.strip().str.lower() == z_low
    w_match = df[COL_WARD].astype(str).str.strip().str.lower() == w_low
    return bool((z_match & w_match).any())


def _month_range_to_dates(start_month: Optional[str], end_month: Optional[str], df=None):
    """Convert YYYY-MM start/end months into (start_date, end_date) clamped to df."""
    if not start_month or not end_month:
        return None
    try:
        import pandas as pd

        start_d = pd.Period(str(start_month), freq="M").start_time.date()
        end_d = pd.Period(str(end_month), freq="M").end_time.date()
        if df is not None and not df.empty and "Grievance Date" in df.columns:
            dates = pd.to_datetime(df["Grievance Date"], errors="coerce").dropna()
            if not dates.empty:
                min_d = dates.min().date()
                max_d = dates.max().date()
                start_d = max(start_d, min_d)
                end_d = min(end_d, max_d)
        if start_d <= end_d:
            return (start_d, end_d)
    except Exception:
        return None
    return None


def apply_investigation_filters_for_page(page_key: str, ctx: dict, df=None) -> None:
    """Pre-fill safe, methodologically valid filters before a page's widgets render."""
    if not ctx or not ctx.get("active"):
        return

    zone = str(ctx.get("zone", "")).strip()
    ward = str(ctx.get("ward", "")).strip()
    category = str(ctx.get("category", "")).strip()
    subcategory = str(ctx.get("subcategory", "")).strip()

    # Guard against transferring a Zone + Ward pair that does not exist in active df.
    location_exists = _has_zone_ward(df, zone, ward)

    if page_key == "chronic_loop":
        # Module 01 supports exact Zone + Ward + Category + Subcategory (lowercased keys).
        if location_exists:
            if zone:
                st.session_state["cl_zone"] = zone.lower()
            if ward:
                st.session_state["cl_ward"] = ward.lower()
        if category:
            st.session_state["cl_category"] = category.lower()
        if subcategory:
            st.session_state["cl_subcategory"] = subcategory.lower()
    elif page_key == "resolution_audit":
        # Module 02 supports Zone + Ward + Category + Date Range (no subcategory filter).
        if location_exists:
            if zone:
                st.session_state["ra_zone"] = zone.lower()
            if ward:
                st.session_state["ra_ward"] = ward.lower()
        if category:
            st.session_state["ra_category"] = category.lower()
        date_pair = _month_range_to_dates(ctx.get("start_month"), ctx.get("end_month"), df=df)
        if date_pair is not None:
            st.session_state["ra_date_range"] = date_pair
    elif page_key == "lead_lag":
        # Module 03 keeps all other categories available for cross-category comparison.
        if location_exists:
            if zone:
                st.session_state["ll_zone"] = _match_df_value(df, COL_ZONE, zone)
            if ward:
                st.session_state["ll_scope"] = _match_df_value(df, COL_WARD, ward)
        if category:
            st.session_state["ll_primary"] = _match_df_value(df, COL_CATEGORY, category)
    elif page_key == "hotspot_risk":
        # Keep citywide scope for fair comparisons and reset forecast selectors so active
        # investigation context highlights the matching Zone+Ward without narrowing the model.
        st.session_state["hs_ward"] = "All Wards"
        st.session_state["hs_category"] = "All Categories"
        st.session_state["hs_fc_zone"] = "All Zones"
        st.session_state["hs_fc_ward"] = "All Wards"
    elif page_key == "resource_optimizer":
        # Intentionally preserve competing zones/wards/categories for fair crew allocation.
        st.session_state["opt_zone"] = "All Zones"
        st.session_state["opt_category"] = "All Categories"


def render_filter_mismatch_notice(
    current_zone: Optional[str] = None,
    current_ward: Optional[str] = None,
    current_category: Optional[str] = None,
) -> None:
    """Show a subtle note if manual filter changes diverge from the active investigation banner."""
    if not is_investigation_active():
        return
    ctx = get_investigation_context()
    diffs: List[str] = []
    if current_zone is not None and str(current_zone).strip().lower() != str(ctx.get("zone", "")).strip().lower():
        diffs.append("zone")
    if current_ward is not None and str(current_ward).strip().lower() != str(ctx.get("ward", "")).strip().lower():
        diffs.append("ward")
    if current_category is not None and str(current_category).strip().lower() != str(ctx.get("category", "")).strip().lower():
        diffs.append("category")
    if diffs:
        st.caption(
            f"Manual override ({', '.join(diffs)}) differs from the original investigation case above."
        )


def get_investigation_context() -> dict:
    """Return a copy of the current investigation context (or an inactive default)."""
    raw = st.session_state.get("investigation_context")
    if not isinstance(raw, dict):
        return _empty_investigation_context()
    ctx = _empty_investigation_context()
    ctx.update(raw)
    return ctx


def is_investigation_active() -> bool:
    """Return True when an investigation with both Zone and Ward is active."""
    ctx = get_investigation_context()
    return bool(ctx.get("active")) and bool(ctx.get("zone")) and bool(ctx.get("ward"))


def reset_investigation_filters() -> None:
    """Safely clear only transferred module filter keys (preserves unrelated settings)."""
    for key in _TRANSFERRED_FILTER_KEYS:
        st.session_state.pop(key, None)
    st.session_state.pop("_investigation_synced_page", None)


def start_investigation(
    zone: str,
    ward: str,
    category: str = "",
    subcategory: str = "",
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    selected_months: int = 0,
    dataset_mode: str = "real",
    initial_page: str = "chronic_loop",
) -> dict:
    """Activate investigation mode for a Zone + Ward issue and reset stage history."""
    zone_clean = str(zone or "").strip()
    ward_clean = str(ward or "").strip()
    ctx = {
        "active": bool(zone_clean and ward_clean),
        "zone": zone_clean,
        "ward": ward_clean,
        "category": str(category or "").strip(),
        "subcategory": str(subcategory or "").strip(),
        "start_month": start_month,
        "end_month": end_month,
        "selected_months": int(selected_months or 0),
        "dataset_mode": str(dataset_mode or ""),
    }
    st.session_state["investigation_context"] = ctx
    st.session_state["visited_investigation_stages"] = (
        [initial_page] if (ctx["active"] and initial_page in _INVESTIGATION_STAGE_KEYS) else []
    )
    st.session_state.pop("_investigation_synced_page", None)
    return ctx


def end_investigation() -> None:
    """End active investigation, clear visited stages and transferred filters safely."""
    st.session_state.pop("investigation_context", None)
    st.session_state.pop("visited_investigation_stages", None)
    reset_investigation_filters()


def navigate_investigation(page_key: str) -> None:
    """Navigate to a page while keeping active investigation context and visited stages."""
    target = page_key if page_key in PAGE_MAP else DEFAULT_PAGE_KEY
    if is_investigation_active() and target in _INVESTIGATION_STAGE_KEYS:
        visited = st.session_state.get("visited_investigation_stages", [])
        if not isinstance(visited, list):
            visited = []
        if target not in visited:
            st.session_state["visited_investigation_stages"] = visited + [target]
    st.session_state["active_page"] = target
    st.query_params["page"] = target
    st.rerun()


def render_story_header(
    stage_label: str,
    question: str,
    subtitle: Optional[str] = None,
) -> None:
    """Render a minimal storytelling page header (stage label, question, short subtitle)."""
    subtitle_html = (
        f'<p class="ca-story-subtitle">{escape(subtitle)}</p>' if subtitle else ""
    )
    st.html(
        _compact_html(
            f"""
            <div class="ca-story-header">
                <div class="ca-story-stage">{escape(stage_label)}</div>
                <h1 class="ca-story-question">{escape(question)}</h1>
                {subtitle_html}
            </div>
            """
        )
    )


def render_investigation_progress(
    current_stage: str,
    visited_stages: Optional[List[str]] = None,
    show_on_home: bool = False,
) -> None:
    """Render compact Find -> Verify -> Connect -> Predict -> Act step progress.

    Only displays during active investigation stages unless show_on_home=True.
    Differentiates current, visited, and upcoming stages using session_state.
    """
    stage_lookup = {key: key for key, _ in INVESTIGATION_STAGES}
    for key, label in INVESTIGATION_STAGES:
        stage_lookup[label.lower()] = key

    normalized_current = stage_lookup.get(str(current_stage).strip().lower(), "")
    if not normalized_current and not show_on_home:
        return

    # Track visited stages automatically in simple session_state if caller did not pass them.
    if visited_stages is None:
        stored = st.session_state.get("visited_investigation_stages", [])
        if not isinstance(stored, list):
            stored = []
        if normalized_current and normalized_current not in stored:
            stored = stored + [normalized_current]
            st.session_state["visited_investigation_stages"] = stored
        visited_set = set(stored)
    else:
        visited_set = {
            stage_lookup.get(str(s).strip().lower(), str(s).strip().lower())
            for s in visited_stages
        }

    parts: List[str] = []
    for idx, (key, label) in enumerate(INVESTIGATION_STAGES):
        if key == normalized_current:
            cls = "ca-step ca-step--current"
        elif key in visited_set:
            cls = "ca-step ca-step--visited"
        else:
            cls = "ca-step"

        parts.append(
            f'<span class="{cls}"><span class="ca-step-dot"></span>{escape(label)}</span>'
        )
        if idx < len(INVESTIGATION_STAGES) - 1:
            parts.append('<span class="ca-step-arrow">&rarr;</span>')

    st.html(_compact_html(f'<div class="ca-progress-bar">{"".join(parts)}</div>'))


INVESTIGATION_TRANSITIONS = {
    "chronic_loop": {
        "question": "What do closure records reveal?",
        "next_label": "Review Closures →",
        "next_page": "resolution_audit",
        "prev_label": None,
        "prev_page": None,
    },
    "resolution_audit": {
        "question": "Are other civic issues associated with this pattern?",
        "next_label": "Explore Linked Problems →",
        "next_page": "lead_lag",
        "prev_label": "← Previous",
        "prev_page": "chronic_loop",
    },
    "lead_lag": {
        "question": "Which wards may see higher complaint demand next week?",
        "next_label": "Predict Emerging Hotspots →",
        "next_page": "hotspot_risk",
        "prev_label": "← Previous",
        "prev_page": "resolution_audit",
    },
    "hotspot_risk": {
        "question": "How could available teams be allocated?",
        "next_label": "Simulate Team Allocation →",
        "next_page": "resource_optimizer",
        "prev_label": "← Previous",
        "prev_page": "lead_lag",
    },
    "resource_optimizer": {
        "question": "Ready to wrap up this investigation?",
        "next_label": "Finish Investigation",
        "next_page": None,
        "prev_label": "← Previous",
        "prev_page": "hotspot_risk",
    },
}


def render_investigation_transition(current_page: str) -> None:
    """Render a minimal guided transition between investigation stages.

    Shown only when an investigation is active. Preserves context, filters,
    view mode, and visited stages during navigation; Finish Investigation clears
    investigation state and returns to the Homepage.
    """
    if not is_investigation_active():
        return
    step = INVESTIGATION_TRANSITIONS.get(current_page)
    if not step:
        return

    with st.container(key="ca_inv_transition"):
        prev_page = step["prev_page"]
        if prev_page:
            q_col, prev_col, next_col = st.columns(
                [5.4, 1.35, 2.3],
                gap="small",
                vertical_alignment="center",
            )
        else:
            q_col, next_col = st.columns(
                [6.75, 2.3],
                gap="small",
                vertical_alignment="center",
            )
            prev_col = None

        with q_col:
            st.html(
                _compact_html(
                    f'<div class="ca-trans-question">{escape(step["question"])}</div>'
                )
            )

        if prev_col is not None and prev_page:
            with prev_col:
                if st.button(
                    step["prev_label"],
                    key=f"inv_prev_{current_page}",
                    type="secondary",
                    width="stretch",
                ):
                    navigate_investigation(prev_page)

        with next_col:
            if st.button(
                step["next_label"],
                key=f"inv_next_{current_page}",
                type="primary",
                width="stretch",
            ):
                if step["next_page"]:
                    navigate_investigation(step["next_page"])
                else:
                    end_investigation()
                    navigate_investigation("overview")


def render_footer() -> None:
    """Render the minimal application footer with non-affiliation notice."""
    st.html(
        _compact_html(
            f"""
            <div class="ca-footer">
                <div class="ca-footer-left">
                    <span>{APP_NAME}</span>
                    <span class="ca-footer-sep">&middot;</span>
                    <span>{DATASET_LABEL}</span>
                    <span class="ca-footer-sep">&middot;</span>
                    <span>{APP_STATUS_LABEL}</span>
                </div>
                <div>Independent research prototype; not officially affiliated with BBMP or any government authority.</div>
            </div>
            """
        )
    )
