"""Global layout components: CSS injection, custom header, top navigation, page headers, and footer."""

from html import escape
from pathlib import Path
from typing import List, Optional

import streamlit as st

from components.icons import get_icon_svg
from config import (
    APP_NAME,
    APP_STATUS_LABEL,
    APP_SUBTITLE,
    DATASET_LABEL,
    PageSpec,
)


def _compact_html(raw: str) -> str:
    """Collapse indentation/newlines so HTML renders cleanly without extra whitespace."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def load_css(css_path: Optional[Path] = None) -> None:
    """Inject the centralized application stylesheet cleanly via st.html."""
    target = css_path or (Path(__file__).resolve().parent.parent / "assets" / "styles.css")
    if target.exists():
        st.html(target)


def render_header() -> None:
    """Render the persistent custom CivicAudit AI header."""
    logo_svg = get_icon_svg("brand")
    st.html(
        _compact_html(
            f"""
            <div class="ca-header">
                <div class="ca-brand">
                    <div class="ca-logo">{logo_svg}</div>
                    <div class="ca-brand-text">
                        <span class="ca-brand-title">CivicAudit <span class="ca-ai-accent">AI</span></span>
                        <span class="ca-brand-subtitle">{APP_SUBTITLE}</span>
                    </div>
                </div>
                <div class="ca-header-meta">
                    <span class="ca-status-chip">
                        <span class="ca-pulse-dot"></span>
                        {APP_STATUS_LABEL}
                    </span>
                </div>
            </div>
            """
        )
    )


def render_top_nav(pages: List[PageSpec], active_key: str) -> str:
    """Render compact horizontal top navigation distinct from default Streamlit tabs."""
    selected_key = active_key

    with st.container(key="ca_top_nav", horizontal=True, gap="small"):
        for page in pages:
            is_active = page.key == active_key
            btn_label = (
                f"{page.module_num}  {page.label}" if page.module_num else page.label
            )
            if st.button(
                btn_label,
                key=f"top_nav_{page.key}",
                type="primary" if is_active else "secondary",
            ):
                selected_key = page.key

    return selected_key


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
    icon_html = get_icon_svg(icon_key, color="#2563EB", size=14)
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
