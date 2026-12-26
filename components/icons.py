"""Clean outline SVG icons for CivicAudit AI brand mark and analytical modules."""

from typing import Dict


_ICONS: Dict[str, str] = {
    "brand": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M12 2.75L20.25 7.5V16.5L12 21.25L3.75 16.5V7.5L12 2.75Z" '
        'stroke="#93C5FD" stroke-width="1.5"/>'
        '<path d="M12 6.5L16.75 9.25V14.75L12 17.5L7.25 14.75V9.25L12 6.5Z" '
        'stroke="#FFFFFF" stroke-width="1.5"/>'
        '<circle cx="12" cy="12" r="1.8" fill="#60A5FA"/>'
        '</svg>'
    ),
    "grid": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1.5"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1.5"/>'
        '</svg>'
    ),
    "loop": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M17 2l4 4-4 4"/>'
        '<path d="M3 11V9a4 4 0 0 1 4-4h14"/>'
        '<path d="M7 22l-4-4 4-4"/>'
        '<path d="M21 13v2a4 4 0 0 1-4 4H3"/>'
        '</svg>'
    ),
    "audit": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l7 3v6c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6l7-3z"/>'
        '<path d="M9.5 12l1.8 1.8L15 10"/>'
        '</svg>'
    ),
    "lead_lag": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 17l5-5 4 4 8-8"/>'
        '<path d="M16 8h4v4"/>'
        '<path d="M3 20h18" stroke-opacity="0.45"/>'
        '</svg>'
    ),
    "hotspot": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="8"/>'
        '<circle cx="12" cy="12" r="3.5"/>'
        '<path d="M12 2v2M12 20v2M2 12h2M20 12h2"/>'
        '</svg>'
    ),
    "optimizer": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 6h16M4 12h16M4 18h16"/>'
        '<circle cx="9" cy="6" r="2" fill="#FFFFFF"/>'
        '<circle cx="15" cy="12" r="2" fill="#FFFFFF"/>'
        '<circle cx="10" cy="18" r="2" fill="#FFFFFF"/>'
        '</svg>'
    ),
    "map": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21"/>'
        '<line x1="9" y1="3" x2="9" y2="18"/>'
        '<line x1="15" y1="6" x2="15" y2="21"/>'
        '</svg>'
    ),
}


def get_icon_svg(icon_key: str, color: str = "#2563EB", size: int = 16) -> str:
    """Return an inline outline SVG icon tinted with the given color."""
    svg = _ICONS.get(icon_key, _ICONS["grid"])
    if icon_key == "brand":
        return svg
    svg = svg.replace('width="16" height="16"', f'width="{size}" height="{size}"')
    return f'<span class="ca-svg-icon" style="color: {color};">{svg}</span>'
