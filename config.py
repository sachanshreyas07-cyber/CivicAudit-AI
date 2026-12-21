"""Centralized configuration, paths, theme palette, and module registry for CivicAudit AI."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# Project root directory
BASE_DIR: Path = Path(__file__).resolve().parent

# Data directories
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
GEOJSON_DIR: Path = DATA_DIR / "geojson"
REFERENCE_DATA_DIR: Path = DATA_DIR / "reference"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Default dataset file paths (project-relative via pathlib)
RAW_GRIEVANCES_PATH: Path = RAW_DATA_DIR / "bbmp_grievances.csv"
PROCESSED_GRIEVANCES_PATH: Path = PROCESSED_DATA_DIR / "cleaned_data.csv"
WARD_GEOJSON_PATH: Path = GEOJSON_DIR / "bbmp_wards.geojson"
COST_REFERENCE_PATH: Path = REFERENCE_DATA_DIR / "resolution_cost_benchmarks.csv"

# Application metadata
APP_TITLE: str = "CivicAudit AI"
APP_NAME: str = "CivicAudit AI"
APP_SUBTITLE: str = "Municipal Intelligence Platform"
APP_STATUS_LABEL: str = "Research Prototype"
DATASET_LABEL: str = "BBMP Grievance Dataset"
EXPECTED_RECORD_COUNT: int = 1_315_533

# Exact column names in data/processed/cleaned_data.csv (18 columns)

COL_COMPLAINT_ID: str = "Complaint ID"
COL_CATEGORY: str = "Category"
COL_SUBCATEGORY: str = "Sub Category"
COL_CREATED_AT: str = "Grievance Date"  # Shared alias used by src/ analytical modules
COL_ZONE: str = "Zone Name"
COL_WARD: str = "Ward Name"
COL_MODE: str = "Grievance Mode"
COL_STATUS: str = "Grievance Status"
COL_REMARKS: str = "Staff Remarks"
COL_STAFF_NAME: str = "Staff Name"
COL_STAFF_DESIGNATION: str = "Staff Designation"
COL_RATING: str = "Rating"
COL_YEAR: str = "year"
COL_MONTH: str = "month"
COL_YEAR_MONTH: str = "year_month"
COL_WEEK_START: str = "week_start"
COL_DAY_OF_WEEK: str = "day_of_week"
COL_HOUR: str = "hour"

PROCESSED_COLUMNS: tuple[str, ...] = (
    COL_COMPLAINT_ID,
    COL_CATEGORY,
    COL_SUBCATEGORY,
    COL_CREATED_AT,
    COL_ZONE,
    COL_WARD,
    COL_MODE,
    COL_STATUS,
    COL_REMARKS,
    COL_STAFF_NAME,
    COL_STAFF_DESIGNATION,
    COL_RATING,
    COL_YEAR,
    COL_MONTH,
    COL_YEAR_MONTH,
    COL_WEEK_START,
    COL_DAY_OF_WEEK,
    COL_HOUR,
)
DATETIME_COLUMNS: tuple[str, ...] = (COL_CREATED_AT, COL_WEEK_START)
# Missing values in Rating and Staff Remarks are intentionally preserved.
PRESERVED_NULL_COLUMNS: tuple[str, ...] = (COL_RATING, COL_REMARKS)

# Analytical parameters
RANDOM_SEED: int = 42
CHRONIC_LOOP_WINDOW_DAYS: int = 30
CHRONIC_MIN_REPEATS: int = 3
DEFAULT_UNIT_COST_INR: float = 2500.0
LEAD_LAG_MAX_LAG_DAYS: int = 14
LEAD_LAG_MAX_LAG_WEEKS: int = 8
LEAD_LAG_MIN_WEEKS: int = 26
LEAD_LAG_SIGNIFICANCE_ALPHA: float = 0.05
LEAD_LAG_MIN_ABS_CORR: float = 0.30
LEAD_LAG_MIN_NONZERO_PCT: float = 20.0
LEAD_LAG_AUTOCORR_WARNING: float = 0.70
LEAD_LAG_CORR_DROP_WARNING: float = 0.20
LEAD_LAG_TRAIN_RATIO: float = 0.80
LEAD_LAG_VALIDATION_DROP_WARNING: float = 0.20
LEAD_LAG_FDR_ALPHA: float = 0.05
LEAD_LAG_QUICK_DISCOVERY_CATEGORIES: int = 10
HOTSPOT_LOOKBACK_DAYS: int = 30
HOTSPOT_FORECAST_DAYS: int = 7


@dataclass(frozen=True)
class PageSpec:
    """Metadata and visual identity for a top-level navigation page."""

    key: str
    label: str
    title: str
    subtitle: str
    icon_key: str
    module_num: Optional[str] = None
    is_hero_module: bool = False


# Palantir + Linear + Vercel inspired layered dark palette
THEME: Dict[str, str] = {
    "bg_main": "#0B0F14",
    "bg_surface": "#0E131A",
    "bg_card": "#111820",
    "bg_secondary": "#151D27",
    "bg_elevated": "#192330",
    "border": "#243040",
    "border_subtle": "#1A2330",
    "border_hover": "#33465D",
    "accent": "#38BDF8",
    "accent_muted": "#2B6CB0",
    "accent_soft": "rgba(56, 189, 248, 0.12)",
    "text_primary": "#E2E8F0",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "risk_critical": "#EF4444",
    "risk_moderate": "#F59E0B",
    "risk_low": "#22C55E",
}

SEVERITY_COLORS: Dict[str, str] = {
    "critical": THEME["risk_critical"],
    "high": THEME["risk_critical"],
    "moderate": THEME["risk_moderate"],
    "medium": THEME["risk_moderate"],
    "low": THEME["risk_low"],
    "info": THEME["accent"],
    "neutral": THEME["text_secondary"],
}

PAGES: List[PageSpec] = [
    PageSpec(
        key="overview",
        label="Overview",
        title="Intelligence Overview",
        subtitle="Unified telemetry across recurring failures, closure audits, and municipal risk.",
        icon_key="grid",
    ),
    PageSpec(
        key="chronic_loop",
        label="Chronic Loop",
        title="Chronic Loop & Waste Estimator",
        subtitle="Detect persistent civic failure cycles and model recurring maintenance exposure.",
        icon_key="loop",
        module_num="01",
        is_hero_module=True,
    ),
    PageSpec(
        key="resolution_audit",
        label="Resolution Audit",
        title="Resolution Quality & Remarks Auditor",
        subtitle="Surface closure anomalies, repeated boilerplate remarks, and rating disconnects.",
        icon_key="audit",
        module_num="02",
    ),
    PageSpec(
        key="lead_lag",
        label="Lead-Lag",
        title="Lead-Lag Cross-Category Engine",
        subtitle="Measure time-lagged statistical associations between municipal failure categories.",
        icon_key="lead_lag",
        module_num="03",
    ),
    PageSpec(
        key="hotspot_risk",
        label="Hotspot Risk",
        title="Civic Neglect & Hotspot Predictor",
        subtitle="Forecast emerging ward-level complaint surges and multi-factor civic risk.",
        icon_key="hotspot",
        module_num="04",
    ),
    PageSpec(
        key="resource_optimizer",
        label="Resource Optimizer",
        title="Anti-Waste Resource Optimizer",
        subtitle="Prioritize municipal interventions under configurable budget and crew constraints.",
        icon_key="optimizer",
        module_num="05",
    ),
    PageSpec(
        key="gis_map",
        label="GIS Map",
        title="GIS Ward Map",
        subtitle="Ward-level spatial intelligence layer ready for verified boundary GeoJSON.",
        icon_key="map",
    ),
]

ANALYTICAL_MODULES: List[PageSpec] = [p for p in PAGES if p.module_num is not None]
PAGE_MAP: Dict[str, PageSpec] = {page.key: page for page in PAGES}
DEFAULT_PAGE_KEY = "overview"
