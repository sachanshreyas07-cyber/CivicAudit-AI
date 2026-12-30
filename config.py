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
MODELS_DIR: Path = BASE_DIR / "models"

# Default dataset file paths (project-relative via pathlib)
RAW_GRIEVANCES_PATH: Path = RAW_DATA_DIR / "bbmp_grievances.csv"
PROCESSED_GRIEVANCES_PATH: Path = PROCESSED_DATA_DIR / "cleaned_data.csv"
WARD_GEOJSON_PATH: Path = GEOJSON_DIR / "bbmp_wards.geojson"
COST_REFERENCE_PATH: Path = REFERENCE_DATA_DIR / "resolution_cost_benchmarks.csv"
HOTSPOT_MODEL_PATH: Path = MODELS_DIR / "hotspot_ridge_pipeline.joblib"
HOTSPOT_METADATA_PATH: Path = MODELS_DIR / "hotspot_ridge_metadata.json"

# Application metadata
APP_TITLE: str = "CivicAudit AI"
APP_NAME: str = "CivicAudit AI"
APP_SUBTITLE: str = "Beyond Complaint Closure"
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
# Chronic Loop & Waste Estimator (Module 01) parameters
CHRONIC_DEFAULT_MONTHS: int = 12
CHRONIC_RECURRING_MIN_DAYS_PER_MONTH: int = 2
CHRONIC_BURST_DAY_THRESHOLD: int = 5
CHRONIC_LIMITED_HISTORY_MONTHS: int = 6
CHRONIC_EXCLUDED_ZONES: tuple[str, ...] = ("unknown",)
CHRONIC_EXCLUDED_LOCATIONS: tuple[tuple[str, str], ...] = (
    ("bbmp ho", "non ward"),
)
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

# Resolution Quality & Remarks Auditor (Module 02) parameters
RESOLUTION_CLOSED_STATUS: str = "closed"
RESOLUTION_RESOLVED_STATUS: str = "resolved"
RESOLUTION_REOPEN_STATUS: str = "reopen"
RESOLUTION_NEGATIVE_RATING_MAX: float = 2.0
RESOLUTION_MIN_REMARK_LENGTH: int = 8
RESOLUTION_DETAILED_REMARK_LENGTH: int = 25
RESOLUTION_EXCLUDED_ZONES: tuple[str, ...] = ("unknown",)
RESOLUTION_EXCLUDED_LOCATIONS: tuple[tuple[str, str], ...] = (
    ("bbmp ho", "non ward"),
)
RESOLUTION_MIN_WARD_CLOSED: int = 100
RESOLUTION_MIN_WARD_RATED_CLOSED: int = 30
RESOLUTION_MIN_MONTH_RATED_CLOSED: int = 50
RESOLUTION_WEIGHT_DOC: float = 0.50
RESOLUTION_WEIGHT_REMARK_RISK: float = 0.30
RESOLUTION_WEIGHT_DISSATISFACTION: float = 0.20
RESOLUTION_FALLBACK_WEIGHT_DOC: float = 0.625
RESOLUTION_FALLBACK_WEIGHT_REMARK_RISK: float = 0.375
RESOLUTION_GENERIC_PHRASES: tuple[str, ...] = (
    # Single-word / very short generic phrases
    "resolved",
    "done",
    "ok",
    "okay",
    "closed",
    "close",
    "na",
    "n/a",
    "nil",
    "nill",
    "none",
    "null",
    "no",
    "yes",
    "attended",
    "attend",
    "clear",
    "cleared",
    "cleaned",
    "completed",
    "complete",
    "rectified",
    "solved",
    "fixed",
    "c",
    "a",
    # Common short boilerplate phrases
    "complaint attended",
    "complaint cleared",
    "complaint resolved",
    "complaint clear",
    "complaint closed",
    "issue resolved",
    "issue closed",
    "problem solved",
    "work done",
    "work completed",
    "action taken",
    "clear sir",
    "ok done",
    "ok resolved",
    "attended and resolved",
    "attended and closed",
    "cleared and closed",
    "the complaint has been resolved",
    # High-frequency typos observed in historical data
    "atteded",
    "antended",
    "resaloved",
    "cleard",
    "resloved",
    "cler",
    "att",
    "attendant the complaint",
    "attend the complent",
)

# Resource Optimizer (Module 05) parameters
OPTIMIZER_UNRESOLVED_STATUSES: tuple[str, ...] = (
    "registered",
    "reopen",
    "in progress",
)
OPTIMIZER_LONG_TERM_STATUS: str = "long term solution"
OPTIMIZER_EXCLUDED_LOCATIONS: tuple[tuple[str, str], ...] = (
    ("bbmp ho", "non ward"),
)
OPTIMIZER_DEFAULT_REFERENCE_DATE: str = "2026-12-05"
OPTIMIZER_INCOMPLETE_CUTOFF_DATE: str = "2026-12-06"
OPTIMIZER_INFLOW_DAYS: int = 7
OPTIMIZER_ACTIVITY_DAYS: int = 30
OPTIMIZER_AGE_CAP_DAYS: int = 90
OPTIMIZER_WEIGHT_BACKLOG: float = 0.50
OPTIMIZER_WEIGHT_AGE: float = 0.30
OPTIMIZER_WEIGHT_INFLOW: float = 0.20
OPTIMIZER_DEFAULT_CREWS: int = 50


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
    tooltip: str = ""
    in_more_menu: bool = False


# Minimal dark municipal intelligence palette
THEME: Dict[str, str] = {
    "bg_main": "#0B1120",
    "bg_surface": "#162236",
    "bg_card": "#111C2E",
    "bg_secondary": "#162236",
    "bg_elevated": "#1E2D45",
    "border": "#1E2D45",
    "border_subtle": "#1E2D45",
    "border_hover": "#2E4263",
    "primary_navy": "#0B1120",
    "accent": "#38BDF8",
    "accent_muted": "#0EA5E9",
    "accent_soft": "rgba(56, 189, 248, 0.12)",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#94A3B8",
    "risk_critical": "#F87171",
    "risk_moderate": "#FBBF24",
    "risk_low": "#34D399",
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
        label="Home",
        title="Intelligence Overview",
        subtitle="Unified telemetry across recurring failures, closure audits, and municipal risk.",
        icon_key="grid",
        tooltip="City Command Center",
    ),
    PageSpec(
        key="chronic_loop",
        label="Find",
        title="Chronic Loop & Waste Estimator",
        subtitle="Detect persistent civic failure cycles and model recurring maintenance exposure.",
        icon_key="loop",
        module_num="01",
        is_hero_module=True,
        tooltip="Discover recurring complaints",
    ),
    PageSpec(
        key="resolution_audit",
        label="Verify",
        title="Resolution Quality & Remarks Auditor",
        subtitle="Surface closure anomalies, repeated boilerplate remarks, and rating disconnects.",
        icon_key="audit",
        module_num="02",
        tooltip="Review complaint closures",
    ),
    PageSpec(
        key="lead_lag",
        label="Connect",
        title="Lead-Lag Cross-Category Engine",
        subtitle="Measure time-lagged statistical associations between municipal failure categories.",
        icon_key="lead_lag",
        module_num="03",
        tooltip="Discover linked problems",
    ),
    PageSpec(
        key="hotspot_risk",
        label="Predict",
        title="Hotspot Forecast & Complaint Pressure",
        subtitle="Simulate next-week all-category ward complaints and inspect historical complaint pressure.",
        icon_key="hotspot",
        module_num="04",
        tooltip="Predict emerging hotspots",
    ),
    PageSpec(
        key="resource_optimizer",
        label="Act",
        title="Anti-Waste Resource Optimizer",
        subtitle="Prioritize municipal interventions under configurable budget and crew constraints.",
        icon_key="optimizer",
        module_num="05",
        tooltip="Plan team deployment",
    ),
    PageSpec(
        key="gis_map",
        label="GIS Map",
        title="GIS Ward Map",
        subtitle="Ward-level spatial intelligence layer ready for verified boundary GeoJSON.",
        icon_key="map",
        tooltip="Ward-level spatial view",
        in_more_menu=True,
    ),
]

ANALYTICAL_MODULES: List[PageSpec] = [p for p in PAGES if p.module_num is not None]
PAGE_MAP: Dict[str, PageSpec] = {page.key: page for page in PAGES}
DEFAULT_PAGE_KEY = "overview"
