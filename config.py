"""Centralized configuration and paths for CivicAudit AI."""

from pathlib import Path

# Project root directory
BASE_DIR: Path = Path(__file__).resolve().parent

# Data directories
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
GEOJSON_DIR: Path = DATA_DIR / "geojson"
REFERENCE_DATA_DIR: Path = DATA_DIR / "reference"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Default dataset file paths (update filenames once raw data is placed in data/raw/)
RAW_GRIEVANCES_PATH: Path = RAW_DATA_DIR / "bbmp_grievances.csv"
PROCESSED_GRIEVANCES_PATH: Path = PROCESSED_DATA_DIR / "bbmp_grievances_clean.parquet"
WARD_GEOJSON_PATH: Path = GEOJSON_DIR / "bbmp_wards.geojson"
COST_REFERENCE_PATH: Path = REFERENCE_DATA_DIR / "resolution_cost_benchmarks.csv"

# Application metadata
APP_TITLE: str = "CivicAudit AI"
APP_SUBTITLE: str = "Municipal Forensics & Anti-Waste Engine (BBMP Citizen Grievances)"
EXPECTED_RECORD_COUNT: int = 1_316_505

# Shared column names (centralized so both developers stay aligned)
COL_COMPLAINT_ID: str = "complaint_id"
COL_CREATED_AT: str = "created_at"
COL_CLOSED_AT: str = "closed_at"
COL_WARD: str = "ward_name"
COL_CATEGORY: str = "category"
COL_SUBCATEGORY: str = "sub_category"
COL_STATUS: str = "status"
COL_REMARKS: str = "remarks"
COL_LAT: str = "latitude"
COL_LON: str = "longitude"

# Analytical parameters
RANDOM_SEED: int = 42
CHRONIC_LOOP_WINDOW_DAYS: int = 30
CHRONIC_MIN_REPEATS: int = 3
DEFAULT_UNIT_COST_INR: float = 2500.0
LEAD_LAG_MAX_LAG_DAYS: int = 14
HOTSPOT_LOOKBACK_DAYS: int = 30
HOTSPOT_FORECAST_DAYS: int = 7
