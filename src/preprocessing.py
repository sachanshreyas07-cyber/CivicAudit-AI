"""Data ingestion, cleaning, and feature preparation for BBMP citizen grievances."""

from pathlib import Path
from typing import Optional, Sequence, Tuple

import pandas as pd

import config


def load_raw_grievances(
    filepath: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:

    source = Path(filepath) if filepath is not None else config.RAW_GRIEVANCES_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {source}. Place the CSV in {config.RAW_DATA_DIR}."
        )
    return pd.read_csv(source, nrows=nrows, low_memory=False)


def clean_grievances(df: pd.DataFrame) -> pd.DataFrame:
   
    cleaned = df.copy()
    cleaned.columns = (
        cleaned.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    for col in ("created_at", "closed_at"):
        if col in cleaned.columns:
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")

    for col in ("ward_name", "category", "sub_category", "status"):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Unknown").astype(str).str.strip()

    if "remarks" in cleaned.columns:
        cleaned["remarks"] = cleaned["remarks"].fillna("").astype(str).str.strip()

    if "created_at" in cleaned.columns and "closed_at" in cleaned.columns:
        delta = cleaned["closed_at"] - cleaned["created_at"]
        cleaned["resolution_hours"] = delta.dt.total_seconds() / 3600.0

    return cleaned


def get_processed_file_signature(filepath: Optional[Path] = None) -> Tuple[str, int, int]:
    """Return a lightweight (resolved_path, mtime_ns, size_bytes) signature for cache invalidation.

    Raises:
        FileNotFoundError: If the processed dataset file does not exist.
    """
    source = Path(filepath) if filepath is not None else config.PROCESSED_GRIEVANCES_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{source}'. "
            f"Expected cleaned CSV at '{config.PROCESSED_GRIEVANCES_PATH}'."
        )
    stat = source.stat()
    return (str(source.resolve()), stat.st_mtime_ns, stat.st_size)


def validate_processed_columns(
    columns: Sequence[str],
    required_columns: Sequence[str] = config.PROCESSED_COLUMNS,
    source: Optional[Path] = None,
) -> None:
    """Validate that required processed dataset columns are present."""
    present = set(columns)
    missing = [col for col in required_columns if col not in present]
    if missing:
        location = f" in '{source}'" if source is not None else ""
        raise ValueError(
            f"Processed dataset{location} is missing required column(s): {missing}. "
            f"Expected schema: {list(required_columns)}."
        )


def load_processed_grievances(filepath: Optional[Path] = None) -> pd.DataFrame:
    
    source = Path(filepath) if filepath is not None else config.PROCESSED_GRIEVANCES_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{source}'. "
            f"Place cleaned_data.csv in '{config.PROCESSED_DATA_DIR}'."
        )

    # Validate header first so incompatible files fail immediately without reading 1.3M+ rows.
    header_df = pd.read_csv(source)
    validate_processed_columns(header_df.columns.tolist(), config.PROCESSED_COLUMNS, source=source)

    df = pd.read_csv(
        source,
        dtype={config.COL_COMPLAINT_ID: "string"},
        parse_dates=list(config.DATETIME_COLUMNS),
        low_memory=False,
    )

    for col in config.DATETIME_COLUMNS:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise ValueError(
                f"Column '{col}' in '{source}' could not be parsed as datetime (got {df[col].dtype})."
            )

    if config.COL_YEAR_MONTH in df.columns:
        try:
            df[config.COL_YEAR_MONTH] = pd.PeriodIndex(df[config.COL_YEAR_MONTH], freq="M")
        except Exception as exc:
            raise ValueError(
                f"Column '{config.COL_YEAR_MONTH}' in '{source}' could not be restored "
                f"to a monthly period (YYYY-MM): {exc}"
            ) from exc

    return df


def save_processed_grievances(
    df: pd.DataFrame,
    filepath: Optional[Path] = None,
) -> Path:
   
    target = Path(filepath) if filepath is not None else config.PROCESSED_GRIEVANCES_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    return target
