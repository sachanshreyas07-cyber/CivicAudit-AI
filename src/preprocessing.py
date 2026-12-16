"""Data ingestion, cleaning, and feature preparation for BBMP citizen grievances."""

from pathlib import Path
from typing import Optional

import pandas as pd

import config


def load_raw_grievances(
    filepath: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load the raw BBMP grievance dataset from CSV.

    Args:
        filepath: Optional path to the CSV file. Defaults to config.RAW_GRIEVANCES_PATH.
        nrows: Optional row limit for quick local testing during development.

    Returns:
        Raw grievance DataFrame.
    """
    source = Path(filepath) if filepath is not None else config.RAW_GRIEVANCES_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {source}. Place the CSV in {config.RAW_DATA_DIR}."
        )
    return pd.read_csv(source, nrows=nrows, low_memory=False)


def clean_grievances(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, parse timestamps, and derive basic duration fields.

    Args:
        df: Raw grievance DataFrame.

    Returns:
        Cleaned DataFrame ready for downstream analytical modules.
    """
    cleaned = df.copy()
    cleaned.columns = (
        cleaned.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    for col in (config.COL_CREATED_AT, config.COL_CLOSED_AT):
        if col in cleaned.columns:
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")

    for col in (config.COL_WARD, config.COL_CATEGORY, config.COL_SUBCATEGORY, config.COL_STATUS):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Unknown").astype(str).str.strip()

    if config.COL_REMARKS in cleaned.columns:
        cleaned[config.COL_REMARKS] = cleaned[config.COL_REMARKS].fillna("").astype(str).str.strip()

    if config.COL_CREATED_AT in cleaned.columns and config.COL_CLOSED_AT in cleaned.columns:
        delta = cleaned[config.COL_CLOSED_AT] - cleaned[config.COL_CREATED_AT]
        cleaned["resolution_hours"] = delta.dt.total_seconds() / 3600.0

    return cleaned


def load_processed_grievances(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load cached cleaned grievances from Parquet for fast dashboard rendering.

    Args:
        filepath: Optional Parquet path. Defaults to config.PROCESSED_GRIEVANCES_PATH.

    Returns:
        Cleaned grievance DataFrame.
    """
    source = Path(filepath) if filepath is not None else config.PROCESSED_GRIEVANCES_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {source}. Run preprocessing first."
        )
    return pd.read_parquet(source)


def save_processed_grievances(
    df: pd.DataFrame,
    filepath: Optional[Path] = None,
) -> Path:
    """Persist cleaned grievances to Parquet.

    Args:
        df: Cleaned grievance DataFrame.
        filepath: Optional output path. Defaults to config.PROCESSED_GRIEVANCES_PATH.

    Returns:
        Path where the Parquet file was written.
    """
    target = Path(filepath) if filepath is not None else config.PROCESSED_GRIEVANCES_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    return target
