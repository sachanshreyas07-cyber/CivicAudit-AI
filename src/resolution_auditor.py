"""Module 2: Resolution Quality & Remarks Auditor.

Audits closure remarks and turnaround times to flag premature closures,
generic copy-paste remarks, and missing resolution notes.
"""

from typing import Dict, Iterable

import pandas as pd

import config

DEFAULT_SUSPICIOUS_PHRASES: tuple[str, ...] = (
    "resolved",
    "done",
    "ok",
    "closed",
    "na",
    "n/a",
    "attended",
)


def audit_resolution_remarks(
    df: pd.DataFrame,
    suspicious_phrases: Iterable[str] = DEFAULT_SUSPICIOUS_PHRASES,
    min_remark_length: int = 8,
    min_resolution_hours: float = 0.5,
) -> pd.DataFrame:
    """Flag tickets with low-quality closure remarks or suspiciously fast closures.

    Args:
        df: Cleaned grievance DataFrame.
        suspicious_phrases: Generic one-word/placeholder remarks to flag.
        min_remark_length: Minimum character length expected for meaningful remarks.
        min_resolution_hours: Threshold below which closure speed is flagged as suspicious.

    Returns:
        Copy of input DataFrame with boolean quality flag columns and an `audit_flag` column.
    """
    audited = df.copy()
    phrases = {p.strip().lower() for p in suspicious_phrases}

    remarks = (
        audited[config.COL_REMARKS].fillna("").astype(str).str.strip()
        if config.COL_REMARKS in audited.columns
        else pd.Series("", index=audited.index)
    )
    normalized = remarks.str.lower()

    audited["flag_empty_or_short_remark"] = normalized.str.len() < min_remark_length
    audited["flag_generic_remark"] = normalized.isin(phrases)

    if "resolution_hours" in audited.columns:
        audited["flag_instant_closure"] = (
            audited["resolution_hours"].notna()
            & (audited["resolution_hours"] >= 0)
            & (audited["resolution_hours"] < min_resolution_hours)
        )
    else:
        audited["flag_instant_closure"] = False

    audited["audit_flag"] = (
        audited["flag_empty_or_short_remark"]
        | audited["flag_generic_remark"]
        | audited["flag_instant_closure"]
    )
    return audited


def summarize_audit_results(audited_df: pd.DataFrame) -> Dict[str, float]:
    """Compute high-level audit metrics from an audited grievance DataFrame.

    Args:
        audited_df: Output DataFrame from `audit_resolution_remarks`.

    Returns:
        Summary dictionary of total records, flagged count, and flag rate percentage.
    """
    total = len(audited_df)
    if total == 0:
        return {"total_records": 0.0, "flagged_records": 0.0, "flag_rate_pct": 0.0}

    flagged = int(audited_df["audit_flag"].sum())
    return {
        "total_records": float(total),
        "flagged_records": float(flagged),
        "flag_rate_pct": round((flagged / total) * 100.0, 2),
    }
