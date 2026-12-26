"""Module 2: Resolution Quality & Remarks Auditor.

Simple, rule-based audit engine for closed BBMP grievances using normalized
remark matching, word-boundary keywords, negation guards, Kannada-safe
documentation scoring, and citizen feedback checks.

Important disclaimers:
- Missing citizen ratings are preserved as NaN and never treated as negative.
- Repeated remarks and audit flags indicate patterns worth review, not proven
  fraud or misconduct.
- cleaned_data.csv has no closure timestamp, so turnaround-time metrics are not
  calculated or invented.
"""

from typing import Any, Dict, Iterable, Optional

import pandas as pd

import config

DEFAULT_SUSPICIOUS_PHRASES: tuple[str, ...] = config.RESOLUTION_GENERIC_PHRASES

# Simple word-boundary regex patterns (no raw substring checks like "na" or "ok").
PENDING_WORK_PATTERN: str = (
    r"\b(?:"
    r"pending|"
    r"in\s+progress|"
    r"under\s+(?:process|progress|consideration|verification|inspection|review|estimation)|"
    r"work\s+(?:is\s+)?(?:going\s+on|started|in\s+progress|will\s+be|yet\s+to)|"
    r"will\s+be\s+(?:done|resolved|cleared|completed|attended|rectified|taken|addressed|fixed|repaired|cleaned)|"
    r"yet\s+to|"
    r"take(?:s)?\s+time|"
    r"action\s+will\s+be|"
    r"shortly|"
    r"soon|"
    r"tender|"
    r"work\s+order|"
    r"estimate|"
    r"budget|"
    r"funds?|"
    r"on\s+hold|"
    r"delayed?|"
    r"wait(?:ing)?"
    r")\b"
)

PENDING_NEGATION_PATTERN: str = (
    r"\b(?:not|no|nothing)\s+(?:pending|in\s+progress|waiting)\b|"
    r"\b(?:if|any)\s+pending\b"
)

TRANSFER_PATTERN: str = (
    r"\b(?:"
    r"transfer(?:red|ed|ring|s)?|"
    r"forward(?:ed|ing)?|"
    r"refer(?:red|ring)?|"
    r"reassign(?:ed|ment)?|"
    r"redirect(?:ed)?|"
    r"shifted\s+to|"
    r"sent\s+to|"
    r"escalat(?:ed|ion)?|"
    r"passed\s+to"
    r")\b"
)

TRANSFER_NEGATION_PATTERN: str = (
    r"\bnot\s+(?:transferred|forwarded|referred|reassigned|redirected)\b"
)

DEPT_MISMATCH_PATTERN: str = (
    r"\b(?:"
    r"wrong\s+(?:dept|department|ward|category|division|zone|office|section)|"
    r"other\s+(?:dept|department|division|agency|wing)|"
    r"concerned\s+(?:dept|department|officer|engineer|section|authority|wing|je|ae|aee)|"
    r"not\s+(?:under|in)\s+(?:our|this|bbmp|my)|"
    r"does\s+not\s+(?:belong|come\s+under|pertain)|"
    r"doesn't\s+(?:belong|come\s+under|pertain)|"
    r"private\s+(?:property|land|road|layout|area|site|premises)|"
    r"outside\s+(?:bbmp|ward|limit|limits|jurisdiction)|"
    r"jurisdiction|"
    r"not\s+bbmp|"
    r"bwssb|bescom|bda|bmrtc|bmrcl|police|nhai|pwd|traffic|railway"
    r")\b"
)

# Only check "forest" when explicitly written as a department outside the forest category.
FOREST_DEPT_PATTERN: str = r"\bforest\s+(?:dept|department|office|officials?)\b"

UNRESOLVED_PATTERN: str = (
    r"\b(?:"
    r"not\s+(?:yet\s+)?(?:re)?solved|"
    r"not\s+(?:yet\s+)?(?:completed?|cleared|cleaned|done|attended|fixed|repaired|rectified)|"
    r"unresolved|"
    r"incomplete|"
    r"no\s+(?:work|action)\s*(?:done|taken)?|"
    r"still\s+(?:pending|open|same|not\s+resolved|not\s+cleared|there|persists?)|"
    r"not\s+satisfied"
    r")\b"
)

# Avoid flagging valid administrative notes like "no action required" or "no action needed".
UNRESOLVED_NEGATION_PATTERN: str = (
    r"\bno\s+action\s+(?:required|needed|necessary)\b|"
    r"\bnot\s+incomplete\b|"
    r"\bnot\s+unresolved\b"
)

COMPLETION_WORD_PATTERN: str = (
    r"\b(?:"
    r"resolved|completed?|cleared|cleaned|removed|rectified|repaired|fixed|"
    r"attended|action\s+taken|solved|closed|done|lifted|desilted|replaced|"
    r"filled|patched|pruned|trimmed|work\s+done"
    r")\b"
)

KANNADA_SCRIPT_PATTERN: str = r"[\u0C80-\u0CFF]"
LATIN_SCRIPT_PATTERN: str = r"[A-Za-z]"

OUTER_PUNCTUATION: str = " .,;:!?-_/\\|'\"()[]"

DISCLAIMER_TEXT: str = (
    "Flags reflect rule-based documentation and citizen-feedback patterns for "
    "administrative review only. They do not prove fraud, misconduct, or fake "
    "closure. Missing ratings are preserved as NaN and never counted as negative."
)


def _normalize_text_column(series: pd.Series) -> pd.Series:
    """Lowercase, trim, collapse spaces, and strip outer punctuation."""
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip(OUTER_PUNCTUATION)
    )


def _clean_label_series(series: pd.Series) -> pd.Series:
    """Standardize status/zone/ward/category labels for safe comparisons."""
    return series.fillna("").astype(str).str.strip().str.lower()


def _safe_pct(numerator: float, denominator: float) -> float:
    """Return rounded percentage or NaN when the denominator is zero."""
    if denominator <= 0:
        return float("nan")
    return round((numerator / denominator) * 100.0, 2)


def _is_active_filter(value: Optional[str], all_labels: tuple[str, ...]) -> bool:
    """Return True if a filter value should narrow the dataset."""
    if value is None:
        return False
    text = str(value).strip().lower()
    if text == "" or text in all_labels:
        return False
    return True


def filter_resolution_data(
    df: pd.DataFrame,
    zone: Optional[str] = None,
    ward: Optional[str] = None,
    category: Optional[str] = None,
    start_date: Optional[Any] = None,
    end_date: Optional[Any] = None,
) -> pd.DataFrame:
    """Filter grievances by zone, ward, category, and creation date range.

    Does not modify the original DataFrame.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])

    mask = pd.Series(True, index=df.index)

    if _is_active_filter(zone, ("all zones", "all")) and config.COL_ZONE in df.columns:
        zone_val = str(zone).strip().lower()
        mask = mask & (_clean_label_series(df[config.COL_ZONE]) == zone_val)

    if _is_active_filter(ward, ("all wards", "all")) and config.COL_WARD in df.columns:
        ward_val = str(ward).strip().lower()
        mask = mask & (_clean_label_series(df[config.COL_WARD]) == ward_val)

    if _is_active_filter(category, ("all categories", "all")) and config.COL_CATEGORY in df.columns:
        cat_val = str(category).strip().lower()
        mask = mask & (_clean_label_series(df[config.COL_CATEGORY]) == cat_val)

    if (start_date is not None or end_date is not None) and config.COL_CREATED_AT in df.columns:
        dates = pd.to_datetime(df[config.COL_CREATED_AT], errors="coerce").dt.normalize()
        if start_date is not None:
            start_ts = pd.Timestamp(start_date).normalize()
            mask = mask & dates.notna() & (dates >= start_ts)
        if end_date is not None:
            end_ts = pd.Timestamp(end_date).normalize()
            mask = mask & dates.notna() & (dates <= end_ts)

    return df.loc[mask].copy()


def audit_resolution_remarks(
    df: pd.DataFrame,
    suspicious_phrases: Iterable[str] = DEFAULT_SUSPICIOUS_PHRASES,
    min_remark_length: int = config.RESOLUTION_MIN_REMARK_LENGTH,
    min_resolution_hours: float = 0.5,
) -> pd.DataFrame:
    """Audit closed grievance remarks and feedback without mutating `df`.

    Preserves backward-compatible columns (`flag_empty_or_short_remark`,
    `flag_generic_remark`, `flag_instant_closure`, `audit_flag`) and adds
    independent closed-ticket quality flags plus `documentation_quality_index`.

    Note: `flag_instant_closure` is always False unless a caller explicitly
    provides a `resolution_hours` column.
    """
    audited = df.copy()
    if audited.empty:
        bool_cols = [
            "is_closed",
            "is_kannada_remark",
            "flag_missing_or_punct",
            "flag_short_or_generic",
            "flag_pending_work",
            "flag_transfer_or_dept_mismatch",
            "flag_explicit_unresolved",
            "flag_negative_feedback",
            "flag_remark_risk",
            "has_mixed_signal",
            "is_insufficient_doc",
            "flag_empty_or_short_remark",
            "flag_generic_remark",
            "flag_instant_closure",
            "audit_flag",
        ]
        audited["normalized_remark"] = pd.Series(dtype="str")
        audited["remark_length"] = pd.Series(dtype="int64")
        audited["documentation_quality_index"] = pd.Series(dtype="float64")
        for col in bool_cols:
            audited[col] = pd.Series(dtype="bool")
        return audited

    phrases = {str(p).strip().lower() for p in suspicious_phrases if str(p).strip()}

    # Status checks
    if config.COL_STATUS in audited.columns:
        status_clean = _clean_label_series(audited[config.COL_STATUS])
    else:
        status_clean = pd.Series("", index=audited.index)
    is_closed = status_clean == config.RESOLUTION_CLOSED_STATUS

    # Remark preparation (raw trimmed, lowercase text, normalized exact form)
    if config.COL_REMARKS in audited.columns:
        raw_remarks = audited[config.COL_REMARKS].fillna("").astype(str).str.strip()
    else:
        raw_remarks = pd.Series("", index=audited.index)

    text_lower = raw_remarks.str.lower()
    normalized = _normalize_text_column(raw_remarks)
    remark_len = raw_remarks.str.len()

    # Script checks so short Kannada-only remarks are not penalized by English length rules
    has_kannada = raw_remarks.str.contains(KANNADA_SCRIPT_PATTERN, regex=True)
    has_latin = raw_remarks.str.contains(LATIN_SCRIPT_PATTERN, regex=True)
    is_kannada_only = has_kannada & (~has_latin)

    # Structural quality checks
    is_missing_or_punct = (raw_remarks == "") | ((normalized == "") & (~has_kannada))
    is_generic = normalized.isin(phrases)
    is_short_non_kannada = (~is_missing_or_punct) & (remark_len < min_remark_length) & (~is_kannada_only)

    # Independent closed-ticket flags
    flag_missing_or_punct = is_closed & is_missing_or_punct
    flag_short_or_generic = is_closed & (~is_missing_or_punct) & (is_generic | is_short_non_kannada)

    # Keyword flags with negation guards (evaluated cleanly on closed rows only)
    pending_hit = text_lower.str.contains(PENDING_WORK_PATTERN, regex=True)
    pending_neg = text_lower.str.contains(PENDING_NEGATION_PATTERN, regex=True)
    flag_pending_work = is_closed & pending_hit & (~pending_neg)

    transfer_hit = text_lower.str.contains(TRANSFER_PATTERN, regex=True)
    transfer_neg = text_lower.str.contains(TRANSFER_NEGATION_PATTERN, regex=True)
    dept_hit = text_lower.str.contains(DEPT_MISMATCH_PATTERN, regex=True)

    # Forest false-positive guard: ignore forest department keywords inside the forest category
    if config.COL_CATEGORY in audited.columns:
        cat_clean = _clean_label_series(audited[config.COL_CATEGORY])
        not_forest_cat = ~cat_clean.str.contains("forest", regex=False)
    else:
        not_forest_cat = pd.Series(True, index=audited.index)
    forest_dept_hit = text_lower.str.contains(FOREST_DEPT_PATTERN, regex=True) & not_forest_cat

    flag_transfer_or_dept_mismatch = is_closed & ((transfer_hit & (~transfer_neg)) | dept_hit | forest_dept_hit)

    unresolved_hit = text_lower.str.contains(UNRESOLVED_PATTERN, regex=True)
    unresolved_neg = text_lower.str.contains(UNRESOLVED_NEGATION_PATTERN, regex=True)
    flag_explicit_unresolved = is_closed & unresolved_hit & (~unresolved_neg)

    # Negative citizen feedback (missing ratings stay NaN -> False, never negative)
    if config.COL_RATING in audited.columns:
        ratings = pd.to_numeric(audited[config.COL_RATING], errors="coerce")
        flag_negative_feedback = is_closed & ratings.notna() & (ratings <= config.RESOLUTION_NEGATIVE_RATING_MAX)
    else:
        flag_negative_feedback = pd.Series(False, index=audited.index)

    # Optional backward-compatible turnaround check (never invented if column is absent)
    if "resolution_hours" in audited.columns:
        res_hours = pd.to_numeric(audited["resolution_hours"], errors="coerce")
        flag_instant_closure = res_hours.notna() & (res_hours >= 0) & (res_hours < min_resolution_hours)
    else:
        flag_instant_closure = pd.Series(False, index=audited.index)

    # Mixed-signal helper: remark mentions completion AND also has pending/transfer/unresolved text
    completion_hit = text_lower.str.contains(COMPLETION_WORD_PATTERN, regex=True)
    flag_remark_risk = flag_pending_work | flag_transfer_or_dept_mismatch | flag_explicit_unresolved
    has_mixed_signal = is_closed & completion_hit & flag_remark_risk

    # Documentation Quality Index (closed tickets only; NaN for non-closed)
    # 0 = missing/punctuation, 25 = generic or <8 chars (non-Kannada), 60 = 8-24 non-generic, 100 = >=25 non-generic
    # Kannada-only non-empty, non-generic remarks skip the <8 penalty (60 if <25, 100 if >=25).
    dqi = pd.Series(float("nan"), index=audited.index, dtype="float64")
    dqi.loc[is_closed & (remark_len >= config.RESOLUTION_DETAILED_REMARK_LENGTH)] = 100.0
    dqi.loc[is_closed & (remark_len < config.RESOLUTION_DETAILED_REMARK_LENGTH)] = 60.0
    dqi.loc[is_closed & is_kannada_only & (remark_len < config.RESOLUTION_DETAILED_REMARK_LENGTH)] = 60.0
    dqi.loc[is_closed & is_kannada_only & (remark_len >= config.RESOLUTION_DETAILED_REMARK_LENGTH)] = 100.0
    dqi.loc[flag_short_or_generic] = 25.0
    dqi.loc[flag_missing_or_punct] = 0.0

    is_insufficient_doc = flag_missing_or_punct | flag_short_or_generic

    # Count each flagged closed ticket once overall via logical OR.
    audit_flag = (
        flag_missing_or_punct
        | flag_short_or_generic
        | flag_pending_work
        | flag_transfer_or_dept_mismatch
        | flag_explicit_unresolved
        | flag_negative_feedback
        | flag_instant_closure
    )

    audited["normalized_remark"] = normalized
    audited["remark_length"] = remark_len
    audited["is_closed"] = is_closed
    audited["is_kannada_remark"] = is_kannada_only
    audited["flag_missing_or_punct"] = flag_missing_or_punct
    audited["flag_short_or_generic"] = flag_short_or_generic
    audited["flag_pending_work"] = flag_pending_work
    audited["flag_transfer_or_dept_mismatch"] = flag_transfer_or_dept_mismatch
    audited["flag_explicit_unresolved"] = flag_explicit_unresolved
    audited["flag_negative_feedback"] = flag_negative_feedback
    audited["flag_remark_risk"] = flag_remark_risk
    audited["has_mixed_signal"] = has_mixed_signal
    audited["documentation_quality_index"] = dqi
    audited["is_insufficient_doc"] = is_insufficient_doc

    # Backward-compatible columns expected by existing overview & view code
    audited["flag_empty_or_short_remark"] = flag_missing_or_punct | (is_closed & is_short_non_kannada)
    audited["flag_generic_remark"] = is_closed & is_generic
    audited["flag_instant_closure"] = flag_instant_closure
    audited["audit_flag"] = audit_flag

    return audited


def summarize_audit_results(audited_df: pd.DataFrame) -> Dict[str, float]:
    """Compute core KPIs and audit metrics from an audited DataFrame."""
    total = len(audited_df)
    if total == 0:
        return {
            "total_records": 0.0,
            "closed_records": 0.0,
            "resolved_records": 0.0,
            "reopened_records": 0.0,
            "flagged_records": 0.0,
            "flag_rate_pct": 0.0,
            "flag_rate_of_all_pct": 0.0,
            "closure_rate_pct": float("nan"),
            "reopened_status_share_pct": float("nan"),
            "rated_records": 0.0,
            "unrated_records": 0.0,
            "rating_coverage_pct": float("nan"),
            "dissatisfied_rated_records": 0.0,
            "dissatisfaction_rate_pct": float("nan"),
            "rated_closed_records": 0.0,
            "closed_negative_feedback_records": 0.0,
            "closed_feedback_mismatch_pct": float("nan"),
            "avg_documentation_quality_index": float("nan"),
            "insufficient_doc_records": 0.0,
            "insufficient_doc_rate_pct": float("nan"),
            "mixed_signal_records": 0.0,
            "kannada_remark_records": 0.0,
        }

    if config.COL_STATUS in audited_df.columns:
        status_clean = _clean_label_series(audited_df[config.COL_STATUS])
        is_closed = status_clean == config.RESOLUTION_CLOSED_STATUS
        is_resolved = status_clean == config.RESOLUTION_RESOLVED_STATUS
        is_reopened = status_clean == config.RESOLUTION_REOPEN_STATUS
    else:
        is_closed = audited_df["is_closed"] if "is_closed" in audited_df.columns else pd.Series(False, index=audited_df.index)
        is_resolved = pd.Series(False, index=audited_df.index)
        is_reopened = pd.Series(False, index=audited_df.index)

    closed_count = int(is_closed.sum())
    resolved_count = int(is_resolved.sum())
    reopened_count = int(is_reopened.sum())

    if config.COL_RATING in audited_df.columns:
        ratings = pd.to_numeric(audited_df[config.COL_RATING], errors="coerce")
        is_rated = ratings.notna()
        is_neg = is_rated & (ratings <= config.RESOLUTION_NEGATIVE_RATING_MAX)
    else:
        is_rated = pd.Series(False, index=audited_df.index)
        is_neg = pd.Series(False, index=audited_df.index)

    rated_count = int(is_rated.sum())
    unrated_count = total - rated_count
    dissatisfied_rated = int(is_neg.sum())
    rated_closed_count = int((is_closed & is_rated).sum())
    closed_neg_count = int((is_closed & is_neg).sum())

    flagged = int(audited_df["audit_flag"].sum()) if "audit_flag" in audited_df.columns else 0
    insufficient_doc = int(audited_df["is_insufficient_doc"].sum()) if "is_insufficient_doc" in audited_df.columns else 0
    mixed_signals = int(audited_df["has_mixed_signal"].sum()) if "has_mixed_signal" in audited_df.columns else 0
    kannada_count = int(audited_df["is_kannada_remark"].sum()) if "is_kannada_remark" in audited_df.columns else 0

    avg_dqi = float("nan")
    if "documentation_quality_index" in audited_df.columns:
        dqi_closed = audited_df.loc[is_closed, "documentation_quality_index"].dropna()
        if not dqi_closed.empty:
            avg_dqi = round(float(dqi_closed.mean()), 2)

    flag_rate_closed = _safe_pct(flagged, closed_count)
    if pd.isna(flag_rate_closed):
        flag_rate_closed = 0.0

    return {
        "total_records": float(total),
        "closed_records": float(closed_count),
        "resolved_records": float(resolved_count),
        "reopened_records": float(reopened_count),
        "flagged_records": float(flagged),
        "flag_rate_pct": flag_rate_closed,
        "flag_rate_of_all_pct": _safe_pct(flagged, total),
        "closure_rate_pct": _safe_pct(closed_count + resolved_count, total),
        "reopened_status_share_pct": _safe_pct(reopened_count, total),
        "rated_records": float(rated_count),
        "unrated_records": float(unrated_count),
        "rating_coverage_pct": _safe_pct(rated_count, total),
        "dissatisfied_rated_records": float(dissatisfied_rated),
        "dissatisfaction_rate_pct": _safe_pct(dissatisfied_rated, rated_count),
        "rated_closed_records": float(rated_closed_count),
        "closed_negative_feedback_records": float(closed_neg_count),
        "closed_feedback_mismatch_pct": _safe_pct(closed_neg_count, rated_closed_count),
        "avg_documentation_quality_index": avg_dqi,
        "insufficient_doc_records": float(insufficient_doc),
        "insufficient_doc_rate_pct": _safe_pct(insufficient_doc, closed_count),
        "mixed_signal_records": float(mixed_signals),
        "kannada_remark_records": float(kannada_count),
    }


def compute_rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return actual 1-5 citizen rating counts with Missing / Unrated kept separate."""
    buckets = ["1", "2", "3", "4", "5", "Missing / Unrated"]
    if df is None or df.empty:
        return pd.DataFrame(
            {
                "rating_bucket": buckets,
                "count": [0, 0, 0, 0, 0, 0],
                "pct_of_all": [float("nan")] * 6,
                "pct_of_rated": [float("nan")] * 6,
            }
        )

    total = len(df)
    if config.COL_RATING in df.columns:
        ratings = pd.to_numeric(df[config.COL_RATING], errors="coerce")
    else:
        ratings = pd.Series(float("nan"), index=df.index)

    rated_total = int(ratings.notna().sum())
    rows = []
    for val in (1, 2, 3, 4, 5):
        cnt = int((ratings == val).sum())
        rows.append(
            {
                "rating_bucket": str(val),
                "count": cnt,
                "pct_of_all": _safe_pct(cnt, total),
                "pct_of_rated": _safe_pct(cnt, rated_total),
            }
        )

    missing_cnt = total - rated_total
    rows.append(
        {
            "rating_bucket": "Missing / Unrated",
            "count": missing_cnt,
            "pct_of_all": _safe_pct(missing_cnt, total),
            "pct_of_rated": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def compute_flag_breakdown(audited_df: pd.DataFrame) -> pd.DataFrame:
    """Return counts and share of closed complaints for each independent audit flag."""
    items = [
        ("Missing / Punctuation Only", "flag_missing_or_punct"),
        ("Short / Generic Remark", "flag_short_or_generic"),
        ("Pending Work Language", "flag_pending_work"),
        ("Transfer / Dept Mismatch", "flag_transfer_or_dept_mismatch"),
        ("Explicit Unresolved Language", "flag_explicit_unresolved"),
        ("Negative Feedback (Rating <= 2)", "flag_negative_feedback"),
        ("Any Flag (Unique Closed Tickets)", "audit_flag"),
        ("Mixed Signals (Informational)", "has_mixed_signal"),
    ]
    if audited_df is None or audited_df.empty:
        return pd.DataFrame(
            {
                "flag_name": [name for name, _ in items],
                "flag_column": [col for _, col in items],
                "count": [0] * len(items),
                "pct_of_closed": [float("nan")] * len(items),
            }
        )

    if "is_closed" in audited_df.columns:
        closed_total = int(audited_df["is_closed"].sum())
    elif config.COL_STATUS in audited_df.columns:
        closed_total = int((_clean_label_series(audited_df[config.COL_STATUS]) == config.RESOLUTION_CLOSED_STATUS).sum())
    else:
        closed_total = 0

    rows = []
    for name, col in items:
        cnt = int(audited_df[col].sum()) if col in audited_df.columns else 0
        rows.append(
            {
                "flag_name": name,
                "flag_column": col,
                "count": cnt,
                "pct_of_closed": _safe_pct(cnt, closed_total),
            }
        )
    return pd.DataFrame(rows)


def compute_ward_priority_ranking(
    audited_df: pd.DataFrame,
    min_closed: int = config.RESOLUTION_MIN_WARD_CLOSED,
    min_rated_closed: int = config.RESOLUTION_MIN_WARD_RATED_CLOSED,
) -> pd.DataFrame:
    """Rank (Zone, Ward) pairs for administrative review.

    Excludes unknown zone and (bbmp ho, non ward). Uses 50/30/20 weights when a
    ward has >= `min_rated_closed` rated closed tickets, otherwise falls back to
    62.5/37.5 on remark-based signals only.
    """
    out_cols = [
        "priority_rank",
        config.COL_ZONE,
        config.COL_WARD,
        "total_count",
        "closed_count",
        "rated_closed_count",
        "negative_closed_count",
        "avg_dqi",
        "insufficient_doc_pct",
        "remark_risk_pct",
        "closed_dissatisfaction_pct",
        "priority_score",
        "scoring_basis",
    ]
    if (
        audited_df is None
        or audited_df.empty
        or config.COL_ZONE not in audited_df.columns
        or config.COL_WARD not in audited_df.columns
    ):
        return pd.DataFrame(columns=out_cols)

    zone_clean = _clean_label_series(audited_df[config.COL_ZONE])
    ward_clean = _clean_label_series(audited_df[config.COL_WARD])

    # Exclude unknown zone and non-ward HO placeholder
    valid_mask = ~zone_clean.isin(config.RESOLUTION_EXCLUDED_ZONES)
    for excl_zone, excl_ward in config.RESOLUTION_EXCLUDED_LOCATIONS:
        valid_mask = valid_mask & ~((zone_clean == excl_zone) & (ward_clean == excl_ward))

    if not valid_mask.any():
        return pd.DataFrame(columns=out_cols)

    sub = audited_df.loc[valid_mask]
    is_closed = sub["is_closed"].astype(bool) if "is_closed" in sub.columns else pd.Series(False, index=sub.index)

    if config.COL_RATING in sub.columns:
        ratings = pd.to_numeric(sub[config.COL_RATING], errors="coerce")
        is_rated_closed = is_closed & ratings.notna()
        is_neg_closed = is_rated_closed & (ratings <= config.RESOLUTION_NEGATIVE_RATING_MAX)
    else:
        is_rated_closed = pd.Series(False, index=sub.index)
        is_neg_closed = pd.Series(False, index=sub.index)

    insuff_doc = sub["is_insufficient_doc"].astype(bool) if "is_insufficient_doc" in sub.columns else pd.Series(False, index=sub.index)
    remark_risk = sub["flag_remark_risk"].astype(bool) if "flag_remark_risk" in sub.columns else pd.Series(False, index=sub.index)
    dqi_vals = sub["documentation_quality_index"] if "documentation_quality_index" in sub.columns else pd.Series(float("nan"), index=sub.index)

    helper = pd.DataFrame(
        {
            config.COL_ZONE: zone_clean.loc[valid_mask],
            config.COL_WARD: ward_clean.loc[valid_mask],
            "total_count": 1,
            "closed_count": is_closed.astype(int),
            "rated_closed_count": is_rated_closed.astype(int),
            "negative_closed_count": is_neg_closed.astype(int),
            "insufficient_doc_count": (is_closed & insuff_doc).astype(int),
            "remark_risk_count": (is_closed & remark_risk).astype(int),
            "dqi_val": dqi_vals,
        }
    )

    grouped = helper.groupby([config.COL_ZONE, config.COL_WARD], as_index=False).agg(
        total_count=("total_count", "sum"),
        closed_count=("closed_count", "sum"),
        rated_closed_count=("rated_closed_count", "sum"),
        negative_closed_count=("negative_closed_count", "sum"),
        insufficient_doc_count=("insufficient_doc_count", "sum"),
        remark_risk_count=("remark_risk_count", "sum"),
        avg_dqi=("dqi_val", "mean"),
    )

    grouped = grouped[grouped["closed_count"] >= min_closed].copy()
    if grouped.empty:
        return pd.DataFrame(columns=out_cols)

    grouped["insufficient_doc_pct"] = (
        grouped["insufficient_doc_count"] / grouped["closed_count"] * 100.0
    ).round(2)
    grouped["remark_risk_pct"] = (
        grouped["remark_risk_count"] / grouped["closed_count"] * 100.0
    ).round(2)

    grouped["closed_dissatisfaction_pct"] = float("nan")
    has_rated = grouped["rated_closed_count"] > 0
    grouped.loc[has_rated, "closed_dissatisfaction_pct"] = (
        grouped.loc[has_rated, "negative_closed_count"]
        / grouped.loc[has_rated, "rated_closed_count"]
        * 100.0
    ).round(2)

    enough_feedback = grouped["rated_closed_count"] >= min_rated_closed
    grouped["priority_score"] = (
        config.RESOLUTION_FALLBACK_WEIGHT_DOC * grouped["insufficient_doc_pct"]
        + config.RESOLUTION_FALLBACK_WEIGHT_REMARK_RISK * grouped["remark_risk_pct"]
    )
    grouped.loc[enough_feedback, "priority_score"] = (
        config.RESOLUTION_WEIGHT_DOC * grouped.loc[enough_feedback, "insufficient_doc_pct"]
        + config.RESOLUTION_WEIGHT_REMARK_RISK * grouped.loc[enough_feedback, "remark_risk_pct"]
        + config.RESOLUTION_WEIGHT_DISSATISFACTION * grouped.loc[enough_feedback, "closed_dissatisfaction_pct"]
    )
    grouped["priority_score"] = grouped["priority_score"].round(2)
    grouped["avg_dqi"] = grouped["avg_dqi"].round(2)

    grouped["scoring_basis"] = "62.5% Doc / 37.5% Remark Risk (Low rated sample)"
    grouped.loc[enough_feedback, "scoring_basis"] = "50% Doc / 30% Remark Risk / 20% Feedback"

    grouped = grouped.sort_values(
        by=["priority_score", "closed_count", config.COL_ZONE, config.COL_WARD],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    grouped["priority_rank"] = grouped.index + 1

    return grouped[out_cols]


def compute_monthly_trends(
    audited_df: pd.DataFrame,
    min_rated_closed: int = config.RESOLUTION_MIN_MONTH_RATED_CLOSED,
    dataset_min_date: Optional[Any] = None,
    dataset_max_date: Optional[Any] = None,
) -> pd.DataFrame:
    """Compute monthly creation-cohort resolution quality trends.

    Flags partial boundary months and sets `closed_dissatisfaction_pct` to NaN
    for months with fewer than `min_rated_closed` rated closed complaints.
    """
    out_cols = [
        "year_month",
        "total_count",
        "closed_count",
        "resolved_count",
        "reopened_count",
        "rated_count",
        "rated_closed_count",
        "closure_rate_pct",
        "reopened_status_share_pct",
        "rating_coverage_pct",
        "closed_dissatisfaction_pct",
        "insufficient_doc_pct",
        "empty_or_punct_pct",
        "avg_dqi",
        "is_partial_month",
        "low_rated_sample",
    ]
    if audited_df is None or audited_df.empty:
        return pd.DataFrame(columns=out_cols)

    # Derive monthly period from creation timestamp (fallback to year_month column)
    dates = None
    if config.COL_CREATED_AT in audited_df.columns:
        dates = pd.to_datetime(audited_df[config.COL_CREATED_AT], errors="coerce")
        ym_series = dates.dt.to_period("M")
    elif config.COL_YEAR_MONTH in audited_df.columns:
        ym_series = pd.PeriodIndex(audited_df[config.COL_YEAR_MONTH].astype(str), freq="M")
        ym_series = pd.Series(ym_series, index=audited_df.index)
    else:
        return pd.DataFrame(columns=out_cols)

    valid_ym = ym_series.notna()
    if not valid_ym.any():
        return pd.DataFrame(columns=out_cols)

    sub = audited_df.loc[valid_ym]
    ym_str = ym_series.loc[valid_ym].astype(str)

    if config.COL_STATUS in sub.columns:
        status_clean = _clean_label_series(sub[config.COL_STATUS])
        is_closed = status_clean == config.RESOLUTION_CLOSED_STATUS
        is_resolved = status_clean == config.RESOLUTION_RESOLVED_STATUS
        is_reopened = status_clean == config.RESOLUTION_REOPEN_STATUS
    else:
        is_closed = sub["is_closed"].astype(bool) if "is_closed" in sub.columns else pd.Series(False, index=sub.index)
        is_resolved = pd.Series(False, index=sub.index)
        is_reopened = pd.Series(False, index=sub.index)

    if config.COL_RATING in sub.columns:
        ratings = pd.to_numeric(sub[config.COL_RATING], errors="coerce")
        is_rated = ratings.notna()
        is_neg_closed = is_closed & is_rated & (ratings <= config.RESOLUTION_NEGATIVE_RATING_MAX)
    else:
        is_rated = pd.Series(False, index=sub.index)
        is_neg_closed = pd.Series(False, index=sub.index)

    insuff_doc = sub["is_insufficient_doc"].astype(bool) if "is_insufficient_doc" in sub.columns else pd.Series(False, index=sub.index)
    empty_punct = sub["flag_missing_or_punct"].astype(bool) if "flag_missing_or_punct" in sub.columns else pd.Series(False, index=sub.index)
    dqi_vals = sub["documentation_quality_index"] if "documentation_quality_index" in sub.columns else pd.Series(float("nan"), index=sub.index)

    helper = pd.DataFrame(
        {
            "year_month": ym_str,
            "total_count": 1,
            "closed_count": is_closed.astype(int),
            "resolved_count": is_resolved.astype(int),
            "reopened_count": is_reopened.astype(int),
            "rated_count": is_rated.astype(int),
            "rated_closed_count": (is_closed & is_rated).astype(int),
            "negative_closed_count": is_neg_closed.astype(int),
            "insufficient_doc_count": insuff_doc.astype(int),
            "empty_or_punct_count": empty_punct.astype(int),
            "dqi_val": dqi_vals,
        }
    )

    monthly = helper.groupby("year_month", as_index=False).agg(
        total_count=("total_count", "sum"),
        closed_count=("closed_count", "sum"),
        resolved_count=("resolved_count", "sum"),
        reopened_count=("reopened_count", "sum"),
        rated_count=("rated_count", "sum"),
        rated_closed_count=("rated_closed_count", "sum"),
        negative_closed_count=("negative_closed_count", "sum"),
        insufficient_doc_count=("insufficient_doc_count", "sum"),
        empty_or_punct_count=("empty_or_punct_count", "sum"),
        avg_dqi=("dqi_val", "mean"),
    )
    monthly = monthly.sort_values("year_month").reset_index(drop=True)

    monthly["closure_rate_pct"] = (
        (monthly["closed_count"] + monthly["resolved_count"]) / monthly["total_count"] * 100.0
    ).round(2)
    monthly["reopened_status_share_pct"] = (
        monthly["reopened_count"] / monthly["total_count"] * 100.0
    ).round(2)
    monthly["rating_coverage_pct"] = (
        monthly["rated_count"] / monthly["total_count"] * 100.0
    ).round(2)

    monthly["low_rated_sample"] = monthly["rated_closed_count"] < min_rated_closed
    monthly["closed_dissatisfaction_pct"] = float("nan")
    ok_rated = ~monthly["low_rated_sample"]
    monthly.loc[ok_rated, "closed_dissatisfaction_pct"] = (
        monthly.loc[ok_rated, "negative_closed_count"]
        / monthly.loc[ok_rated, "rated_closed_count"]
        * 100.0
    ).round(2)

    monthly["insufficient_doc_pct"] = float("nan")
    monthly["empty_or_punct_pct"] = float("nan")
    has_closed = monthly["closed_count"] > 0
    monthly.loc[has_closed, "insufficient_doc_pct"] = (
        monthly.loc[has_closed, "insufficient_doc_count"]
        / monthly.loc[has_closed, "closed_count"]
        * 100.0
    ).round(2)
    monthly.loc[has_closed, "empty_or_punct_pct"] = (
        monthly.loc[has_closed, "empty_or_punct_count"]
        / monthly.loc[has_closed, "closed_count"]
        * 100.0
    ).round(2)
    monthly["avg_dqi"] = monthly["avg_dqi"].round(2)

    # Identify partial boundary months from overall dataset min/max creation dates
    partial_months = set()
    ref_min = pd.Timestamp(dataset_min_date) if dataset_min_date is not None else (dates.dropna().min() if dates is not None and dates.notna().any() else None)
    ref_max = pd.Timestamp(dataset_max_date) if dataset_max_date is not None else (dates.dropna().max() if dates is not None and dates.notna().any() else None)
    if ref_min is not None and ref_min.day > 1:
        partial_months.add(str(ref_min.to_period("M")))
    if ref_max is not None and ref_max.day < ref_max.days_in_month:
        partial_months.add(str(ref_max.to_period("M")))

    monthly["is_partial_month"] = monthly["year_month"].isin(partial_months)

    return monthly[out_cols]


def analyze_resolution_quality(
    df: pd.DataFrame,
    zone: Optional[str] = None,
    ward: Optional[str] = None,
    category: Optional[str] = None,
    start_date: Optional[Any] = None,
    end_date: Optional[Any] = None,
    suspicious_phrases: Iterable[str] = DEFAULT_SUSPICIOUS_PHRASES,
    min_remark_length: int = config.RESOLUTION_MIN_REMARK_LENGTH,
    min_ward_closed: int = config.RESOLUTION_MIN_WARD_CLOSED,
    min_ward_rated_closed: int = config.RESOLUTION_MIN_WARD_RATED_CLOSED,
    min_month_rated_closed: int = config.RESOLUTION_MIN_MONTH_RATED_CLOSED,
) -> Dict[str, Any]:
    """Run the full Resolution Quality & Remarks Auditor pipeline.

    Returns a dictionary containing:
    - audited_df
    - summary
    - rating_distribution_df
    - flag_breakdown_df
    - ward_ranking_df
    - monthly_trends_df
    - disclaimer
    """
    dataset_min_date = None
    dataset_max_date = None
    if df is not None and not df.empty and config.COL_CREATED_AT in df.columns:
        all_dates = pd.to_datetime(df[config.COL_CREATED_AT], errors="coerce").dropna()
        if not all_dates.empty:
            dataset_min_date = all_dates.min()
            dataset_max_date = all_dates.max()

    filtered = filter_resolution_data(
        df,
        zone=zone,
        ward=ward,
        category=category,
        start_date=start_date,
        end_date=end_date,
    )
    audited_df = audit_resolution_remarks(
        filtered,
        suspicious_phrases=suspicious_phrases,
        min_remark_length=min_remark_length,
    )
    return {
        "audited_df": audited_df,
        "summary": summarize_audit_results(audited_df),
        "rating_distribution_df": compute_rating_distribution(audited_df),
        "flag_breakdown_df": compute_flag_breakdown(audited_df),
        "ward_ranking_df": compute_ward_priority_ranking(
            audited_df,
            min_closed=min_ward_closed,
            min_rated_closed=min_ward_rated_closed,
        ),
        "monthly_trends_df": compute_monthly_trends(
            audited_df,
            min_rated_closed=min_month_rated_closed,
            dataset_min_date=dataset_min_date,
            dataset_max_date=dataset_max_date,
        ),
        "disclaimer": DISCLAIMER_TEXT,
    }
