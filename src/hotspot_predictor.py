"""Module 4: Civic Neglect & Hotspot Predictor.

Contains:
1. Preserved historical pressure score calculation (`compute_ward_neglect_scores`).
2. Reusable backend forecasting helpers for the exported Ridge(alpha=10) pipeline:
   - Loading saved joblib pipeline and JSON metadata (`load_hotspot_forecast_artifacts`)
   - Prior-only feature preparation (`prepare_next_week_features`)
   - Transparent 6-category hotspot classification (`classify_hotspot_row`)
   - End-to-end next-week forecast simulation (`predict_next_week_hotspots`)

Important:
- Forecasts use exact (Zone Name + Ward Name) identities and ALL-CATEGORY complaints only.
- Target-week complaints are never read or used for eligibility.
- Outputs are historical next-week forecast simulations, not live predictions or
  calibrated risk probabilities.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config


DEFAULT_NUMERIC_FEATURES: List[str] = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "rolling_max_4",
    "rolling_min_4",
    "weekly_change",
    "weekly_pct_growth",
    "recent_2wk_minus_prev_2wk",
    "month",
    "quarter",
    "week_of_year",
    "time_index",
]
DEFAULT_CATEGORICAL_FEATURES: List[str] = ["Zone Name"]
EXCLUDED_ZONES: Tuple[str, ...] = ("unknown", "bbmp ho")
EXCLUDED_WARD: str = "non ward"
GRACE_WEEKS: int = 4

REQUIRED_METADATA_KEYS: Tuple[str, ...] = (
    "model_name",
    "numeric_features",
    "categorical_features",
    "feature_columns",
    "training_cutoff",
    "forecast_week",
    "min_week",
    "test_metrics",
    "classification_thresholds",
    "library_versions",
)


def compute_ward_neglect_scores(
    df: pd.DataFrame,
    lookback_days: int = config.HOTSPOT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Compute a normalized civic neglect risk score per ward.

    Args:
        df: Cleaned grievance DataFrame.
        lookback_days: Recent window used to compare recent complaint velocity vs baseline.

    Returns:
        DataFrame with one row per ward, component metrics, and `neglect_score` (0-100).
    """
    required = {config.COL_WARD, config.COL_CREATED_AT}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for hotspot scoring: {sorted(missing)}")

    if df.empty:
        return pd.DataFrame(
            columns=[config.COL_WARD, "total_complaints", "recent_complaints", "neglect_score"]
        )

    work = df.dropna(subset=[config.COL_WARD, config.COL_CREATED_AT]).copy()
    max_date = work[config.COL_CREATED_AT].max()
    cutoff = max_date - pd.to_timedelta(int(lookback_days), unit="D")

    total_by_ward = work.groupby(config.COL_WARD).size().rename("total_complaints")
    recent_by_ward = (
        work[work[config.COL_CREATED_AT] >= cutoff]
        .groupby(config.COL_WARD)
        .size()
        .rename("recent_complaints")
    )

    summary = pd.concat([total_by_ward, recent_by_ward], axis=1).fillna(0.0).reset_index()
    summary["recent_share"] = np.where(
        summary["total_complaints"] > 0,
        summary["recent_complaints"] / summary["total_complaints"],
        0.0,
    )

    features = summary[["total_complaints", "recent_complaints", "recent_share"]].values
    if len(summary) == 1:
        summary["neglect_score"] = 50.0
    else:
        scaled = MinMaxScaler().fit_transform(features)
        # Weighted composite: 40% total volume, 40% recent volume, 20% recent surge share
        raw_score = 0.4 * scaled[:, 0] + 0.4 * scaled[:, 1] + 0.2 * scaled[:, 2]
        summary["neglect_score"] = (raw_score * 100.0).round(2)

    return summary.sort_values(by="neglect_score", ascending=False).reset_index(drop=True)


def load_hotspot_forecast_artifacts(
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load the exported Ridge pipeline and its JSON metadata from disk.

    Raises:
        FileNotFoundError: If either the model file or metadata file is missing.
        ValueError: If metadata JSON is invalid or missing required keys.
    """
    m_path = Path(model_path) if model_path is not None else config.HOTSPOT_MODEL_PATH
    meta_path = Path(metadata_path) if metadata_path is not None else config.HOTSPOT_METADATA_PATH

    if not m_path.exists():
        raise FileNotFoundError(
            f"Hotspot forecast model not found at {m_path}. Export the fitted pipeline first."
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Hotspot forecast metadata not found at {meta_path}. Export the metadata JSON first."
        )

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read hotspot metadata JSON: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError("Hotspot metadata JSON must contain an object.")

    missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in metadata]
    if missing_keys:
        raise ValueError(f"Hotspot metadata is missing required keys: {missing_keys}")

    pipeline = joblib.load(m_path)
    return pipeline, metadata


def _build_prior_weekly_panel(
    df: pd.DataFrame,
    forecast_week_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Build a causal weekly complaint panel strictly before `forecast_week_ts`.

    Matches notebook Phase 2 rules:
    - Excludes 'unknown' zone, 'bbmp ho' zone, and 'non ward' ward.
    - Uses exact `Zone Name | Ward Name` location_id (never merges duplicate ward names).
    - Removes the first incomplete calendar week of the dataset.
    - Drops ALL records on or after `forecast_week_ts` immediately so target-week
      complaints or activity can never leak into features or eligibility.
    - Preserves genuine zero weeks using the 4-week causal grace period.
    """
    required = {config.COL_ZONE, config.COL_WARD, config.COL_CREATED_AT}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for forecast features: {sorted(missing)}")

    keep_cols = [config.COL_ZONE, config.COL_WARD, config.COL_CREATED_AT]
    if config.COL_COMPLAINT_ID in df.columns:
        keep_cols.append(config.COL_COMPLAINT_ID)

    work = df[keep_cols].copy()
    work[config.COL_CREATED_AT] = pd.to_datetime(work[config.COL_CREATED_AT], errors="coerce")
    work = work.dropna(subset=[config.COL_ZONE, config.COL_WARD, config.COL_CREATED_AT])
    if work.empty:
        return pd.DataFrame()

    # Monday-based week start (Monday=0 .. Sunday=6)
    days_since_monday = work[config.COL_CREATED_AT].dt.day_of_week
    work["week_start"] = (work[config.COL_CREATED_AT] - pd.to_timedelta(days_since_monday, unit="D")).dt.normalize()

    # Hard leakage barrier: drop target week and any future week immediately.
    first_raw_week = work["week_start"].min()
    work = work[(work["week_start"] > first_raw_week) & (work["week_start"] < forecast_week_ts)].copy()
    if work.empty:
        return pd.DataFrame()

    # Clean text labels (same convention as cleaned_data.csv / Phase 2).
    work[config.COL_ZONE] = work[config.COL_ZONE].astype(str).str.strip().str.lower()
    work[config.COL_WARD] = work[config.COL_WARD].astype(str).str.strip().str.lower()

    is_excluded = work[config.COL_ZONE].isin(EXCLUDED_ZONES) | (work[config.COL_WARD] == EXCLUDED_WARD)
    work = work[~is_excluded].copy()
    if work.empty:
        return pd.DataFrame()

    # Exact Zone + Ward identifier so duplicate ward names are never merged.
    work["location_id"] = work[config.COL_ZONE] + " | " + work[config.COL_WARD]

    count_col = config.COL_COMPLAINT_ID if config.COL_COMPLAINT_ID in work.columns else config.COL_CREATED_AT
    weekly_agg = (
        work.groupby([config.COL_ZONE, config.COL_WARD, "location_id", "week_start"], as_index=False)[count_col]
        .count()
        .rename(columns={count_col: "observed_complaints"})
    )

    # Continuous weekly grid up to the last week strictly before forecast_week_ts.
    start_week = weekly_agg["week_start"].min()
    end_week = weekly_agg["week_start"].max()
    all_weeks = pd.date_range(start=start_week, end=end_week, freq="7D")

    locations = (
        weekly_agg[[config.COL_ZONE, config.COL_WARD, "location_id"]]
        .drop_duplicates()
        .sort_values([config.COL_ZONE, config.COL_WARD])
        .reset_index(drop=True)
    )
    grid = pd.MultiIndex.from_product(
        [locations["location_id"], all_weeks],
        names=["location_id", "week_start"],
    ).to_frame(index=False)

    panel = grid.merge(locations, on="location_id", how="left")
    panel = panel.merge(
        weekly_agg[["location_id", "week_start", "observed_complaints"]],
        on=["location_id", "week_start"],
        how="left",
    )
    panel["has_record"] = panel["observed_complaints"].notna()
    panel["observed_complaints"] = panel["observed_complaints"].fillna(0).astype(int)
    panel = panel.sort_values(["location_id", "week_start"]).reset_index(drop=True)

    # Zone-level weekly reporting status (strictly same week, <= end_week).
    zone_week = (
        panel.groupby([config.COL_ZONE, "week_start"], as_index=False)["observed_complaints"]
        .sum()
        .rename(columns={"observed_complaints": "zone_weekly_complaints"})
    )
    panel = panel.merge(zone_week, on=[config.COL_ZONE, "week_start"], how="left")
    panel["zone_is_reporting"] = panel["zone_weekly_complaints"] > 0

    # Causal forward-fill of last seen active week (never peeks into the future).
    active_marker = panel["week_start"].where(panel["has_record"])
    panel["prev_active_week"] = active_marker.groupby(panel["location_id"]).ffill()
    panel["has_started_by_now"] = panel["prev_active_week"].notna()
    panel["weeks_since_prev_active"] = (panel["week_start"] - panel["prev_active_week"]).dt.days / 7.0

    # Genuine zeros inside the 4-week grace period; missing/inactive stays NaN.
    panel["complaint_count"] = np.nan
    obs_mask = panel["has_record"]
    zero_mask = (
        (~obs_mask)
        & panel["has_started_by_now"]
        & panel["zone_is_reporting"]
        & (panel["weeks_since_prev_active"] <= GRACE_WEEKS)
    )
    panel.loc[obs_mask, "complaint_count"] = panel.loc[obs_mask, "observed_complaints"].astype(float)
    panel.loc[zero_mask, "complaint_count"] = 0.0
    return panel


def prepare_next_week_features(
    df: pd.DataFrame,
    metadata: Dict[str, Any],
    forecast_week: Optional[Any] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build prior-only next-week forecast features for all Zone+Ward locations.

    Args:
        df: Cleaned ALL-CATEGORY grievance DataFrame (never mutated).
        metadata: Loaded metadata dictionary containing `forecast_week`, `min_week`, etc.
        forecast_week: Optional Monday week-start override. Defaults to `metadata["forecast_week"]`.

    Returns:
        Tuple of:
        - `features_df`: Model-ready feature rows for eligible locations only.
        - `status_df`: Eligibility and limitation metadata for ALL locations.
        - `info`: Dict summarizing `forecast_week`, `last_complete_week`, `prior_8_weeks`, etc.
    """
    target_week_val = forecast_week if forecast_week is not None else metadata["forecast_week"]
    forecast_week_ts = pd.Timestamp(target_week_val).normalize()
    last_complete_week = forecast_week_ts - pd.Timedelta(days=7)
    prior_8_weeks = [forecast_week_ts - pd.Timedelta(days=7 * k) for k in range(8, 0, -1)]
    min_week_all = pd.Timestamp(metadata["min_week"]).normalize()

    panel = _build_prior_weekly_panel(df, forecast_week_ts)
    if panel.empty:
        empty_info = {
            "forecast_week": forecast_week_ts.strftime("%Y-%m-%d"),
            "last_complete_week": last_complete_week.strftime("%Y-%m-%d"),
            "prior_window_start": prior_8_weeks[0].strftime("%Y-%m-%d"),
            "prior_window_end": prior_8_weeks[-1].strftime("%Y-%m-%d"),
            "total_locations": 0,
            "eligible_locations": 0,
            "insufficient_history_locations": 0,
        }
        return pd.DataFrame(), pd.DataFrame(), empty_info

    # Calendar features for forecast_week (identical to notebook Phase 3 & 5).
    fc_month = int(forecast_week_ts.month)
    fc_quarter = int(forecast_week_ts.quarter)
    fc_week_of_year = int(forecast_week_ts.isocalendar().week)
    fc_time_index = int((forecast_week_ts - min_week_all).days // 7)

    original_train_zones = set(metadata.get("original_train_zones", []))
    train_val_locs = set(metadata.get("train_val_locations", []))

    prior_slice = panel[panel["week_start"].isin(prior_8_weeks)].copy()
    total_obs_weeks = (
        panel.groupby("location_id")["complaint_count"]
        .apply(lambda s: int(s.notna().sum()))
        .to_dict()
    )

    all_locations = (
        panel[[config.COL_ZONE, config.COL_WARD, "location_id"]]
        .drop_duplicates()
        .sort_values([config.COL_ZONE, config.COL_WARD])
        .reset_index(drop=True)
    )

    # Index prior values quickly by (location_id, week_start).
    prior_lookup = prior_slice.set_index(["location_id", "week_start"])["complaint_count"].to_dict()

    feature_rows: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []

    for _, loc in all_locations.iterrows():
        z_name = str(loc[config.COL_ZONE])
        w_name = str(loc[config.COL_WARD])
        loc_id = str(loc["location_id"])

        raw_vals = [prior_lookup.get((loc_id, wk), np.nan) for wk in prior_8_weeks]
        avail_8 = sum(1 for v in raw_vals if pd.notna(v))
        total_hist = int(total_obs_weeks.get(loc_id, 0))
        is_new_zone = bool(original_train_zones) and (z_name not in original_train_zones)
        is_new_loc = bool(train_val_locs) and (loc_id not in train_val_locs)

        if avail_8 < 8:
            status_rows.append(
                {
                    config.COL_ZONE: z_name,
                    config.COL_WARD: w_name,
                    "location_id": loc_id,
                    "forecast_week": forecast_week_ts.strftime("%Y-%m-%d"),
                    "eligible": False,
                    "prior_8wk_available": avail_8,
                    "total_history_weeks": total_hist,
                    "is_new_zone": is_new_zone,
                    "is_new_location": is_new_loc,
                    "lag_1": np.nan,
                    "rolling_mean_4": np.nan,
                    "rolling_mean_8": np.nan,
                }
            )
            continue

        # Ordered oldest -> newest: vals[0] = t-8 ... vals[7] = t-1
        vals = np.asarray(raw_vals, dtype=float)
        lag_1, lag_2, lag_3, lag_4 = float(vals[7]), float(vals[6]), float(vals[5]), float(vals[4])
        last_4 = vals[4:8]
        prev_2_avg = float(np.mean(vals[4:6]))
        recent_2_avg = float(np.mean(vals[6:8]))

        rm_4 = float(np.mean(last_4))
        rm_8 = float(np.mean(vals))
        rstd_4 = float(np.std(last_4, ddof=1))
        rmax_4 = float(np.max(last_4))
        rmin_4 = float(np.min(last_4))
        wk_change = lag_1 - lag_2

        if lag_2 > 0:
            wk_pct = (lag_1 - lag_2) / lag_2 * 100.0
        elif lag_1 == 0:
            wk_pct = 0.0
        else:
            wk_pct = np.nan

        feature_rows.append(
            {
                config.COL_ZONE: z_name,
                config.COL_WARD: w_name,
                "location_id": loc_id,
                "forecast_week": forecast_week_ts.strftime("%Y-%m-%d"),
                "lag_1": lag_1,
                "lag_2": lag_2,
                "lag_3": lag_3,
                "lag_4": lag_4,
                "rolling_mean_4": rm_4,
                "rolling_mean_8": rm_8,
                "rolling_std_4": rstd_4,
                "rolling_max_4": rmax_4,
                "rolling_min_4": rmin_4,
                "weekly_change": wk_change,
                "weekly_pct_growth": wk_pct,
                "recent_2wk_minus_prev_2wk": recent_2_avg - prev_2_avg,
                "month": fc_month,
                "quarter": fc_quarter,
                "week_of_year": fc_week_of_year,
                "time_index": fc_time_index,
            }
        )
        status_rows.append(
            {
                config.COL_ZONE: z_name,
                config.COL_WARD: w_name,
                "location_id": loc_id,
                "forecast_week": forecast_week_ts.strftime("%Y-%m-%d"),
                "eligible": True,
                "prior_8wk_available": avail_8,
                "total_history_weeks": total_hist,
                "is_new_zone": is_new_zone,
                "is_new_location": is_new_loc,
                "lag_1": lag_1,
                "rolling_mean_4": rm_4,
                "rolling_mean_8": rm_8,
            }
        )

    features_df = pd.DataFrame(feature_rows)
    status_df = pd.DataFrame(status_rows)
    eligible_count = int(status_df["eligible"].sum()) if not status_df.empty else 0

    info = {
        "forecast_week": forecast_week_ts.strftime("%Y-%m-%d"),
        "last_complete_week": last_complete_week.strftime("%Y-%m-%d"),
        "prior_window_start": prior_8_weeks[0].strftime("%Y-%m-%d"),
        "prior_window_end": prior_8_weeks[-1].strftime("%Y-%m-%d"),
        "total_locations": int(len(status_df)),
        "eligible_locations": eligible_count,
        "insufficient_history_locations": int(len(status_df)) - eligible_count,
    }
    return features_df, status_df, info


def compute_safe_pct_growth(predicted: float, baseline: float) -> Tuple[Optional[float], bool]:
    """Calculate percentage growth with safe handling when baseline is zero.

    Returns:
        Tuple of `(pct_growth_or_nan, from_zero_baseline_flag)`.
    """
    if baseline > 0.0:
        return round((predicted - baseline) / baseline * 100.0, 2), False
    if predicted == 0.0:
        return 0.0, False
    return None, True


def classify_hotspot_row(row: Dict[str, Any], thresholds: Dict[str, float]) -> str:
    """Assign one simple, mutually exclusive hotspot category to a forecast row.

    Rules (checked in order):
    1. Insufficient History: fewer than 8 contiguous prior weeks.
    2. Emerging Hotspot: abs_change >= abs_increase AND (pct_growth >= pct_growth
       OR jumped from a zero 4-week baseline).
    3. Persistent High Demand: baseline >= high_demand AND predicted >= high_demand.
    4. Declining: abs_change <= -abs_increase AND pct_growth <= -pct_growth.
    5. Small-volume Increase: baseline < low_volume AND abs_change > 0.
       (Minor positive changes on normal/high-volume wards are labeled Stable.)
    6. Stable: all remaining eligible locations.
    """
    if not bool(row.get("eligible", False)):
        return "Insufficient History"

    low_vol = float(thresholds["low_volume_threshold"])
    high_dem = float(thresholds["high_demand_threshold"])
    abs_inc = float(thresholds["abs_increase_threshold"])
    pct_inc = float(thresholds["pct_growth_threshold"])

    base = float(row["rolling_mean_4"])
    pred = float(row["predicted_complaints"])
    diff = float(row["abs_change"])
    pct = row.get("pct_growth")
    from_zero = bool(row.get("from_zero_baseline", False))

    if diff >= abs_inc and ((pct is not None and not pd.isna(pct) and float(pct) >= pct_inc) or from_zero):
        return "Emerging Hotspot"

    if base >= high_dem and pred >= high_dem:
        return "Persistent High Demand"

    if diff <= -abs_inc and pct is not None and not pd.isna(pct) and float(pct) <= -pct_inc:
        return "Declining"

    if base < low_vol and diff > 0.0:
        return "Small-volume Increase"

    return "Stable"


def build_limitation_flags(row: Dict[str, Any], low_volume_threshold: float) -> str:
    """Build a readable semicolon-separated string of limitation flags for one location."""
    flags: List[str] = []
    if not bool(row.get("eligible", False)):
        flags.append(f"Incomplete history ({int(row['prior_8wk_available'])}/8 prior wks)")
    else:
        if float(row["rolling_mean_4"]) < low_volume_threshold:
            flags.append("Low-volume baseline")
        if bool(row.get("from_zero_baseline", False)):
            flags.append("Zero 4-wk baseline")
    if bool(row.get("is_new_location", False)):
        flags.append("New location (unseen in Train+Val)")
    if bool(row.get("is_new_zone", False)):
        flags.append("New GBA zone (unseen in Train)")
    if int(row.get("total_history_weeks", 0)) < 26:
        flags.append(f"Short history ({int(row['total_history_weeks'])} wks)")
    return "; ".join(flags) if flags else "None"


def predict_next_week_hotspots(
    df: pd.DataFrame,
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    forecast_week: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run next-week all-category complaint forecast simulation using saved artifacts.

    Loads the pre-fitted joblib pipeline from disk (never retrains on request),
    builds strictly prior-only features, clips negative predictions to 0, classifies
    every Zone+Ward location, and returns structured results + summary + metadata.
    """
    pipeline, metadata = load_hotspot_forecast_artifacts(
        model_path=model_path,
        metadata_path=metadata_path,
    )
    feature_cols: List[str] = list(metadata["feature_columns"])
    thresholds: Dict[str, float] = dict(metadata["classification_thresholds"])
    low_vol_thresh = float(thresholds["low_volume_threshold"])

    features_df, status_df, info = prepare_next_week_features(
        df=df,
        metadata=metadata,
        forecast_week=forecast_week,
    )

    if status_df.empty:
        return {
            "predictions_df": pd.DataFrame(),
            "summary": {**info, "category_counts": {}, "raw_negative_clipped": 0, "all_category_only": True},
            "metadata": metadata,
        }

    neg_clipped = 0
    if not features_df.empty:
        X_fc = features_df[feature_cols].copy()
        raw_preds = np.asarray(pipeline.predict(X_fc), dtype=float)
        neg_clipped = int((raw_preds < 0.0).sum())
        clipped_preds = np.clip(raw_preds, 0.0, None)

        pred_df = features_df[["location_id", "rolling_mean_4"]].copy()
        pred_df["predicted_complaints"] = np.round(clipped_preds, 2)
        pred_df["abs_change"] = np.round(pred_df["predicted_complaints"] - pred_df["rolling_mean_4"], 2)

        pct_values: List[Optional[float]] = []
        zero_flags: List[bool] = []
        for _, r in pred_df.iterrows():
            pct_val, is_zero = compute_safe_pct_growth(
                float(r["predicted_complaints"]),
                float(r["rolling_mean_4"]),
            )
            pct_values.append(pct_val)
            zero_flags.append(is_zero)

        pred_df["pct_growth"] = pct_values
        pred_df["from_zero_baseline"] = zero_flags

        out_df = status_df.merge(
            pred_df[["location_id", "predicted_complaints", "abs_change", "pct_growth", "from_zero_baseline"]],
            on="location_id",
            how="left",
        )
    else:
        out_df = status_df.copy()
        out_df["predicted_complaints"] = np.nan
        out_df["abs_change"] = np.nan
        out_df["pct_growth"] = np.nan
        out_df["from_zero_baseline"] = False

    out_df["from_zero_baseline"] = out_df["from_zero_baseline"].fillna(False).astype(bool)

    categories = [classify_hotspot_row(r.to_dict(), thresholds) for _, r in out_df.iterrows()]
    lim_flags = [build_limitation_flags(r.to_dict(), low_vol_thresh) for _, r in out_df.iterrows()]

    out_df["category"] = categories
    out_df["is_low_volume"] = out_df["eligible"] & (out_df["rolling_mean_4"] < low_vol_thresh)
    out_df["is_short_history"] = out_df["total_history_weeks"] < 26
    out_df["limitation_flags"] = lim_flags

    ordered_cols = [
        config.COL_ZONE,
        config.COL_WARD,
        "location_id",
        "forecast_week",
        "eligible",
        "prior_8wk_available",
        "total_history_weeks",
        "rolling_mean_4",
        "rolling_mean_8",
        "lag_1",
        "predicted_complaints",
        "abs_change",
        "pct_growth",
        "from_zero_baseline",
        "category",
        "is_low_volume",
        "is_new_zone",
        "is_new_location",
        "is_short_history",
        "limitation_flags",
    ]
    out_df = out_df[ordered_cols].sort_values(
        by=["eligible", "predicted_complaints", config.COL_ZONE, config.COL_WARD],
        ascending=[False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)

    summary = {
        **info,
        "model_name": metadata["model_name"],
        "all_category_only": True,
        "simulation_disclaimer": (
            "Historical next-week forecast simulation only — not live predictions "
            "or calibrated risk probabilities."
        ),
        "raw_negative_clipped": neg_clipped,
        "total_predicted_complaints": round(float(out_df["predicted_complaints"].sum()), 2),
        "total_prior_4wk_avg": round(float(out_df.loc[out_df["eligible"], "rolling_mean_4"].sum()), 2),
        "category_counts": out_df["category"].value_counts().to_dict(),
    }
    return {
        "predictions_df": out_df,
        "summary": summary,
        "metadata": metadata,
    }
