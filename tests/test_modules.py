"""Unit tests for CivicAudit AI analytical modules and processed data loading."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import config
from src.chronic_loop import detect_chronic_loops, estimate_loop_waste
from src.hotspot_predictor import compute_ward_neglect_scores
from src.lead_lag import (
    analyze_differenced_correlation,
    build_daily_category_counts,
    build_historical_series,
    build_lag_aligned_series,
    build_weekly_category_counts,
    build_weekly_differences,
    calculate_autocorrelation,
    calculate_bh_adjusted_pvalues,
    calculate_lag_correlation,
    check_category_sparsity,
    classify_discovery_relationship,
    compute_all_weekly_lead_lag_pairs,
    compute_lead_lag_correlations,
    compute_weekly_cross_category_matrix,
    discover_weekly_lead_lag_pairs,
    filter_by_location,
    find_best_lag,
    generate_lead_lag_insights,
    get_weekly_matrix_summary,
    validate_historical_relationship,
)
from src.preprocessing import (
    clean_grievances,
    get_processed_file_signature,
    load_processed_grievances,
)
from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results
from src.resource_optimizer import optimize_crew_allocation


def _make_processed_sample_df() -> pd.DataFrame:
    """Build a small deterministic DataFrame matching data/processed/cleaned_data.csv."""
    rows = [
        {
            config.COL_COMPLAINT_ID: "21000001",
            config.COL_CATEGORY: "solid waste (garbage) related",
            config.COL_SUBCATEGORY: "garbage dump",
            config.COL_CREATED_AT: pd.Timestamp("2025-01-01 09:00:00"),
            config.COL_ZONE: "south",
            config.COL_WARD: "koramangala",
            config.COL_MODE: "whatsapp",
            config.COL_STATUS: "closed",
            config.COL_REMARKS: "done",
            config.COL_STAFF_NAME: "Staff A",
            config.COL_STAFF_DESIGNATION: "ae",
            config.COL_RATING: None,
            config.COL_YEAR: 2025,
            config.COL_MONTH: 1,
            config.COL_YEAR_MONTH: pd.Period("2025-01", freq="M"),
            config.COL_WEEK_START: pd.Timestamp("2024-12-30"),
            config.COL_DAY_OF_WEEK: "Wednesday",
            config.COL_HOUR: 9,
        },
        {
            config.COL_COMPLAINT_ID: "21000002",
            config.COL_CATEGORY: "solid waste (garbage) related",
            config.COL_SUBCATEGORY: "garbage dump",
            config.COL_CREATED_AT: pd.Timestamp("2025-01-05 10:00:00"),
            config.COL_ZONE: "south",
            config.COL_WARD: "koramangala",
            config.COL_MODE: "whatsapp",
            config.COL_STATUS: "closed",
            config.COL_REMARKS: "Cleared garbage pile and sanitized street",
            config.COL_STAFF_NAME: "Staff A",
            config.COL_STAFF_DESIGNATION: "ae",
            config.COL_RATING: 5.0,
            config.COL_YEAR: 2025,
            config.COL_MONTH: 1,
            config.COL_YEAR_MONTH: pd.Period("2025-01", freq="M"),
            config.COL_WEEK_START: pd.Timestamp("2024-12-30"),
            config.COL_DAY_OF_WEEK: "Sunday",
            config.COL_HOUR: 10,
        },
        {
            config.COL_COMPLAINT_ID: "21000003",
            config.COL_CATEGORY: "solid waste (garbage) related",
            config.COL_SUBCATEGORY: "garbage dump",
            config.COL_CREATED_AT: pd.Timestamp("2025-01-10 11:00:00"),
            config.COL_ZONE: "south",
            config.COL_WARD: "koramangala",
            config.COL_MODE: "whatsapp",
            config.COL_STATUS: "closed",
            config.COL_REMARKS: "ok",
            config.COL_STAFF_NAME: "Staff B",
            config.COL_STAFF_DESIGNATION: "ae",
            config.COL_RATING: None,
            config.COL_YEAR: 2025,
            config.COL_MONTH: 1,
            config.COL_YEAR_MONTH: pd.Period("2025-01", freq="M"),
            config.COL_WEEK_START: pd.Timestamp("2025-01-06"),
            config.COL_DAY_OF_WEEK: "Friday",
            config.COL_HOUR: 11,
        },
        {
            config.COL_COMPLAINT_ID: "21000004",
            config.COL_CATEGORY: "storm water drain(swd)",
            config.COL_SUBCATEGORY: "drain blockage",
            config.COL_CREATED_AT: pd.Timestamp("2025-01-12 08:00:00"),
            config.COL_ZONE: "east",
            config.COL_WARD: "indiranagar",
            config.COL_MODE: "nammabengaluru app",
            config.COL_STATUS: "closed",
            config.COL_REMARKS: "Desilted storm water drain near main road",
            config.COL_STAFF_NAME: "Staff C",
            config.COL_STAFF_DESIGNATION: "aee",
            config.COL_RATING: 4.0,
            config.COL_YEAR: 2025,
            config.COL_MONTH: 1,
            config.COL_YEAR_MONTH: pd.Period("2025-01", freq="M"),
            config.COL_WEEK_START: pd.Timestamp("2025-01-06"),
            config.COL_DAY_OF_WEEK: "Sunday",
            config.COL_HOUR: 8,
        },
    ]
    df = pd.DataFrame(rows)
    df[config.COL_COMPLAINT_ID] = df[config.COL_COMPLAINT_ID].astype("string")
    return df


class TestCivicAuditModules(unittest.TestCase):
    """Verify baseline analytical contracts for all five core modules and CSV loader."""

    def setUp(self) -> None:
        self.df = _make_processed_sample_df()

    def test_legacy_clean_grievances_standardizes_raw_columns(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "Complaint ID": "C1",
                    "Created At": "2025-01-01 09:00:00",
                    "Closed At": "2025-01-01 09:10:00",
                    "Ward Name": "Koramangala",
                    "Category": "Garbage",
                    "Status": "Closed",
                    "Remarks": "done",
                }
            ]
        )
        cleaned = clean_grievances(raw)
        self.assertIn("ward_name", cleaned.columns)
        self.assertIn("resolution_hours", cleaned.columns)
        self.assertAlmostEqual(cleaned.loc[0, "resolution_hours"], 1 / 6, places=3)

    def test_load_processed_grievances_validates_and_preserves_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "cleaned_data.csv"
            export_df = self.df.copy()
            export_df[config.COL_YEAR_MONTH] = export_df[config.COL_YEAR_MONTH].astype(str)
            export_df.to_csv(csv_path, index=False)

            loaded = load_processed_grievances(csv_path)
            self.assertEqual(tuple(loaded.columns), config.PROCESSED_COLUMNS)
            self.assertTrue(pd.api.types.is_string_dtype(loaded[config.COL_COMPLAINT_ID]))
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded[config.COL_CREATED_AT]))
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded[config.COL_WEEK_START]))
            self.assertEqual(str(loaded[config.COL_YEAR_MONTH].dtype), "period[M]")
            self.assertEqual(int(loaded[config.COL_RATING].isna().sum()), 2)

            sig = get_processed_file_signature(csv_path)
            self.assertEqual(sig[2], csv_path.stat().st_size)

    def test_load_processed_grievances_raises_on_missing_file_or_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "does_not_exist.csv"
            with self.assertRaises(FileNotFoundError):
                load_processed_grievances(missing_path)

            bad_path = Path(tmpdir) / "bad.csv"
            pd.DataFrame([{"Complaint ID": "1", "Category": "x"}]).to_csv(bad_path, index=False)
            with self.assertRaises(ValueError) as ctx:
                load_processed_grievances(bad_path)
            self.assertIn("missing required column", str(ctx.exception).lower())

    def test_chronic_loop_detection_and_waste(self) -> None:
        loops = detect_chronic_loops(self.df, window_days=30, min_repeats=3)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops.loc[0, config.COL_WARD], "koramangala")
        self.assertEqual(loops.loc[0, "repeat_count"], 3)

        waste = estimate_loop_waste(loops, unit_cost_inr=1000.0)
        self.assertEqual(waste["avoidable_tickets"], 2.0)
        self.assertEqual(waste["estimated_waste_inr"], 2000.0)

    def test_resolution_auditor_flags_suspicious_records(self) -> None:
        audited = audit_resolution_remarks(self.df)
        summary = summarize_audit_results(audited)
        self.assertEqual(summary["total_records"], 4.0)
        self.assertEqual(summary["flagged_records"], 2.0)
        self.assertEqual(summary["flag_rate_pct"], 50.0)

    def test_lead_lag_engine_builds_matrix_and_correlations(self) -> None:
        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        records = []
        for idx, day in enumerate(dates):
            lead_count = (idx % 5) + 1
            for _ in range(lead_count):
                records.append({config.COL_CREATED_AT: day, config.COL_CATEGORY: "Road Digging"})
            if idx >= 2:
                lag_count = ((idx - 2) % 5) + 1
                for _ in range(lag_count):
                    records.append({config.COL_CREATED_AT: day, config.COL_CATEGORY: "Waterlogging"})

        synthetic_df = pd.DataFrame(records)
        daily = build_daily_category_counts(synthetic_df)
        corr = compute_lead_lag_correlations(daily, max_lag_days=5, min_corr=0.8)
        self.assertFalse(corr.empty)
        self.assertEqual(corr.loc[0, "lead_category"], "Road Digging")
        self.assertEqual(corr.loc[0, "lag_category"], "Waterlogging")

    def test_hotspot_and_resource_optimizer(self) -> None:
        scores = compute_ward_neglect_scores(self.df, lookback_days=30)
        self.assertEqual(len(scores), 2)
        self.assertEqual(scores.loc[0, config.COL_WARD], "koramangala")

        plan = optimize_crew_allocation(scores, total_crews=10)
        self.assertIn("allocated_crews", plan.columns)
        self.assertGreaterEqual(plan["allocated_crews"].sum(), 1)

    def test_weekly_matrix_preserves_missing_weeks_as_nan_and_absent_category_as_zero(self) -> None:
        rows = [
            # Week 1: both categories present
            {config.COL_WEEK_START: pd.Timestamp("2025-01-06"), config.COL_ZONE: "south", config.COL_WARD: "ward_a", config.COL_CATEGORY: "Drainage"},
            {config.COL_WEEK_START: pd.Timestamp("2025-01-06"), config.COL_ZONE: "south", config.COL_WARD: "ward_a", config.COL_CATEGORY: "Potholes"},
            # Week 2 (2025-01-13) intentionally missing completely -> should be NaN
            # Week 3: only Drainage present -> Potholes should be 0
            {config.COL_WEEK_START: pd.Timestamp("2025-01-20"), config.COL_ZONE: "south", config.COL_WARD: "ward_a", config.COL_CATEGORY: "Drainage"},
            # Same ward name in a different zone -> must be excluded by zone-first filter
            {config.COL_WEEK_START: pd.Timestamp("2025-01-13"), config.COL_ZONE: "east", config.COL_WARD: "ward_a", config.COL_CATEGORY: "Drainage"},
        ]
        df = pd.DataFrame(rows)
        filtered = filter_by_location(df, "south", "ward_a")
        self.assertEqual(len(filtered), 3)

        weekly = build_weekly_category_counts(filtered)
        self.assertEqual(len(weekly), 3)
        self.assertTrue(weekly.loc[pd.Timestamp("2025-01-13")].isna().all())
        self.assertEqual(weekly.loc[pd.Timestamp("2025-01-20"), "Drainage"], 1.0)
        self.assertEqual(weekly.loc[pd.Timestamp("2025-01-20"), "Potholes"], 0.0)

        summary = get_weekly_matrix_summary(weekly)
        self.assertEqual(summary["total_expected_weeks"], 3)
        self.assertEqual(summary["available_weeks"], 2)
        self.assertEqual(summary["missing_weeks"], 1)

    def test_weekly_lead_lag_detects_positive_delay_stronger_than_baseline(self) -> None:
        weeks = pd.date_range("2024-01-01", periods=40, freq="W-MON")
        drainage = [10, 25, 12, 30, 15, 28, 11, 22, 18, 35] * 4
        potholes = []
        for idx in range(len(weeks)):
            if idx >= 2:
                potholes.append(drainage[idx - 2])
            else:
                potholes.append(10)

        weekly = pd.DataFrame({"Drainage": drainage, "Potholes": potholes}, index=weeks)
        weekly.index.name = config.COL_WEEK_START

        lag_df = calculate_lag_correlation(
            weekly, "Drainage", "Potholes", max_lag=5, min_weeks=26, include_lag_zero=True
        )
        p_sparse = check_category_sparsity(weekly, "Drainage")
        s_sparse = check_category_sparsity(weekly, "Potholes")
        best = find_best_lag(
            lag_df,
            weekly=weekly,
            primary_cat="Drainage",
            secondary_cat="Potholes",
            min_corr=0.30,
            min_weeks=26,
            primary_sparsity=p_sparse,
            secondary_sparsity=s_sparse,
        )
        self.assertEqual(best["lag_weeks"], 2)
        self.assertGreater(best["peak_correlation"], 0.99)
        self.assertGreater(best["correlation_improvement"], 0.0)
        self.assertTrue(best["is_candidate"])
        self.assertEqual(best["matched_weeks_used"], 38)

        aligned = build_lag_aligned_series(weekly, "Drainage", "Potholes", lag_weeks=2)
        self.assertEqual(len(aligned), 40)

        matrix = compute_weekly_cross_category_matrix(weekly, lag_weeks=2, top_n=5, min_weeks=26)
        self.assertGreater(matrix.loc["Drainage", "Potholes"], 0.99)

        pairs = compute_all_weekly_lead_lag_pairs(weekly, max_lag=5, min_weeks=26, min_corr=0.30)
        self.assertFalse(pairs.empty)
        self.assertEqual(pairs.loc[0, "Leading Category"], "Drainage")
        self.assertEqual(pairs.loc[0, "Following Category"], "Potholes")
        self.assertEqual(int(pairs.loc[0, "Selected Lag"]), 2)

        insights = generate_lead_lag_insights(
            primary_cat="Drainage",
            secondary_cat="Potholes",
            best_lag=best,
            ranked_pairs=pairs,
            matrix_summary=get_weekly_matrix_summary(weekly),
            primary_sparsity=p_sparse,
            secondary_sparsity=s_sparse,
            zone="east",
            ward="w1",
            min_corr=0.30,
        )
        self.assertGreaterEqual(len(insights), 3)

    def test_zero_lag_stronger_than_every_positive_lag(self) -> None:
        weeks = pd.date_range("2024-01-01", periods=40, freq="W-MON")
        # Both categories move together in the same week, with weaker correlation at lags.
        primary = [10, 22, 14, 28, 12, 30, 16, 26, 11, 24] * 4
        secondary = [val + 3 for val in primary]
        weekly = pd.DataFrame({"A": primary, "B": secondary}, index=weeks)
        weekly.index.name = config.COL_WEEK_START

        lag_df = calculate_lag_correlation(weekly, "A", "B", max_lag=4, min_weeks=26, include_lag_zero=True)
        best = find_best_lag(
            lag_df, weekly=weekly, primary_cat="A", secondary_cat="B", min_corr=0.30, min_weeks=26
        )
        self.assertFalse(best["is_candidate"])
        self.assertTrue(best["is_exploratory"])
        self.assertIsNotNone(best["matched_baseline_corr"])
        self.assertAlmostEqual(best["overall_baseline_corr"], 1.0, places=6)
        if best["lag_weeks"] is not None:
            self.assertLessEqual(best["correlation_improvement"], 0.0)
            self.assertEqual(
                best["relationship_status"],
                "No stronger delayed association detected compared with the same-week relationship.",
            )

    def test_negative_correlation_with_large_magnitude_is_not_selected(self) -> None:
        # Synthetic lag table where Lag 2 has a huge NEGATIVE correlation (-0.95)
        # while all positive lags are either negative or weak.
        lag_df = pd.DataFrame(
            {
                "Lag (Weeks)": [0, 1, 2, 3, 4],
                "Correlation": [0.10, -0.40, -0.95, -0.20, 0.15],
                "Raw Pearson p-value (exploratory)": [0.50, 0.01, 0.0001, 0.20, 0.35],
                "Weeks Used": [40, 39, 38, 37, 36],
                "Strength": ["Negligible", "Moderate", "Strong", "Negligible", "Negligible"],
                "Direction": ["Positive (+)", "Negative (-)", "Negative (-)", "Negative (-)", "Positive (+)"],
            }
        )

        best = find_best_lag(lag_df, min_corr=0.30, min_weeks=26)
        # Must NOT pick Lag 2 (-0.95) using abs(correlation)!
        self.assertEqual(best["lag_weeks"], 4)
        self.assertAlmostEqual(best["peak_correlation"], 0.15, places=6)
        self.assertFalse(best["is_candidate"])
        self.assertEqual(
            best["relationship_status"],
            "No sufficiently strong delayed association detected.",
        )

    def test_constant_series_returns_no_eligible_lag(self) -> None:
        weeks = pd.date_range("2024-01-01", periods=40, freq="W-MON")
        weekly = pd.DataFrame({"A": [5] * 40, "B": list(range(40))}, index=weeks)
        weekly.index.name = config.COL_WEEK_START

        lag_df = calculate_lag_correlation(weekly, "A", "B", max_lag=4, min_weeks=26, include_lag_zero=True)
        self.assertTrue(lag_df.empty)
        best = find_best_lag(
            lag_df, weekly=weekly, primary_cat="A", secondary_cat="B", min_corr=0.30, min_weeks=26
        )
        self.assertIsNone(best["lag_weeks"])
        self.assertFalse(best["is_candidate"])

    def test_fewer_than_26_valid_pairs_is_rejected(self) -> None:
        weeks = pd.date_range("2024-01-01", periods=20, freq="W-MON")
        weekly = pd.DataFrame(
            {"A": [1, 2, 3, 4] * 5, "B": [2, 4, 6, 8] * 5},
            index=weeks,
        )
        weekly.index.name = config.COL_WEEK_START

        lag_df = calculate_lag_correlation(weekly, "A", "B", max_lag=4, min_weeks=26, include_lag_zero=True)
        self.assertTrue(lag_df.empty)
        best = find_best_lag(
            lag_df, weekly=weekly, primary_cat="A", secondary_cat="B", min_corr=0.30, min_weeks=26
        )
        self.assertIsNone(best["lag_weeks"])
        self.assertFalse(best["is_candidate"])

    def test_sparse_category_screening_and_no_preventive_recommendation(self) -> None:
        weeks = pd.date_range("2024-01-01", periods=40, freq="W-MON")
        # Only 4 non-zero weeks out of 40 = 10% (below 20% threshold)
        sparse_vals = [0] * 40
        sparse_vals[5] = 10
        sparse_vals[15] = 12
        sparse_vals[25] = 15
        sparse_vals[35] = 11
        lagged_vals = [0] * 40
        lagged_vals[7] = 10
        lagged_vals[17] = 12
        lagged_vals[27] = 15
        lagged_vals[37] = 11

        weekly = pd.DataFrame({"SparseA": sparse_vals, "SparseB": lagged_vals}, index=weeks)
        weekly.index.name = config.COL_WEEK_START

        p_sparse = check_category_sparsity(weekly, "SparseA", min_nonzero_pct=20.0)
        s_sparse = check_category_sparsity(weekly, "SparseB", min_nonzero_pct=20.0)
        self.assertTrue(p_sparse["is_sparse"])
        self.assertEqual(p_sparse["observed_weeks"], 40)
        self.assertEqual(p_sparse["nonzero_weeks"], 4)
        self.assertAlmostEqual(p_sparse["nonzero_pct"], 10.0, places=2)
        # Ensure legitimate zeros were NOT replaced with NaN
        self.assertEqual(int(weekly["SparseA"].isna().sum()), 0)

        lag_df = calculate_lag_correlation(weekly, "SparseA", "SparseB", max_lag=4, min_weeks=26, include_lag_zero=True)
        best = find_best_lag(
            lag_df,
            weekly=weekly,
            primary_cat="SparseA",
            secondary_cat="SparseB",
            min_corr=0.30,
            min_weeks=26,
            primary_sparsity=p_sparse,
            secondary_sparsity=s_sparse,
        )
        self.assertTrue(best["is_sparse_pair"])
        insights = generate_lead_lag_insights(
            primary_cat="SparseA",
            secondary_cat="SparseB",
            best_lag=best,
            ranked_pairs=pd.DataFrame(),
            matrix_summary=get_weekly_matrix_summary(weekly),
            primary_sparsity=p_sparse,
            secondary_sparsity=s_sparse,
            zone="All Zones",
            ward="All Wards",
            min_corr=0.30,
        )
        titles = [item["title"] for item in insights]
        self.assertIn("Sparse Category Warning", titles)
        self.assertNotIn("Exploratory Preventive Monitoring Signal", titles)

    def test_equal_correlations_prefer_smaller_lag(self) -> None:
        lag_df = pd.DataFrame(
            {
                "Lag (Weeks)": [0, 1, 2, 3, 4],
                "Correlation": [0.10, 0.25, 0.60, 0.60, 0.40],
                "Raw Pearson p-value (exploratory)": [0.5, 0.2, 0.01, 0.01, 0.05],
                "Weeks Used": [40, 39, 38, 37, 36],
                "Strength": ["Negligible", "Negligible", "Moderate", "Moderate", "Moderate"],
                "Direction": ["Positive (+)"] * 5,
            }
        )
        best = find_best_lag(lag_df, min_corr=0.30, min_weeks=26)
        self.assertEqual(best["lag_weeks"], 2)
        self.assertAlmostEqual(best["peak_correlation"], 0.60, places=6)

    def test_matched_baseline_uses_exact_same_target_weeks_with_missing_weeks(self) -> None:
        weeks = pd.date_range("2024-01-01", periods=40, freq="W-MON")
        primary = [10, 25, 12, 30, 15, 28, 11, 22, 18, 35] * 4
        secondary = [primary[idx - 2] if idx >= 2 else 10 for idx in range(40)]
        weekly = pd.DataFrame({"A": primary, "B": secondary}, index=weeks, dtype=float)
        weekly.index.name = config.COL_WEEK_START
        # Insert internal missing calendar weeks as NaN
        weekly.iloc[10] = [float("nan"), float("nan")]
        weekly.iloc[20] = [float("nan"), float("nan")]

        lag_df = calculate_lag_correlation(weekly, "A", "B", max_lag=4, min_weeks=26, include_lag_zero=True)
        best = find_best_lag(
            lag_df, weekly=weekly, primary_cat="A", secondary_cat="B", min_corr=0.30, min_weeks=26
        )
        self.assertEqual(best["baseline_comparison_type"], "Matched Target Weeks")
        # Target weeks missing either t (10, 20), t-2 (12, 22), or edge (0, 1) -> 40 - 6 = 34 matched weeks
        self.assertEqual(best["matched_weeks_used"], 34)
        self.assertEqual(best["overall_baseline_weeks"], 38)
        self.assertIsNotNone(best["matched_baseline_corr"])
        self.assertAlmostEqual(
            best["correlation_improvement"],
            best["matched_peak_corr"] - best["matched_baseline_corr"],
            places=10,
        )

    def test_autocorrelation_preserves_missing_weeks_and_warns_when_strong(self) -> None:
        weeks = pd.date_range("2023-01-02", periods=40, freq="W-MON")
        # Smooth upward series -> strong lag-1 autocorrelation
        values = [float(10 + i * 2) for i in range(40)]
        values[15] = float("nan")
        weekly = pd.DataFrame({"CatA": values, "Const": [7.0] * 40}, index=weeks)

        ac = calculate_autocorrelation(weekly, "CatA", lag=1, min_weeks=26, warning_threshold=0.70)
        self.assertIsNotNone(ac["autocorrelation"])
        self.assertTrue(ac["is_strong"])
        self.assertGreaterEqual(ac["autocorrelation"], 0.99)
        # 40 weeks: shift(1) loses index 0; NaN at 15 drops pairs (15,14) and (16,15) -> 37 pairs
        self.assertEqual(ac["valid_pairs"], 37)

        ac_const = calculate_autocorrelation(weekly, "Const", lag=1, min_weeks=26)
        self.assertIsNone(ac_const["autocorrelation"])
        self.assertFalse(ac_const["is_strong"])
        self.assertEqual(ac_const["status"], "Unavailable")

    def test_weekly_differences_preserves_nans_negatives_and_original(self) -> None:
        weeks = pd.date_range("2025-01-06", periods=5, freq="W-MON")
        weekly = pd.DataFrame(
            {"A": [100.0, 120.0, float("nan"), 110.0, 90.0], "B": [10.0, 20.0, 30.0, 25.0, 40.0]},
            index=weeks,
        )
        original_copy = weekly.copy()
        diffs = build_weekly_differences(weekly, "A", "B")

        pd.testing.assert_frame_equal(weekly, original_copy)
        self.assertTrue(pd.isna(diffs.loc[weeks[0], "primary_diff"]))
        self.assertEqual(diffs.loc[weeks[1], "primary_diff"], 20.0)
        self.assertTrue(pd.isna(diffs.loc[weeks[2], "primary_diff"]))
        # Week 3 follows a missing week, so its diff MUST also be NaN (not 110 - 120)
        self.assertTrue(pd.isna(diffs.loc[weeks[3], "primary_diff"]))
        # Negative change preserved
        self.assertEqual(diffs.loc[weeks[4], "primary_diff"], -20.0)

    def test_differenced_correlation_handles_linear_trend_and_real_jumps(self) -> None:
        weeks = pd.date_range("2023-01-02", periods=50, freq="W-MON")
        # Perfectly linear trends -> constant differences -> diff_corr must be None (not 0.0!)
        linear_weekly = pd.DataFrame(
            {"A": [float(i) for i in range(50)], "B": [float(i * 2) for i in range(50)]},
            index=weeks,
        )
        lin_res = analyze_differenced_correlation(linear_weekly, "A", "B", lag_weeks=2, min_weeks=26)
        self.assertIsNotNone(lin_res["raw_corr"])
        self.assertIsNone(lin_res["diff_corr"])

        # True jump-following-jump series at lag 2 -> stays strong after differencing
        pattern = [10, 30, 15, 35, 12, 28, 18, 40, 11, 26] * 5
        lagged = [pattern[i - 2] if i >= 2 else 10 for i in range(50)]
        jump_weekly = pd.DataFrame({"A": pattern, "B": lagged}, index=weeks, dtype=float)
        jump_res = analyze_differenced_correlation(jump_weekly, "A", "B", lag_weeks=2, min_weeks=26)
        self.assertGreater(jump_res["raw_corr"], 0.99)
        self.assertGreater(jump_res["diff_corr"], 0.99)
        self.assertFalse(jump_res["trend_warning"])
        self.assertEqual(
            jump_res["interpretation"],
            "The association remains present when weekly changes are analysed.",
        )

    def test_historical_validation_consistent_and_reversal_and_insufficient(self) -> None:
        # 1. Historically Consistent (200 weeks: 160 train, 40 val)
        weeks = pd.date_range("2020-01-06", periods=200, freq="W-MON")
        pattern = [10, 28, 14, 34, 12, 30, 16, 26, 11, 32] * 20
        lagged = [pattern[i - 2] if i >= 2 else 10 for i in range(200)]
        weekly_ok = pd.DataFrame({"A": pattern, "B": lagged}, index=weeks, dtype=float)
        val_ok = validate_historical_relationship(
            weekly_ok, "A", "B", max_lag=5, min_corr=0.30, min_weeks=26, train_ratio=0.80
        )
        self.assertEqual(val_ok["train_lag"], 2)
        self.assertEqual(val_ok["outcome_label"], "Historically Consistent")
        self.assertEqual(
            val_ok["primary_status"],
            "The delayed association remains present in a later historical period.",
        )
        self.assertTrue(val_ok["direction_consistent"])
        self.assertEqual(val_ok["val_valid_pairs"], 40)

        # 2. Direction Reversal (positive lag 2 in train, negative lag 2 in val)
        reversed_lagged = []
        for i in range(200):
            src = pattern[i - 2] if i >= 2 else 10
            if i < 160:
                reversed_lagged.append(src)
            else:
                reversed_lagged.append(50 - src)
        weekly_rev = pd.DataFrame({"A": pattern, "B": reversed_lagged}, index=weeks, dtype=float)
        val_rev = validate_historical_relationship(
            weekly_rev, "A", "B", max_lag=5, min_corr=0.30, min_weeks=26, train_ratio=0.80
        )
        self.assertEqual(val_rev["outcome_label"], "Direction Reversal")
        self.assertTrue(val_rev["flags"]["direction_reversal"])
        self.assertFalse(val_rev["direction_consistent"])

        # 3. Insufficient data (only 60 total weeks -> 12 validation weeks < 26)
        short_weekly = weekly_ok.iloc[:60]
        val_short = validate_historical_relationship(
            short_weekly, "A", "B", max_lag=5, min_corr=0.30, min_weeks=26, train_ratio=0.80
        )
        self.assertEqual(val_short["outcome_label"], "Insufficient Data")
        self.assertTrue(val_short["flags"]["insufficient_data"])
        self.assertEqual(
            val_short["primary_status"],
            "Insufficient historical data for validation.",
        )

    def test_bh_adjusted_pvalues_exact_math_and_invalid_handling(self) -> None:
        # Input with invalid None and NaN plus 4 valid p-values
        # Sorted valid: [0.01, 0.04, 0.03, 0.50] -> sorted [0.01(r=1), 0.03(r=2), 0.04(r=3), 0.50(r=4)]
        # Raw BH (m=4): [0.04, 0.06, 0.053333..., 0.50]
        # Reverse cummin: [0.04, 0.053333..., 0.053333..., 0.50]
        raw = [0.04, None, 0.01, float("nan"), 0.50, 0.03]
        adj = calculate_bh_adjusted_pvalues(raw)

        self.assertEqual(len(adj), 6)
        self.assertIsNone(adj[1])
        self.assertIsNone(adj[3])
        self.assertAlmostEqual(adj[2], 0.04, places=8)
        self.assertAlmostEqual(adj[5], (0.04 * 4) / 3, places=8)
        self.assertAlmostEqual(adj[0], (0.04 * 4) / 3, places=8)
        self.assertAlmostEqual(adj[4], 0.50, places=8)

        # Reverse cumulative minimum check on [0.8, 0.9]:
        # raw BH = [1.6, 0.9] -> reverse cummin = [0.9, 0.9]
        adj_mono = calculate_bh_adjusted_pvalues([0.8, 0.9])
        self.assertAlmostEqual(adj_mono[0], 0.9, places=8)
        self.assertAlmostEqual(adj_mono[1], 0.9, places=8)

        # Capping at 1.0 check (rank 1 = 1.6 -> capped to 1.0, rank 2 = 1.0)
        adj_cap = calculate_bh_adjusted_pvalues([0.8, 1.0])
        self.assertEqual(adj_cap[0], 1.0)
        self.assertEqual(adj_cap[1], 1.0)

    def test_staged_discovery_quick_and_full_modes_and_bh_family(self) -> None:
        weeks = pd.date_range("2020-01-06", periods=100, freq="W-MON")
        base_a = [10, 28, 14, 34, 12, 30, 16, 26, 11, 32] * 10
        follow_b = [base_a[i - 2] if i >= 2 else 10 for i in range(100)]
        const_c = [5] * 100
        weekly = pd.DataFrame({"A": base_a, "B": follow_b, "C": const_c}, index=weeks, dtype=float)
        weekly.index.name = config.COL_WEEK_START

        res = discover_weekly_lead_lag_pairs(
            weekly=weekly,
            discovery_mode="full",
            max_lag=4,
            min_weeks=26,
            min_corr=0.30,
        )
        meta = res["metadata"]
        pairs_df = res["pairs_df"]

        # 3 categories -> 6 ordered pairs; pairs involving constant C are unavailable (4 of 6)
        self.assertEqual(meta["categories_considered"], 3)
        self.assertEqual(meta["total_ordered_pairs"], 6)
        self.assertEqual(meta["valid_ordered_pairs"], 2)
        self.assertEqual(meta["unavailable_ordered_pairs"], 4)
        # 2 valid ordered pairs * 4 lags = 8 tests in BH family
        self.assertEqual(meta["valid_pvalue_tests"], 8)
        self.assertFalse(pairs_df.empty)
        self.assertIn("BH-adjusted p-value", pairs_df.columns)
        self.assertIn("Validation Scope", pairs_df.columns)
        top_row = pairs_df.iloc[0]
        self.assertEqual(top_row["Leading Category"], "A")
        self.assertEqual(top_row["Following Category"], "B")
        self.assertEqual(top_row["Validation Scope"], "Retrospective Diagnostic")

    def test_preventive_recommendation_suppressed_on_unvalidated_or_mismatched_lag(self) -> None:
        best_lag = {
            "lag_weeks": 5,
            "peak_correlation": 0.55,
            "matched_baseline_corr": 0.25,
            "overall_baseline_corr": 0.24,
            "correlation_improvement": 0.30,
            "matched_weeks_used": 100,
            "weeks_used": 100,
            "strength": "Moderate",
            "is_candidate": True,
            "is_sparse_pair": False,
            "relationship_status": "Candidate early-warning pattern (exploratory — not proof of causation).",
        }
        not_sparse = {"is_sparse": False, "observed_weeks": 100, "nonzero_weeks": 100, "nonzero_pct": 100.0}
        summary = {"available_weeks": 100, "total_expected_weeks": 100, "missing_weeks": 0}

        # Case 1: Validation unavailable -> MUST withhold preventive recommendation
        insights_no_val = generate_lead_lag_insights(
            primary_cat="A", secondary_cat="B", best_lag=best_lag, ranked_pairs=pd.DataFrame(),
            matrix_summary=summary, primary_sparsity=not_sparse, secondary_sparsity=not_sparse,
            zone="All Zones", ward="All Wards", min_corr=0.30, validation_result=None,
        )
        titles_no_val = [f["title"] for f in insights_no_val]
        self.assertIn("Preventive Recommendation Withheld (Exploratory Only)", titles_no_val)
        self.assertNotIn("Historically Consistent Preventive Monitoring Signal (Non-Causal)", titles_no_val)

        # Case 2: Full-history lag (5w) != validated training lag (3w) -> MUST withhold
        mismatched_val = {
            "outcome_label": "Historically Consistent",
            "primary_status": "The delayed association remains present in a later historical period.",
            "train_lag": 3,
            "train_delayed_corr": 0.50,
            "val_delayed_corr": 0.45,
            "flags": {"below_threshold": False, "substantial_drop": False, "no_delayed_improvement": False, "direction_reversal": False, "insufficient_data": False, "sparse_data": False},
        }
        insights_mismatch = generate_lead_lag_insights(
            primary_cat="A", secondary_cat="B", best_lag=best_lag, ranked_pairs=pd.DataFrame(),
            matrix_summary=summary, primary_sparsity=not_sparse, secondary_sparsity=not_sparse,
            zone="All Zones", ward="All Wards", min_corr=0.30, validation_result=mismatched_val,
        )
        titles_mismatch = [f["title"] for f in insights_mismatch]
        self.assertIn("Preventive Recommendation Withheld (Exploratory Only)", titles_mismatch)

        # Case 3: Matching lag + Historically Consistent -> recommendation allowed
        matching_val = dict(mismatched_val)
        matching_val["train_lag"] = 5
        status_label, _ = classify_discovery_relationship(
            best_lag=best_lag, diff_result=None, validation_result=matching_val, is_sparse_pair=False, min_corr=0.30
        )
        self.assertEqual(status_label, "Historically Consistent Candidate")
        insights_ok = generate_lead_lag_insights(
            primary_cat="A", secondary_cat="B", best_lag=best_lag, ranked_pairs=pd.DataFrame(),
            matrix_summary=summary, primary_sparsity=not_sparse, secondary_sparsity=not_sparse,
            zone="All Zones", ward="All Wards", min_corr=0.30, validation_result=matching_val,
        )
        titles_ok = [f["title"] for f in insights_ok]
        self.assertIn("Historically Consistent Preventive Monitoring Signal (Non-Causal)", titles_ok)


if __name__ == "__main__":
    unittest.main()
