"""Unit tests for CivicAudit AI analytical modules and processed data loading."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import config
from src.chronic_loop import (
    RANKING_COLUMNS,
    TREND_COLUMNS,
    analyze_chronic_loops,
    detect_chronic_loops,
    estimate_loop_waste,
    simulate_chronic_exposure,
)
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
from src.resolution_auditor import (
    analyze_resolution_quality,
    audit_resolution_remarks,
    compute_flag_breakdown,
    compute_monthly_trends,
    compute_rating_distribution,
    compute_ward_priority_ranking,
    filter_resolution_data,
    summarize_audit_results,
)
from src.resource_optimizer import (
    RESULT_COLUMNS,
    allocate_crews_largest_remainder,
    optimize_crew_allocation,
    optimize_resource_plan,
)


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

    def _make_optimizer_row(
        self,
        zone: str,
        ward: str,
        category: str,
        status: str,
        date_str: str,
    ) -> dict:
        ts = pd.Timestamp(date_str)
        return {
            config.COL_COMPLAINT_ID: f"{zone}-{ward}-{date_str}-{status}-{category}",
            config.COL_ZONE: zone,
            config.COL_WARD: ward,
            config.COL_CATEGORY: category,
            config.COL_STATUS: status,
            config.COL_CREATED_AT: ts,
        }

    def test_optimizer_reference_date_filters_and_no_mutation(self) -> None:
        df = pd.DataFrame(
            [
                # Global latest date is Dec 6 (incomplete day) -> ref must default to Dec 5
                self._make_optimizer_row("east", "ward_a", "roads", "registered", "2026-12-06 08:00:00"),
                self._make_optimizer_row("east", "ward_a", "roads", "registered", "2026-12-05 10:00:00"),
                self._make_optimizer_row("east", "ward_a", "roads", "closed", "2026-11-29 09:00:00"),
                self._make_optimizer_row("east", "ward_a", "roads", "closed", "2026-11-28 09:00:00"),
                # Different zone whose own max date is much older
                self._make_optimizer_row("west", "ward_b", "waste", "registered", "2026-09-01 09:00:00"),
                # Excluded non-field location
                self._make_optimizer_row("bbmp ho", "non ward", "roads", "registered", "2026-12-05 09:00:00"),
            ]
        )
        original = df.copy(deep=True)

        # Filter to west only: global reference date MUST still be 2026-12-05 (not 2026-09-01)
        res_west = optimize_resource_plan(df, total_crews=5, zone="west")
        pd.testing.assert_frame_equal(df, original)
        self.assertEqual(res_west["summary"]["reference_date"], "2026-12-05")
        self.assertEqual(res_west["summary"]["review_required_locations"], 1)
        self.assertEqual(res_west["summary"]["allocated_crews"], 0)
        self.assertEqual(res_west["summary"]["unallocated_crews"], 5)

        # Full run checks inclusive 7-day window (Nov 29..Dec 5) and bbmp ho exclusion
        res_all = optimize_resource_plan(df, total_crews=1)
        plan = res_all["plan_df"]
        self.assertEqual(list(plan.columns), RESULT_COLUMNS)
        self.assertFalse(((plan["Zone"] == "bbmp ho") & (plan["Ward"] == "non ward")).any())

        east_row = plan[(plan["Zone"] == "east") & (plan["Ward"] == "ward_a")].iloc[0]
        # Dec 6 excluded from backlog and inflow; Nov 28 excluded from 7d inflow; Nov 29 closed INCLUDED in 7d inflow
        self.assertEqual(int(east_row["Pending Complaints"]), 1)
        self.assertEqual(int(east_row["Seven-Day Inflow"]), 2)
        self.assertEqual(east_row["Last Complaint Date"], "2026-12-05")

        # Small test dataset with custom dates works automatically
        small_df = pd.DataFrame(
            [
                self._make_optimizer_row("south", "kora", "roads", "registered", "2025-01-10"),
                self._make_optimizer_row("south", "kora", "roads", "reopen", "2025-01-15"),
            ]
        )
        res_small = optimize_resource_plan(small_df, total_crews=1)
        self.assertEqual(res_small["summary"]["reference_date"], "2025-01-15")
        self.assertEqual(int(res_small["plan_df"].iloc[0]["Pending Complaints"]), 2)

        # Explicit reference_date overrides default and excludes records after it
        res_override = optimize_resource_plan(small_df, total_crews=1, reference_date="2025-01-12")
        self.assertEqual(res_override["summary"]["reference_date"], "2025-01-12")
        self.assertEqual(int(res_override["plan_df"].iloc[0]["Pending Complaints"]), 1)

    def test_optimizer_statuses_duplicates_activity_and_category_filter(self) -> None:
        df = pd.DataFrame(
            [
                # Same ward name in TWO zones — must remain separate rows
                self._make_optimizer_row("zone_a", "dup_ward", "roads", "registered", "2026-12-05"),
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "in progress", "2026-12-05"),
                # Long term solution (excluded by default)
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "long term solution", "2026-12-01"),
                # Non-backlog statuses
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "closed", "2026-12-04"),
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "non relevant", "2026-12-04"),
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "rejected", "2026-12-04"),
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "resolved", "2026-12-04"),
                self._make_optimizer_row("zone_b", "dup_ward", "roads", "unknown", "2026-12-04"),
                # 30-day activity comes from OTHER category ("waste") -> must stay Eligible when filtering to "roads"
                self._make_optimizer_row("zone_c", "active_other_cat", "roads", "reopen", "2026-08-01"),
                self._make_optimizer_row("zone_c", "active_other_cat", "waste", "closed", "2026-12-03"),
                # Truly stale ward (no complaints in last 30 days in ANY category) -> Review Required
                self._make_optimizer_row("zone_d", "stale_ward", "roads", "registered", "2026-10-01"),
                # Zero backlog ward with recent activity -> always ineligible
                self._make_optimizer_row("zone_e", "zero_backlog", "roads", "closed", "2026-12-05"),
            ]
        )

        res_default = optimize_resource_plan(
            df,
            total_crews=2,
            reference_date="2026-12-05",
            category="roads",
            include_long_term=False,
            include_review_required=False,
        )
        plan = res_default["plan_df"].set_index(["Zone", "Ward"])
        self.assertEqual(len(plan), 5)
        self.assertEqual(int(plan.loc[("zone_a", "dup_ward"), "Pending Complaints"]), 1)
        self.assertEqual(int(plan.loc[("zone_b", "dup_ward"), "Pending Complaints"]), 1)
        self.assertEqual(plan.loc[("zone_c", "active_other_cat"), "Eligibility Status"], "Eligible")
        self.assertEqual(plan.loc[("zone_d", "stale_ward"), "Eligibility Status"], "Review Required")
        self.assertEqual(int(plan.loc[("zone_d", "stale_ward"), "Allocated Crews"]), 0)
        self.assertEqual(plan.loc[("zone_e", "zero_backlog"), "Eligibility Status"], "Zero Backlog")
        self.assertEqual(int(plan.loc[("zone_e", "zero_backlog"), "Allocated Crews"]), 0)
        self.assertEqual(res_default["summary"]["total_pending"], 4)
        self.assertEqual(res_default["summary"]["eligible_locations"], 3)
        self.assertEqual(res_default["summary"]["review_required_locations"], 1)

        # include_long_term=True adds long term solution to zone_b
        res_lts = optimize_resource_plan(
            df,
            total_crews=2,
            reference_date="2026-12-05",
            category="roads",
            include_long_term=True,
            include_review_required=True,
        )
        plan_lts = res_lts["plan_df"].set_index(["Zone", "Ward"])
        self.assertEqual(int(plan_lts.loc[("zone_b", "dup_ward"), "Pending Complaints"]), 2)
        self.assertEqual(res_lts["summary"]["total_pending"], 5)
        self.assertEqual(int(plan_lts.loc[("zone_e", "zero_backlog"), "Allocated Crews"]), 0)
        self.assertEqual(res_lts["summary"]["allocation_pool_locations"], 4)

    def test_optimizer_priority_score_cap_and_zero_denominator_safety(self) -> None:
        df = pd.DataFrame(
            [
                # Old ticket: 200 days pending (capped to 90 for score, preserved as 200 in Median Age)
                # No 7-day inflow anywhere -> tests zero denominator handling for inflow
                self._make_optimizer_row("z1", "w1", "roads", "registered", "2026-05-19"),
                self._make_optimizer_row("z1", "w1", "roads", "registered", "2026-05-19"),
                # Recent activity on day -20 so Eligible (within 30 days, outside 7-day inflow)
                self._make_optimizer_row("z1", "w1", "roads", "closed", "2026-11-15"),
                # Second ward: 1 pending ticket, 45 days old, also 0 inflow
                self._make_optimizer_row("z2", "w2", "roads", "registered", "2026-10-21"),
                self._make_optimizer_row("z2", "w2", "roads", "closed", "2026-11-15"),
            ]
        )
        res = optimize_resource_plan(df, total_crews=2, reference_date="2026-12-05")
        plan = res["plan_df"].set_index(["Zone", "Ward"])

        # z1/w1: B=100, A=min(200,90)/90*100=100, I=0 -> 0.50*100 + 0.30*100 + 0 = 80.0
        self.assertEqual(float(plan.loc[("z1", "w1"), "Median Age"]), 200.0)
        self.assertEqual(int(plan.loc[("z1", "w1"), "Pending Over 90 Days"]), 2)
        self.assertEqual(float(plan.loc[("z1", "w1"), "Priority Score"]), 80.0)
        # z2/w2: B=50, A=45/90*100=50, I=0 -> 0.50*50 + 0.30*50 + 0 = 40.0
        self.assertEqual(float(plan.loc[("z2", "w2"), "Median Age"]), 45.0)
        self.assertEqual(int(plan.loc[("z2", "w2"), "Pending Over 90 Days"]), 0)
        self.assertEqual(float(plan.loc[("z2", "w2"), "Priority Score"]), 40.0)

    def test_lrm_allocation_tie_break_capacity_cap_and_unallocated(self) -> None:
        # 1. Exact tie broken by higher Priority, higher Backlog, then alphabetical Zone and Ward
        tie_df = pd.DataFrame(
            [
                {"Zone": "beta", "Ward": "a_ward", "Pending Complaints": 10, "Priority Score": 50.0},
                {"Zone": "alpha", "Ward": "b_ward", "Pending Complaints": 10, "Priority Score": 50.0},
                {"Zone": "alpha", "Ward": "a_ward", "Pending Complaints": 10, "Priority Score": 50.0},
                {"Zone": "gamma", "Ward": "a_ward", "Pending Complaints": 5, "Priority Score": 50.0},
            ]
        )
        eligible = pd.Series([True, True, True, True], index=tie_df.index)
        alloc, unalloc = allocate_crews_largest_remainder(tie_df, total_crews=2, eligible_mask=eligible)
        self.assertEqual(alloc.tolist(), [0, 1, 1, 0])
        self.assertEqual(unalloc, 0)

        # 2. Capacity cap & redistribution: high-score ward capped at Pending=2, excess goes to other eligible ward
        cap_df = pd.DataFrame(
            [
                {"Zone": "z1", "Ward": "w1", "Pending Complaints": 2, "Priority Score": 90.0},
                {"Zone": "z2", "Ward": "w2", "Pending Complaints": 10, "Priority Score": 10.0},
                {"Zone": "z3", "Ward": "ineligible", "Pending Complaints": 10, "Priority Score": 100.0},
            ]
        )
        cap_elig = pd.Series([True, True, False], index=cap_df.index)
        alloc2, unalloc2 = allocate_crews_largest_remainder(cap_df, total_crews=10, eligible_mask=cap_elig)
        self.assertEqual(alloc2.tolist(), [2, 8, 0])
        self.assertEqual(unalloc2, 0)

        # 3. Insufficient demand reports unallocated crews
        alloc3, unalloc3 = allocate_crews_largest_remainder(cap_df, total_crews=15, eligible_mask=cap_elig)
        self.assertEqual(alloc3.tolist(), [2, 10, 0])
        self.assertEqual(unalloc3, 3)

        # 4. Invalid crew counts rejected
        with self.assertRaises(ValueError):
            allocate_crews_largest_remainder(cap_df, total_crews=-1, eligible_mask=cap_elig)
        with self.assertRaises(ValueError):
            allocate_crews_largest_remainder(cap_df, total_crews=True, eligible_mask=cap_elig)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            allocate_crews_largest_remainder(cap_df, total_crews=2.5, eligible_mask=cap_elig)  # type: ignore[arg-type]

    def _make_chronic_row(
        self,
        zone: str,
        ward: str,
        category: str,
        subcategory: str,
        date_str: str,
    ) -> dict:
        return {
            config.COL_COMPLAINT_ID: f"{zone}-{ward}-{category}-{subcategory}-{date_str}",
            config.COL_ZONE: zone,
            config.COL_WARD: ward,
            config.COL_CATEGORY: category,
            config.COL_SUBCATEGORY: subcategory,
            config.COL_CREATED_AT: pd.Timestamp(date_str),
        }

    def test_chronic_grouping_duplicate_wards_exclusions_and_no_mutation(self) -> None:
        rows = [
            # Incomplete start boundary month (2025-01 starts on day 15) -> excluded
            self._make_chronic_row("east", "dup_ward", "roads", "potholes", "2025-01-15"),
            # Complete months: 2025-02, 2025-03, 2025-04
            # Group 1: east / dup_ward / roads / potholes
            # Feb: 2 distinct days (recurring); Mar: 1 day (active, not recurring); Apr: 0 days
            self._make_chronic_row("east", "dup_ward", "roads", "potholes", "2025-02-01"),
            self._make_chronic_row("east", "dup_ward", "roads", "potholes", "2025-02-05"),
            self._make_chronic_row("east", "dup_ward", "roads", "potholes", "2025-03-01"),
            # Group 2: west / dup_ward / roads / potholes (same ward name, different zone!)
            self._make_chronic_row("west", "dup_ward", "roads", "potholes", "2025-02-10"),
            self._make_chronic_row("west", "dup_ward", "roads", "potholes", "2025-04-10"),
            # Excluded locations
            self._make_chronic_row("bbmp ho", "non ward", "roads", "potholes", "2025-02-10"),
            self._make_chronic_row("unknown", "some_ward", "roads", "potholes", "2025-02-10"),
            # Incomplete end boundary month (2025-05 ends on day 10) -> excluded
            self._make_chronic_row("east", "dup_ward", "roads", "potholes", "2025-05-10"),
            # Anchor day 2025-04-30 so April is complete
            self._make_chronic_row("south", "anchor_ward", "waste", "dump", "2025-04-30"),
        ]
        df = pd.DataFrame(rows)
        original = df.copy(deep=True)

        res = analyze_chronic_loops(df, unit_cost_inr=1000.0)
        pd.testing.assert_frame_equal(df, original)

        ranking = res["ranking_df"]
        trend = res["monthly_trend_df"]
        summary = res["summary"]

        self.assertEqual(list(ranking.columns), RANKING_COLUMNS)
        self.assertEqual(list(trend.columns), TREND_COLUMNS)
        self.assertEqual(summary["excluded_boundary_months"], ["2025-01", "2025-05"])
        self.assertEqual(summary["selected_complete_months"], 3)
        self.assertEqual(summary["selected_start_month"], "2025-02")
        self.assertEqual(summary["selected_end_month"], "2025-04")
        self.assertEqual(summary["excluded_location_rows"], 2)

        # Both zones kept separate, and shared ward name flagged as possible restructuring
        east_row = ranking[
            (ranking[config.COL_ZONE] == "east") & (ranking[config.COL_WARD] == "dup_ward")
        ].iloc[0]
        west_row = ranking[
            (ranking[config.COL_ZONE] == "west") & (ranking[config.COL_WARD] == "dup_ward")
        ].iloc[0]
        self.assertEqual(int(east_row["total_complaints"]), 3)
        self.assertEqual(int(east_row["unique_days"]), 3)
        self.assertEqual(int(east_row["active_months"]), 2)
        self.assertEqual(int(east_row["recurring_months"]), 1)
        # 100 * 1 / 3 = 33.33 (includes zero-report April in denominator)
        self.assertAlmostEqual(float(east_row["monthly_chronicity_index"]), 33.33, places=2)
        self.assertTrue(bool(east_row["possible_restructuring"]))
        self.assertTrue(bool(west_row["possible_restructuring"]))
        # south only active in April (1 of 3 months) -> limited_history=True
        south_row = ranking[ranking[config.COL_ZONE] == "south"].iloc[0]
        self.assertTrue(bool(south_row["limited_history"]))
        self.assertTrue(pd.isna(south_row["mean_gap_days"]))
        self.assertTrue(pd.isna(south_row["median_gap_days"]))

    def test_chronic_same_day_bursts_gaps_and_ranking(self) -> None:
        # Full 2 complete months: 2025-06 (starts day 1) and 2025-07 (ends day 31)
        rows = []
        # Group A: 6 tickets on same day (burst!), plus 2 more distinct days in June -> 3 unique days, 1 burst day
        for idx in range(6):
            rows.append(
                self._make_chronic_row("east", "ward_a", "roads", "potholes", f"2025-06-01 0{idx}:00:00")
            )
        rows.append(self._make_chronic_row("east", "ward_a", "roads", "potholes", "2025-06-05"))
        rows.append(self._make_chronic_row("east", "ward_a", "roads", "potholes", "2025-06-15"))
        # Group B: 2 distinct days in June AND 2 distinct days in July -> 2 recurring months (should rank #1!)
        rows.extend(
            [
                self._make_chronic_row("east", "ward_b", "roads", "potholes", "2025-06-01"),
                self._make_chronic_row("east", "ward_b", "roads", "potholes", "2025-06-11"),
                self._make_chronic_row("east", "ward_b", "roads", "potholes", "2025-07-01"),
                self._make_chronic_row("east", "ward_b", "roads", "potholes", "2025-07-31"),
            ]
        )
        # Group C: 5 tickets all on ONE single day -> 0 recurring months, 1 burst day, NaN gaps
        for idx in range(5):
            rows.append(
                self._make_chronic_row("east", "ward_c", "waste", "dump", f"2025-06-10 1{idx}:00:00")
            )
        df = pd.DataFrame(rows)

        res = analyze_chronic_loops(df, burst_threshold=5, unit_cost_inr=500.0)
        ranking = res["ranking_df"]

        # Ranking order: B (2 rec months) > A (1 rec month, 3 unique days) > C (0 rec months, 1 unique day)
        self.assertEqual(ranking[config.COL_WARD].tolist(), ["ward_b", "ward_a", "ward_c"])
        self.assertEqual(ranking["rank"].tolist(), [1, 2, 3])

        row_a = ranking[ranking[config.COL_WARD] == "ward_a"].iloc[0]
        self.assertEqual(int(row_a["total_complaints"]), 8)
        self.assertEqual(int(row_a["unique_days"]), 3)
        self.assertEqual(int(row_a["burst_days"]), 1)
        # Distinct day gaps for ward_a: (Jun 5 - Jun 1)=4, (Jun 15 - Jun 5)=10 -> mean=7.0, median=7.0
        self.assertAlmostEqual(float(row_a["mean_gap_days"]), 7.0, places=2)
        self.assertAlmostEqual(float(row_a["median_gap_days"]), 7.0, places=2)

        row_b = ranking[ranking[config.COL_WARD] == "ward_b"].iloc[0]
        # Distinct day gaps for ward_b: 10, 20, 30 -> mean=20.0, median=20.0
        self.assertAlmostEqual(float(row_b["mean_gap_days"]), 20.0, places=2)
        self.assertAlmostEqual(float(row_b["median_gap_days"]), 20.0, places=2)
        self.assertAlmostEqual(float(row_b["monthly_chronicity_index"]), 100.0, places=2)
        self.assertFalse(bool(row_b["limited_history"]))

        row_c = ranking[ranking[config.COL_WARD] == "ward_c"].iloc[0]
        self.assertEqual(int(row_c["recurring_months"]), 0)
        self.assertEqual(int(row_c["burst_days"]), 1)
        self.assertTrue(pd.isna(row_c["mean_gap_days"]))
        self.assertTrue(pd.isna(row_c["median_gap_days"]))

        # Exposure simulator: default unique_days basis vs total_complaints basis
        # unique_days repeats: B=(4-1)=3, A=(3-1)=2, C=(1-1)=0 -> total=5 -> 2500.0
        self.assertEqual(res["summary"]["total_exposure_units"], 5)
        self.assertAlmostEqual(res["summary"]["estimated_exposure_inr"], 2500.0, places=2)

        exp_total = simulate_chronic_exposure(ranking, unit_cost_inr=500.0, basis="total_complaints")
        # total_complaints repeats: B=3, A=7, C=4 -> total=14 -> 7000.0
        self.assertEqual(exp_total["total_exposure_units"], 14)
        self.assertAlmostEqual(exp_total["estimated_exposure_inr"], 7000.0, places=2)
        self.assertIn("not verified financial waste", exp_total["disclaimer"].lower())

        # Zero unit cost allowed; negative / invalid rejected
        exp_zero = simulate_chronic_exposure(ranking, unit_cost_inr=0.0)
        self.assertEqual(exp_zero["estimated_exposure_inr"], 0.0)
        with self.assertRaises(ValueError):
            simulate_chronic_exposure(ranking, unit_cost_inr=-10.0)
        with self.assertRaises(ValueError):
            simulate_chronic_exposure(ranking, unit_cost_inr=100.0, basis="bad_basis")

    def test_chronic_default_12_months_filters_and_empty_inputs(self) -> None:
        # 14 complete months: 2024-01 through 2025-02
        rows = []
        for month_start in pd.date_range("2024-01-01", periods=14, freq="MS"):
            month_end = month_start + pd.offsets.MonthEnd(0)
            rows.append(self._make_chronic_row("east", "w1", "roads", "potholes", str(month_start.date())))
            rows.append(self._make_chronic_row("east", "w1", "roads", "potholes", str(month_end.date())))
        # Add one complaint in another category only in 2025-01
        rows.append(self._make_chronic_row("west", "w2", "waste", "dump", "2025-01-10"))
        df = pd.DataFrame(rows)

        # Default selects latest 12 complete months: 2024-03 through 2025-02
        res_default = analyze_chronic_loops(df)
        self.assertEqual(res_default["summary"]["available_complete_months"], 14)
        self.assertEqual(res_default["summary"]["selected_complete_months"], 12)
        self.assertEqual(res_default["summary"]["selected_start_month"], "2024-03")
        self.assertEqual(res_default["summary"]["selected_end_month"], "2025-02")
        self.assertEqual(len(res_default["monthly_trend_df"]), 12)

        # Filter to waste/dump: denominator MUST stay 12 complete months (zero-report months included)
        res_filtered = analyze_chronic_loops(df, zone="west", category="waste", subcategory="dump")
        self.assertEqual(res_filtered["summary"]["selected_complete_months"], 12)
        self.assertEqual(res_filtered["summary"]["total_groups"], 1)
        self.assertEqual(res_filtered["summary"]["total_complaints"], 1)
        self.assertEqual(len(res_filtered["monthly_trend_df"]), 12)
        self.assertEqual(int(res_filtered["monthly_trend_df"]["total_complaints"].sum()), 1)

        # Non-matching filter returns empty ranking + zero-filled 12-month trend
        res_none = analyze_chronic_loops(df, category="nonexistent")
        self.assertTrue(res_none["ranking_df"].empty)
        self.assertEqual(len(res_none["monthly_trend_df"]), 12)
        self.assertEqual(int(res_none["monthly_trend_df"]["total_complaints"].sum()), 0)

        # Empty DataFrame
        empty_df = pd.DataFrame(columns=list(df.columns))
        res_empty = analyze_chronic_loops(empty_df)
        self.assertTrue(res_empty["ranking_df"].empty)
        self.assertTrue(res_empty["monthly_trend_df"].empty)
        self.assertEqual(res_empty["summary"]["total_complaints"], 0)

        # Partial-only dataset (Jan 10..Jan 20) -> 0 complete months
        partial_df = pd.DataFrame(
            [
                self._make_chronic_row("east", "w1", "roads", "potholes", "2025-01-10"),
                self._make_chronic_row("east", "w1", "roads", "potholes", "2025-01-20"),
            ]
        )
        res_partial = analyze_chronic_loops(partial_df)
        self.assertTrue(res_partial["ranking_df"].empty)
        self.assertEqual(res_partial["summary"]["available_complete_months"], 0)
        self.assertEqual(res_partial["summary"]["excluded_boundary_months"], ["2025-01"])

    def _make_ra_row(
        self,
        cid: str,
        zone: str,
        ward: str,
        category: str,
        status: str,
        remarks,
        rating=None,
        date_str: str = "2025-01-15 10:00:00",
    ) -> dict:
        ts = pd.Timestamp(date_str)
        return {
            config.COL_COMPLAINT_ID: cid,
            config.COL_CATEGORY: category,
            config.COL_SUBCATEGORY: "general",
            config.COL_CREATED_AT: ts,
            config.COL_ZONE: zone,
            config.COL_WARD: ward,
            config.COL_MODE: "nammabengaluru app",
            config.COL_STATUS: status,
            config.COL_REMARKS: remarks,
            config.COL_STAFF_NAME: "Staff X",
            config.COL_STAFF_DESIGNATION: "ae",
            config.COL_RATING: rating,
            config.COL_YEAR: ts.year,
            config.COL_MONTH: ts.month,
            config.COL_YEAR_MONTH: ts.to_period("M"),
            config.COL_WEEK_START: ts - pd.Timedelta(days=ts.weekday()),
            config.COL_DAY_OF_WEEK: ts.day_name(),
            config.COL_HOUR: ts.hour,
        }

    def test_resolution_auditor_flags_negations_forest_and_kannada(self) -> None:
        rows = [
            # 0: missing remark -> DQI 0
            self._make_ra_row("R0", "east", "w1", "solid waste", "closed", None, None),
            # 1: punctuation-only -> DQI 0
            self._make_ra_row("R1", "east", "w1", "solid waste", "closed", "...", None),
            # 2: normalized typo generic -> DQI 25
            self._make_ra_row("R2", "east", "w1", "solid waste", "closed", "Atteded!", 5.0),
            # 3: word-boundary safety ("drainage" != "na", "broken" != "ok") -> clean detailed -> DQI 100
            self._make_ra_row(
                "R3",
                "east",
                "w1",
                "solid waste",
                "closed",
                "Drainage broken cover replaced completely today",
                4.0,
            ),
            # 4: mixed signal (cleared + pending) -> flag_pending_work=True & has_mixed_signal=True
            self._make_ra_row(
                "R4",
                "east",
                "w1",
                "solid waste",
                "closed",
                "Garbage cleared sir but remaining debris pending sir",
                1.0,
            ),
            # 5: negation of pending -> NOT flagged for pending work
            self._make_ra_row(
                "R5",
                "east",
                "w1",
                "e khata",
                "closed",
                "Your application is not pending in office login as on today",
                5.0,
            ),
            # 6: forest dept inside forest category -> NOT transfer/dept mismatch
            self._make_ra_row(
                "R6",
                "east",
                "w1",
                "forest",
                "closed",
                "Forest department team trimmed the fallen branch safely",
                5.0,
            ),
            # 7: forest dept outside forest category -> IS transfer/dept mismatch
            self._make_ra_row(
                "R7",
                "east",
                "w1",
                "solid waste",
                "closed",
                "This work belongs to forest department office officials",
                None,
            ),
            # 8: policy constraint "cannot" -> NOT explicit unresolved
            self._make_ra_row(
                "R8",
                "east",
                "w1",
                "veterinary",
                "closed",
                "Dogs cannot be relocated as per Supreme Court ABC rules",
                3.0,
            ),
            # 9: explicit unresolved + negation "no action required" comparison
            self._make_ra_row(
                "R9",
                "east",
                "w1",
                "road maintenance",
                "closed",
                "Not resolved still waterlogging exists near cross road",
                2.0,
            ),
            # 10: "no action required" -> NOT explicit unresolved
            self._make_ra_row(
                "R10",
                "east",
                "w1",
                "road maintenance",
                "closed",
                "Site inspected twice and no action required at location",
                5.0,
            ),
            # 11: "not transferred" -> NOT transfer flag
            self._make_ra_row(
                "R11",
                "east",
                "w1",
                "solid waste",
                "closed",
                "Issue is not transferred and waste was lifted by ward crew",
                5.0,
            ),
            # 12: short Kannada-only remark -> NO <8 penalty -> DQI 60
            self._make_ra_row("R12", "east", "w1", "revenue", "closed", "ಕ್ಲೋಸ್", None),
            # 13: long Kannada-only remark -> DQI 100
            self._make_ra_row(
                "R13",
                "east",
                "w1",
                "revenue",
                "closed",
                "ದಾಖಲೆಗಳನ್ನು ಪರಿಶೀಲಿಸಿ ನಿಯಮಾನುಸಾರ ಕ್ರಮ ಕೈಗೊಳ್ಳಲಾಗಿದೆ",
                5.0,
            ),
            # 14: non-closed ticket with missing remark & transfer text -> NOT closed-audit flagged
            self._make_ra_row("R14", "east", "w1", "solid waste", "registered", "Transferred Task", 1.0),
            # 15: legacy resolved status
            self._make_ra_row("R15", "east", "w1", "solid waste", "resolved", "done", 5.0),
            # 16: reopened status
            self._make_ra_row("R16", "east", "w1", "solid waste", "reopen", None, None),
            # 17: short non-Kannada non-generic (len 3) -> DQI 25
            self._make_ra_row("R17", "east", "w1", "solid waste", "closed", "xyz", None),
            # 18: non-generic 8-24 chars -> DQI 60
            self._make_ra_row("R18", "east", "w1", "solid waste", "closed", "Waste lifted at gate", None),
            # 19: bare "forest" outside forest category without dept phrase -> NOT dept mismatch
            self._make_ra_row(
                "R19",
                "east",
                "w1",
                "solid waste",
                "closed",
                "Cleared plastic waste dump near the forest boundary gate",
                5.0,
            ),
        ]
        df = pd.DataFrame(rows)
        original_cols = list(df.columns)
        original_ratings = df[config.COL_RATING].copy()

        audited = audit_resolution_remarks(df)

        # Original DataFrame must stay untouched
        self.assertEqual(list(df.columns), original_cols)
        pd.testing.assert_series_equal(df[config.COL_RATING], original_ratings)

        # Check individual rows
        self.assertTrue(bool(audited.loc[0, "flag_missing_or_punct"]))
        self.assertEqual(audited.loc[0, "documentation_quality_index"], 0.0)
        self.assertTrue(bool(audited.loc[1, "flag_missing_or_punct"]))
        self.assertEqual(audited.loc[1, "documentation_quality_index"], 0.0)
        self.assertTrue(bool(audited.loc[2, "flag_short_or_generic"]))
        self.assertEqual(audited.loc[2, "documentation_quality_index"], 25.0)
        self.assertFalse(bool(audited.loc[3, "audit_flag"]))
        self.assertEqual(audited.loc[3, "documentation_quality_index"], 100.0)
        self.assertTrue(bool(audited.loc[4, "flag_pending_work"]))
        self.assertTrue(bool(audited.loc[4, "flag_negative_feedback"]))
        self.assertTrue(bool(audited.loc[4, "has_mixed_signal"]))
        self.assertFalse(bool(audited.loc[5, "flag_pending_work"]))
        self.assertFalse(bool(audited.loc[6, "flag_transfer_or_dept_mismatch"]))
        self.assertTrue(bool(audited.loc[7, "flag_transfer_or_dept_mismatch"]))
        self.assertFalse(bool(audited.loc[8, "flag_explicit_unresolved"]))
        self.assertTrue(bool(audited.loc[9, "flag_explicit_unresolved"]))
        self.assertTrue(bool(audited.loc[9, "flag_negative_feedback"]))
        self.assertFalse(bool(audited.loc[10, "flag_explicit_unresolved"]))
        self.assertFalse(bool(audited.loc[11, "flag_transfer_or_dept_mismatch"]))
        self.assertTrue(bool(audited.loc[12, "is_kannada_remark"]))
        self.assertFalse(bool(audited.loc[12, "flag_short_or_generic"]))
        self.assertEqual(audited.loc[12, "documentation_quality_index"], 60.0)
        self.assertEqual(audited.loc[13, "documentation_quality_index"], 100.0)
        # Non-closed rows not flagged as closed audit issues
        self.assertFalse(bool(audited.loc[14, "audit_flag"]))
        self.assertTrue(pd.isna(audited.loc[14, "documentation_quality_index"]))
        self.assertFalse(bool(audited.loc[15, "audit_flag"]))
        self.assertFalse(bool(audited.loc[16, "audit_flag"]))
        self.assertEqual(audited.loc[17, "documentation_quality_index"], 25.0)
        self.assertEqual(audited.loc[18, "documentation_quality_index"], 60.0)
        self.assertFalse(bool(audited.loc[19, "flag_transfer_or_dept_mismatch"]))
        # No invented closure time flag
        self.assertFalse(bool(audited["flag_instant_closure"].any()))

        # Each flagged closed ticket counted ONCE overall (rows 0,1,2,4,7,9,17 = 7)
        summary = summarize_audit_results(audited)
        self.assertEqual(summary["total_records"], 20.0)
        self.assertEqual(summary["closed_records"], 17.0)
        self.assertEqual(summary["resolved_records"], 1.0)
        self.assertEqual(summary["reopened_records"], 1.0)
        self.assertEqual(summary["closure_rate_pct"], 90.0)
        self.assertEqual(summary["reopened_status_share_pct"], 5.0)
        self.assertEqual(summary["flagged_records"], 7.0)
        # Ratings: 12 rated (R2..R6,R8..R11,R13..R15,R19 -> let's count: 13 rated, 7 missing)
        self.assertEqual(summary["rated_records"], 13.0)
        self.assertEqual(summary["unrated_records"], 7.0)
        # Negative rated overall: R4(1), R9(2), R14(1) = 3 / 13 = 23.08%
        self.assertAlmostEqual(summary["dissatisfaction_rate_pct"], 23.08, places=2)
        # Closed rated: 11 (excludes R14 registered, R15 resolved); neg closed = 2 (R4, R9)
        self.assertEqual(summary["rated_closed_records"], 11.0)
        self.assertEqual(summary["closed_negative_feedback_records"], 2.0)
        self.assertAlmostEqual(summary["closed_feedback_mismatch_pct"], 18.18, places=2)

        # Rating distribution keeps Missing separate
        rdist = compute_rating_distribution(audited)
        self.assertEqual(int(rdist.loc[rdist["rating_bucket"] == "Missing / Unrated", "count"].iloc[0]), 7)
        self.assertTrue(pd.isna(rdist.loc[rdist["rating_bucket"] == "Missing / Unrated", "pct_of_rated"].iloc[0]))

        # Flag breakdown row count matches unique count
        fb = compute_flag_breakdown(audited)
        any_row = fb.loc[fb["flag_column"] == "audit_flag", "count"].iloc[0]
        self.assertEqual(int(any_row), 7)

    def test_resolution_auditor_filters_ranking_and_monthly_trends(self) -> None:
        rows = []
        # Zone A + shared ward name "shared" (6 closed, 4 rated -> 2 negative => 50%)
        for i in range(6):
            rows.append(
                self._make_ra_row(
                    f"A{i}",
                    "east",
                    "shared",
                    "solid waste",
                    "closed",
                    "ok" if i < 3 else "Cleared waste pile near main junction",
                    1.0 if i < 2 else (5.0 if i < 4 else None),
                    date_str=f"2025-01-{10 + i:02d} 09:00:00",
                )
            )
        # Zone B + SAME ward name "shared" (6 closed, 1 rated -> low rated fallback 62.5/37.5)
        for i in range(6):
            rows.append(
                self._make_ra_row(
                    f"B{i}",
                    "west",
                    "shared",
                    "solid waste",
                    "closed",
                    "Pending tender approval for road repair work",
                    1.0 if i == 0 else None,
                    date_str=f"2025-02-{1 + i:02d} 09:00:00",
                )
            )
        # Excluded locations: unknown zone & bbmp ho / non ward
        for i in range(6):
            rows.append(self._make_ra_row(f"U{i}", "unknown", "w9", "solid waste", "closed", "ok", 1.0, "2025-02-10 09:00:00"))
            rows.append(self._make_ra_row(f"H{i}", "bbmp ho", "non ward", "solid waste", "closed", "ok", 1.0, "2025-02-10 09:00:00"))
        # Below min_closed threshold (2 closed)
        for i in range(2):
            rows.append(self._make_ra_row(f"S{i}", "south", "tiny", "solid waste", "closed", "ok", 1.0, "2025-02-10 09:00:00"))

        df = pd.DataFrame(rows)

        # Zone + date filtering
        filtered = filter_resolution_data(df, zone="east", start_date="2025-01-12", end_date="2025-01-14")
        self.assertEqual(len(filtered), 3)

        # Full pipeline with low test thresholds
        res = analyze_resolution_quality(
            df,
            min_ward_closed=5,
            min_ward_rated_closed=3,
            min_month_rated_closed=3,
        )
        ranking = res["ward_ranking_df"]
        # Only east/shared and west/shared remain (unknown, bbmp ho/non ward, tiny excluded)
        self.assertEqual(len(ranking), 2)
        row_east = ranking[ranking[config.COL_ZONE] == "east"].iloc[0]
        row_west = ranking[ranking[config.COL_ZONE] == "west"].iloc[0]
        # east/shared: insuff=50.0, remark_risk=0.0, dissat=50.0 -> 0.5*50 + 0.3*0 + 0.2*50 = 35.0
        self.assertAlmostEqual(row_east["priority_score"], 35.0, places=2)
        self.assertIn("50% Doc", row_east["scoring_basis"])
        # west/shared: insuff=0.0, remark_risk=100.0, low rated -> 0.625*0 + 0.375*100 = 37.5
        self.assertAlmostEqual(row_west["priority_score"], 37.5, places=2)
        self.assertIn("62.5% Doc", row_west["scoring_basis"])
        self.assertEqual(ranking.iloc[0][config.COL_ZONE], "west")

        # Monthly trends: 2025-01 starts on day 10 (partial), 2025-02 ends on day 10 (partial)
        trends = res["monthly_trends_df"]
        self.assertEqual(len(trends), 2)
        jan = trends[trends["year_month"] == "2025-01"].iloc[0]
        feb = trends[trends["year_month"] == "2025-02"].iloc[0]
        self.assertTrue(bool(jan["is_partial_month"]))
        self.assertTrue(bool(feb["is_partial_month"]))
        self.assertAlmostEqual(jan["closed_dissatisfaction_pct"], 50.0, places=2)
        # Feb has 1+6+6+2 = 15 rated closed >= 3 -> not NaN
        self.assertFalse(pd.isna(feb["closed_dissatisfaction_pct"]))

        # When min_rated_closed=50, dissatisfaction becomes NaN
        trends_strict = compute_monthly_trends(res["audited_df"], min_rated_closed=50)
        self.assertTrue(trends_strict["closed_dissatisfaction_pct"].isna().all())

        # Empty DataFrame safety
        empty_res = analyze_resolution_quality(pd.DataFrame(columns=list(df.columns)))
        self.assertEqual(empty_res["summary"]["total_records"], 0.0)
        self.assertTrue(empty_res["ward_ranking_df"].empty)
        self.assertTrue(empty_res["monthly_trends_df"].empty)
        self.assertTrue(empty_res["audited_df"].empty)


if __name__ == "__main__":
    unittest.main()
