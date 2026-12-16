"""Unit tests for CivicAudit AI analytical modules in src/."""

import unittest

import pandas as pd

import config
from src.chronic_loop import detect_chronic_loops, estimate_loop_waste
from src.hotspot_predictor import compute_ward_neglect_scores
from src.lead_lag import build_daily_category_counts, compute_lead_lag_correlations
from src.preprocessing import clean_grievances
from src.resolution_auditor import audit_resolution_remarks, summarize_audit_results
from src.resource_optimizer import optimize_crew_allocation


def _make_sample_df() -> pd.DataFrame:
    """Build a small deterministic DataFrame mimicking BBMP grievance records."""
    rows = [
        {
            "Complaint ID": "C1",
            "Created At": "2025-01-01 09:00:00",
            "Closed At": "2025-01-01 09:10:00",
            "Ward Name": "Koramangala",
            "Category": "Garbage",
            "Status": "Closed",
            "Remarks": "done",
        },
        {
            "Complaint ID": "C2",
            "Created At": "2025-01-05 10:00:00",
            "Closed At": "2025-01-06 10:00:00",
            "Ward Name": "Koramangala",
            "Category": "Garbage",
            "Status": "Closed",
            "Remarks": "Cleared garbage pile and sanitized street",
        },
        {
            "Complaint ID": "C3",
            "Created At": "2025-01-10 11:00:00",
            "Closed At": "2025-01-11 11:00:00",
            "Ward Name": "Koramangala",
            "Category": "Garbage",
            "Status": "Closed",
            "Remarks": "ok",
        },
        {
            "Complaint ID": "C4",
            "Created At": "2025-01-12 08:00:00",
            "Closed At": "2025-01-13 08:00:00",
            "Ward Name": "Indiranagar",
            "Category": "Drainage",
            "Status": "Closed",
            "Remarks": "Desilted storm water drain near main road",
        },
    ]
    return clean_grievances(pd.DataFrame(rows))


class TestCivicAuditModules(unittest.TestCase):
    """Verify baseline analytical contracts for all five core modules."""

    def setUp(self) -> None:
        self.df = _make_sample_df()

    def test_preprocessing_standardizes_columns_and_duration(self) -> None:
        self.assertIn(config.COL_WARD, self.df.columns)
        self.assertIn("resolution_hours", self.df.columns)
        self.assertAlmostEqual(self.df.loc[0, "resolution_hours"], 1 / 6, places=3)

    def test_chronic_loop_detection_and_waste(self) -> None:
        loops = detect_chronic_loops(self.df, window_days=30, min_repeats=3)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops.loc[0, config.COL_WARD], "Koramangala")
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
        self.assertEqual(scores.loc[0, config.COL_WARD], "Koramangala")

        plan = optimize_crew_allocation(scores, total_crews=10)
        self.assertIn("allocated_crews", plan.columns)
        self.assertGreaterEqual(plan["allocated_crews"].sum(), 1)


if __name__ == "__main__":
    unittest.main()
