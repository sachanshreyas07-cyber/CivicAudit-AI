"""Isolated demonstration data for UI layout communication when no live dataset is loaded."""

from typing import Any, Dict, List

import pandas as pd


DEMO_WARDS: List[str] = [
    "All Wards",
    "Ward A (Placeholder)",
    "Ward B (Placeholder)",
    "Ward C (Placeholder)",
    "Ward D (Placeholder)",
    "Ward E (Placeholder)",
]

DEMO_CATEGORIES: List[str] = [
    "All Categories",
    "Solid Waste Management",
    "Road & Pothole Maintenance",
    "Streetlight Faults",
    "Stormwater Drains",
    "Water & Sewerage",
]

DEMO_SUBCATEGORIES: List[str] = [
    "All Subcategories",
    "Uncollected Waste (Sample)",
    "Surface Damage (Sample)",
    "Lamp Outage (Sample)",
    "Drain Blockage (Sample)",
]


def get_overview_demo_data() -> Dict[str, Any]:
    """Fallback illustrative overview payloads when dataset is not yet loaded."""
    kpis = [
        {
            "label": "Unique Complaint IDs",
            "value": "—",
            "caption": "Target dataset scale: ~1.31M records (pending load)",
            "badge": "Awaiting Data",
        },
        {
            "label": "Ward Labels",
            "value": "—",
            "caption": "Distinct municipal wards after normalization",
            "badge": "Awaiting Data",
        },
        {
            "label": "Complaint Categories",
            "value": "—",
            "caption": "Standardized primary grievance taxonomies",
            "badge": "Awaiting Data",
        },
        {
            "label": "Citizen Feedback Coverage",
            "value": "—",
            "caption": "Share of records carrying citizen ratings",
            "badge": "Awaiting Data",
        },
    ]

    activity_df = pd.DataFrame(
        {
            "Month": [
                "2023-07", "2023-08", "2023-09", "2023-10", "2023-11", "2023-12",
                "2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06",
            ],
            "Complaints": [18200, 19400, 22100, 24500, 21300, 18900, 17600, 18400, 19800, 20900, 23400, 25100],
        }
    )

    categories_df = pd.DataFrame(
        {
            "Category": [
                "Solid Waste Management",
                "Streetlight Faults",
                "Road & Pothole Maintenance",
                "Stormwater Drains",
                "Water & Sewerage",
                "Public Sanitation",
            ],
            "Count": [42000, 31500, 26800, 19200, 14600, 9400],
        }
    )

    findings = [
        {
            "title": "Placeholder: Chronic Recurrence Signal",
            "severity": "moderate",
            "explanation": (
                "Slot reserved for top recurring ward-category loops identified by "
                "src/chronic_loop.py once a dataset is loaded."
            ),
            "evidence": "Source: src/chronic_loop.py",
        },
        {
            "title": "Placeholder: Closure Review Queue",
            "severity": "critical",
            "explanation": (
                "Slot reserved for closures flagged for administrative review due to repeated "
                "boilerplate remarks or instant closures."
            ),
            "evidence": "Source: src/resolution_auditor.py",
        },
        {
            "title": "Placeholder: Cross-Category Temporal Lead",
            "severity": "info",
            "explanation": (
                "Slot reserved for statistically notable lagged relationships across complaint "
                "categories (correlation only, not causation)."
            ),
            "evidence": "Source: src/lead_lag.py",
        },
    ]

    return {
        "kpis": kpis,
        "activity_df": activity_df,
        "categories_df": categories_df,
        "findings": findings,
    }


def get_chronic_loop_demo_data() -> Dict[str, Any]:
    """Fallback illustrative chronic loop payloads."""
    kpis = [
        {
            "label": "Persistent Complaint Clusters",
            "value": "—",
            "caption": "Ward-category pairs exceeding repeat threshold",
            "badge": "Awaiting Data",
        },
        {
            "label": "Chronicity Index",
            "value": "—",
            "caption": "Composite recurrence indicator",
            "badge": "Awaiting Data",
        },
        {
            "label": "Recurring Complaint Volume",
            "value": "—",
            "caption": "Avoidable repeat tickets in flagged windows",
            "badge": "Awaiting Data",
        },
        {
            "label": "Estimated Maintenance Exposure",
            "value": "—",
            "caption": "Indicative assumption-based range, not audited spend",
            "badge": "Awaiting Data",
        },
    ]

    heatmap_df = pd.DataFrame(
        [
            [12, 14, 18, 22, 20, 16],
            [8, 9, 15, 19, 17, 13],
            [16, 15, 14, 13, 18, 21],
            [5, 7, 11, 14, 12, 9],
        ],
        index=[
            "Ward A · Drain Blockage",
            "Ward B · Surface Damage",
            "Ward C · Uncollected Waste",
            "Ward D · Lamp Outage",
        ],
        columns=["M1", "M2", "M3", "M4", "M5", "M6"],
    )

    trend_df = pd.DataFrame(
        {
            "Month": ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"],
            "Complaints": [120, 135, 148, 162, 155, 171],
        }
    )

    exposure_df = pd.DataFrame(
        {
            "Category": [
                "Road & Pothole Maintenance",
                "Stormwater Drains",
                "Solid Waste Management",
                "Streetlight Faults",
            ],
            "Indicative Units": [48, 36, 29, 18],
        }
    )

    table_df = pd.DataFrame(
        columns=["ward_name", "category", "window_start", "repeat_count"]
    )

    findings = [
        {
            "title": "Awaiting Grievance Dataset",
            "severity": "info",
            "explanation": (
                "Load the BBMP dataset in data/raw/ or data/processed/ to execute "
                "src/chronic_loop.py across ward-category windows."
            ),
            "evidence": "Engine: src/chronic_loop.py",
        }
    ]

    return {
        "kpis": kpis,
        "heatmap_df": heatmap_df,
        "trend_df": trend_df,
        "exposure_df": exposure_df,
        "table_df": table_df,
        "findings": findings,
    }


def get_resolution_audit_demo_data() -> Dict[str, Any]:
    """Fallback illustrative resolution audit payloads."""
    kpis = [
        {
            "label": "Records Reviewed",
            "value": "—",
            "caption": "Grievances evaluated for remark & closure signals",
            "badge": "Awaiting Data",
        },
        {
            "label": "Flagged Closures",
            "value": "—",
            "caption": "Records marked Flagged for Review",
            "badge": "Awaiting Data",
        },
        {
            "label": "Repeated Remarks",
            "value": "—",
            "caption": "High-frequency generic or boilerplate closure notes",
            "badge": "Awaiting Data",
        },
        {
            "label": "Citizen Feedback Coverage",
            "value": "—",
            "caption": "Missing ratings are tracked separately, not as negative",
            "badge": "Awaiting Data",
        },
    ]

    status_df = pd.DataFrame(
        {
            "Status": ["Closed", "In Progress", "Reopened", "Registered"],
            "Count": [680, 140, 95, 85],
        }
    )

    rating_df = pd.DataFrame(
        {
            "Rating Bucket": ["5", "4", "3", "2", "1", "Missing / Unrated"],
            "Count": [210, 150, 90, 55, 75, 420],
        }
    )

    remarks_df = pd.DataFrame(
        {
            "Remark Template (Sample)": [
                "Work completed / Issue resolved",
                "Site inspected, action taken",
                "Referred to concerned engineer",
                "Attended and rectified",
            ],
            "Occurrences": [320, 215, 160, 110],
        }
    )

    ward_risk_df = pd.DataFrame(
        {
            "Ward": ["Ward A (Sample)", "Ward B (Sample)", "Ward C (Sample)", "Ward D (Sample)"],
            "Flagged Share (%)": [14.2, 11.8, 9.5, 6.1],
        }
    )

    table_df = pd.DataFrame(
        columns=[
            "Complaint ID",
            "Ward",
            "Category",
            "Grievance Status",
            "Staff Remarks",
            "Citizen Rating",
            "Review Reason",
        ]
    )

    findings = [
        {
            "title": "Awaiting Remarks & Closure Audit",
            "severity": "info",
            "explanation": (
                "Load the BBMP dataset to run src/resolution_auditor.py and inspect "
                "closures marked Flagged for Review."
            ),
            "evidence": "Engine: src/resolution_auditor.py",
        }
    ]

    return {
        "kpis": kpis,
        "status_df": status_df,
        "rating_df": rating_df,
        "remarks_df": remarks_df,
        "ward_risk_df": ward_risk_df,
        "table_df": table_df,
        "findings": findings,
    }


def get_lead_lag_demo_data() -> Dict[str, Any]:
    """Fallback illustrative lead-lag payloads."""
    kpis = [
        {
            "label": "Strongest Observed Relationship",
            "value": "—",
            "caption": "Highest absolute cross-category correlation pair",
            "badge": "Awaiting Data",
        },
        {
            "label": "Estimated Lag",
            "value": "—",
            "caption": "Temporal offset in days",
            "badge": "Awaiting Data",
        },
        {
            "label": "Correlation Strength",
            "value": "—",
            "caption": "Statistical association (not causal proof)",
            "badge": "Awaiting Data",
        },
        {
            "label": "Analysis Period",
            "value": "—",
            "caption": "Selected evaluation window",
            "badge": "Awaiting Data",
        },
    ]

    cats = ["Drains", "Roads", "Waste", "Streetlights"]
    corr_matrix = pd.DataFrame(
        [
            [1.00, 0.62, 0.41, 0.12],
            [0.62, 1.00, 0.28, 0.18],
            [0.41, 0.28, 1.00, 0.09],
            [0.12, 0.18, 0.09, 1.00],
        ],
        index=cats,
        columns=cats,
    )

    lag_df = pd.DataFrame(
        {
            "Lag (Days)": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Correlation": [0.22, 0.41, 0.58, 0.62, 0.54, 0.46, 0.39, 0.31, 0.25, 0.19],
        }
    )

    dual_df = pd.DataFrame(
        {
            "Period": ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"],
            "Primary": [110, 132, 148, 165, 152, 140, 160, 178],
            "Secondary": [95, 102, 121, 139, 154, 147, 138, 159],
        }
    )

    table_df = pd.DataFrame(
        columns=["lead_category", "lag_category", "best_lag_days", "correlation", "p_value"]
    )

    findings = [
        {
            "title": "Correlation vs. Causation Guardrail",
            "severity": "info",
            "explanation": (
                "Lead-lag outputs measure statistical co-movement across time windows. "
                "Observed lag associations must not be interpreted as direct causal proof."
            ),
            "evidence": "Engine: src/lead_lag.py",
        }
    ]

    return {
        "kpis": kpis,
        "corr_matrix": corr_matrix,
        "lag_df": lag_df,
        "dual_df": dual_df,
        "table_df": table_df,
        "findings": findings,
    }


def get_hotspot_demo_data(forecast_horizon: str) -> Dict[str, Any]:
    """Fallback illustrative hotspot payloads."""
    kpis = [
        {
            "label": "High-Risk Wards",
            "value": "—",
            "caption": "Wards exceeding configured neglect score threshold",
            "badge": "Awaiting Data",
        },
        {
            "label": "Emerging Hotspots",
            "value": "—",
            "caption": "Wards with elevated recent surge momentum",
            "badge": "Awaiting Data",
        },
        {
            "label": "Predicted Complaint Volume",
            "value": "—",
            "caption": "Aggregate projected volume across selected scope",
            "badge": "Awaiting Data",
        },
        {
            "label": "Forecast Horizon",
            "value": forecast_horizon,
            "caption": "Configured projection window",
            "badge": "Configured",
        },
    ]

    trajectory_df = pd.DataFrame(
        {
            "Period": ["T-5", "T-4", "T-3", "T-2", "T-1", "T0", "T+1", "T+2", "T+3"],
            "Historical": [140, 148, 144, 158, 165, 172, None, None, None],
            "Predicted": [None, None, None, None, None, 172, 181, 189, 196],
        }
    )

    ward_rank_df = pd.DataFrame(
        {
            "Ward": ["Ward A (Sample)", "Ward B (Sample)", "Ward C (Sample)", "Ward D (Sample)"],
            "Neglect Score": [82.0, 74.0, 56.0, 34.0],
        }
    )

    risk_dist_df = pd.DataFrame(
        {
            "Risk Level": ["Critical", "Moderate", "Low"],
            "Ward Count": [18, 54, 126],
        }
    )

    table_df = pd.DataFrame(
        columns=["ward_name", "total_complaints", "recent_complaints", "recent_share", "neglect_score"]
    )

    findings = [
        {
            "title": "Awaiting Hotspot Scoring Dataset",
            "severity": "info",
            "explanation": (
                "Load the BBMP dataset to compute ward neglect scores in "
                "src/hotspot_predictor.py."
            ),
            "evidence": "Engine: src/hotspot_predictor.py",
        }
    ]

    return {
        "kpis": kpis,
        "trajectory_df": trajectory_df,
        "ward_rank_df": ward_rank_df,
        "risk_dist_df": risk_dist_df,
        "table_df": table_df,
        "findings": findings,
    }


def get_optimizer_demo_data(budget_inr: int, workforce: int) -> Dict[str, Any]:
    """Fallback illustrative resource optimizer payloads."""
    kpis = [
        {
            "label": "Available Budget",
            "value": f"INR {budget_inr:,}",
            "caption": "Configurable assumption input (not municipal accounting)",
            "badge": "Input",
        },
        {
            "label": "Proposed Allocation",
            "value": "—",
            "caption": "Computed once dataset is loaded",
            "badge": "Awaiting Data",
        },
        {
            "label": "Prioritized Interventions",
            "value": "—",
            "caption": f"Constraint pool: {workforce} field crews configured",
            "badge": "Awaiting Data",
        },
        {
            "label": "Remaining Resources",
            "value": "—",
            "caption": "Unallocated budget & crew capacity",
            "badge": "Awaiting Data",
        },
    ]

    allocation_df = pd.DataFrame(
        {
            "Category": [
                "Stormwater Drains",
                "Road & Pothole Maintenance",
                "Solid Waste Management",
                "Streetlight Faults",
            ],
            "Indicative Share": [34, 28, 22, 16],
        }
    )

    priority_df = pd.DataFrame(
        {
            "Intervention": [
                "Ward A · Drain Loop",
                "Ward B · Road Resurfacing",
                "Ward C · Waste Route",
                "Ward D · Streetlight Feeder",
            ],
            "Priority Score": [88.0, 79.0, 67.0, 54.0],
        }
    )

    utilization_df = pd.DataFrame(
        {
            "Resource": ["Budget Ceiling", "Workforce Units", "Equipment Slots"],
            "Configured (%)": [100, 100, 100],
        }
    )

    table_df = pd.DataFrame(
        columns=["ward_name", "neglect_score", "allocated_crews", "allocation_share_pct"]
    )

    findings = [
        {
            "title": "Awaiting Grievance Dataset for Allocation",
            "severity": "info",
            "explanation": (
                "Cost parameters and budget ceilings shown here are configurable planning "
                "assumptions rather than official municipal expenditure records."
            ),
            "evidence": "Engine: src/resource_optimizer.py",
        }
    ]

    return {
        "kpis": kpis,
        "allocation_df": allocation_df,
        "priority_df": priority_df,
        "utilization_df": utilization_df,
        "table_df": table_df,
        "findings": findings,
    }


def get_gis_demo_data() -> Dict[str, Any]:
    """Fallback empty GIS payload."""
    table_df = pd.DataFrame(
        columns=[
            "Ward",
            "Selected Metric",
            "Value",
            "Risk Level",
            "Boundary Status",
        ]
    )
    findings = [
        {
            "title": "Spatial Join Pending Ward GeoJSON",
            "severity": "info",
            "explanation": (
                "Geographical overlays require verified BBMP ward boundary polygons. "
                "No synthetic coordinates or approximate polygons are generated."
            ),
            "evidence": "Expected boundary asset: data/geojson/bbmp_wards.geojson",
        }
    ]
    return {
        "geojson": None,
        "ward_metrics": None,
        "table_df": table_df,
        "findings": findings,
    }
