# CivicAudit AI — Beyond Complaint Closure

CivicAudit AI is an offline, hackathon-ready municipal decision-support platform that analyzes **1,315,533 BBMP citizen grievance records** (`Feb 2020 – Dec 2026`) to go beyond surface-level ticket closure rates.

> **Disclaimer:** Independent hackathon prototype — not affiliated with BBMP, the Greater Bengaluru Authority (GBA), or any government agency. Forecasts and resource plans are historical/scenario simulations, not live dispatch orders or calibrated risk probabilities.

## Problem Statement & Solution

Municipal portals often report high closure percentages (`93.4%` closed/resolved) without revealing whether underlying civic issues are actually solved. In Bengaluru's historical grievance records:
- **`78.7%`** of closed tickets (`960,825 / 1,221,280`) carry limited closure documentation (missing, short, or boilerplate remarks).
- Only **`3.2%`** (`42,400 / 1,315,533`) include citizen feedback ratings.
- **`163`** ward names repeat across multiple zones due to BBMP → GBA administrative restructuring.

**CivicAudit AI's solution** connects six deterministic analytical, ML forecasting, and GIS views in one guided investigation flow (`Home → Find → Verify → Connect → Predict → Act`, plus `GIS Map`) with zero invented coordinates, strict data-leakage guards, and explicit limitations on every chart.

## Six Core Modules

1. **01 Find — Chronic Loop & Waste Estimator** (`src/chronic_loop.py` + `views/chronic_loop_view.py`)  
   Detects recurring `Zone + Ward + Sub Category` failure cycles, same-day bursts, and assumption-based maintenance exposure.
2. **02 Verify — Resolution Quality & Remarks Auditor** (`src/resolution_auditor.py` + `views/resolution_audit_view.py`)  
   Scores documentation quality, flags generic/negated remarks (including short Kannada-only remark exemptions), and tracks missing ratings separately. Raw staff names and remarks are stripped before display.
3. **03 Connect — Lead-Lag Cross-Category Engine** (`src/lead_lag.py` + `views/lead_lag_view.py`)  
   Measures weekly time-lagged associations between complaint categories with autocorrelation checks, differenced correlation, Benjamini–Hochberg FDR adjustment, and train/validation consistency warnings (correlation only, not causation).
4. **04 Predict — Hotspot Forecast & Complaint Pressure** (`src/hotspot_predictor.py` + `views/hotspot_view.py`)  
   Serves the exported `Ridge (alpha=10)` all-category next-week complaint simulation (`models/hotspot_ridge_pipeline.joblib`) alongside preserved historical complaint pressure scores.
5. **05 Act — Anti-Waste Resource Optimizer** (`src/resource_optimizer.py` + `views/optimizer_view.py`)  
   Scores `Zone + Ward` pending backlog, capped median age, and 7-day inflow, then allocates integer field crews with the Largest Remainder Method.
6. **GIS Map — Ward Boundary View** (`views/gis_map.py` + `data/geojson/bbmp_wards.geojson`)  
   Interactive Folium choropleth on OpenStreetMap tiles (`© OpenStreetMap contributors`) displaying Recorded Complaints, Pending Complaints, and Historical Pressure Score with strict `(zone, ward)` matching and full coverage reporting.

## Architecture & Tech Stack

```text
CivicAudit-AI/
├── app.py                  # Streamlit entrypoint, caching, Demo Mode toggle, router
├── config.py               # Relative pathlib paths, column names, theme, constants
├── requirements.txt        # Python dependencies
├── assets/styles.css       # Centralized dark municipal intelligence theme
├── components/             # Reusable KPI cards, charts, layout, explanations, demo data
├── models/                 # Exported Ridge(alpha=10) pipeline & metadata JSON (~14 KB)
├── notebooks/              # hotspot_predictor.ipynb (Phases 1–5), eda.ipynb
├── src/                    # Pure analytical & ML logic (no Streamlit imports)
├── views/                  # Streamlit page views (Executive & Analyst modes)
├── tests/test_modules.py   # Automated unit & GIS/ML tests
└── data/                   # Local datasets & GeoJSON (ignored by Git)
```

**Tested stack:** `Python 3.13.12`, `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `streamlit 1.68.0`, `plotly 7.2.0`, `folium 1.0.0`, `streamlit-folium 0.28.1`, `pytest 9.2.0`.

## Installation & Running

1. **Create and activate a virtual environment**
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Prepare local data files** *(not committed to Git — see Sources below)*
   - Place the processed grievance dataset at `data/processed/cleaned_data.csv` (or toggle **Demo Mode (Synthetic)** in **Settings** inside the app to preview all 7 pages without the CSV).
   - Place the verified GBA 2025 369-ward GeoJSON at `data/geojson/bbmp_wards.geojson` to enable interactive map polygons.
4. **Launch the app**
   ```bash
   streamlit run app.py
   ```
5. **Run unit tests**
   ```bash
   python -m unittest discover -s tests -v
   ```

## ML Forecasting Results (`notebooks/hotspot_predictor.ipynb` & `models/`)

Chronological split by unique Monday-based weeks (`70%` train / `15%` val / `15%` test, `70,708` eligible ward-weeks, `random_state=42`, zero-leakage `Pipeline` fitted on training data only). Final selection was **frozen by Validation MAE (`8.384`) before touching the Test set**.

**Held-Out Test Set (`2025-11-24` → `2026-11-23`, `53` weeks, `12,488` rows):**

| Method | Test MAE | Test RMSE | Test R² | Weekly Top-10 Overlap |
|---|---:|---:|---:|---:|
| **`Ridge (alpha=10)` (Selected)** | **`8.279`** | **`17.556`** | **`0.7393`** | **`72.64%`** |
| Baseline: Prev Week (`lag_1`) | `8.549` | `18.769` | `0.7020` | `69.81%` |
| Baseline: 4-Wk Avg (`rolling_mean_4`) | `8.675` | `20.236` | `0.6536` | `71.51%` |
| Baseline: 8-Wk Avg (`rolling_mean_8`) | `9.855` | `21.437` | `0.6113` | `66.23%` |

- **Historical next-week simulation (`2026-11-30`):** Refit on all `70,708` eligible rows using prior-only weeks (`2026-10-05` → `2026-11-23`); `369 / 622` locations eligible (`253` `Insufficient History`), `1` `Emerging Hotspot`, `20` `Persistent High Demand`, `53` `Small-volume Increase` (`rolling_mean_4 < 5`), `294` `Stable`, `1` `Declining`.
- **Backend parity:** `369 / 369` exact matches (`max abs diff = 0.0`) against notebook outputs.

## Testing Statistics

- **Unit tests:** `41+` passing (`python -m unittest discover -s tests -v`), covering preprocessing, chronic loops, resolution auditing, lead-lag FDR/validation, resource optimization, GIS matching/rendering, and ML forecast feature parity, leakage protection, classification, and missing artifacts.
- **UI verification:** Full `21`-render Streamlit `AppTest` sweep (`7` pages × Executive, Analyst, Demo modes), full `app.py` navigation journey, and live browser verification (`Home`, `04 Predict`, `GIS Map`, `05 Act`) with zero exceptions.

## Dataset Sources, Attribution & Privacy

- **BBMP Grievance Dataset (`data/processed/cleaned_data.csv`, `1,315,533` rows):** Excluded from Git via `.gitignore`. Contains `Staff Name` (`2,454` unique values) and free-text `Staff Remarks` (including `15,829` phone-like digit strings and `90` email-like strings). Do **not** commit or redistribute raw/processed grievance files publicly without checking original portal terms and anonymizing personal fields. The app never displays raw `Staff Name` or `Staff Remarks`.
- **Ward Boundaries (`data/geojson/bbmp_wards.geojson`, `369` wards):** Greater Bengaluru Authority (GBA) Nov 2025 Final Delimitation, sourced from **OpenCity / Oorvani Foundation** (`https://data.opencity.in/dataset/gba-wards-delimitation-2025`, downloaded via Bharatlas `wards_bengaluru_gba`). License: **`CC0-1.0` (Public Domain)**.
- **Basemap Tiles:** OpenStreetMap (`© OpenStreetMap contributors`, no API key required).

## Key Limitations

- **Administrative restructuring (`2025–2026`):** BBMP's shift to GBA zones causes `329 / 693` legacy `(zone, ward)` pairs (`1,119,686` historical complaints) to remain unmatched on the 2025 GBA map (`364 / 369` polygons matched, `14.8%` all-time complaints / `32.5%` of 2026 complaints) and leaves `253` legacy locations with `Insufficient History` for forecasting.
- **Forecast scope:** `Ridge (alpha=10)` predicts **all-category** weekly totals only and slightly over-predicts quiet/new wards (`<= 9` complaints/wk) relative to 4-week averages.
- **No street-level GPS coordinates:** Spatial colors represent ward-level aggregates only.
- **Offline basemap:** Vector ward polygons and tooltips work offline; OpenStreetMap raster tiles require browser internet access.
- **Cold render speed:** First uncached load of `Home` / `Verify` takes `~16–21s` on 1.31M rows (regex remark audit); `Find`, `Connect`, `Predict`, and `Act` render in `1.5–4.9s`.
