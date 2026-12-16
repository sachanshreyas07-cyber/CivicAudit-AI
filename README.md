# CivicAudit AI — Municipal Forensics & Anti-Waste Engine

Built for **Hack with UP**, CivicAudit AI analyzes **1,316,505 BBMP citizen grievance records** to expose chronic complaint loops, questionable ticket closures, cross-category spillover patterns, emerging neglect hotspots, and optimal field-crew allocation.

## Architecture

CivicAudit AI follows a **simple modular monolith** design:

- `config.py` — Centralized `pathlib` paths, shared column names, and tuning constants.
- `src/` — Pure analytical & ML logic (no Streamlit UI code).
- `views/` — Streamlit page renderers and GIS visualizations (calls `src/`).
- `app.py` — Main Streamlit entry point and sidebar router.
- `data/` — Local raw, processed (Parquet), GeoJSON, and reference files (ignored by Git).
- `notebooks/` — Exploratory data analysis (`eda.ipynb`).
- `tests/` — Unit tests (`test_modules.py`).

## Core Modules

1. **Chronic Loop & Waste Estimator (Hero)** — `src/chronic_loop.py` + `views/chronic_loop_view.py`
2. **Resolution Quality & Remarks Auditor** — `src/resolution_auditor.py` + `views/resolution_audit_view.py`
3. **Lead-Lag Cross-Category Engine** — `src/lead_lag.py` + `views/lead_lag_view.py`
4. **Civic Neglect & Hotspot Predictor** — `src/hotspot_predictor.py` + `views/hotspot_view.py`
5. **Anti-Waste Resource Optimizer** — `src/resource_optimizer.py` + `views/optimizer_view.py`
6. **Ward-Level GIS Map & Executive Overview** — `views/gis_map.py` + `views/overview.py`

## Parallel Team Split (2 Developers)

Because analytical logic (`src/`) and pages (`views/`) are decoupled per module, both developers can work independently on separate branches without merge conflicts:

- **Developer A**: `src/preprocessing.py`, `src/chronic_loop.py`, `src/resolution_auditor.py`, `views/overview.py`, `views/chronic_loop_view.py`, `views/resolution_audit_view.py`
- **Developer B**: `src/lead_lag.py`, `src/hotspot_predictor.py`, `src/resource_optimizer.py`, `views/lead_lag_view.py`, `views/hotspot_view.py`, `views/optimizer_view.py`, `views/gis_map.py`

## Quickstart

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place raw BBMP grievance data in `data/raw/bbmp_grievances.csv` (and ward boundaries in `data/geojson/bbmp_wards.geojson`).
4. Run unit tests:
   ```bash
   python -m unittest discover -s tests -v
   ```
5. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   *(Tip: Check **"Use synthetic demo dataset"** in the sidebar to preview every page before loading the full CSV.)*
