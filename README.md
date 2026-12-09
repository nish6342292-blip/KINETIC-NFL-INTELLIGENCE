# 🏈 KINET!C — NFL Intelligence Arena

**THINK IN MOTION. DISCOVER THE MECHANICS. EVALUATE THE EVIDENCE.**

KINET!C is an experimental NFL player-intelligence platform combining tracking-data engineering, biomechanics, machine learning research and interactive 3D visualization.

> **Current status:** Foundation release. The dashboard uses clearly labeled synthetic demonstration data. Real NFL tracking data has not yet been connected in this repository.

## What is included now

- Streamlit command-center dashboard.
- Interactive 3D field scene using Three.js.
- Synthetic player tracking generator for safe demos.
- Reusable tracking feature engineering: speed, acceleration, braking and turning.
- Plotly motion-analysis charts.
- Initial automated tests and GitHub Actions workflow.
- CSV export of the synthetic tracking and feature data.

## Research foundation

The companion research project investigates whether Combine route-transition braking mechanics are associated with later NFL receiving separation. Its findings are observational, not causal. Any previously reported research statistics belong to that separate analysis and are not recomputed by this demo application.

## Run locally (Windows PowerShell)

```powershell
git clone https://github.com/nish6342292-blip/KINETIC-NFL-INTELLIGENCE.git
cd KINETIC-NFL-INTELLIGENCE
py -3.11 -m venv .venv
..venvScriptsActivate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation for this terminal, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Project layout

```text
app.py
src/
  __init__.py
  demo_data.py
  features.py
tests/
  test_features.py
.github/workflows/tests.yml
requirements.txt
```

## Data and responsible use

- Synthetic demo rows are generated locally and are not NFL observations.
- Do not commit licensed, restricted, personally identifying or otherwise non-redistributable data.
- Obtain real tracking data from its official source and follow the applicable license and competition rules.
- Keep player-level conclusions appropriately uncertain; small samples and noisy outcomes require careful validation.

## Roadmap

1. Harden data ingestion and schema validation.
2. Add reproducible biomechanics and quality-control reports.
3. Add temporal model evaluation and uncertainty analysis.
4. Expand the 3D arena with playback, player selection and tactical overlays.
5. Add API/database services and deployment configuration.
6. Run the complete test suite and document verified results.

## Disclaimer

KINET!C is an analytics and research prototype, not an official NFL product, medical tool, or guaranteed scouting decision system.
