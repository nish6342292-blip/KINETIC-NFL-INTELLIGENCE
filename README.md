# 🏈 KINET!C — NFL Intelligence Arena

**THINK IN MOTION. DISCOVER THE MECHANICS. EVALUATE THE EVIDENCE.**

KINET!C is an experimental NFL player-intelligence platform combining tracking-data engineering, biomechanics, machine learning research and interactive **live 3D visualization**.

> **Current status:** Research prototype with a synthetic **live 3D dashboard** (playback, scrubbing, camera presets, frame-synced stats) plus an upload-driven temporal model evaluation studio. No real NFL data is bundled; researchers must supply data they are licensed to use.

## What is included now

- Streamlit command-center dashboard.
- **3D Live Dashboard** powered by Three.js:
  - Play / pause / reset playback
  - Frame scrubber and variable playback speed
  - Camera presets (isometric, sideline, end zone, top-down)
  - Player trails, capsules, labels, and goal posts
  - Live per-player speed / acceleration / braking stats synced to the current frame
- Synthetic player tracking generator for safe demos.
- Reusable tracking feature engineering: speed, acceleration, braking and turning.
- Plotly motion-analysis charts.
- Initial automated tests and GitHub Actions workflow.
- CSV export of the synthetic tracking and feature data.
- CSV upload with tracking schema normalization and a data-quality report.
- Model Studio comparing a median baseline, Random Forest and Gradient Boosting on a future-only temporal holdout.
- Holdout MAE, RMSE, R², bootstrap MAE intervals, permutation importance and residual exports.

## Research foundation

The companion research project investigates whether Combine route-transition braking mechanics are associated with later NFL receiving separation. Its findings are observational, not causal. Any previously reported research statistics belong to that separate analysis and are not recomputed by this demo application.

## Run locally (Windows PowerShell)

```powershell
git clone https://github.com/nish6342292-blip/KINETIC-NFL-INTELLIGENCE.git
cd KINETIC-NFL-INTELLIGENCE
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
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
  data_io.py
  modeling.py
tests/
  test_features.py
.github/workflows/tests.yml
requirements.txt
```

## Reproducible CLI analysis

```powershell
python scripts/run_analysis.py --input .\data\research.csv --target separation --time week --features median_peak_speed,median_p90_braking
```

The command writes metrics, future-holdout predictions, permutation importance and run metadata under `artifacts/analysis`.

## Data and responsible use

- Synthetic demo rows are generated locally and are not NFL observations.
- Do not commit licensed, restricted, personally identifying or otherwise non-redistributable data.
- Obtain real tracking data from its official source and follow the applicable license and competition rules.
- Keep player-level conclusions appropriately uncertain; small samples and noisy outcomes require careful validation.

## Roadmap

1. Connect a documented, licensed NFL tracking and outcome dataset.
2. Reproduce the research notebook end-to-end inside this repository.
3. Add grouped player-level bootstrap and nested temporal validation.
4. Expand the 3D arena with tactical overlays and play diagrams.
5. Add API/database services and one-click deployment.
6. Add a model card, data card and experiment registry.

## Disclaimer

KINET!C is an analytics and research prototype, not an official NFL product, medical tool, or guaranteed scouting decision system.
