# User Guide

## 1. Run the Complete Research Experiment Suite (Experiments A–G)
```powershell
python -m src.experiments.run_experiments
```
Outputs are saved automatically to:
- `reports/tables/` (CSV tables for Experiments A–G)
- `reports/figures/` (PNG charts)
- `reports/experiment_results/run_metadata.json`

## 2. Launch the Interactive Streamlit Dashboard
```powershell
streamlit run app/streamlit_app.py
```

## 3. Run Automated Tests
```powershell
pytest
```
