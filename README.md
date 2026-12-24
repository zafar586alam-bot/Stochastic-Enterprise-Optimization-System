# Stochastic Enterprise Decision & Resource Optimization System

### Probabilistic Forecasting | Deep Learning | Stochastic Programming | Risk Optimization | Prescriptive Analytics

An end-to-end, research-grade enterprise decision-making platform that integrates statistical/ML/deep learning forecasting, Monte Carlo & CVAE scenario generation, and mixed-integer stochastic mathematical programming (Expected Value, CVaR, Chance-Constrained, Robust, and Distributionally Robust Optimization) using open-source solvers (HiGHS, PyTorch, SciPy).

---

## Research Question
> **Can a hybrid system combining deep learning-based uncertainty estimation and mathematical stochastic optimization produce better, more robust, and more cost-efficient enterprise decisions than traditional deterministic optimization and conventional forecasting-based decision systems?**

## Key Experimental Findings (Out-of-Sample on Held-Out Scenarios)
- **Risk-Aware Optimization Outperforms Deterministic Baselines**: Two-stage `CVaR_95` stochastic optimization reduced out-of-sample expected cost by **49.5%** (\$27,086.59 vs. \$53,626.36), reduced tail risk (`CVaR-95`) by **64.4%** (\$32,059.64 vs. \$90,111.85), and raised fill rate from **91.70%** to **99.82%**.
- **Forecasting Accuracy vs. Calibration**: On a 365-day seasonal dataset, classical `ExponentialSmoothing` achieved the lowest point RMSE (`7.087`), while `QuantileGRU` (`1.43%` calibration error) and `DeepEnsemble` (`2.86%` calibration error) achieved the best-calibrated 90% prediction intervals.
- **Ablation Evidence**: Removing CVaR risk penalization increased out-of-sample expected cost by **48.4%**; removing cross-product correlation increased it by **52.6%**; removing stochasticity (deterministic baseline) increased it by **98.0%**.

---

## Key Features
- **12 Forecasting Models**: `SeasonalNaive`, `MovingAverage`, `ExponentialSmoothing`, `ARIMA`, `RandomForest`, `GradientBoosting`, `XGBoost`, `LSTM`, `GRU`, `Transformer`, `QuantileGRU` (Pinball loss), and `DeepEnsemble` (epistemic vs. aleatoric uncertainty).
- **5 Scenario Generators**: Independent sampling, correlated multivariate sampling, Gaussian copula with lognormal marginals, historical residual bootstrap, and Conditional Variational Autoencoder (`CVAE`).
- **7 Optimization Modes**: Deterministic, Two-Stage Stochastic EV (SAA), CVaR (Rockafellar-Uryasev MILP), Exact MILP Chance-Constrained, Box-Budget Robust, Total-Variation/Wasserstein DRO, and Multi-Stage approximation.
- **Out-of-Sample Simulator & Stress Testing**: Evaluates fixed first-stage policies on unseen test scenarios and 5 adverse stress regimes.
- **9-Page Streamlit Dashboard**: Interactive executive overview, data management, forecasting, scenario simulation, optimization configuration, results, risk analysis, research laboratory, and downloadable executive recommendations.

---

## Installation & Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install open-source dependencies
pip install -r requirements.txt

# 3. Run automated test suite (8/8 tests)
pytest

# 4. Run all research experiments (Experiments A-G -> reports/tables & reports/figures)
python -m src.experiments.run_experiments

# 5. Launch the 9-page interactive dashboard
streamlit run app/streamlit_app.py
```

---

## Project Structure
```text
stochastic optimization folder/
├── app/                     # 9-page Streamlit enterprise dashboard
├── configs/                 # YAML configuration (seed, enterprise, forecasting, optimization)
├── data/                    # Synthetic & external datasets
├── docs/                    # Mathematical foundations, architecture, data dictionary, guides
├── reports/
│   ├── figures/             # Generated PNG visualizations
│   ├── tables/              # Experimental CSV tables (Experiments A-G)
│   └── research_report.md   # Full academic research report
├── src/
│   ├── data/                # Synthetic generator, loaders, validation, preprocessing
│   ├── statistics/          # MLE distribution fitting, Bayes update, ADF, DM/KS tests
│   ├── features/            # Lag, rolling, calendar, and sequence window builders
│   ├── forecasting/         # Statistical, ML, DL, and probabilistic forecasters
│   ├── scenarios/           # Monte Carlo, copula, bootstrap, CVAE generators
│   ├── optimization/        # Deterministic, Stochastic EV, CVaR, CC, Robust, DRO, MultiStage
│   ├── simulation/          # Out-of-sample recourse simulator & stress testing
│   ├── evaluation/          # Forecasting, optimization, and risk metrics
│   ├── experiments/         # Experiment runner (A-G), sensitivity, ablation
│   └── visualization/       # Matplotlib & Plotly figure generators
└── tests/                   # Pytest unit and end-to-end integration tests
```

---

## Documentation
- [Mathematical Foundations](docs/MATHEMATICAL_FOUNDATIONS.md)
- [Research Report](reports/research_report.md)
- [System Architecture](docs/PROJECT_ARCHITECTURE.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md)
- [Installation Guide](docs/INSTALLATION_GUIDE.md)
- [User Guide](docs/USER_GUIDE.md)
