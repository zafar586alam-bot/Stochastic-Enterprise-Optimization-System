# System Architecture

The system follows a modular, layered architecture separating data engineering, statistical/ML/DL forecasting, scenario generation, mathematical optimization, out-of-sample simulation, and interactive decision support.

```
[Data Layer: src/data/]
  ├── Synthetic Enterprise Generator (reproducible seed)
  ├── External Downloaders (UCI Online Retail) & Custom CSV Loader
  └── Schema Validation & Chronological Splitting
        │
        ▼
[Forecasting Layer: src/forecasting/ + src/features/]
  ├── Classical: SeasonalNaive, MovingAverage, ExponentialSmoothing, ARIMA
  ├── ML: RandomForest, GradientBoosting, XGBoost
  ├── Deep Learning: LSTM, GRU, Transformer (PyTorch CPU)
  └── Probabilistic: QuantileGRU (Pinball Loss), DeepEnsemble (Epistemic + Aleatoric)
        │
        ▼
[Scenario Generation Layer: src/scenarios/]
  ├── Independent & Correlated Multivariate Sampling
  ├── Gaussian Copula + Lognormal Marginals
  ├── Historical Residual Bootstrap
  └── Conditional Variational Autoencoder (CVAE)
        │
        ▼
[Optimization Engine: src/optimization/] (HiGHS MILP via SciPy)
  ├── Deterministic Baseline
  ├── Two-Stage Stochastic Programming (EV / SAA)
  ├── Risk-Aware CVaR Optimization (Rockafellar-Uryasev)
  ├── Exact MILP Chance-Constrained Optimization
  ├── Robust Optimization & Distributionally Robust Optimization (DRO)
  └── Multi-Stage Approximation
        │
        ▼
[Evaluation & Simulation: src/simulation/ + src/experiments/]
  ├── Out-of-Sample Recourse Simulator
  ├── Stress Testing (Demand Shocks, Supply Disruptions, Cost Surges)
  └── Experiments A–G, Sensitivity & Ablation Studies
        │
        ▼
[Presentation Layer: app/]
  └── 9-Page Interactive Streamlit + Plotly Dashboard
```
