# Stochastic Enterprise Decision & Resource Optimization Under Demand and Supply Uncertainty: An Experimental Study

## Abstract
Enterprise supply-chain and resource allocation decisions are routinely made under uncertain customer demand, variable purchasing prices, transportation cost shocks, and stochastic supplier disruptions. Traditional deterministic optimization relies on point forecasts and nominal capacities, exposing organizations to severe stockouts and tail-risk losses. This study implements and evaluates an end-to-end **Stochastic Enterprise Decision & Resource Optimization System** combining classical statistical forecasting, machine learning, deep learning (LSTM, GRU, Transformer, QuantileGRU, Deep Ensembles), Monte Carlo and Conditional Variational Autoencoder (CVAE) scenario generation, and mixed-integer linear stochastic programming (Expected Value, Conditional Value at Risk, Chance-Constrained, Robust, and Distributionally Robust Optimization) solved via the open-source HiGHS solver. Using a reproducible multi-product, multi-warehouse, multi-supplier, multi-market enterprise benchmark evaluated strictly out-of-sample on held-out test scenarios, we find that: (1) on a 365-day seasonal series, classical Holt-Winters Exponential Smoothing achieves the lowest point RMSE (7.087), whereas Deep Learning (`QuantileGRU` and `DeepEnsemble`) achieves superior 90% prediction interval calibration (calibration errors of 1.43% and 2.86%, respectively); (2) two-stage CVaR-95 stochastic optimization reduces out-of-sample expected cost by **49.5%** (\$27,086.59 vs. \$53,626.36) and CVaR-95 tail cost by **64.4%** (\$32,059.64 vs. \$90,111.85) relative to deterministic optimization; and (3) ablation and stress-testing experiments confirm that CVaR risk penalization and cross-product correlation modeling are the primary drivers of out-of-sample resilience.

---

## 1. Introduction & Business Problem
Organizations managing multi-product inventories across regional warehouses and unreliable suppliers face coupled *here-and-now* decisions (supplier contracting, procurement quantities, safety stock allocation) and *wait-and-see* recourse decisions (warehouse-to-market shipments, emergency procurement, shortage penalties). Optimizing against a single point forecast ignores asymmetric shortage penalties and supplier outages.

**Central Research Question**: *Can a hybrid system combining deep learning-based uncertainty estimation and mathematical stochastic optimization produce better, more robust, and more cost-efficient enterprise decisions than traditional deterministic optimization and conventional forecasting-based decision systems?*

---

## 2. Literature Review
1. **Two-Stage Stochastic Programming & SAA**: Birge, J. R., & Louveaux, F. (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer. Shapiro, A., Dentcheva, D., & Ruszczyński, A. (2021). *Lectures on Stochastic Programming* (3rd ed.). SIAM.
2. **Conditional Value at Risk (CVaR)**: Rockafellar, R. T., & Uryasev, S. (2000). "Optimization of conditional value-at-risk." *Journal of Risk*, 2(3), 21–41.
3. **Robust Optimization**: Bertsimas, D., & Sim, M. (2004). "The price of robustness." *Operations Research*, 52(1), 35–53.
4. **Distributionally Robust Optimization**: Esfahani, P. M., & Kuhn, D. (2018). "Data-driven distributionally robust optimization using the Wasserstein metric." *Mathematical Programming*, 171, 115–166.
5. **Deep Ensembles & Uncertainty**: Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). "Simple and scalable predictive uncertainty estimation using deep ensembles." *NeurIPS*, 30.
6. **Sequence Forecasting**: Hochreiter, S., & Schmidhuber, J. (1997). "Long short-term memory." *Neural Computation*, 9(8); Vaswani, A., et al. (2017). "Attention is all you need." *NeurIPS*, 30.

---

## 3. System Architecture & Methodology
The modular pipeline (`src/`) comprises:
- **Data Layer (`src/data/`)**: Reproducible synthetic enterprise generator (5 products, 3 warehouses, 4 suppliers, 4 markets, 365 daily observations), schema validation, and chronological train/val/test splitting (70% / 15% / 15%).
- **Forecasting (`src/forecasting/`)**: 12 models spanning statistical (`SeasonalNaive`, `MovingAverage`, `ExponentialSmoothing`, `ARIMA`), ML (`RandomForest`, `GradientBoosting`, `XGBoost`), Deep Learning (`LSTM`, `GRU`, `Transformer`), and Probabilistic (`QuantileGRU`, `DeepEnsemble`).
- **Scenario Generation (`src/scenarios/`)**: `independent`, `correlated` multivariate, Gaussian `copula`, historical residual `bootstrap`, and `cvae`.
- **Optimization Engine (`src/optimization/`)**: Exact sparse MILPs solved via SciPy/HiGHS (`Deterministic`, `Stochastic_EV`, `CVaR`, `ChanceConstrained`, `Robust`, `DRO`).
- **Out-of-Sample Simulator (`src/simulation/`)**: Evaluates fixed first-stage decisions on 200 unseen held-out test scenarios and 5 stress-test regimes.

---

## 4. Experimental Results

### 4.1 Experiment A: Forecasting Comparison
| Model | MAE | RMSE | Pinball Loss | 90% PI Coverage (%) | Calibration Error (%) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| ExponentialSmoothing | 5.409 | 7.087 | 1.767 | 98.57 | 8.57 | 0.681 |
| RandomForest | 5.574 | 7.702 | 1.947 | 67.14 | 22.86 | 4.171 |
| Transformer | 6.228 | 8.075 | 1.908 | 94.29 | 4.29 | 7.167 |
| XGBoost | 6.118 | 8.083 | 2.265 | 51.43 | 38.57 | 1.349 |
| GRU | 6.504 | 8.355 | 1.980 | 94.29 | 4.29 | 7.467 |
| ARIMA | 6.464 | 8.384 | 2.020 | 97.14 | 7.14 | 1.354 |
| DeepEnsemble | 6.678 | 8.548 | 2.026 | 92.86 | 2.86 | 27.760 |
| QuantileGRU | 6.666 | 8.558 | 2.036 | 91.43 | 1.43 | 7.550 |

**Finding**: Classical `ExponentialSmoothing` achieves the lowest point RMSE (`7.087`) on this 365-day seasonal dataset, demonstrating that deep learning does not automatically dominate point accuracy on small-to-medium tabular/time-series data. However, `QuantileGRU` (`1.43%` error) and `DeepEnsemble` (`2.86%` error) provide the best-calibrated 90% prediction intervals, whereas tree-based ML models severely under-cover (`51.4%–67.1%`).

![Forecasting RMSE](../reports/figures/fig1_forecasting_rmse.png)

### 4.2 Experiment B: Optimization Mode Comparison (Out-of-Sample)
| Policy | OOS Expected Cost (\$) | OOS CVaR-95 (\$) | OOS Worst-Case (\$) | Fill Rate (%) | Stockout Rate (%) | Solve Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic (ARIMA) | 58,583.23 | 95,167.59 | 98,843.81 | 90.29 | 100.0 | 0.0161 |
| Deterministic (DL) | 53,626.36 | 90,111.85 | 93,757.10 | 91.70 | 99.0 | 0.0128 |
| Stochastic_EV (ARIMA) | 43,255.13 | 76,731.78 | 80,259.86 | 93.96 | 95.0 | 1.7796 |
| Stochastic_EV (DL) | 40,197.58 | 73,087.58 | 76,595.84 | 94.81 | 87.0 | 1.8154 |
| **CVaR_95 (DL)** | **27,086.59** | **32,059.64** | **34,444.01** | **99.82** | **31.0** | 2.7324 |
| ChanceConstrained (eps=0.05) | 40,197.58 | 73,087.58 | 76,595.84 | 94.81 | 87.0 | 2.5299 |
| Robust (Gamma=1.5) | 28,905.71 | 49,145.13 | 52,094.50 | 97.84 | 51.5 | 0.0127 |
| DRO (rho=0.15) | 34,293.28 | 63,073.76 | 66,462.51 | 96.20 | 68.0 | 2.1905 |

![Optimization Comparison](../reports/figures/fig2_optimization_comparison.png)

### 4.3 Experiment C: Scenario Generation Comparison
`correlated` sampling achieved the lowest mean relative error (`0.1047`), best standard deviation ratio (`0.9282`), lowest KS statistic (`0.2003`), and highest 95th-percentile tail ratio (`0.8795`). `copula` achieved the lowest correlation Frobenius error (`0.2673`). `cvae` exhibited variance compression (`std_ratio=0.3619`) on the 365-day training set, highlighting the data-efficiency trade-off of generative neural models on short histories.

### 4.4 Experiment D & E: Risk Pareto & Stress Testing
- Sweeping CVaR weight $\lambda \in [0, 1]$ shows $\lambda=0.25$ minimizes OOS expected cost (\$26,088.57) and CVaR-95 (\$31,017.98), while $\lambda=0.50$ maximizes fill rate (99.82%).
- Under a **+30% Demand Shock**, Deterministic (DL) cost surges to \$126,057.62 (fill rate 81.29%), whereas CVaR-95 (DL) limits expected cost to \$54,910.21 (fill rate 94.00%).

### 4.5 Experiment F & G: Scalability & Ablation Study
- **Scalability**: CVaR-95 MILP runtime scales from 0.211s (50 scenarios) to 10.111s (500 scenarios), while OOS CVaR-95 converges from \$47,711.34 to \$31,595.95.
- **Ablation**: Removing stochasticity increases OOS cost from \$27,086.59 to \$53,626.36 (+98.0%). Removing CVaR increases OOS cost to \$40,197.58 (+48.4%). Removing cross-product correlation increases OOS cost to \$41,329.53 (+52.6%). Replacing DL with ARIMA increases stockout rate from 31.0% to 53.5%.

---

## 5. Limitations & Future Directions
1. **Dataset Scope**: Experiments were executed on a 365-day synthetic enterprise dataset; external M5/UCI datasets require manual/network download and domain mapping.
2. **CVAE Sample Efficiency**: With 365 daily points, the CVAE under-dispersed scenario variance (`std_ratio = 0.3619`); pretraining on larger multi-store datasets (e.g., M5) is a promising extension.
3. **Multi-Stage Scalability**: Full multi-stage stochastic dynamic programming suffers from exponential scenario-tree growth; our rolling two-period approximation balances tractability and non-anticipativity.

---

## 6. Conclusion
Combining probabilistic uncertainty estimation with risk-aware two-stage stochastic optimization (`CVaR_95`) yields substantially lower out-of-sample costs, higher service levels, and dramatically reduced tail risk compared to deterministic and risk-neutral baselines.
