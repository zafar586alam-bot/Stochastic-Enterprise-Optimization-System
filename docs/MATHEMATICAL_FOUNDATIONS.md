# Mathematical Foundations

This document provides a rigorous, educational reference for the mathematical, statistical, machine learning, and optimization methods implemented in the **Stochastic Enterprise Decision & Resource Optimization System**.

---

## 1. Probability, Statistics, and Uncertainty Modeling

### 1.1 Maximum Likelihood Estimation (MLE) & Distribution Fitting
- **Problem**: Demand and lead-time uncertainty must be parameterized from historical observations $y_1, \dots, y_T$.
- **Formulation**: Given a parametric family $p(y \mid \theta)$, MLE finds $\hat{\theta} = \arg\max_\theta \sum_{t=1}^T \log p(y_t \mid \theta)$. We fit **Normal**, **Lognormal**, **Exponential**, and **Poisson** distributions and select the best fit via Akaike Information Criterion ($\text{AIC} = 2k - 2\ell(\hat{\theta})$) and Kolmogorov-Smirnov (KS) goodness-of-fit tests.
- **Python Implementation**: `src/statistics/distributions.py` (`fit_distributions`, `fit_best_distribution`).

### 1.2 Bayesian Updating
- **Problem**: Updating demand mean beliefs as new observations arrive.
- **Formulation**: With conjugate Normal prior $\mu \sim \mathcal{N}(\mu_0, \sigma_0^2)$ and $n$ observations with known variance $\sigma^2$ and sample mean $\bar{y}$:
  $$\sigma_{\text{post}}^2 = \left(\frac{1}{\sigma_0^2} + \frac{n}{\sigma^2}\right)^{-1}, \qquad \mu_{\text{post}} = \sigma_{\text{post}}^2 \left(\frac{\mu_0}{\sigma_0^2} + \frac{n \bar{y}}{\sigma^2}\right)$$
- **Python Implementation**: `src/statistics/distributions.py` (`bayesian_normal_update`).

---

## 2. Probabilistic Forecasting & Uncertainty Decomposition

### 2.1 Pinball Loss & Quantile Regression
- **Problem**: Point forecasts ($\mathbb{E}[Y \mid X]$) ignore asymmetry and tail risk.
- **Formulation**: For quantile level $\alpha \in (0, 1)$, the pinball loss is:
  $$L_\alpha(y, \hat{y}_\alpha) = \max\big(\alpha(y - \hat{y}_\alpha),\; (\alpha - 1)(y - \hat{y}_\alpha)\big)$$
- **Python Implementation**: `src/forecasting/probabilistic_models.py` (`QuantileGRUForecaster`).

### 2.2 Aleatoric vs. Epistemic Uncertainty (Deep Ensembles)
- **Aleatoric uncertainty**: Irreducible data noise inherent in demand (captured by residual variance or multi-quantile spread).
- **Epistemic uncertainty**: Model uncertainty due to finite training data (captured by the variance across $M$ independently initialized neural networks in `DeepEnsembleForecaster`):
  $$\sigma_{\text{total}}^2 = \sigma_{\text{epistemic}}^2 + \sigma_{\text{aleatoric}}^2 = \text{Var}_{m=1}^M(\hat{y}^{(m)}) + \frac{1}{M}\sum_{m=1}^M \hat{\sigma}_m^2$$

---

## 3. Enterprise Optimization Problem Formulation

### Sets & Indices
- $p \in \mathcal{P}$: Products ($|\mathcal{P}| = P$)
- $w \in \mathcal{W}$: Warehouses ($|\mathcal{W}| = W$)
- $k \in \mathcal{K}$: Suppliers ($|\mathcal{K}| = K$)
- $m \in \mathcal{M}$: Geographical markets ($|\mathcal{M}| = M$)
- $s \in \mathcal{S}$: Uncertainty scenarios with probability $\pi_s$ ($\sum_{s \in \mathcal{S}} \pi_s = 1$)

### First-Stage Decisions (Here-and-Now)
- $y_k \in \{0, 1\}$: Binary supplier selection decision.
- $q_{k,p,w} \ge 0$: Procurement quantity of product $p$ from supplier $k$ shipped to warehouse $w$.
- $r_{p,w} \ge 0$: Safety stock reserved at warehouse $w$ for product $p$.

### Second-Stage Recourse Decisions (Wait-and-See, per Scenario $s$)
- $x_{s,p,w,m} \ge 0$: Shipment of product $p$ from warehouse $w$ to market $m$.
- $e_{s,p,m} \ge 0$: Emergency procurement of product $p$ for market $m$.
- $u_{s,p,m} \ge 0$: Unmet demand (shortage) of product $p$ in market $m$.
- $I_{s,p,w}^+ \ge 0$: Excess/leftover inventory at warehouse $w$.

### Constraints
1. **Supplier Capacity & Minimum Order Quantity (MOQ)**:
   $$m_k y_k \le \sum_{p,w} q_{k,p,w} \le C_k^{\text{sup}} y_k \qquad \forall k \in \mathcal{K}$$
2. **Warehouse Storage Capacity**:
   $$\sum_p v_p \left(\sum_k q_{k,p,w} + r_{p,w}\right) \le C_w^{\text{wh}} \qquad \forall w \in \mathcal{W}$$
3. **First-Stage Budget**:
   $$\sum_k F_k y_k + \sum_{k,p,w} (c_{k,p}^{\text{pur}} + t_{k,w}^{\text{sw}}) q_{k,p,w} + \sum_{p,w} h_p r_{p,w} \le B$$
4. **Scenario Inventory Flow Conservation** (with random supplier availability $a_{s,k} \in [0, 1]$):
   $$\sum_m x_{s,p,w,m} + I_{s,p,w}^+ = \sum_k a_{s,k} q_{k,p,w} + r_{p,w} \qquad \forall s, p, w$$
5. **Scenario Market Demand Balance**:
   $$\sum_w x_{s,p,w,m} + e_{s,p,m} + u_{s,p,m} = D_{s,p,m} \qquad \forall s, p, m$$

---

## 4. Optimization Paradigms

### 4.1 Deterministic Optimization Baseline
Replaces random variables with point estimates ($\hat{D}_{p,m}$, $a_k = 1$).
- **Limitation**: Suffers from the *flaw of averages*—ignores tail demand spikes and supplier disruptions, leading to severe stockouts or emergency costs out-of-sample.
- **Implementation**: `src/optimization/deterministic.py`.

### 4.2 Two-Stage Stochastic Programming (Sample Average Approximation)
$$\min_{y, q, r} \; \mathbb{E}_{\xi}[L(y, q, r, \xi)] \approx \sum_{s=1}^S \pi_s L_s$$
- **Derivation**: Replaces the continuous expectation over $\xi$ with a finite Monte Carlo sample of size $S$ (Sample Average Approximation, SAA).
- **Implementation**: `src/optimization/stochastic.py`, `src/optimization/solver_core.py`.

### 4.3 Conditional Value at Risk (CVaR) Optimization
- **Problem**: Expected-value optimization is risk-neutral and may accept catastrophic tail losses.
- **Formulation (Rockafellar & Uryasev, 2000)**:
  $$\text{CVaR}_\alpha(L) = \min_{\eta \in \mathbb{R}} \left[ \eta + \frac{1}{1-\alpha} \mathbb{E}\big[(L - \eta)^+\big] \right]$$
  Linearized in MILP using auxiliary variables $\eta \in \mathbb{R}$ and $\nu_s \ge 0$ with $\nu_s \ge L_s - \eta$:
  $$\min \; (1 - \lambda)\sum_s \pi_s L_s + \lambda \left(\eta + \frac{1}{1-\alpha}\sum_s \pi_s \nu_s\right)$$
- **Numerical Example**: If $S=20$ equally likely scenarios have sorted costs where the top scenario is \$150,000, $\text{VaR}_{0.95}$ is the 95th percentile and $\text{CVaR}_{0.95}$ is the average of the worst $5\%$ of outcomes. Setting $\lambda = 0.50$ balances expected cost against tail-risk protection.
- **Implementation**: `src/optimization/cvar.py`.

### 4.4 Chance-Constrained Optimization
- **Formulation**:
  $$\mathbb{P}\left(\sum_{p,m} u_{s,p,m} \le (1 - \text{SL}_{\text{target}})\sum_{p,m} D_{s,p,m}\right) \ge 1 - \epsilon$$
  Linearized exactly via binary violation indicators $z_s \in \{0, 1\}$ and Big-$M_s = \sum_{p,m} D_{s,p,m}$:
  $$\sum_{p,m} u_{s,p,m} \le (1 - \text{SL}_{\text{target}})\sum_{p,m} D_{s,p,m} + M_s z_s, \qquad \sum_s \pi_s z_s \le \epsilon$$
- **Implementation**: `src/optimization/chance_constraints.py`.

### 4.5 Robust Optimization
- **Formulation**: Optimizes against a budgeted box uncertainty set $\mathcal{U}(\Gamma)$:
  $$D^{\text{rob}}_{p,m} = \bar{D}_{p,m} + \Gamma \sigma_{p,m}, \qquad a_k^{\text{rob}} = Q_{0.10}(a_k)$$
- **Limitation**: Can be overly conservative if $\Gamma$ is large, increasing holding/disposal costs in normal regimes.
- **Implementation**: `src/optimization/robust.py`.

### 4.6 Distributionally Robust Optimization (DRO)
- **Formulation**: Protects against distributional shift within a Total-Variation / Wasserstein ambiguity ball $\mathcal{B}_\rho(\hat{\mathbb{P}})$:
  $$\sup_{\mathbb{Q} \in \mathcal{B}_\rho(\hat{\mathbb{P}})} \mathbb{E}_{\mathbb{Q}}[L] = (1 - \rho)\mathbb{E}_{\hat{\mathbb{P}}}[L] + \rho \, \text{CVaR}_{1-\rho}(L)$$
- **Implementation**: `src/optimization/distributionally_robust.py`.
