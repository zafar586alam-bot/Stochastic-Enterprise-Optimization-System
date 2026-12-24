"""Publication-quality Matplotlib and Plotly visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_research_figures(
    figures_dir: Path,
    exp_a: pd.DataFrame,
    exp_b: pd.DataFrame,
    exp_d_risk: pd.DataFrame,
    exp_e: pd.DataFrame,
    exp_f: pd.DataFrame,
) -> None:
    """Generate and save PNG figures for the research report."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Forecasting RMSE Comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    df_a = exp_a.sort_values("rmse", ascending=True)
    ax.barh(df_a["model"], df_a["rmse"], color="#2b5c8f")
    ax.set_xlabel("RMSE (units/day)")
    ax.set_title("Experiment A: Forecasting Model RMSE Comparison")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_forecasting_rmse.png", dpi=150)
    plt.close(fig)

    # 2. Optimization OOS Expected Cost vs CVaR-95
    fig, ax = plt.subplots(figsize=(9, 5))
    df_b = exp_b[exp_b["is_feasible"]].copy()
    x = range(len(df_b))
    width = 0.38
    ax.bar([i - width / 2 for i in x], df_b["oos_expected_cost"], width=width, label="OOS Expected Cost", color="#3b82f6")
    ax.bar([i + width / 2 for i in x], df_b["oos_cvar_95"], width=width, label="OOS CVaR (95%)", color="#ef4444")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df_b["policy"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Total Cost ($)")
    ax.set_title("Experiment B: Out-of-Sample Expected Cost vs. CVaR-95")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_optimization_comparison.png", dpi=150)
    plt.close(fig)

    # 3. CVaR Risk-Aversion Pareto Frontier
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(exp_d_risk["oos_expected_cost"], exp_d_risk["oos_cvar_95"], marker="o", linewidth=2, color="#0f766e")
    for _, row in exp_d_risk.iterrows():
        ax.annotate(f"λ={row['cvar_lambda']:.2f}", (row["oos_expected_cost"], row["oos_cvar_95"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Out-of-Sample Expected Cost ($)")
    ax.set_ylabel("Out-of-Sample CVaR-95 ($)")
    ax.set_title("Experiment D: Cost vs. Tail-Risk (CVaR-95) Pareto Frontier")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_cvar_pareto.png", dpi=150)
    plt.close(fig)

    # 4. Stress Testing Fill Rate across Regimes
    fig, ax = plt.subplots(figsize=(9, 4.8))
    piv = exp_e.pivot(index="regime", columns="policy", values="fill_rate_pct")
    piv.plot(kind="bar", ax=ax)
    ax.set_ylabel("Fill Rate (%)")
    ax.set_title("Experiment E: Service Level Under Stress Regimes")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_stress_testing.png", dpi=150)
    plt.close(fig)

    # 5. Scalability Runtime vs Scenario Count
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(exp_f["n_scenarios"], exp_f["ev_solve_time_sec"], marker="s", label="Stochastic EV")
    ax.plot(exp_f["n_scenarios"], exp_f["cvar_solve_time_sec"], marker="o", label="CVaR-95 MILP")
    ax.set_xlabel("Number of Monte Carlo Scenarios")
    ax.set_ylabel("Solver Runtime (seconds)")
    ax.set_title("Experiment F: Computational Scalability with Scenario Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_scalability.png", dpi=150)
    plt.close(fig)
