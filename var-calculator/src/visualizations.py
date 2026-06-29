"""
visualizations.py
-------------------
Produces the key charts for the VaR project README / portfolio writeup:

1. Return distribution with VaR & CVaR cutoffs marked
2. Rolling VaR over time with actual breaches highlighted
3. Method comparison bar chart (Historical vs Parametric vs Monte Carlo vs CVaR)
4. Diversification benefit chart (individual vs portfolio VaR)
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid")


def plot_return_distribution(portfolio_returns, var_amount, cvar_amount, portfolio_value, confidence=0.95, save_path=None):
    var_return = -var_amount / portfolio_value
    cvar_return = -cvar_amount / portfolio_value

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.histplot(portfolio_returns, bins=60, kde=True, ax=ax, color="#4C72B0", alpha=0.6)

    ax.axvline(var_return, color="#DD8452", linestyle="--", linewidth=2,
               label=f"VaR @ {int(confidence*100)}% = {var_return:.2%}")
    ax.axvline(cvar_return, color="#C44E52", linestyle="--", linewidth=2,
               label=f"CVaR (Expected Shortfall) = {cvar_return:.2%}")

    ax.set_title(f"Portfolio Daily Return Distribution with VaR & CVaR Thresholds", fontsize=13, fontweight="bold")
    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Frequency")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_rolling_backtest(backtest_df, save_path=None):
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(backtest_df.index, backtest_df["actual_return"], color="#4C72B0",
            linewidth=1, alpha=0.8, label="Actual Daily Return")
    ax.plot(backtest_df.index, backtest_df["var_threshold_return"], color="#DD8452",
            linewidth=1.5, linestyle="--", label="Rolling 95% VaR Threshold")

    breaches = backtest_df[backtest_df["breach"]]
    ax.scatter(breaches.index, breaches["actual_return"], color="#C44E52",
               s=40, zorder=5, label=f"Breaches (n={len(breaches)})")

    ax.set_title("Rolling VaR Backtest: Actual Returns vs. VaR Threshold", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Return")
    ax.legend(loc="lower left", frameon=True)
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_method_comparison(summary_df, save_path=None):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    value_col = [c for c in summary_df.columns if c != "Method"][0]

    bars = ax.bar(summary_df["Method"], summary_df[value_col], color=colors)
    ax.bar_label(bars, fmt="₹%.0f", padding=3, fontsize=9)

    ax.set_title("VaR Method Comparison", fontsize=13, fontweight="bold")
    ax.set_ylabel(value_col)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_diversification_benefit(div_dict, save_path=None):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    individual = div_dict["individual_vars"]
    labels = list(individual.keys()) + ["Naive Sum", "Diversified\n(Actual Portfolio)"]
    values = list(individual.values()) + [div_dict["naive_sum_var"], div_dict["diversified_var"]]
    colors = ["#8C9EB2"] * len(individual) + ["#DD8452", "#55A868"]

    bars = ax.bar(labels, values, color=colors)
    ax.bar_label(bars, fmt="₹%.0f", padding=3, fontsize=9)

    benefit_pct = div_dict["diversification_benefit_pct"]
    ax.set_title(f"Diversification Benefit: {benefit_pct:.1f}% VaR Reduction", fontsize=13, fontweight="bold")
    ax.set_ylabel("VaR (₹)")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
