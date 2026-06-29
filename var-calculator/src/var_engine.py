"""
var_engine.py
--------------
Core Value-at-Risk (VaR) calculation engine.

Implements three industry-standard VaR methods:
  1. Historical VaR       - empirical percentile of actual past returns
  2. Parametric VaR       - assumes normal distribution, uses mean/std
  3. Monte Carlo VaR      - simulates many possible future return paths

Also implements:
  - Portfolio-level VaR (using covariance matrix, not naive summation)
  - Conditional VaR / Expected Shortfall (CVaR) - the average loss
    BEYOND the VaR threshold, addressing VaR's main weakness: it tells you
    the cutoff, not how bad things get past that cutoff.

All VaR figures are returned as POSITIVE numbers representing a loss
(e.g. VaR = 50000 means "you could lose ₹50,000"), which is the standard
risk-desk convention, even though the underlying return is negative.
"""

import numpy as np
import pandas as pd
from scipy import stats


class VaRCalculator:
    def __init__(self, prices: pd.DataFrame, weights: dict = None, portfolio_value: float = 1_000_000):
        """
        prices: DataFrame of daily prices, dates as index, tickers as columns
        weights: dict mapping ticker -> portfolio weight (must sum to 1).
                  If None, assumes equal weighting.
        portfolio_value: total ₹/$ value of the portfolio (VaR scales with this)
        """
        self.prices = prices
        self.tickers = list(prices.columns)
        self.returns = prices.pct_change().dropna()
        self.portfolio_value = portfolio_value

        if weights is None:
            n = len(self.tickers)
            self.weights = pd.Series(1 / n, index=self.tickers)
        else:
            self.weights = pd.Series(weights)
            assert abs(self.weights.sum() - 1.0) < 1e-6, "Weights must sum to 1"

        # Portfolio daily returns = weighted sum of asset returns
        self.portfolio_returns = self.returns @ self.weights

    # ------------------------------------------------------------------
    # 1. HISTORICAL VaR
    # ------------------------------------------------------------------
    def historical_var(self, confidence=0.95, horizon_days=1):
        """
        Looks at actual historical portfolio returns and finds the loss
        at the (1-confidence) percentile. No distributional assumption.
        """
        alpha = 1 - confidence
        scaled_returns = self.portfolio_returns * np.sqrt(horizon_days)
        var_return = np.percentile(scaled_returns, alpha * 100)
        var_amount = -var_return * self.portfolio_value
        return max(var_amount, 0)

    # ------------------------------------------------------------------
    # 2. PARAMETRIC (Variance-Covariance) VaR
    # ------------------------------------------------------------------
    def parametric_var(self, confidence=0.95, horizon_days=1):
        """
        Assumes portfolio returns are normally distributed. Uses the
        mean and standard deviation of historical returns plus a
        z-score for the desired confidence level.

        Weakness (worth knowing for interviews): real markets have
        "fat tails" -- extreme moves happen more often than a normal
        distribution predicts. Parametric VaR will tend to UNDERESTIMATE
        risk during volatile/crisis periods.
        """
        mu = self.portfolio_returns.mean()
        sigma = self.portfolio_returns.std()
        z = stats.norm.ppf(1 - confidence)

        horizon_mu = mu * horizon_days
        horizon_sigma = sigma * np.sqrt(horizon_days)

        var_return = horizon_mu + z * horizon_sigma
        var_amount = -var_return * self.portfolio_value
        return max(var_amount, 0)

    # ------------------------------------------------------------------
    # 3. MONTE CARLO VaR
    # ------------------------------------------------------------------
    def monte_carlo_var(self, confidence=0.95, horizon_days=1, n_simulations=10_000, seed=42):
        """
        Simulates n_simulations possible future paths for EACH asset
        (respecting their correlation structure via the covariance
        matrix), combines them into simulated portfolio returns, then
        reads off the loss percentile -- same idea as Historical VaR,
        but on simulated rather than actually-observed data.

        Useful when you don't trust the historical window to contain
        enough "bad days," or want to stress-test hypothetical scenarios.
        """
        rng = np.random.default_rng(seed)

        mu = self.returns.mean().values
        cov = self.returns.cov().values

        # Simulate correlated asset returns over the horizon
        simulated_asset_returns = rng.multivariate_normal(
            mean=mu * horizon_days,
            cov=cov * horizon_days,
            size=n_simulations,
        )
        simulated_portfolio_returns = simulated_asset_returns @ self.weights.values

        alpha = 1 - confidence
        var_return = np.percentile(simulated_portfolio_returns, alpha * 100)
        var_amount = -var_return * self.portfolio_value
        return max(var_amount, 0), simulated_portfolio_returns

    # ------------------------------------------------------------------
    # CONDITIONAL VaR / EXPECTED SHORTFALL
    # ------------------------------------------------------------------
    def conditional_var(self, confidence=0.95, horizon_days=1):
        """
        CVaR (a.k.a. Expected Shortfall) = the AVERAGE loss, given that
        the loss already exceeded the VaR threshold.

        Why this matters: VaR at 95% tells you "5% of the time you'll
        lose more than X" but says NOTHING about how much more. CVaR
        answers "ok, on those bad days, what's the average damage?"
        This is the metric Basel III / modern risk frameworks prefer
        precisely because VaR can hide catastrophic tail risk.
        """
        alpha = 1 - confidence
        scaled_returns = self.portfolio_returns * np.sqrt(horizon_days)
        var_threshold_return = np.percentile(scaled_returns, alpha * 100)

        tail_returns = scaled_returns[scaled_returns <= var_threshold_return]
        cvar_return = tail_returns.mean()
        cvar_amount = -cvar_return * self.portfolio_value
        return max(cvar_amount, 0)

    # ------------------------------------------------------------------
    # Diversification benefit
    # ------------------------------------------------------------------
    def diversification_benefit(self, confidence=0.95):
        """
        Compares the portfolio's actual (diversified) Historical VaR
        against the NAIVE sum of each individual asset's standalone VaR.
        The difference is the "diversification benefit" -- proof that
        not all assets crash on the same day.
        """
        individual_vars = {}
        for ticker in self.tickers:
            asset_returns = self.returns[ticker]
            alpha = 1 - confidence
            var_return = np.percentile(asset_returns, alpha * 100)
            asset_value = self.weights[ticker] * self.portfolio_value
            individual_vars[ticker] = max(-var_return * asset_value, 0)

        naive_sum_var = sum(individual_vars.values())
        diversified_var = self.historical_var(confidence=confidence)
        benefit = naive_sum_var - diversified_var
        benefit_pct = (benefit / naive_sum_var * 100) if naive_sum_var > 0 else 0

        return {
            "individual_vars": individual_vars,
            "naive_sum_var": naive_sum_var,
            "diversified_var": diversified_var,
            "diversification_benefit": benefit,
            "diversification_benefit_pct": benefit_pct,
        }

    # ------------------------------------------------------------------
    # Summary across all methods
    # ------------------------------------------------------------------
    def summary(self, confidence=0.95, horizon_days=1):
        hist = self.historical_var(confidence, horizon_days)
        param = self.parametric_var(confidence, horizon_days)
        mc, _ = self.monte_carlo_var(confidence, horizon_days)
        cvar = self.conditional_var(confidence, horizon_days)

        return pd.DataFrame({
            "Method": ["Historical", "Parametric", "Monte Carlo", "CVaR (Expected Shortfall)"],
            f"VaR @ {int(confidence*100)}% ({horizon_days}d)": [hist, param, mc, cvar],
        })
