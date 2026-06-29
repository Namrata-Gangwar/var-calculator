"""
generate_data.py
-----------------
Generates synthetic but realistically-calibrated daily price data for a
multi-asset portfolio. This is a STAND-IN for live market data (yfinance,
NSE/BSE bhavcopy, Bloomberg, etc.) so the VaR engine can be built and tested
end-to-end before real data is plugged in.

Calibration notes (so the synthetic data behaves like the real thing):
- HDFCBANK.NS-like asset: ~18% annualized vol, ~12% annualized drift
- RELIANCE.NS-like asset: ~25% annualized vol, ~14% annualized drift
- SPY-like asset (US large cap): ~16% annualized vol, ~10% annualized drift
- Assets are correlated (~0.3-0.5) since real equities rarely move independently
- Returns use a Student's t-distribution (not pure normal) to mimic real
  "fat tails" -- this matters later when we compare Parametric vs Historical
  VaR, since Parametric assumes normality and will visibly underestimate risk.

To swap in real data later: replace the output of `generate_prices()` with
a DataFrame of the same shape (dates as index, tickers as columns, values
as adjusted close prices) loaded from a CSV or yfinance call.
"""

import numpy as np
import pandas as pd


def generate_prices(
    tickers=("HDFCBANK_SIM", "RELIANCE_SIM", "SPY_SIM"),
    start="2023-01-01",
    periods=504,  # ~2 years of trading days
    seed=42,
):
    np.random.seed(seed)

    annual_vols = np.array([0.18, 0.25, 0.16])
    annual_drifts = np.array([0.12, 0.14, 0.10])
    daily_vols = annual_vols / np.sqrt(252)
    daily_drifts = annual_drifts / 252

    # Correlation structure: Indian bank & Reliance moderately correlated
    # (same market), SPY less correlated (different market/geography)
    corr = np.array([
        [1.00, 0.45, 0.25],
        [0.45, 1.00, 0.20],
        [0.25, 0.20, 1.00],
    ])
    cov = np.outer(daily_vols, daily_vols) * corr

    # Fat-tailed returns via Student's t, scaled to match target covariance
    dof = 5  # lower dof = fatter tails = more extreme moves than normal
    raw = np.random.standard_t(dof, size=(periods, 3))
    # Scale raw t-draws to have the right covariance structure
    L = np.linalg.cholesky(cov)
    t_scale = np.sqrt(dof / (dof - 2))  # variance correction for t-dist
    correlated_shocks = (raw / t_scale) @ L.T

    returns = daily_drifts + correlated_shocks

    prices = 100 * np.cumprod(1 + returns, axis=0)
    dates = pd.bdate_range(start=start, periods=periods)

    df = pd.DataFrame(prices, index=dates, columns=tickers)
    return df


if __name__ == "__main__":
    prices = generate_prices()
    prices.to_csv("/home/claude/var-calculator/data/portfolio_prices.csv")
    print(prices.tail())
    print(f"\nShape: {prices.shape}")
    print(f"Saved to data/portfolio_prices.csv")
