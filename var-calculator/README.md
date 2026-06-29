# Value at Risk (VaR) Calculator

A quantitative risk management tool implementing **Historical**, **Parametric**, and **Monte Carlo** VaR methods, with **Conditional VaR (CVaR/Expected Shortfall)**, portfolio diversification analysis, and statistical backtesting via the **Kupiec Proportion-of-Failures test**.

## Why this project

Value at Risk answers a question every bank risk desk asks daily: *"What's the maximum loss we could realistically expect on this portfolio, with X% confidence, over the next N days?"* This project doesn't just implement the formula — it validates whether the resulting risk estimates are actually statistically accurate against realized outcomes, which is the step most VaR exercises skip.

## What's implemented

| Component | Detail |
|---|---|
| **Historical VaR** | Empirical percentile of actual past portfolio returns |
| **Parametric VaR** | Normal-distribution assumption using mean/std + z-score |
| **Monte Carlo VaR** | 10,000-path simulation respecting asset correlation structure |
| **CVaR (Expected Shortfall)** | Average loss *beyond* the VaR threshold — the metric Basel III frameworks increasingly prefer over plain VaR |
| **Diversification benefit** | Quantifies risk reduction from holding correlated-but-not-perfectly-correlated assets vs. naive risk summation |
| **Backtesting** | Rolling-window VaR validated against actual realized returns |
| **Kupiec POF test** | Formal statistical test (used in real bank model validation) checking whether breach rates match the model's stated confidence level |

## Project structure

```
var-calculator/
├── data/
│   └── portfolio_prices.csv       # Price data (synthetic placeholder; swap for live data)
├── src/
│   ├── generate_data.py           # Synthetic data generator, calibrated to real vol/correlation
│   ├── var_engine.py               # Core VaR/CVaR calculation engine
│   ├── backtesting.py              # Rolling backtest + Kupiec test
│   └── visualizations.py          # Chart generation
├── notebooks/
│   └── VaR_Calculator.ipynb       # Full analysis notebook with narrative
└── outputs/                        # Generated chart PNGs
```

## Data note

This project currently uses **synthetic but realistically-calibrated price data** — matched to real-world volatility, drift, and correlation characteristics of Indian banking, Indian energy, and US large-cap equities, with fat-tailed returns via a Student's t-distribution (mimicking real market behavior more accurately than a normal distribution). See `src/generate_data.py` for details.

**To use real market data:** replace `data/portfolio_prices.csv` with actual historical prices (via `yfinance`, NSE/BSE data, or any source) — the VaR engine is fully data-source agnostic and requires no code changes.

## Key results (on synthetic data)

- 95% 1-day Historical VaR: ~₹12,900 on a ₹10L portfolio
- CVaR exceeds VaR at every confidence level, as expected by construction
- ~29% VaR reduction from diversification vs. naive risk summation
- Kupiec test: **PASS** — model's breach rate is statistically consistent with its stated confidence level (p ≈ 0.50)

## Possible extensions

- Stress testing against historical crisis scenarios (2008 GFC, 2020 COVID crash)
- Component VaR — decomposing total risk into each asset's marginal contribution
- GARCH volatility modeling for time-varying (rather than constant) volatility
- Live market data integration

## Resume bullet

> Built a Value-at-Risk engine comparing Historical, Parametric, and Monte Carlo methods across a multi-asset portfolio; implemented Conditional VaR and validated model calibration via Kupiec's Proportion-of-Failures backtest.

## Tech stack

Python · Pandas · NumPy · SciPy · Matplotlib · Seaborn · Jupyter
