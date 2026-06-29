"""
backtesting.py
---------------
Validates whether a VaR model is actually accurate, instead of just
trusting the formula. This is the step most student projects skip --
and exactly the kind of rigor a Risk interviewer will ask about.

Two pieces:

1. Rolling VaR backtest
   For each day in the test period, compute VaR using only the data
   available UP TO that point (a rolling window), then check whether
   the NEXT day's actual loss exceeded that VaR prediction. This
   mimics how a real risk desk operates: you don't get to use future
   data to judge today's risk.

2. Kupiec Proportion-of-Failures (POF) test
   A real statistical test used in bank risk management (and required
   under Basel regulatory frameworks) to check if the number of VaR
   breaches is statistically consistent with the stated confidence
   level. E.g. for 95% VaR over 252 days, you'd EXPECT ~12-13 breaches
   (5% of 252). The Kupiec test tells you whether your actual breach
   count is close enough to that expectation, or whether your model
   is systematically wrong (too conservative or too risky).
"""

import numpy as np
import pandas as pd
from scipy import stats


def rolling_var_backtest(returns: pd.Series, confidence=0.95, window=250):
    """
    For each day after the initial window, calculates historical VaR
    using only the preceding `window` days, then records whether the
    NEXT actual return breached that VaR.

    Returns a DataFrame with columns: date, actual_return, var_threshold, breach
    """
    alpha = 1 - confidence
    records = []

    for i in range(window, len(returns) - 1):
        train_window = returns.iloc[i - window:i]
        var_threshold_return = np.percentile(train_window, alpha * 100)

        next_date = returns.index[i + 1]
        actual_return = returns.iloc[i + 1]
        breach = actual_return < var_threshold_return

        records.append({
            "date": next_date,
            "actual_return": actual_return,
            "var_threshold_return": var_threshold_return,
            "breach": breach,
        })

    return pd.DataFrame(records).set_index("date")


def kupiec_test(breach_results: pd.DataFrame, confidence=0.95):
    """
    Kupiec's Proportion-of-Failures (POF) test.

    Null hypothesis: the observed breach rate matches the expected
    breach rate (1 - confidence) implied by the VaR model.

    Returns the likelihood ratio statistic, p-value, and a verdict.
    A p-value < 0.05 means we REJECT the null -- i.e. the model's
    breach rate is statistically inconsistent with its stated
    confidence level (the model is miscalibrated).
    """
    n = len(breach_results)
    x = breach_results["breach"].sum()  # number of actual breaches
    p = 1 - confidence  # expected breach probability

    if x == 0:
        # Avoid log(0); treat as strong evidence of over-conservatism
        observed_rate = 0
        lr_stat = -2 * n * np.log(1 - p)
    else:
        observed_rate = x / n
        # Likelihood ratio test statistic
        lr_stat = -2 * (
            (n - x) * np.log(1 - p) + x * np.log(p)
            - (n - x) * np.log(1 - observed_rate) - x * np.log(observed_rate)
        )

    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)

    expected_breaches = n * p
    verdict = "PASS (model well-calibrated)" if p_value >= 0.05 else "FAIL (model miscalibrated)"

    return {
        "n_observations": n,
        "n_breaches": int(x),
        "expected_breaches": round(expected_breaches, 2),
        "observed_breach_rate": round(observed_rate, 4),
        "expected_breach_rate": round(p, 4),
        "lr_statistic": round(lr_stat, 4),
        "p_value": round(p_value, 4),
        "verdict": verdict,
    }
