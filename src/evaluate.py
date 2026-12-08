"""Measure how far predicted prices are from the real asking prices.

All models are scored with the same functions, so the numbers are comparable.
"""

import numpy as np
import pandas as pd


def errors(real: pd.Series, predicted: pd.Series) -> dict:
    """Median % error, the share of flats predicted within 10% and 20%, and the median miss in euros."""
    e = (np.abs(predicted - real) / real).to_numpy()
    return {"median % error": np.median(e), "within 10%": np.mean(e < 0.10), "within 20%": np.mean(e < 0.20),
            "median € error": np.median(np.abs(predicted - real))}


def table(results: dict):
    """{model name: errors(...)} as a readable table."""
    return pd.DataFrame(results).T.style.format(
        {"median % error": "{:.1%}", "within 10%": "{:.1%}", "within 20%": "{:.1%}", "median € error": "€{:,.0f}"})


def standard_errors(real: pd.Series, predicted: pd.Series) -> dict:
    """The usual regression metrics: MAE and RMSE in euros, R² on log(price).

    R² is the share of the differences in log(price) between flats that the predictions explain
    (1 = perfect, 0 = no better than predicting the same price for every flat).
    """
    error = predicted - real
    log_real, log_predicted = np.log(real), np.log(predicted)
    return {
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "R² (log price)": 1 - ((log_predicted - log_real) ** 2).sum() / ((log_real - log_real.mean()) ** 2).sum(),
    }


def standard_table(results: dict):
    """{model name: standard_errors(...)} as a readable table."""
    return pd.DataFrame(results).T.style.format({"MAE": "€{:,.0f}", "RMSE": "€{:,.0f}", "R² (log price)": "{:.3f}"})
