from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def align_price_panel(
    prices: pd.DataFrame,
    trad_assets: Iterable[str],
    business_days_only: bool = True,
    drop_rows_with_missing_trad: bool = True,
) -> pd.DataFrame:
    out = prices.copy().sort_index()

    if business_days_only:
        out = out[out.index.dayofweek < 5]

    trad_assets = list(trad_assets)
    if drop_rows_with_missing_trad:
        out = out.dropna(subset=trad_assets)

    out = out.dropna(how="all")
    return out


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    returns = np.log(prices).diff()
    return returns.dropna(how="all")


def realized_volatility(
    returns: pd.DataFrame,
    window: int = 21,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    return returns.rolling(window).std(ddof=1) * np.sqrt(annualization_factor)


def run_stationarity_tests(returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in returns.columns:
        series = returns[col].dropna()
        if len(series) < 30:
            rows.append(
                {
                    "asset": col,
                    "adf_pvalue": np.nan,
                    "kpss_pvalue": np.nan,
                    "adf_stationary_5pct": False,
                    "kpss_stationary_5pct": False,
                }
            )
            continue

        try:
            adf_p = adfuller(series, autolag="AIC")[1]
        except Exception:
            adf_p = np.nan

        try:
            kpss_p = kpss(series, regression="c", nlags="auto")[1]
        except Exception:
            kpss_p = np.nan

        rows.append(
            {
                "asset": col,
                "adf_pvalue": adf_p,
                "kpss_pvalue": kpss_p,
                "adf_stationary_5pct": bool(pd.notna(adf_p) and adf_p < 0.05),
                "kpss_stationary_5pct": bool(pd.notna(kpss_p) and kpss_p > 0.05),
            }
        )

    return pd.DataFrame(rows).set_index("asset")
