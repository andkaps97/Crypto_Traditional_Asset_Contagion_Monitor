from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests


def _pairwise_granger(x: pd.Series, y: pd.Series, max_lag: int) -> dict:
    data = pd.concat([y, x], axis=1).dropna()
    if len(data) <= max_lag + 10:
        return {
            "best_lag": np.nan,
            "min_pvalue": np.nan,
            "significant": False,
        }

    result = grangercausalitytests(data.values, maxlag=max_lag, addconst=True, verbose=False)
    pvals = {lag: result[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1)}
    best_lag = min(pvals, key=pvals.get)
    min_pvalue = float(pvals[best_lag])
    return {
        "best_lag": int(best_lag),
        "min_pvalue": min_pvalue,
        "significant": min_pvalue < 0.05,
    }


def run_volatility_granger(
    volatility_panel: pd.DataFrame,
    crypto_assets: List[str],
    trad_assets: List[str],
    max_lag: int = 5,
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for crypto in crypto_assets:
        for trad in trad_assets:
            if crypto not in volatility_panel.columns or trad not in volatility_panel.columns:
                continue

            forward = _pairwise_granger(volatility_panel[crypto], volatility_panel[trad], max_lag=max_lag)
            backward = _pairwise_granger(volatility_panel[trad], volatility_panel[crypto], max_lag=max_lag)

            rows.append(
                {
                    "direction": f"{crypto} -> {trad}",
                    "source": crypto,
                    "target": trad,
                    **forward,
                }
            )
            rows.append(
                {
                    "direction": f"{trad} -> {crypto}",
                    "source": trad,
                    "target": crypto,
                    **backward,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    valid = out["min_pvalue"].notna()
    adjusted = np.full(len(out), np.nan)
    rejected = np.full(len(out), False)
    if valid.any():
        reject, pvals_adj, _, _ = multipletests(
            out.loc[valid, "min_pvalue"].values,
            alpha=fdr_alpha,
            method="fdr_bh",
        )
        adjusted[valid.to_numpy()] = pvals_adj
        rejected[valid.to_numpy()] = reject

    out["adjusted_pvalue"] = adjusted
    out["fdr_rejected"] = rejected
    out = out.sort_values(["target", "source"]).reset_index(drop=True)
    return out
