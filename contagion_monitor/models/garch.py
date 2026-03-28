from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from arch import arch_model


@dataclass(slots=True)
class UnivariateGarchResult:
    asset: str
    conditional_volatility: pd.Series
    standardized_residuals: pd.Series
    residuals: pd.Series
    params: dict
    loglikelihood: float


def fit_univariate_garch(
    asset: str,
    returns: pd.Series,
    dist: str = "t",
) -> UnivariateGarchResult:
    clean = returns.dropna().astype(float)
    if clean.empty:
        raise ValueError(f"No returns to fit GARCH for {asset}.")

    model = arch_model(
        clean * 100.0,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist=dist,
    )
    fitted = model.fit(disp="off")

    cond_vol = pd.Series(
        fitted.conditional_volatility / 100.0,
        index=clean.index,
        name=asset,
    )
    resid = pd.Series(fitted.resid / 100.0, index=clean.index, name=asset)
    std_resid = resid / cond_vol.replace(0.0, np.nan)
    std_resid = std_resid.replace([np.inf, -np.inf], np.nan)

    return UnivariateGarchResult(
        asset=asset,
        conditional_volatility=cond_vol,
        standardized_residuals=std_resid,
        residuals=resid,
        params={k: float(v) for k, v in fitted.params.items()},
        loglikelihood=float(fitted.loglikelihood),
    )


def fit_garch_panel(returns: pd.DataFrame, dist: str = "t") -> Dict[str, UnivariateGarchResult]:
    results: Dict[str, UnivariateGarchResult] = {}
    for asset in returns.columns:
        results[asset] = fit_univariate_garch(asset=asset, returns=returns[asset], dist=dist)
    return results


def standardized_residual_panel(garch_results: Dict[str, UnivariateGarchResult]) -> pd.DataFrame:
    panel = pd.concat(
        {asset: result.standardized_residuals for asset, result in garch_results.items()},
        axis=1,
    )
    return panel.dropna(how="any")


def conditional_vol_panel(garch_results: Dict[str, UnivariateGarchResult]) -> pd.DataFrame:
    panel = pd.concat(
        {asset: result.conditional_volatility for asset, result in garch_results.items()},
        axis=1,
    )
    return panel.dropna(how="all")
