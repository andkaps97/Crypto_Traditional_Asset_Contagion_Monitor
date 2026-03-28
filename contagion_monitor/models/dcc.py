from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from contagion_monitor.utils import nearest_psd, stable_corr


@dataclass(slots=True)
class DCCResult:
    a: float
    b: float
    qbar: np.ndarray
    correlations: np.ndarray
    dates: pd.Index
    assets: List[str]

    @property
    def latest_correlation(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.correlations[-1],
            index=self.assets,
            columns=self.assets,
        )


def _unpack_params(theta: np.ndarray) -> Tuple[float, float]:
    exp_theta = np.exp(theta)
    denom = 1.0 + exp_theta.sum()
    a = 0.995 * exp_theta[0] / denom
    b = 0.995 * exp_theta[1] / denom
    return float(a), float(b)


def _dcc_loglik(theta: np.ndarray, z: np.ndarray, qbar: np.ndarray) -> float:
    a, b = _unpack_params(theta)
    t_obs, n_assets = z.shape

    q_prev = qbar.copy()
    total = 0.0

    for t in range(t_obs):
        if t > 0:
            outer = np.outer(z[t - 1], z[t - 1])
            q_prev = (1.0 - a - b) * qbar + a * outer + b * q_prev

        q_prev = nearest_psd(q_prev)
        r_t = stable_corr(q_prev)

        sign, logdet = np.linalg.slogdet(r_t)
        if sign <= 0:
            return 1e12

        try:
            inv_r = np.linalg.inv(r_t)
        except np.linalg.LinAlgError:
            return 1e12

        z_t = z[t]
        total += logdet + float(z_t.T @ inv_r @ z_t) - float(z_t.T @ z_t)

    return 0.5 * total


def fit_dcc(z: pd.DataFrame) -> DCCResult:
    clean = z.dropna(how="any")
    if clean.empty:
        raise ValueError("DCC input contains no valid observations.")

    z_vals = clean.to_numpy(dtype=float)
    z_vals = z_vals - np.nanmean(z_vals, axis=0, keepdims=True)
    qbar = np.cov(z_vals, rowvar=False, ddof=0)
    qbar = nearest_psd(qbar)

    x0 = np.array([-3.5, 2.5], dtype=float)
    opt = minimize(
        _dcc_loglik,
        x0=x0,
        args=(z_vals, qbar),
        method="L-BFGS-B",
    )
    if not opt.success:
        # conservative fallback
        theta = np.array([-3.9, 2.2], dtype=float)
    else:
        theta = opt.x

    a, b = _unpack_params(theta)

    correlations = []
    q_prev = qbar.copy()
    for t in range(len(clean)):
        if t > 0:
            outer = np.outer(z_vals[t - 1], z_vals[t - 1])
            q_prev = (1.0 - a - b) * qbar + a * outer + b * q_prev
        q_prev = nearest_psd(q_prev)
        correlations.append(stable_corr(q_prev))

    corr_array = np.stack(correlations, axis=0)
    return DCCResult(
        a=a,
        b=b,
        qbar=qbar,
        correlations=corr_array,
        dates=clean.index,
        assets=list(clean.columns),
    )


def correlation_cube_to_frames(result: DCCResult) -> Dict[pd.Timestamp, pd.DataFrame]:
    out: Dict[pd.Timestamp, pd.DataFrame] = {}
    for idx, date in enumerate(result.dates):
        out[pd.Timestamp(date)] = pd.DataFrame(
            result.correlations[idx],
            index=result.assets,
            columns=result.assets,
        )
    return out


def pairwise_correlation_frame(result: DCCResult) -> pd.DataFrame:
    rows = []
    assets = result.assets
    for idx, date in enumerate(result.dates):
        row = {}
        corr = result.correlations[idx]
        for i, left in enumerate(assets):
            for j, right in enumerate(assets):
                if i >= j:
                    continue
                row[f"{left}__{right}"] = float(corr[i, j])
        rows.append(row)
    return pd.DataFrame(rows, index=result.dates)


def rolling_dcc_correlations(
    returns: pd.DataFrame,
    window: int = 500,
    refit_every: int = 21,
    dist: str = "t",
) -> dict:
    from .garch import conditional_vol_panel, fit_garch_panel, standardized_residual_panel

    if len(returns) < window + 10:
        raise ValueError(
            f"Not enough data for rolling DCC. Need at least {window + 10} rows, got {len(returns)}."
        )

    pair_rows = []
    matrix_rows = []
    fit_meta = []

    end_points = list(range(window, len(returns) + 1, refit_every))
    if end_points[-1] != len(returns):
        end_points.append(len(returns))

    for end_idx in end_points:
        sample = returns.iloc[end_idx - window:end_idx].dropna(how="any")
        if len(sample) < max(60, window // 3):
            continue

        garch = fit_garch_panel(sample, dist=dist)
        z_panel = standardized_residual_panel(garch)
        vol_panel = conditional_vol_panel(garch)
        dcc_fit = fit_dcc(z_panel)

        latest_date = pd.Timestamp(z_panel.index[-1])
        latest_corr = dcc_fit.latest_correlation
        matrix_rows.append((latest_date, latest_corr))
        fit_meta.append(
            {
                "date": latest_date,
                "a": dcc_fit.a,
                "b": dcc_fit.b,
                "window_start": pd.Timestamp(sample.index[0]),
                "window_end": pd.Timestamp(sample.index[-1]),
            }
        )

        pair_series = {}
        assets = list(z_panel.columns)
        corr = latest_corr.to_numpy()
        for i, left in enumerate(assets):
            for j, right in enumerate(assets):
                if i >= j:
                    continue
                pair_series[f"{left}__{right}"] = float(corr[i, j])
        pair_rows.append(pd.Series(pair_series, name=latest_date))

    if not pair_rows:
        raise RuntimeError("Rolling DCC failed to generate any output.")

    pair_df = pd.DataFrame(pair_rows).sort_index()
    pair_df = pair_df.reindex(returns.index).ffill()

    latest_matrix = matrix_rows[-1][1]
    matrix_history = {date: frame for date, frame in matrix_rows}

    return {
        "pairwise_correlations": pair_df,
        "latest_matrix": latest_matrix,
        "matrix_history": matrix_history,
        "fit_meta": pd.DataFrame(fit_meta).set_index("date"),
    }
