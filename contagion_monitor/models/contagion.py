from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


@dataclass(slots=True)
class ContagionOutputs:
    pair_signals: pd.DataFrame
    alerts: pd.DataFrame
    current_state: dict
    score_history: pd.DataFrame


def _crypto_trad_pairs(columns: Iterable[str], crypto_assets: List[str], trad_assets: List[str]) -> List[str]:
    wanted = []
    seen = set()
    for c in columns:
        if "__" not in c:
            continue
        left, right = c.split("__", 1)
        if left in crypto_assets and right in trad_assets:
            wanted.append(c)
            seen.add(c)
        elif right in crypto_assets and left in trad_assets:
            normalized = f"{right}__{left}"
            if normalized not in seen:
                wanted.append(c)
                seen.add(normalized)
    return wanted


def empirical_tail_pvalue(series: pd.Series, value: float) -> float:
    clean = series.dropna()
    if clean.empty or pd.isna(value):
        return np.nan
    return float((1.0 + (clean >= value).sum()) / (len(clean) + 1.0))


def build_contagion_outputs(
    pairwise_correlations: pd.DataFrame,
    crypto_assets: List[str],
    trad_assets: List[str],
    baseline_window: int = 126,
    alert_percentile: float = 0.95,
    amber_score_threshold: float = 0.45,
    red_score_threshold: float = 0.65,
    fdr_alpha: float = 0.05,
) -> ContagionOutputs:
    pair_cols = _crypto_trad_pairs(pairwise_correlations.columns, crypto_assets, trad_assets)
    if not pair_cols:
        raise ValueError("No crypto-to-traditional pairs were found in the correlation panel.")

    panel = pairwise_correlations[pair_cols].copy()
    baseline = panel.rolling(baseline_window, min_periods=max(20, baseline_window // 4)).median()
    delta = panel - baseline

    thresholds = delta.expanding(min_periods=max(30, baseline_window // 2)).quantile(alert_percentile)
    raw_breach = delta > thresholds

    score = panel.clip(lower=0.0).mean(axis=1)
    pair_signal_rows = []
    alert_rows = []

    for date in panel.index:
        day_pvals = []
        day_pairs = []

        for pair in pair_cols:
            current_corr = panel.at[date, pair]
            current_delta = delta.at[date, pair]
            current_threshold = thresholds.at[date, pair]
            breach = bool(raw_breach.at[date, pair]) if pd.notna(raw_breach.at[date, pair]) else False

            hist = delta.loc[:date, pair].iloc[:-1]
            pval = empirical_tail_pvalue(hist, current_delta) if breach else np.nan

            pair_signal_rows.append(
                {
                    "date": date,
                    "pair": pair,
                    "correlation": current_corr,
                    "delta": current_delta,
                    "threshold": current_threshold,
                    "raw_breach": breach,
                    "empirical_pvalue": pval,
                }
            )

            if breach and pd.notna(pval):
                day_pairs.append(pair)
                day_pvals.append(pval)

        rejected_pairs = set()
        if day_pvals:
            reject, pvals_adj, _, _ = multipletests(day_pvals, alpha=fdr_alpha, method="fdr_bh")
            for pair, is_rejected, p_adj in zip(day_pairs, reject, pvals_adj):
                if is_rejected:
                    rejected_pairs.add(pair)
                alert_rows.append(
                    {
                        "date": date,
                        "pair": pair,
                        "adjusted_pvalue": p_adj,
                        "fdr_rejected": bool(is_rejected),
                    }
                )

        active_pairs = len(rejected_pairs)
        if active_pairs >= 2 or score.loc[date] >= red_score_threshold:
            risk_state = "RED"
        elif active_pairs >= 1 or score.loc[date] >= amber_score_threshold:
            risk_state = "AMBER"
        else:
            risk_state = "GREEN"

        alert_rows.append(
            {
                "date": date,
                "pair": "__aggregate__",
                "adjusted_pvalue": np.nan,
                "fdr_rejected": False,
                "active_pairs": active_pairs,
                "aggregate_score": score.loc[date],
                "risk_state": risk_state,
            }
        )

    pair_signals = pd.DataFrame(pair_signal_rows).set_index(["date", "pair"]).sort_index()
    alerts = pd.DataFrame(alert_rows).sort_values(["date", "pair"]).reset_index(drop=True)

    aggregate = alerts[alerts["pair"] == "__aggregate__"].copy()
    aggregate = aggregate.set_index("date")[["active_pairs", "aggregate_score", "risk_state"]]
    current_state = aggregate.iloc[-1].to_dict()

    return ContagionOutputs(
        pair_signals=pair_signals,
        alerts=alerts,
        current_state=current_state,
        score_history=aggregate,
    )
