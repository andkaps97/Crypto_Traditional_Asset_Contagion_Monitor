from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Any

import pandas as pd

from .config import MonitorConfig
from .data import YahooFinanceProvider
from .preprocessing import (
    align_price_panel,
    compute_log_returns,
    realized_volatility,
    run_stationarity_tests,
)
from .utils import ensure_directory, write_json
from .models.dcc import rolling_dcc_correlations
from .models.contagion import build_contagion_outputs
from .models.causality import run_volatility_granger


@dataclass(slots=True)
class MonitorRun:
    config: MonitorConfig
    prices: pd.DataFrame
    returns: pd.DataFrame
    realized_vol: pd.DataFrame
    stationarity: pd.DataFrame
    pairwise_correlations: pd.DataFrame
    latest_matrix: pd.DataFrame
    fit_meta: pd.DataFrame
    pair_signals: pd.DataFrame
    alerts: pd.DataFrame
    score_history: pd.DataFrame
    current_state: Dict[str, Any]
    granger_results: pd.DataFrame


class ContagionMonitor:
    def __init__(self, config: MonitorConfig, provider: YahooFinanceProvider | None = None) -> None:
        self.config = config
        self.provider = provider or YahooFinanceProvider()

    def run(self) -> MonitorRun:
        fetched = self.provider.download_prices(
            symbol_map=self.config.symbols,
            start=self.config.start,
            end=self.config.end,
            price_field=self.config.price_field,
        )

        prices = align_price_panel(
            fetched.prices,
            trad_assets=self.config.trad_assets,
            business_days_only=self.config.business_days_only,
            drop_rows_with_missing_trad=self.config.drop_rows_with_missing_trad,
        )

        returns = compute_log_returns(prices).dropna(how="any")
        stationarity = run_stationarity_tests(returns)
        realized_vol = realized_volatility(
            returns=returns,
            window=self.config.realized_vol_window,
            annualization_factor=self.config.annualization_factor,
        )

        dcc_outputs = rolling_dcc_correlations(
            returns=returns,
            window=self.config.dcc_window,
            refit_every=self.config.refit_every,
            dist=self.config.garch_dist,
        )

        contagion = build_contagion_outputs(
            pairwise_correlations=dcc_outputs["pairwise_correlations"],
            crypto_assets=self.config.crypto_assets,
            trad_assets=self.config.trad_assets,
            baseline_window=self.config.baseline_window,
            alert_percentile=self.config.alert_percentile,
            amber_score_threshold=self.config.amber_score_threshold,
            red_score_threshold=self.config.red_score_threshold,
            fdr_alpha=self.config.fdr_alpha,
        )

        granger = run_volatility_granger(
            volatility_panel=realized_vol.apply(lambda s: s.ffill()),
            crypto_assets=self.config.crypto_assets,
            trad_assets=self.config.trad_assets,
            max_lag=self.config.granger_max_lag,
            fdr_alpha=self.config.fdr_alpha,
        )

        return MonitorRun(
            config=self.config,
            prices=prices,
            returns=returns,
            realized_vol=realized_vol,
            stationarity=stationarity,
            pairwise_correlations=dcc_outputs["pairwise_correlations"],
            latest_matrix=dcc_outputs["latest_matrix"],
            fit_meta=dcc_outputs["fit_meta"],
            pair_signals=contagion.pair_signals,
            alerts=contagion.alerts,
            score_history=contagion.score_history,
            current_state=contagion.current_state,
            granger_results=granger,
        )

    def save_run(self, run: MonitorRun, output_dir: str | Path | None = None) -> Path:
        output_dir = ensure_directory(output_dir or self.config.output_dir)

        run.prices.to_parquet(output_dir / "prices.parquet")
        run.returns.to_parquet(output_dir / "returns.parquet")
        run.realized_vol.to_parquet(output_dir / "realized_vol.parquet")
        run.stationarity.to_csv(output_dir / "stationarity.csv")
        run.pairwise_correlations.to_parquet(output_dir / "pairwise_correlations.parquet")
        run.latest_matrix.to_csv(output_dir / "latest_correlation_matrix.csv")
        run.fit_meta.to_csv(output_dir / "dcc_fit_meta.csv")
        run.pair_signals.reset_index().to_parquet(output_dir / "pair_signals.parquet")
        run.alerts.to_csv(output_dir / "alerts.csv", index=False)
        run.score_history.to_csv(output_dir / "score_history.csv")
        run.granger_results.to_csv(output_dir / "granger_results.csv", index=False)

        write_json(
            output_dir / "current_state.json",
            {
                "config": asdict(run.config),
                "current_state": run.current_state,
                "last_date": str(run.score_history.index.max()),
            },
        )
        return Path(output_dir)
