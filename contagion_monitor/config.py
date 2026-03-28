from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


DEFAULT_SYMBOL_MAP = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "SPX": "^GSPC",
    "TLT": "TLT",
    "GLD": "GLD",
    "HYG": "HYG",
}


@dataclass(slots=True)
class MonitorConfig:
    start: str = "2020-01-01"
    end: str | None = None
    symbols: Dict[str, str] = field(default_factory=lambda: DEFAULT_SYMBOL_MAP.copy())

    crypto_assets: List[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL"])
    trad_assets: List[str] = field(default_factory=lambda: ["SPX", "TLT", "GLD", "HYG"])

    price_field: str = "Adj Close"
    business_days_only: bool = True
    drop_rows_with_missing_trad: bool = True

    garch_dist: str = "t"
    dcc_window: int = 500
    refit_every: int = 21

    realized_vol_window: int = 21
    baseline_window: int = 126
    alert_percentile: float = 0.95
    amber_score_threshold: float = 0.45
    red_score_threshold: float = 0.65
    fdr_alpha: float = 0.05

    granger_max_lag: int = 5
    annualization_factor: int = 252

    output_dir: str = "outputs"

    @property
    def all_assets(self) -> List[str]:
        return list(self.symbols.keys())
