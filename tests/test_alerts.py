import numpy as np
import pandas as pd

from contagion_monitor.models.contagion import build_contagion_outputs


def test_contagion_outputs_have_state():
    idx = pd.date_range("2021-01-01", periods=200, freq="B")
    data = pd.DataFrame(
        {
            "BTC__SPX": np.linspace(0.1, 0.9, len(idx)),
            "ETH__SPX": np.linspace(0.05, 0.8, len(idx)),
            "SOL__SPX": np.linspace(0.02, 0.85, len(idx)),
            "BTC__TLT": np.linspace(-0.2, 0.2, len(idx)),
        },
        index=idx,
    )

    outputs = build_contagion_outputs(
        pairwise_correlations=data,
        crypto_assets=["BTC", "ETH", "SOL"],
        trad_assets=["SPX", "TLT"],
        baseline_window=40,
        alert_percentile=0.90,
        amber_score_threshold=0.3,
        red_score_threshold=0.6,
        fdr_alpha=0.05,
    )

    assert "risk_state" in outputs.current_state
    assert outputs.score_history.index.max() == idx.max()
