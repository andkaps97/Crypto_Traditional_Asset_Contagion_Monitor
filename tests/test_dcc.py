import numpy as np
import pandas as pd

from contagion_monitor.models.dcc import fit_dcc


def test_fit_dcc_returns_valid_shapes():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        rng.normal(size=(250, 4)),
        columns=["A", "B", "C", "D"],
        index=pd.date_range("2022-01-01", periods=250, freq="B"),
    )

    result = fit_dcc(data)
    assert result.correlations.shape == (250, 4, 4)
    latest = result.latest_correlation
    assert latest.shape == (4, 4)
    assert np.allclose(np.diag(latest), 1.0)
