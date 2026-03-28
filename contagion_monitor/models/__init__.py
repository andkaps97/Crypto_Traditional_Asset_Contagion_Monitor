__all__ = [
    "fit_garch_panel",
    "fit_dcc",
    "rolling_dcc_correlations",
    "build_contagion_outputs",
    "run_volatility_granger",
]


def __getattr__(name):
    if name == "fit_garch_panel":
        from .garch import fit_garch_panel
        return fit_garch_panel
    if name in {"fit_dcc", "rolling_dcc_correlations"}:
        from .dcc import fit_dcc, rolling_dcc_correlations
        return {"fit_dcc": fit_dcc, "rolling_dcc_correlations": rolling_dcc_correlations}[name]
    if name == "build_contagion_outputs":
        from .contagion import build_contagion_outputs
        return build_contagion_outputs
    if name == "run_volatility_granger":
        from .causality import run_volatility_granger
        return run_volatility_granger
    raise AttributeError(name)
