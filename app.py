from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from contagion_monitor import ContagionMonitor, MonitorConfig


st.set_page_config(
    page_title="Crypto–Traditional Contagion Monitor",
    page_icon="📉",
    layout="wide",
)

st.title("Crypto–Traditional Asset Contagion Monitor")
st.caption("DCC-GARCH correlations, contagion alerts, and Granger causality in one dashboard.")


@st.cache_data(show_spinner=False)
def run_monitor_cached(
    start: str,
    end: str | None,
    dcc_window: int,
    refit_every: int,
    realized_vol_window: int,
    baseline_window: int,
    alert_percentile: float,
    fdr_alpha: float,
):
    config = MonitorConfig(
        start=start,
        end=end,
        dcc_window=dcc_window,
        refit_every=refit_every,
        realized_vol_window=realized_vol_window,
        baseline_window=baseline_window,
        alert_percentile=alert_percentile,
        fdr_alpha=fdr_alpha,
    )
    monitor = ContagionMonitor(config)
    return monitor.run()


with st.sidebar:
    st.header("Run settings")
    start = st.date_input("Start date", value=pd.Timestamp("2020-01-01"))
    end = st.date_input("End date", value=pd.Timestamp.today())
    dcc_window = st.number_input("DCC window", min_value=120, max_value=1500, value=500, step=20)
    refit_every = st.number_input("Refit every N days", min_value=1, max_value=120, value=21, step=1)
    realized_vol_window = st.number_input("Realized vol window", min_value=5, max_value=252, value=21, step=1)
    baseline_window = st.number_input("Alert baseline window", min_value=20, max_value=504, value=126, step=5)
    alert_percentile = st.slider("Alert percentile", min_value=0.80, max_value=0.995, value=0.95, step=0.005)
    fdr_alpha = st.slider("FDR alpha", min_value=0.01, max_value=0.20, value=0.05, step=0.01)

try:
    run = run_monitor_cached(
        start=str(start),
        end=str(end),
        dcc_window=int(dcc_window),
        refit_every=int(refit_every),
        realized_vol_window=int(realized_vol_window),
        baseline_window=int(baseline_window),
        alert_percentile=float(alert_percentile),
        fdr_alpha=float(fdr_alpha),
    )
except Exception as exc:
    st.error("Monitor run failed during data acquisition or model fitting.")
    st.exception(exc)
    st.info(
        "Windows fix: move the project and virtual environment to an ASCII-only path, "
        "for example C:\\quant\\crypto_monitor, recreate the venv, reinstall requirements, and rerun. "
        "This is especially important when your folder name contains the long dash character (–)."
    )
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Current risk state", str(run.current_state.get("risk_state", "N/A")))
c2.metric("Active pairs", int(run.current_state.get("active_pairs", 0)))
c3.metric("Contagion score", f"{float(run.current_state.get('aggregate_score', 0.0)):.3f}")

st.subheader("Aggregate contagion score")
score_plot = px.line(
    run.score_history.reset_index(),
    x="date",
    y="aggregate_score",
    color="risk_state",
    markers=True,
)
score_plot.update_layout(height=350)
st.plotly_chart(score_plot, use_container_width=True)

st.subheader("Current DCC correlation matrix")
heat = px.imshow(
    run.latest_matrix,
    text_auto=".2f",
    aspect="auto",
)
heat.update_layout(height=500)
st.plotly_chart(heat, use_container_width=True)

st.subheader("Key crypto → traditional DCC correlations")
pair_df = run.pairwise_correlations.copy()
pair_cols = [c for c in pair_df.columns if any(c.startswith(x + "__") for x in run.config.crypto_assets)]
selected_pairs = st.multiselect(
    "Choose pairs",
    options=pair_cols,
    default=pair_cols[: min(6, len(pair_cols))],
)
if selected_pairs:
    long_pairs = pair_df[selected_pairs].reset_index()
    xcol = long_pairs.columns[0]
    long_pairs = long_pairs.melt(id_vars=xcol, var_name="pair", value_name="correlation")
    pair_plot = px.line(long_pairs, x=xcol, y="correlation", color="pair")
    pair_plot.update_layout(height=500)
    st.plotly_chart(pair_plot, use_container_width=True)

left, right = st.columns(2)

with left:
    st.subheader("Recent contagion states")
    st.dataframe(run.score_history.tail(20), use_container_width=True)

with right:
    st.subheader("Recent raw pair signals")
    st.dataframe(run.pair_signals.reset_index().tail(20), use_container_width=True)

st.subheader("Stationarity diagnostics")
st.dataframe(run.stationarity, use_container_width=True)

st.subheader("Granger causality on realized volatility")
st.dataframe(run.granger_results, use_container_width=True)

st.subheader("Recent alerts")
st.dataframe(run.alerts.tail(50), use_container_width=True)
