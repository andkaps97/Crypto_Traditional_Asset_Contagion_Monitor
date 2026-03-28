# Crypto–Traditional Asset Contagion Monitor

An opinionated Python implementation of a **crypto-to-traditional contagion monitor** for:

- **Crypto:** BTC, ETH, SOL
- **Traditional assets:** SPX, TLT, GLD, HYG

The system does five jobs:

1. Pulls price history
2. Aligns calendars and computes returns/volatility
3. Fits **univariate GARCH** and a **custom DCC correlation layer**
4. Detects **contagion alerts**
5. Tests **Granger causality** between crypto and traditional-asset volatility

It also ships with a **Streamlit dashboard**.

## What this project is and what it is not

This is a serious starter build, not toy pseudocode.

That said, it makes one deliberate trade-off:

- the default data source is **yfinance** because it is frictionless and fast to run for a first build
- for institutional deployment, you should swap the provider layer for licensed feeds

## Core implementation choices

- **Univariate volatility:** `arch` GARCH(1,1)
- **Dynamic correlation:** custom DCC(1,1) second-stage estimator
- **Causality tests:** `statsmodels`
- **Dashboard:** `streamlit` + `plotly`
- **Storage:** CSV / Parquet / JSON snapshots

## Project structure

```text
crypto_trad_contagion_monitor/
├── README.md
├── requirements.txt
├── app.py
├── run_monitor.py
├── contagion_monitor/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── utils.py
│   └── models/
│       ├── __init__.py
│       ├── garch.py
│       ├── dcc.py
│       ├── contagion.py
│       └── causality.py
└── tests/
    ├── test_alerts.py
    └── test_dcc.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run from CLI

```bash
python run_monitor.py \
  --start 2020-01-01 \
  --end 2026-03-28 \
  --window 500 \
  --refit-every 21 \
  --output-dir outputs
```

### Optional flags

```bash
python run_monitor.py --help
```

## Run the dashboard

```bash
streamlit run app.py
```


## Windows SSL / Yahoo Finance troubleshooting

If you see an error like:

```text
curl: (77) error setting certificate verify locations
```

that is usually **not** a ticker problem. It is typically a Windows + `curl_cffi` + certificate-path problem.

The most important fix is:

1. move the project and its virtual environment to an **ASCII-only path**
   - good: `C:\\quant\\crypto_monitor`
   - bad: folders containing characters like `–`, accented letters, or other non-ASCII symbols
2. recreate the virtual environment
3. reinstall dependencies
4. rerun the app

This project now also uses a safer fallback download path:
- it downloads tickers one by one instead of all at once
- it uses a custom Yahoo session
- by default it disables SSL verification inside that Yahoo session to bypass broken local CA path handling

That fallback is pragmatic for local development. For production, fix the certificate chain properly or use a licensed data vendor.

### Clean Windows reinstall

```powershell
cd C:mkdir quant
cd quant
python -m venv crypto_monitor_env
crypto_monitor_env\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Also keep the **project folder name itself** ASCII-only.

## Default symbol mapping

- BTC → `BTC-USD`
- ETH → `ETH-USD`
- SOL → `SOL-USD`
- SPX → `^GSPC`
- TLT → `TLT`
- GLD → `GLD`
- HYG → `HYG`

## Alert logic

The contagion engine computes:

- pairwise crypto→trad DCC correlations
- pairwise changes vs rolling baseline
- empirical tail p-values for each pair
- Benjamini–Hochberg FDR adjustment across pairs on each date
- aggregate contagion score

Risk state:

- **GREEN**: no meaningful co-movement spike
- **AMBER**: some pair-level breach or elevated aggregate stress
- **RED**: broad, statistically strong crypto→trad co-movement

## Important production notes

If you want this to be fund-grade instead of demo-grade, replace the default provider:

- crypto: exchange REST/WebSocket or consolidated crypto market data
- traditional assets: licensed equities/ETF/index vendor
- SPX especially should come from a properly licensed source if this goes live

Also, the rolling DCC implementation here uses **periodic re-estimation** and carries the latest estimate until the next refit. That is a sensible operational compromise for a first production build, but if you want a stricter institutional implementation you can extend the out-of-sample volatility filtering step.

## Testing

```bash
pytest -q
```

## Suggested next upgrades

1. Swap provider layer to Alpha Vantage / Polygon / institutional feeds
2. Add intraday realized volatility
3. Add Slack/email alert transport
4. Add database persistence and scheduled jobs
5. Add Diebold–Yilmaz spillover index
