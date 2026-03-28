from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import warnings

import pandas as pd
import yfinance as yf

try:
    from curl_cffi import requests as curl_requests
except Exception:  # pragma: no cover - optional dependency path
    curl_requests = None


@dataclass(slots=True)
class PriceFetchResult:
    prices: pd.DataFrame
    raw: pd.DataFrame


class YahooFinanceProvider:
    """
    Frictionless default provider.

    This is fine for a first build.
    It is not what you should use for licensed institutional deployment.

    Notes
    -----
    Yahoo / yfinance can fail on some Windows setups when curl_cffi cannot open
    the CA bundle path. This class therefore:
    1) uses a custom session with SSL verification optionally disabled,
    2) downloads each ticker independently so one bad symbol does not poison all,
    3) returns partial data when possible and raises a diagnostic error otherwise.
    """

    def __init__(self, verify_ssl: bool = False, timeout: int = 30) -> None:
        self.verify_ssl = verify_ssl
        self.timeout = timeout

    def download_prices(
        self,
        symbol_map: Dict[str, str],
        start: str,
        end: str | None = None,
        price_field: str = "Adj Close",
    ) -> PriceFetchResult:
        session = self._build_session()
        prices: dict[str, pd.Series] = {}
        raw_frames: dict[str, pd.DataFrame] = {}
        failures: dict[str, str] = {}

        for asset, ticker in symbol_map.items():
            try:
                raw_single = self._download_single_ticker(
                    ticker=ticker,
                    start=start,
                    end=end,
                    session=session,
                )
                if raw_single is None or raw_single.empty:
                    failures[ticker] = "No rows returned by provider."
                    continue

                series = self._extract_series(raw=raw_single, ticker=ticker, field=price_field)
                if series.dropna().empty:
                    failures[ticker] = f"Downloaded data for {ticker} but {price_field}/Close was empty."
                    continue

                prices[asset] = series.rename(asset)
                raw_frames[ticker] = raw_single.copy()
            except Exception as exc:
                failures[ticker] = str(exc)

        if not prices:
            raise ValueError(self._format_download_error(failures))

        if failures:
            warnings.warn(
                "Partial download failure. Continuing with available assets. "
                + "; ".join(f"{ticker}: {msg}" for ticker, msg in failures.items()),
                RuntimeWarning,
                stacklevel=2,
            )

        price_df = pd.concat(prices, axis=1).sort_index()
        price_df.index = pd.to_datetime(price_df.index).tz_localize(None)

        raw = pd.concat(raw_frames, axis=1).sort_index() if raw_frames else pd.DataFrame(index=price_df.index)
        if not raw.empty:
            raw.index = pd.to_datetime(raw.index).tz_localize(None)

        return PriceFetchResult(prices=price_df, raw=raw)

    def _build_session(self):
        """Build a yfinance-compatible session when curl_cffi is available."""
        if curl_requests is None:
            return None

        session = curl_requests.Session(impersonate="chrome")
        if not self.verify_ssl:
            session.verify = False
        return session

    def _download_single_ticker(
        self,
        ticker: str,
        start: str,
        end: str | None,
        session,
    ) -> pd.DataFrame:
        kwargs = dict(
            tickers=ticker,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
            group_by="column",
            multi_level_index=False,
            timeout=self.timeout,
            repair=True,
        )
        if session is not None:
            kwargs["session"] = session

        df = yf.download(**kwargs)
        if df is None or df.empty:
            ticker_obj = yf.Ticker(ticker, session=session) if session is not None else yf.Ticker(ticker)
            df = ticker_obj.history(
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                repair=True,
                timeout=self.timeout,
            )
        return df

    @staticmethod
    def _extract_series(raw: pd.DataFrame, ticker: str, field: str) -> pd.Series:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker in raw.columns.get_level_values(0):
                sub = raw[ticker]
                if field in sub.columns:
                    return sub[field].rename(ticker)
                if "Close" in sub.columns:
                    return sub["Close"].rename(ticker)
            if field in raw.columns.get_level_values(0):
                sub = raw[field]
                if ticker in sub.columns:
                    return sub[ticker].rename(ticker)
            if "Close" in raw.columns.get_level_values(0):
                sub = raw["Close"]
                if ticker in sub.columns:
                    return sub[ticker].rename(ticker)

        if field in raw.columns:
            return raw[field].rename(ticker)
        if "Close" in raw.columns:
            return raw["Close"].rename(ticker)

        raise KeyError(f"Could not extract {field} or Close for {ticker}.")

    @staticmethod
    def _format_download_error(failures: dict[str, str]) -> str:
        details = "; ".join(f"{ticker}: {msg}" for ticker, msg in failures.items()) or "No provider details available."
        return (
            "No price data was downloaded. "
            "Most likely causes on Windows: "
            "(1) yfinance/curl_cffi SSL certificate path issue, especially when the virtualenv path contains non-ASCII characters; "
            "(2) broken certifi CA bundle; "
            "(3) temporary Yahoo Finance throttling. "
            "Fastest fix: move the project/venv to an ASCII-only path such as C:\\quant\\crypto_monitor, recreate the venv, "
            "or use the built-in insecure session fallback in this patched version. "
            f"Provider details: {details}"
        )
