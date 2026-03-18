"""Trading signal based on crossing moving averages (SMA)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from enum import Enum

import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from ..api.alpaca_connection import AlpacaConnection

logger = logging.getLogger(__name__)


class Signal(Enum):
    """Possible trading signals."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class MovingAverageSignal:
    """Generates BUY / SELL / HOLD signals from two simple moving averages.

    A *golden cross* (short SMA crosses above long SMA) triggers a BUY.
    A *death cross* (short SMA crosses below long SMA) triggers a SELL.
    Otherwise the signal is HOLD.

    Args:
        connection: An AlpacaConnection instance used to fetch market data.
        symbol: The ticker symbol to analyse (e.g. ``"SPY"``).
        short_window: Number of bars for the short (fast) SMA.
        long_window: Number of bars for the long (slow) SMA.
        timeframe: Bar timeframe — defaults to daily bars.
    """

    def __init__(
        self,
        connection: AlpacaConnection,
        symbol: str = "SPY",
        short_window: int = 20,
        long_window: int = 50,
        timeframe: TimeFrame = TimeFrame.Day,
    ):
        if short_window >= long_window:
            raise ValueError("short_window must be smaller than long_window")

        self.connection = connection
        self.symbol = symbol
        self.short_window = short_window
        self.long_window = long_window
        self.timeframe = timeframe

    def _fetch_bars(self) -> pd.DataFrame:
        """Fetch enough historical bars to compute both SMAs."""
        # We need at least long_window + 1 bars to detect a crossover.
        # Fetch extra bars as a buffer for weekends / holidays.
        lookback_days = int(self.long_window * 2)
        start = datetime.now() - timedelta(days=lookback_days)
        # Free-tier Alpaca data is delayed by 15 minutes.
        end = datetime.now() - timedelta(minutes=16)

        request = StockBarsRequest(
            symbol_or_symbols=self.symbol,
            timeframe=self.timeframe,
            start=start,
            end=end,
            feed=DataFeed.IEX,
        )
        barset = self.connection.get_bars(request)
        df = barset.df
        # When multiple symbols are requested the index is a MultiIndex.
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(self.symbol, level="symbol")
        return df

    def compute(self) -> tuple[Signal, pd.DataFrame]:
        """Compute the current signal and return it alongside the enriched DataFrame.

        Returns:
            A tuple ``(signal, dataframe)`` where *dataframe* contains the
            close price and both SMA columns.
        """
        df = self._fetch_bars()
        df["sma_short"] = df["close"].rolling(window=self.short_window).mean()
        df["sma_long"] = df["close"].rolling(window=self.long_window).mean()

        # Drop rows where SMAs are not yet available
        df = df.dropna(subset=["sma_short", "sma_long"])

        if len(df) < 2:
            logger.warning("Not enough data to determine a crossover.")
            return Signal.HOLD, df

        prev = df.iloc[-2]
        curr = df.iloc[-1]

        # Detect crossover between the last two bars
        if prev["sma_short"] <= prev["sma_long"] and curr["sma_short"] > curr["sma_long"]:
            signal = Signal.BUY
        elif prev["sma_short"] >= prev["sma_long"] and curr["sma_short"] < curr["sma_long"]:
            signal = Signal.SELL
        else:
            signal = Signal.HOLD

        logger.info(
            "%s | SMA(%d)=%.2f  SMA(%d)=%.2f → %s",
            self.symbol,
            self.short_window,
            curr["sma_short"],
            self.long_window,
            curr["sma_long"],
            signal.value,
        )

        return signal, df
