"""Backtester — evaluates a MovingAverage signal strategy against historical data."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from ..api.alpaca_connection import AlpacaConnection
from ..signals.moving_average_signal import Signal

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """A single simulated trade."""
    date: datetime
    side: str          # "BUY" or "SELL"
    price: float
    qty: float


@dataclass
class BacktestResult:
    """Summary produced by the Backtester."""
    symbol: str
    start: datetime
    end: datetime
    short_window: int
    long_window: int
    initial_cash: float
    final_cash: float
    final_position_qty: float
    final_position_value: float
    total_equity: float
    total_return_pct: float
    num_trades: int
    trades: list[Trade] = field(repr=False)
    dataframe: pd.DataFrame = field(repr=False)

    def summary(self) -> str:
        lines = [
            f"{'='*50}",
            f"  Backtest: {self.symbol}",
            f"  Zeitraum: {self.start:%Y-%m-%d} → {self.end:%Y-%m-%d}",
            f"  SMA: {self.short_window} / {self.long_window}",
            f"{'='*50}",
            f"  Startkapital      : ${self.initial_cash:>12,.2f}",
            f"  Endkapital (Cash) : ${self.final_cash:>12,.2f}",
            f"  Position          : {self.final_position_qty} Stk. (${self.final_position_value:,.2f})",
            f"  Gesamtwert        : ${self.total_equity:>12,.2f}",
            f"  Rendite           : {self.total_return_pct:>+11.2f} %",
            f"  Anzahl Trades     : {self.num_trades}",
            f"{'='*50}",
        ]
        return "\n".join(lines)


class Backtester:
    """Simulates the moving-average crossover strategy on historical bars.

    Args:
        connection: AlpacaConnection for fetching historical data.
        symbol: Ticker symbol to backtest.
        short_window: Short SMA period.
        long_window: Long SMA period.
        start: Start date for the backtest.
        end: End date for the backtest.
        timeframe: Bar timeframe (default: daily).
        initial_cash: Starting capital in USD.
        qty_per_trade: Shares to buy/sell per signal.
    """

    def __init__(
        self,
        connection: AlpacaConnection,
        symbol: str = "SPY",
        short_window: int = 20,
        long_window: int = 50,
        start: datetime | None = None,
        end: datetime | None = None,
        timeframe: TimeFrame = TimeFrame.Day,
        initial_cash: float = 100_000.0,
        qty_per_trade: float = 1.0,
    ):
        if short_window >= long_window:
            raise ValueError("short_window must be smaller than long_window")

        self.connection = connection
        self.symbol = symbol
        self.short_window = short_window
        self.long_window = long_window
        self.start = start or datetime(2024, 1, 1)
        # Free-tier Alpaca data is delayed by 15 minutes.
        self.end = end
        self.timeframe = timeframe
        self.initial_cash = initial_cash
        self.qty_per_trade = qty_per_trade

    def _fetch_bars(self) -> pd.DataFrame:
        """Fetch historical bars for the full backtest period.

        Requests extra bars before ``self.start`` so the long SMA is
        available from the first evaluation date.
        """
        buffer_days = int(self.long_window * 2.5)
        fetch_start = self.start - timedelta(days=buffer_days)

        request = StockBarsRequest(
            symbol_or_symbols=self.symbol,
            timeframe=self.timeframe,
            start=fetch_start,
            end=self.end,
            feed=DataFeed.IEX,
        )
        barset = self.connection.get_bars(request)
        df = barset.df

        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(self.symbol, level="symbol")

        return df

    def run(self) -> BacktestResult:
        """Execute the backtest and return a BacktestResult."""
        df = self._fetch_bars()

        df["sma_short"] = df["close"].rolling(window=self.short_window).mean()
        df["sma_long"] = df["close"].rolling(window=self.long_window).mean()
        df = df.dropna(subset=["sma_short", "sma_long"])

        # Only evaluate from the requested start date onward
        start_ts = pd.Timestamp(self.start, tz=df.index.tz) if df.index.tz else pd.Timestamp(self.start)
        df_eval = df.loc[df.index >= start_ts].copy()

        if len(df_eval) < 2:
            raise ValueError("Not enough data in the evaluation period.")

        # Detect signals for every bar
        df_eval["prev_sma_short"] = df_eval["sma_short"].shift(1)
        df_eval["prev_sma_long"] = df_eval["sma_long"].shift(1)

        def _classify(row):
            if pd.isna(row["prev_sma_short"]):
                return Signal.HOLD
            if row["prev_sma_short"] <= row["prev_sma_long"] and row["sma_short"] > row["sma_long"]:
                return Signal.BUY
            if row["prev_sma_short"] >= row["prev_sma_long"] and row["sma_short"] < row["sma_long"]:
                return Signal.SELL
            return Signal.HOLD

        df_eval["signal"] = df_eval.apply(_classify, axis=1)

        # Simulate trades
        cash = self.initial_cash
        position_qty = 0.0
        trades: list[Trade] = []

        for idx, row in df_eval.iterrows():
            price = row["close"]
            sig = row["signal"]

            if sig == Signal.BUY and cash >= price * self.qty_per_trade:
                cash -= price * self.qty_per_trade
                position_qty += self.qty_per_trade
                trades.append(Trade(date=idx, side="BUY", price=price, qty=self.qty_per_trade))

            elif sig == Signal.SELL and position_qty >= self.qty_per_trade:
                cash += price * self.qty_per_trade
                position_qty -= self.qty_per_trade
                trades.append(Trade(date=idx, side="SELL", price=price, qty=self.qty_per_trade))

        last_price = df_eval["close"].iloc[-1]
        position_value = position_qty * last_price
        total_equity = cash + position_value
        total_return_pct = ((total_equity - self.initial_cash) / self.initial_cash) * 100

        result = BacktestResult(
            symbol=self.symbol,
            start=self.start,
            end=self.end,
            short_window=self.short_window,
            long_window=self.long_window,
            initial_cash=self.initial_cash,
            final_cash=cash,
            final_position_qty=position_qty,
            final_position_value=position_value,
            total_equity=total_equity,
            total_return_pct=total_return_pct,
            num_trades=len(trades),
            trades=trades,
            dataframe=df_eval,
        )

        logger.info("Backtest abgeschlossen — %d Trades, Rendite: %.2f%%", len(trades), total_return_pct)
        return result
