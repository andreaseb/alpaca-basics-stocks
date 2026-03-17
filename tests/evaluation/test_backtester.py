"""Tests for Backtester."""

import pytest
from unittest.mock import MagicMock
from datetime import datetime

import pandas as pd
import numpy as np

from src.evaluation.backtester import Backtester, BacktestResult, Trade
from src.signals.moving_average_signal import Signal


def _make_bars(prices: list[float], start: str = "2023-06-01") -> pd.DataFrame:
    """Build a DataFrame mimicking Alpaca bar data."""
    index = pd.date_range(start, periods=len(prices), freq="B")
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1000] * len(prices),
        },
        index=index,
    )


@pytest.fixture
def bt_connection(mock_connection):
    """Fixture that returns a mock connection wired to return fake bars."""
    return mock_connection


class TestBacktesterInit:
    def test_valid_windows(self, bt_connection):
        bt = Backtester(bt_connection, short_window=10, long_window=30)
        assert bt.short_window == 10
        assert bt.long_window == 30

    def test_short_ge_long_raises(self, bt_connection):
        with pytest.raises(ValueError, match="short_window must be smaller"):
            Backtester(bt_connection, short_window=50, long_window=50)

    def test_defaults(self, bt_connection):
        bt = Backtester(bt_connection)
        assert bt.symbol == "SPY"
        assert bt.initial_cash == 100_000.0
        assert bt.qty_per_trade == 1.0


class TestBacktesterRun:
    def _wire_bars(self, mock_conn, prices, start="2023-06-01"):
        barset = MagicMock()
        barset.df = _make_bars(prices, start)
        mock_conn._data_client.get_stock_bars.return_value = barset

    def test_no_trades_on_flat_prices(self, bt_connection):
        """Flat prices → no crossover → no trades."""
        prices = [100.0] * 80
        self._wire_bars(bt_connection, prices)

        bt = Backtester(
            bt_connection,
            symbol="TEST",
            short_window=3,
            long_window=5,
            start=datetime(2023, 8, 1),
            end=datetime(2023, 10, 30),
            initial_cash=10_000.0,
        )
        result = bt.run()

        assert result.num_trades == 0
        assert result.final_cash == 10_000.0
        assert result.total_return_pct == pytest.approx(0.0)

    def test_buy_and_sell_cycle(self, bt_connection):
        """Declining → rising → declining prices trigger BUY then SELL."""
        # Start high, decline → short SMA below long SMA
        # Then rise sharply → golden cross (BUY)
        # Then decline again → death cross (SELL)
        prices = (
            [200.0] * 5
            + [200 - i * 5 for i in range(1, 11)]   # decline to 150
            + [150.0] * 5
            + [150 + i * 10 for i in range(1, 11)]   # rise to 250
            + [250.0] * 5
            + [250 - i * 10 for i in range(1, 11)]   # fall back to 150
            + [150.0] * 5
        )
        self._wire_bars(bt_connection, prices, start="2023-01-01")

        bt = Backtester(
            bt_connection,
            symbol="TEST",
            short_window=3,
            long_window=5,
            start=datetime(2023, 1, 10),
            end=datetime(2023, 12, 31),
            initial_cash=100_000.0,
            qty_per_trade=1.0,
        )
        result = bt.run()

        assert result.num_trades >= 1
        assert len(result.trades) == result.num_trades
        assert all(isinstance(t, Trade) for t in result.trades)

    def test_insufficient_data_raises(self, bt_connection):
        """Too few rows in the evaluation window should raise."""
        prices = [100.0] * 10
        self._wire_bars(bt_connection, prices, start="2023-06-01")

        bt = Backtester(
            bt_connection,
            symbol="TEST",
            short_window=3,
            long_window=5,
            # start far after available data
            start=datetime(2025, 1, 1),
            end=datetime(2025, 12, 31),
        )
        with pytest.raises(ValueError, match="Not enough data"):
            bt.run()

    def test_result_fields(self, bt_connection):
        prices = [100.0] * 80
        self._wire_bars(bt_connection, prices)

        bt = Backtester(
            bt_connection,
            symbol="TEST",
            short_window=3,
            long_window=5,
            start=datetime(2023, 8, 1),
            end=datetime(2023, 10, 30),
            initial_cash=50_000.0,
        )
        result = bt.run()

        assert isinstance(result, BacktestResult)
        assert result.symbol == "TEST"
        assert result.short_window == 3
        assert result.long_window == 5
        assert result.initial_cash == 50_000.0
        assert isinstance(result.dataframe, pd.DataFrame)
        assert "signal" in result.dataframe.columns

    def test_cash_not_negative_after_buys(self, bt_connection):
        """Cash should never go negative."""
        prices = [10.0] * 10 + list(range(10, 50))
        self._wire_bars(bt_connection, prices, start="2023-06-01")

        bt = Backtester(
            bt_connection,
            symbol="TEST",
            short_window=3,
            long_window=5,
            start=datetime(2023, 7, 1),
            end=datetime(2023, 12, 31),
            initial_cash=100.0,   # very low cash
            qty_per_trade=1.0,
        )
        result = bt.run()

        assert result.final_cash >= 0


class TestBacktestResultSummary:
    def test_summary_contains_key_info(self):
        result = BacktestResult(
            symbol="SPY",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 12, 31),
            short_window=20,
            long_window=50,
            initial_cash=100_000.0,
            final_cash=95_000.0,
            final_position_qty=2.0,
            final_position_value=10_000.0,
            total_equity=105_000.0,
            total_return_pct=5.0,
            num_trades=4,
            trades=[],
            dataframe=pd.DataFrame(),
        )

        text = result.summary()

        assert "SPY" in text
        assert "2024-01-01" in text
        assert "20 / 50" in text
        assert "5.00" in text
        assert "4" in text


class TestTradeDataclass:
    def test_trade_fields(self):
        t = Trade(date=datetime(2024, 3, 1), side="BUY", price=150.0, qty=2.0)
        assert t.side == "BUY"
        assert t.price == 150.0
        assert t.qty == 2.0
