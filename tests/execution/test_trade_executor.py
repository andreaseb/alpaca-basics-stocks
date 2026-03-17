"""Tests for TradeExecutor."""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd

from src.execution.trade_executor import TradeExecutor
from src.signals.moving_average_signal import MovingAverageSignal, Signal


@pytest.fixture
def executor_setup(mock_connection):
    """Return (executor, mock_signal_gen, mock_connection)."""
    signal_gen = MagicMock(spec=MovingAverageSignal)
    signal_gen.symbol = "SPY"
    executor = TradeExecutor(
        connection=mock_connection,
        signal_generator=signal_gen,
        qty=2.0,
    )
    return executor, signal_gen, mock_connection


class TestTradeExecutorInit:
    def test_attributes(self, executor_setup):
        executor, signal_gen, conn = executor_setup
        assert executor.connection is conn
        assert executor.signal_generator is signal_gen
        assert executor.qty == 2.0


class TestTradeExecutorBuy:
    def test_buy_signal_submits_order(self, executor_setup):
        executor, signal_gen, conn = executor_setup
        df = pd.DataFrame({"close": [100.0]})
        signal_gen.compute.return_value = (Signal.BUY, df)

        fake_order = MagicMock()
        fake_order.id = "order-123"
        conn.trading_client.submit_order.return_value = fake_order

        result = executor.execute()

        assert result["signal"] == "BUY"
        assert result["action"] == "ORDER_SUBMITTED"
        assert result["order"] is fake_order
        conn.trading_client.submit_order.assert_called_once()


class TestTradeExecutorSell:
    def test_sell_signal_with_position_submits_order(self, executor_setup):
        executor, signal_gen, conn = executor_setup
        df = pd.DataFrame({"close": [100.0]})
        signal_gen.compute.return_value = (Signal.SELL, df)

        # Simulate an open position
        position = MagicMock()
        position.qty = "5.0"
        conn.trading_client.get_open_position.return_value = position

        fake_order = MagicMock()
        fake_order.id = "order-456"
        conn.trading_client.submit_order.return_value = fake_order

        result = executor.execute()

        assert result["signal"] == "SELL"
        assert result["action"] == "ORDER_SUBMITTED"
        assert result["order"] is fake_order

    def test_sell_signal_without_position_no_action(self, executor_setup):
        executor, signal_gen, conn = executor_setup
        df = pd.DataFrame({"close": [100.0]})
        signal_gen.compute.return_value = (Signal.SELL, df)

        # No position → get_open_position raises
        conn.trading_client.get_open_position.side_effect = Exception("no position")

        result = executor.execute()

        assert result["signal"] == "SELL"
        assert result["action"] == "NO_ACTION"
        assert result["order"] is None

    def test_sell_qty_capped_at_position(self, executor_setup):
        """If position qty < executor.qty, sell only what we have."""
        executor, signal_gen, conn = executor_setup
        executor.qty = 10.0

        df = pd.DataFrame({"close": [100.0]})
        signal_gen.compute.return_value = (Signal.SELL, df)

        position = MagicMock()
        position.qty = "3.0"
        conn.trading_client.get_open_position.return_value = position

        fake_order = MagicMock()
        conn.trading_client.submit_order.return_value = fake_order

        result = executor.execute()

        # The submitted order should use min(10.0, 3.0) = 3.0
        submitted_request = conn.trading_client.submit_order.call_args[0][0]
        assert float(submitted_request.qty) == 3.0


class TestTradeExecutorHold:
    def test_hold_signal_no_action(self, executor_setup):
        executor, signal_gen, conn = executor_setup
        df = pd.DataFrame({"close": [100.0]})
        signal_gen.compute.return_value = (Signal.HOLD, df)

        result = executor.execute()

        assert result["signal"] == "HOLD"
        assert result["action"] == "NO_ACTION"
        assert result["order"] is None
        conn.trading_client.submit_order.assert_not_called()


class TestTradeExecutorResult:
    def test_result_contains_expected_keys(self, executor_setup):
        executor, signal_gen, _ = executor_setup
        df = pd.DataFrame({"close": [100.0]})
        signal_gen.compute.return_value = (Signal.HOLD, df)

        result = executor.execute()

        assert "symbol" in result
        assert "signal" in result
        assert "action" in result
        assert "order" in result
        assert "dataframe" in result
        assert result["symbol"] == "SPY"
