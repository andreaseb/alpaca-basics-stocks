"""Tests for TradingBot."""

import pytest
from unittest.mock import MagicMock, patch
import threading
import time

from src.bot.trading_bot import TradingBot
from src.signals.moving_average_signal import MovingAverageSignal, Signal


@pytest.fixture
def bot_setup(mock_connection):
    """Return (bot, mock_executor, mock_signal_gen)."""
    signal_gen = MagicMock(spec=MovingAverageSignal)
    signal_gen.symbol = "SPY"

    executor = MagicMock()
    executor.execute.return_value = {
        "symbol": "SPY",
        "signal": "HOLD",
        "action": "NO_ACTION",
        "order": None,
        "dataframe": None,
    }

    bot = TradingBot(
        connection=mock_connection,
        signal_generator=signal_gen,
        executor=executor,
        interval_seconds=1,
    )
    return bot, executor, signal_gen


class TestTradingBotInit:
    def test_attributes(self, bot_setup):
        bot, executor, signal_gen = bot_setup
        assert bot.interval_seconds == 1
        assert bot._running is False
        assert bot.executor is executor
        assert bot.signal_generator is signal_gen


class TestTradingBotStop:
    def test_stop_sets_running_false(self, bot_setup):
        bot, _, _ = bot_setup
        bot._running = True
        bot.stop()
        assert bot._running is False


class TestTradingBotStart:
    def test_runs_at_least_one_cycle(self, bot_setup):
        bot, executor, _ = bot_setup

        # Stop the bot after the first execution
        def stop_after_first(*args, **kwargs):
            bot._running = False
            return {
                "symbol": "SPY",
                "signal": "HOLD",
                "action": "NO_ACTION",
                "order": None,
                "dataframe": None,
            }

        executor.execute.side_effect = stop_after_first

        bot.start()

        executor.execute.assert_called_once()

    def test_handles_executor_exception(self, bot_setup):
        bot, executor, _ = bot_setup
        call_count = 0

        def fail_then_stop(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("API error")
            bot._running = False
            return {
                "symbol": "SPY",
                "signal": "HOLD",
                "action": "NO_ACTION",
                "order": None,
                "dataframe": None,
            }

        executor.execute.side_effect = fail_then_stop

        # Should not raise — errors are caught
        bot.start()

        assert call_count == 2

    def test_signal_handler_stops_bot(self, bot_setup):
        bot, _, _ = bot_setup
        bot._running = True
        bot._on_stop_signal(2, None)  # SIGINT = 2
        assert bot._running is False
