"""Continuous trading bot that runs the signal → execute cycle on a schedule."""

from __future__ import annotations

import logging
import signal
import time
from datetime import datetime

from ..api.alpaca_connection import AlpacaConnection
from ..signals.moving_average_signal import MovingAverageSignal
from ..execution.trade_executor import TradeExecutor

logger = logging.getLogger(__name__)


class TradingBot:
    """Runs the TradeExecutor in a loop with a configurable interval.

    Args:
        connection: An AlpacaConnection instance.
        signal_generator: A MovingAverageSignal instance.
        executor: A TradeExecutor instance.
        interval_seconds: Seconds to wait between each cycle.
    """

    def __init__(
        self,
        connection: AlpacaConnection,
        signal_generator: MovingAverageSignal,
        executor: TradeExecutor,
        interval_seconds: int = 60,
    ):
        self.connection = connection
        self.signal_generator = signal_generator
        self.executor = executor
        self.interval_seconds = interval_seconds
        self._running = False

    def _on_stop_signal(self, signum, frame):
        """Handle SIGINT / SIGTERM for graceful shutdown."""
        logger.info("Received signal %s — stopping after current cycle.", signum)
        self._running = False

    def start(self) -> None:
        """Start the continuous trading loop.

        The loop runs until interrupted by SIGINT (Ctrl-C) or SIGTERM.
        """
        self._running = True

        # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._on_stop_signal)
        signal.signal(signal.SIGTERM, self._on_stop_signal)

        logger.info(
            "TradingBot gestartet — Symbol: %s | Intervall: %ds",
            self.signal_generator.symbol,
            self.interval_seconds,
        )

        cycle = 0
        while self._running:
            cycle += 1
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info("=== Zyklus %d — %s ===", cycle, ts)

            try:
                result = self.executor.execute()

                logger.info(
                    "Symbol: %s | Signal: %s | Aktion: %s",
                    result["symbol"],
                    result["signal"],
                    result["action"],
                )
                if result["order"]:
                    logger.info("Order-ID: %s", result["order"].id)

            except Exception:
                logger.exception("Fehler im Zyklus %d", cycle)

            if self._running:
                logger.info("Nächster Zyklus in %d Sekunden …", self.interval_seconds)
                # Sleep in small increments so we can react to stop signals quickly
                slept = 0
                while slept < self.interval_seconds and self._running:
                    time.sleep(min(1, self.interval_seconds - slept))
                    slept += 1

        logger.info("TradingBot gestoppt nach %d Zyklen.", cycle)

    def stop(self) -> None:
        """Request the bot to stop after the current cycle."""
        self._running = False
