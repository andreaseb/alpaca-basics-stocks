"""Executes trades on Alpaca based on signals from MovingAverageSignal."""

from __future__ import annotations

import logging

from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from ..api.alpaca_connection import AlpacaConnection
from ..signals.moving_average_signal import MovingAverageSignal, Signal

logger = logging.getLogger(__name__)


class TradeExecutor:
    """Sends orders to the Alpaca trading platform based on computed signals.

    Args:
        connection: An AlpacaConnection instance.
        signal_generator: A MovingAverageSignal instance that produces trading signals.
        qty: The number of shares (or fractional shares) per order.
    """

    def __init__(
        self,
        connection: AlpacaConnection,
        signal_generator: MovingAverageSignal,
        qty: float = 1.0,
    ):
        self.connection = connection
        self.signal_generator = signal_generator
        self.qty = qty

    def _current_position_qty(self) -> float:
        """Return the current position quantity for the symbol, or 0."""
        try:
            position = self.connection.trading_client.get_open_position(
                self.signal_generator.symbol
            )
            return float(position.qty)
        except Exception:
            return 0.0

    def _submit_order(self, side: OrderSide) -> object:
        """Submit a market order and return the order object."""
        order_request = MarketOrderRequest(
            symbol=self.signal_generator.symbol,
            qty=self.qty,
            side=side,
            time_in_force=TimeInForce.DAY,
        )
        order = self.connection.trading_client.submit_order(order_request)
        logger.info(
            "Order submitted: %s %s x%s — order id %s",
            side.value,
            self.signal_generator.symbol,
            self.qty,
            order.id,
        )
        return order

    def execute(self) -> dict:
        """Compute the signal and execute the appropriate trade.

        Returns:
            A dict summarising what happened::

                {
                    "symbol": "SPY",
                    "signal": "BUY",
                    "action": "ORDER_SUBMITTED" | "NO_ACTION",
                    "order": <Order object or None>,
                }
        """
        signal, df = self.signal_generator.compute()
        result: dict = {
            "symbol": self.signal_generator.symbol,
            "signal": signal.value,
            "action": "NO_ACTION",
            "order": None,
            "dataframe": df,
        }

        if signal == Signal.BUY:
            order = self._submit_order(OrderSide.BUY)
            result["action"] = "ORDER_SUBMITTED"
            result["order"] = order

        elif signal == Signal.SELL:
            # Only sell if we actually hold a position
            pos_qty = self._current_position_qty()
            if pos_qty > 0:
                sell_qty = min(self.qty, pos_qty)
                order_request = MarketOrderRequest(
                    symbol=self.signal_generator.symbol,
                    qty=sell_qty,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                )
                order = self.connection.trading_client.submit_order(order_request)
                logger.info(
                    "SELL order submitted: %s x%s — order id %s",
                    self.signal_generator.symbol,
                    sell_qty,
                    order.id,
                )
                result["action"] = "ORDER_SUBMITTED"
                result["order"] = order
            else:
                logger.info("SELL signal but no open position — skipping.")

        else:
            logger.info("HOLD — no action taken.")

        return result
