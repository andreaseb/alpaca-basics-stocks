"""Manages the connection to the Alpaca API."""

import os
import logging

from alpaca.trading.client import TradingClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

logger = logging.getLogger(__name__)


class AlpacaConnection:
    """Manages Alpaca API clients for trading and market data."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        paper: bool = True,
    ):
        self._api_key = api_key
        self._secret_key = secret_key

        if not self._api_key or not self._secret_key:
            raise ValueError(
                "API key and secret key must be provided or set as "
                "environment variables ALPACA_API_KEY / ALPACA_SECRET_KEY."
            )

        self._paper = paper
        self._trading_client: TradingClient | None = None
        self._data_client: StockHistoricalDataClient | None = None

    @property
    def trading_client(self) -> TradingClient:
        """Lazily initialise and return the TradingClient."""
        if self._trading_client is None:
            self._trading_client = TradingClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
                paper=self._paper,
            )
            logger.info("TradingClient initialised (paper=%s)", self._paper)
        return self._trading_client

    @property
    def data_client(self) -> StockHistoricalDataClient:
        """Lazily initialise and return the StockHistoricalDataClient."""
        if self._data_client is None:
            self._data_client = StockHistoricalDataClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
            )
            logger.info("StockHistoricalDataClient initialised")
        return self._data_client

    def get_account(self):
        """Return the current trading account information."""
        return self.trading_client.get_account()

    def get_bars(self, request: StockBarsRequest):
        """Fetch historical bar data for a symbol.

        Args:
            request: A StockBarsRequest describing symbol, timeframe, etc.

        Returns:
            A barset returned by the Alpaca data API.
        """
        return self.data_client.get_stock_bars(request)
