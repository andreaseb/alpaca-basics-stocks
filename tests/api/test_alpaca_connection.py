"""Tests for AlpacaConnection."""

import pytest
from unittest.mock import patch, MagicMock

from src.api.alpaca_connection import AlpacaConnection


class TestAlpacaConnectionInit:
    def test_valid_credentials(self):
        conn = AlpacaConnection(api_key="key", secret_key="secret", paper=True)
        assert conn._api_key == "key"
        assert conn._secret_key == "secret"
        assert conn._paper is True

    def test_empty_api_key_raises(self):
        with pytest.raises(ValueError, match="API key and secret key"):
            AlpacaConnection(api_key="", secret_key="secret")

    def test_empty_secret_key_raises(self):
        with pytest.raises(ValueError, match="API key and secret key"):
            AlpacaConnection(api_key="key", secret_key="")


class TestAlpacaConnectionClients:
    @patch("src.api.alpaca_connection.TradingClient")
    def test_trading_client_lazy_init(self, mock_cls):
        conn = AlpacaConnection(api_key="key", secret_key="secret", paper=True)
        assert conn._trading_client is None

        client = conn.trading_client
        mock_cls.assert_called_once_with(api_key="key", secret_key="secret", paper=True)
        assert client is mock_cls.return_value

    @patch("src.api.alpaca_connection.TradingClient")
    def test_trading_client_cached(self, mock_cls):
        conn = AlpacaConnection(api_key="key", secret_key="secret")
        _ = conn.trading_client
        _ = conn.trading_client
        mock_cls.assert_called_once()

    @patch("src.api.alpaca_connection.StockHistoricalDataClient")
    def test_data_client_lazy_init(self, mock_cls):
        conn = AlpacaConnection(api_key="key", secret_key="secret")
        assert conn._data_client is None

        client = conn.data_client
        mock_cls.assert_called_once_with(api_key="key", secret_key="secret")
        assert client is mock_cls.return_value

    @patch("src.api.alpaca_connection.StockHistoricalDataClient")
    def test_data_client_cached(self, mock_cls):
        conn = AlpacaConnection(api_key="key", secret_key="secret")
        _ = conn.data_client
        _ = conn.data_client
        mock_cls.assert_called_once()


class TestAlpacaConnectionMethods:
    def test_get_account_delegates(self, mock_connection):
        mock_connection.get_account()
        mock_connection._trading_client.get_account.assert_called_once()

    def test_get_bars_delegates(self, mock_connection):
        request = MagicMock()
        mock_connection.get_bars(request)
        mock_connection._data_client.get_stock_bars.assert_called_once_with(request)
