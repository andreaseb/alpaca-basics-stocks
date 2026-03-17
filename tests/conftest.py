"""Shared fixtures for all tests."""

import pytest
from unittest.mock import MagicMock

from src.api.alpaca_connection import AlpacaConnection


@pytest.fixture
def mock_connection():
    """Return an AlpacaConnection with mocked internals (no real API calls)."""
    conn = AlpacaConnection.__new__(AlpacaConnection)
    conn._api_key = "test-key"
    conn._secret_key = "test-secret"
    conn._paper = True
    conn._trading_client = MagicMock()
    conn._data_client = MagicMock()
    return conn
