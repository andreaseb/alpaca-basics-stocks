"""Evaluation entry point — runs a backtest of the moving-average strategy."""

import json
import logging
from configparser import ConfigParser
from datetime import datetime, timedelta
from pathlib import Path

from ..api.alpaca_connection import AlpacaConnection
from .backtester import Backtester

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configuration" / "evaluation" / "backtest.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def main() -> None:
    cfg = load_config()

    start = datetime.strptime(cfg.get("start", "2024-01-01"), "%Y-%m-%d")
    end_str = cfg.get("end")
    end = datetime.strptime(end_str, "%Y-%m-%d") if end_str else (datetime.now() - timedelta(minutes=16))

    config_parser = ConfigParser()
    config_parser.read("secrets.ini")
    api_key = config_parser.get("alpaca", "API_KEY")
    secret_key = config_parser.get("alpaca", "API_SECRET_KEY")

    paper = cfg.get("paper", True)

    conn = AlpacaConnection(api_key=api_key, secret_key=secret_key, paper=paper)

    bt = Backtester(
        connection=conn,
        symbol=cfg.get("symbol", "SPY"),
        short_window=cfg.get("short_window", 20),
        long_window=cfg.get("long_window", 50),
        start=start,
        end=end,
        initial_cash=cfg.get("initial_cash", 100_000.0),
        qty_per_trade=cfg.get("qty_per_trade", 1.0),
    )

    result = bt.run()

    print(result.summary())
    print("\nLetzte 10 Zeilen:")
    print(result.dataframe[["close", "sma_short", "sma_long", "signal"]].tail(10))

    if result.trades:
        print(f"\nAlle {result.num_trades} Trades:")
        for t in result.trades:
            print(f"  {t.date:%Y-%m-%d}  {t.side:4s}  {t.qty} x ${t.price:.2f}")


if __name__ == "__main__":
    main()
