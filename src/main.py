import json
import logging
from configparser import ConfigParser
from pathlib import Path

from .api.alpaca_connection import AlpacaConnection
from .signals.moving_average_signal import MovingAverageSignal
from .execution.trade_executor import TradeExecutor
from .bot.trading_bot import TradingBot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configuration" / "trading" / "trading.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def main() -> None:
    cfg = load_config()

    # Secrets lesen
    config_parser = ConfigParser()
    config_parser.read("secrets.ini")
    api_key = config_parser.get("alpaca", "API_KEY")
    secret_key = config_parser.get("alpaca", "API_SECRET_KEY")

    paper = cfg.get("paper", True)

    # 1 — Verbindung aufbauen
    conn = AlpacaConnection(api_key=api_key, secret_key=secret_key, paper=paper)

    # 2 — Signal-Generator konfigurieren
    signal_gen = MovingAverageSignal(
        connection=conn,
        symbol=cfg.get("symbol", "SPY"),
        short_window=cfg.get("short_window", 20),
        long_window=cfg.get("long_window", 50),
    )

    # 3 — Executor erstellen
    executor = TradeExecutor(
        connection=conn,
        signal_generator=signal_gen,
        qty=cfg.get("qty", 1.0),
    )

    if cfg.get("once", False):
        # Einmaliger Durchlauf
        result = executor.execute()
        print(f"\nSymbol : {result['symbol']}")
        print(f"Signal : {result['signal']}")
        print(f"Aktion : {result['action']}")
        if result["order"]:
            print(f"Order-ID: {result['order'].id}")
        print(result["dataframe"][["close", "sma_short", "sma_long"]].tail(10))
    else:
        # 4 — Kontinuierlicher Betrieb
        bot = TradingBot(
            connection=conn,
            signal_generator=signal_gen,
            executor=executor,
            interval_seconds=cfg.get("interval", 60),
        )
        bot.start()


if __name__ == "__main__":
    main()