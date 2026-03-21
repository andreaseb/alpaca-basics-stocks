import json
import logging
from configparser import ConfigParser
from pathlib import Path

from .api.alpaca_connection import AlpacaConnection
from .signals.ml_model_signal_wrapper import MLModelSignalWrapper
import numpy as np
import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.enums import DataFeed
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
def get_latest_feature_window(conn, symbol, seq_len, feature_cols, timeframe):
    end = datetime.now()
    start = end - timedelta(days=seq_len * 2)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=timeframe,
        start=start,
        end=end,
        feed=DataFeed.IEX,
    )
    df = conn.get_bars(request).df
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")
    features = df[feature_cols].values[-seq_len:]
    return features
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


    # 2 — MLModelSignalWrapper als Signal-Generator konfigurieren
    model_path = cfg.get("model_path", "out/model.pt")
    input_size = int(cfg.get("input_size", 10))
    seq_len = int(cfg.get("seq_len", 30))
    symbol = cfg.get("symbol", "SPY")
    feature_cols = cfg.get("feature_cols", ["open", "close", "high", "low", "volume", "sma_short", "sma_long", "sma_cross"])
    # TimeFrame dynamisch aus String
    tf_map = {"Minute": TimeFrame.Minute, "Hour": TimeFrame.Hour, "Day": TimeFrame.Day, "Week": TimeFrame.Week, "Month": TimeFrame.Month}
    timeframe = tf_map.get(cfg.get("timeframe", "Hour"), TimeFrame.Hour)

    feature_fn = lambda: get_latest_feature_window(conn, symbol, seq_len, feature_cols, timeframe)
    signal_gen = MLModelSignalWrapper(model_path, input_size, seq_len, symbol, feature_fn)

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