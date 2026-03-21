import numpy as np
import pandas as pd
import argparse
import os
import json
import configparser
from src.evaluation.backtester import Backtester
from src.api.alpaca_connection import AlpacaConnection

def signal_to_label(signal):
    # Map signals to int: buy=0, sell=1, hold=2, no_action=3
    if signal == "BUY":
        return 0
    elif signal == "SELL":
        return 1
    elif signal == "HOLD":
        return 2
    else:
        return 3

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configuration/features/extract.json')
    parser.add_argument('--override', nargs='*', help='Optional key=value pairs to override config')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    if args.override:
        for kv in args.override:
            k, v = kv.split('=', 1)
            if v.lower() in ['true', 'false']:
                v = v.lower() == 'true'
            elif v.isdigit():
                v = int(v)
            else:
                try:
                    v = float(v)
                except ValueError:
                    pass
            cfg[k] = v

    # API keys aus secrets.ini oder env laden
    
    config = configparser.ConfigParser()
    config.read('secrets.ini')
    api_key = config.get('alpaca', 'API_KEY')
    secret_key = config.get('alpaca', 'API_SECRET_KEY')

    conn = AlpacaConnection(api_key, secret_key, paper=True)
    from datetime import datetime
    start = None
    end = None
    if cfg.get('start'):
        start = datetime.strptime(cfg['start'], "%Y-%m-%d")
    if cfg.get('end'):
        end = datetime.strptime(cfg['end'], "%Y-%m-%d")
    # TimeFrame aus Konfiguration lesen (Standard: 'Day')
    from alpaca.data.timeframe import TimeFrame
    tf_str = cfg.get('timeframe', 'Day')
    # Unterstützte Werte: 'Minute', 'Hour', 'Day', 'Week', 'Month'
    tf_map = {
        'Minute': TimeFrame.Minute,
        'Hour': TimeFrame.Hour,
        'Day': TimeFrame.Day,
        'Week': TimeFrame.Week,
        'Month': TimeFrame.Month
    }
    timeframe = tf_map.get(tf_str, TimeFrame.Day)

    bt = Backtester(
        connection=conn,
        symbol=cfg['symbol'],
        short_window=cfg['short_window'],
        long_window=cfg['long_window'],
        start=start,
        end=end,
        timeframe=timeframe,
    )
    df = bt._fetch_bars()
    df["sma_short"] = df["close"].rolling(window=cfg['short_window']).mean()
    df["sma_long"] = df["close"].rolling(window=cfg['long_window']).mean()
    df = df.dropna(subset=["sma_short", "sma_long"])
    df["prev_sma_short"] = df["sma_short"].shift(1)
    df["prev_sma_long"] = df["sma_long"].shift(1)
    def _classify(row):
        if pd.isna(row["prev_sma_short"]):
            return "HOLD"
        if row["prev_sma_short"] <= row["prev_sma_long"] and row["sma_short"] > row["sma_long"]:
            return "BUY"
        if row["prev_sma_short"] >= row["prev_sma_long"] and row["sma_short"] < row["sma_long"]:
            return "SELL"
        return "HOLD"
    df["signal"] = df.apply(_classify, axis=1)
    df["sma_cross"] = ((df["prev_sma_short"] <= df["prev_sma_long"]) & (df["sma_short"] > df["sma_long"])) | ((df["prev_sma_short"] >= df["prev_sma_long"]) & (df["sma_short"] < df["sma_long"]))
    df["sma_cross"] = df["sma_cross"].astype(int)

    # Features: open, close, high, low, volume, vwap, trade_count, sma_short, sma_long, sma_cross
    feature_cols = [
        "open", "close", "high", "low", "volume"
    ]
    if "vwap" in df.columns:
        feature_cols.append("vwap")
    if "trade_count" in df.columns:
        feature_cols.append("trade_count")
    feature_cols += ["sma_short", "sma_long", "sma_cross"]
    # Rolling-Window-Feature-Export
    seq_len = cfg.get('seq_len', 30)
    feature_arr = df[feature_cols].values
    label_arr = df["signal"].map(signal_to_label).values

    X_seq = []
    y_seq = []
    for i in range(seq_len - 1, len(df)):
        X_seq.append(feature_arr[i - seq_len + 1:i + 1])  # shape: (seq_len, n_features)
        y_seq.append(label_arr[i])  # Label: Signal am letzten Zeitpunkt
    X_seq = np.stack(X_seq)  # shape: (n_samples, seq_len, n_features)
    y_seq = np.array(y_seq)

    os.makedirs(os.path.dirname(cfg['out_X']), exist_ok=True)
    np.save(cfg['out_X'], X_seq)
    np.save(cfg['out_y'], y_seq)
    print(f"Features (Rolling Window) gespeichert: {cfg['out_X']}  Labels: {cfg['out_y']}")

if __name__ == "__main__":
    main()
