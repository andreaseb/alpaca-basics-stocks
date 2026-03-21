import numpy as np
from src.signals.ml_model_signal import MLModelSignal

class MLModelSignalWrapper:
    """
    Wrapper für MLModelSignal, um compute() wie bei MovingAverageSignal bereitzustellen.
    """
    def __init__(self, model_path, input_size, seq_len, symbol, feature_fn, device="cpu"):
        self.symbol = symbol
        self.model_signal = MLModelSignal(model_path, input_size, seq_len, device)
        self.feature_fn = feature_fn  # Funktion, die das aktuelle Feature-Window liefert

    def compute(self):
        # Feature-Window erzeugen (z.B. aus aktuellen Marktdaten)
        feature_window = self.feature_fn()  # shape: (seq_len, n_features)
        pred = self.model_signal.get_signal(feature_window)
        # Mapping zu Signal-Enum-String
        mapping = {0: "BUY", 1: "SELL", 2: "HOLD", 3: "NO_ACTION"}
        signal_str = mapping.get(pred, "HOLD")
        return signal_str, None  # Zweiter Wert ist für Kompatibilität (z.B. DataFrame)
