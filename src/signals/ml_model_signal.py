import torch
import numpy as np
from src.ml.model.lstm_classifier import LSTMClassifier

class MLModelSignal:
    """
    Signal-Generator, der ein trainiertes ML-Modell (z.B. LSTM) für Vorhersagen nutzt.
    """
    def __init__(self, model_path, input_size, seq_len, device="cpu"):
        self.device = torch.device(device)
        self.model = LSTMClassifier(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            num_classes=4,
            dropout=0.3,
            use_gru=False,
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.seq_len = seq_len

    def get_signal(self, feature_window: np.ndarray):
        """
        feature_window: np.ndarray der Form (seq_len, n_features)
        Rückgabe: int (0=BUY, 1=SELL, 2=HOLD, 3=NO_ACTION)
        """
        x = torch.tensor(feature_window[None, ...], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(x)
            pred = logits.argmax(dim=1).item()
        return pred
