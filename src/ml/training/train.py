import logging

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import os
import argparse
import numpy as np
from ..model.lstm_classifier import LSTMClassifier
from ..data.timeseries_dataset import TimeSeriesDataset
from ..training.utils import setup_logging, save_model, load_model, save_numpy, load_numpy


def train_model(model, train_loader, val_loader, epochs, lr, device, log=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        msg = f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f}"
        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, device)
            msg += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        if log:
            log.info(msg)
        else:
            print(msg)
    return model

def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    correct = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = F.cross_entropy(logits, y)
            total_loss += loss.item() * X.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
    avg_loss = total_loss / len(loader.dataset)
    acc = correct / len(loader.dataset)
    return avg_loss, acc

if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configuration/ml/train.json')
    parser.add_argument('--override', nargs='*', help='Optional key=value pairs to override config')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    # Optional overrides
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

    setup_logging(cfg['logfile'])
    log = logging.getLogger("train")


    # Daten laden
    if os.path.exists(cfg['train_data']) and os.path.exists(cfg['train_labels']):
        X = load_numpy(cfg['train_data'])
        y = load_numpy(cfg['train_labels'])
        log.info(f"Trainingsdaten geladen: {X.shape}, {y.shape}")
    else:
        num_samples, seq_len, num_features = 1000, 30, 8
        num_classes = 4
        X = np.random.randn(num_samples, seq_len, num_features)
        y = np.random.randint(0, num_classes, size=(num_samples,))
        save_numpy(X, cfg['train_data'])
        save_numpy(y, cfg['train_labels'])
        log.info("Dummy-Trainingsdaten erzeugt und gespeichert.")

    # Dynamischer Split, falls keine val_data/val_labels existieren
    val_split = float(cfg.get('val_split', 0.2))
    n = len(X)
    split_idx = int(n * (1 - val_split))
    if os.path.exists(cfg.get('val_data', '')) and os.path.exists(cfg.get('val_labels', '')):
        X_val = load_numpy(cfg['val_data'])
        y_val = load_numpy(cfg['val_labels'])
        log.info(f"Validierungsdaten geladen: {X_val.shape}, {y_val.shape}")
        X_train, y_train = X, y
    else:
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        log.info(f"Train/Val Split: {X_train.shape}, {X_val.shape}")

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'])

    num_features = X.shape[2]
    num_classes = 4
    model = LSTMClassifier(
        input_size=num_features,
        hidden_size=64,
        num_layers=2,
        num_classes=num_classes,
        dropout=0.3,
        use_gru=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.get('resume', False) and os.path.exists(cfg['model_path']):
        model = load_model(model, cfg['model_path'], device)
        log.info(f"Vortrainiertes Modell geladen: {cfg['model_path']}")

    model = train_model(model, train_loader, val_loader, epochs=cfg['epochs'], lr=cfg['lr'], device=device, log=log)
    save_model(model, cfg['model_path'])
    log.info(f"Modell gespeichert: {cfg['model_path']}")
