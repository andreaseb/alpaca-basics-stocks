import torch
from torch.utils.data import Dataset

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        """
        X: numpy array or torch tensor of shape (num_samples, seq_len, num_features)
        y: numpy array or torch tensor of shape (num_samples,)
        """
        self.X = torch.tensor(X, dtype=torch.float32) if not torch.is_tensor(X) else X
        self.y = torch.tensor(y, dtype=torch.long) if not torch.is_tensor(y) else y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
