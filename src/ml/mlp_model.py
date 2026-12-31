import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn


def to_tensor(array):
    return torch.tensor(array, dtype=torch.float32)


class TorchMLP(RegressorMixin, BaseEstimator):
    """PyTorch network with fit and predict, so it can be used like any scikit-learn model"""

    def __init__(self, epochs=50, batch_size=1024, lr=0.01, layers=(64, 32)):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.layers = layers

    def build_network(self, n_inputs):
        blocks = []
        size_in = n_inputs
        for size_out in self.layers:
            blocks += [nn.Linear(size_in, size_out), nn.ReLU()]
            size_in = size_out
        return nn.Sequential(*blocks, nn.Linear(size_in, 1))

    def fit(self, X, y):
        X_t = to_tensor(X)
        y_t = to_tensor(y.to_numpy().reshape(-1, 1))

        # Same random weights at each run
        torch.manual_seed(0)
        self.network_ = self.build_network(X_t.shape[1])

        loss_function = nn.MSELoss()
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.lr)
        # The learning rate goes down to 0, big steps first and small ones to finish
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        for epoch in range(self.epochs):
            # Shuffle the rows, then take them batch by batch
            for rows in torch.randperm(len(X_t)).split(self.batch_size):
                loss = loss_function(self.network_(X_t[rows]), y_t[rows])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    def predict(self, X):
        with torch.no_grad():
            return self.network_(to_tensor(X)).numpy().ravel()
