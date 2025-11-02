import torch
import torch.nn as nn
import data_loading

dataloaders = data_loading.prepare_data(batch_size=64, binary_digits=(0, 1))
train_loader = dataloaders["binary"]["train"]
val_loader = dataloaders["binary"]["val"]
test_loader = dataloaders["binary"]["test"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LogisticRegressionModel(nn.Module):
    def __init__(self, n_input_features=784):
        super(LogisticRegressionModel, self).__init__()
        # MANUAL weight and bias creation
        self.W = torch.randn(n_input_features, 1, device=device)
        self.b = torch.zeros(1, device=device)

    def sigmoid(self, z):
        return 1 / (1 + torch.exp(-z))

    def forward(self, X):
        # MANUAL computation of z = XW + b
        z = X @ self.W + self.b
        y_pred = self.sigmoid(z)
        return y_pred

    def binary_cross_entropy(self, y_pred, y_true):
        eps = 1e-8  # to avoid log(0) errors
        return -(
            y_true * torch.log(y_pred + eps)
            + (1 - y_true) * torch.log(1 - y_pred + eps)
        ).mean()

    def fit(self, train_loader, learning_rate=0.01, num_epochs=10):
        for epoch in range(num_epochs):
            total_loss = 0.0
            correct = 0
            total = 0

            for X, y in train_loader:
                X, y = X.to(device), y.to(device).float().unsqueeze(1)

                # Forward pass: prediction + loss calculation
                y_pred = self(X)
                loss = self.binary_cross_entropy(y_pred, y)

                # Compute gradients
                error = y_pred - y  # (batch_size, 1)
                dW = X.T @ error / X.size(0)  # mean gradient for W
                db = error.mean()  # mean gradient for b
                
                
                self.W -= learning_rate * dW
                self.b -= learning_rate * db

                # Accuracy tracking
                total_loss += loss.item() * X.size(0)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)

            avg_loss = total_loss / total
            accuracy = correct / total * 100
            print(
                f"Epoch [{epoch+1}/{num_epochs}] | Loss: {avg_loss:.4f} | Train Acc: {accuracy:.2f}%"
            )

    def evaluate(self, data_loader):
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in data_loader:
                X, y = X.to(device), y.to(device).float().unsqueeze(1)
                y_pred = self(X)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)
        print(f"Accuracy: {correct / total * 100:.2f}%")