import torch
import torch.nn as nn
import time
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LogisticRegressionModel(nn.Module):
    def __init__(self, n_input_features=784):
        super(LogisticRegressionModel, self).__init__()
        # Manual parameters
        self.W = torch.randn(n_input_features, 1)
        self.b = torch.zeros(1)

    def sigmoid(self, z):
        return 1 / (1 + torch.exp(-z))

    def forward(self, X):
        z = X @ self.W + self.b
        return self.sigmoid(z)

    def binary_cross_entropy(self, y_pred, y_true):
        eps = 1e-8
        return -(
            y_true * torch.log(y_pred + eps)
            + (1 - y_true) * torch.log(1 - y_pred + eps)
        ).mean()

    def evaluate(self, data_loader):
        """Evaluate model performance on given dataset."""
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in data_loader:
                X, y = X, y.float().unsqueeze(1)
                y_pred = self(X)
                loss = self.binary_cross_entropy(y_pred, y)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y).sum().item()
                total_loss += loss.item() * X.size(0)
                total += y.size(0)
        avg_loss = total_loss / total
        accuracy = correct / total * 100
        return avg_loss, accuracy

    def fit(self, train_loader, val_loader=None, learning_rate=0.01, num_epochs=10):
        train_losses, val_losses = [], []
        train_accuracies, val_accuracies = [], []

        start_time = time.time()

        for epoch in range(num_epochs):
            total_loss = 0.0
            correct = 0
            total = 0

            for X, y in train_loader:
                X, y = X, y.float().unsqueeze(1)

                # Forward pass
                y_pred = self(X)
                loss = self.binary_cross_entropy(y_pred, y)

                # Gradients (manual)
                error = y_pred - y
                dW = X.T @ error / X.size(0)
                db = error.mean()

                # Update parameters
                self.W -= learning_rate * dW
                self.b -= learning_rate * db

                # Track stats
                total_loss += loss.item() * X.size(0)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)

            avg_train_loss = total_loss / total
            train_acc = correct / total * 100

            # Evaluate on validation set
            if val_loader:
                val_loss, val_acc = self.evaluate(val_loader)
                val_losses.append(val_loss)
                val_accuracies.append(val_acc)
            else:
                val_loss, val_acc = None, None

            train_losses.append(avg_train_loss)
            train_accuracies.append(train_acc)

            print(
                f"Epoch [{epoch+1}/{num_epochs}] "
                f"| Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% "
                + (
                    f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
                    if val_loader
                    else ""
                )
            )
        end_time = time.time() - start_time
        print(f"Training completed in: {end_time:.2f} seconds")
        return {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_accuracies": train_accuracies,
            "val_accuracies": val_accuracies,
        }
    def predict(self, X):
        with torch.no_grad():
            y_pred = self(X)
            preds = (y_pred >= 0.5).float()
        return preds.squeeze() 