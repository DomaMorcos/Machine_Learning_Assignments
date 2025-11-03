import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Simple Softmax Regression model that inherits from nn.Module
class SoftmaxRegressionModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        # Linear layer to map input features to class scores (logits) Z = XW^T + b
        self.linear = nn.Linear(input_dim, num_classes)

    # Forward pass to compute logits (runs when calling the model)
    def forward(self, x):
        # Compute logits x: shape (batch_size, input_dim)
        return self.linear(x)
    
# Loss function
def softmax_cross_entropy_loss(logits, labels):
    # Applies softmax function to logits and converts them into probabilities that sum to 1 across dim=1.
    # dim = 1 indicates that softmax is applied across the class dimension for each sample (each row) in the batch.
    # Then computes the natural log-probabilities
    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    # Returns the averaged negative log likelihood loss for the batch
    return torch.nn.functional.nll_loss(log_probs, labels)

# Evaluation function
def evaluate_softmax_regression(model, dataloader):
    # Set model to evaluation mode
    model.eval()
    # Initialize metrics
    total_loss, correct, total = 0, 0, 0

    device = next(model.parameters()).device
    
    # Disable gradient computation for evaluation to save memory and computation time
    with torch.no_grad():
        # loop over batches
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            # perform forward pass to get logits for this batch
            logits = model(inputs)
            # compute loss for this batch
            loss = softmax_cross_entropy_loss(logits, labels)
            # multiply scalar value of the loss (average batch loss) by batch size to get total loss for the batch then accumulate
            total_loss += loss.item() * inputs.size(0)
            # convert logits into final predictions by finding index of highest logit for each sample accross class dimension
            preds = torch.argmax(logits, dim=1)
            # compare predictions to true labels (which creates a boolean tensor) and accumulate number of true positives
            correct += (preds == labels).sum().item()
            # accumulate total number of samples processed
            total += labels.size(0)
    # return average loss per sample and overall accuracy
    return total_loss / total, correct / total

# Training function
def train_softmax_regression(model, train_loader, val_loader, epochs=50, lr=0.01):
    # Set up optimizer: Stochastic Gradient Descent
    # provide model parameters (weights and biases) and learning rate to optimizer
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    # Initialize lists to store metrics for each epoch
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    device = next(model.parameters()).device

    # Training loop: iterate over number of epochs
    # Each epoch processes the entire training dataset once
    for epoch in range(epochs):
        # Set model to training mode
        model.train()
        # reset metrics for this epoch
        total_loss, correct, total = 0, 0, 0
        # loop over batches in training data
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # zero the gradients from previous step to prevent accumulation and start fresh
            optimizer.zero_grad()
            # perform forward pass to get logits for this batch
            logits = model(inputs)
            # compute loss for this batch
            loss = softmax_cross_entropy_loss(logits, labels)
            # perform backpropagation to compute gradients of loss w.r.t. model parameters
            loss.backward()
            # update model parameters using computed gradients
            optimizer.step()
            # multiply scalar value of the loss (average batch loss) by batch size to get total loss for the batch then accumulate
            total_loss += loss.item() * inputs.size(0)
            # convert logits into final predictions by finding index of highest logit for each sample accross class dimension
            preds = torch.argmax(logits, dim=1)
            # compare predictions to true labels (which creates a boolean tensor) and accumulate number of true positives
            correct += (preds == labels).sum().item()
            # accumulate total number of samples processed
            total += labels.size(0)
        # compute and store average loss and accuracy for this epoch
        train_losses.append(total_loss / total)
        train_accs.append(correct / total)
        # evaluate on validation set
        val_loss, val_acc = evaluate_softmax_regression(model, val_loader)
        # store validation metrics
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        # print metrics for this epoch
        print(f"Epoch {epoch+1}/{epochs} Train Loss: {train_losses[-1]:.4f} Val Loss: {val_loss:.4f} Train Acc: {train_accs[-1]:.4f} Val Acc: {val_acc:.4f}")

    # return training and validation metrics over all epochs
    return train_losses, val_losses, train_accs, val_accs

# Prediction function
def predict_softmax_regression(model, dataloader):
    # Set model to evaluation mode
    model.eval()
    # Initialize lists to store true labels and predictions
    y_true, y_pred = [], []

    device = next(model.parameters()).device

    # Disable gradient computation for prediction to save memory and computation time
    with torch.no_grad():
        # loop over batches
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            # perform forward pass to get logits for this batch
            logits = model(inputs)
            # convert logits into final predictions by finding index of highest logit for each sample accross class dimension
            preds = torch.argmax(logits, dim=1)
            # accumulate true labels and predictions
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    
    # return numpy arrays of true labels and predictions
    return np.array(y_true), np.array(y_pred)
