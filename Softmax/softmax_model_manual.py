import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time

# Simple Softmax Regression model that inherits from nn.Module
# from scratch implementation of the linear layer
class SoftmaxRegressionModelFromScratch(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        
        # define weights and bias as trainable parameters
        # calculate the bound
        stdv = 1. / np.sqrt(input_dim)
        # Initialize weights 'W' with shape (num_classes, input_dim)
        # to shift the uniform distribution from [0, 1] to [-stdv, +stdv]
        # to prevent either exploding or vanishing gradients
        self.weights = nn.Parameter(torch.rand(num_classes, input_dim) * 2 * stdv - stdv)
        
        # Initialize bias 'b' with shape (num_classes)
        self.bias = nn.Parameter(torch.zeros(num_classes))

    # Forward pass to compute logits (runs when calling the model)
    def forward(self, x):
        # Manually compute logits x: shape (batch_size, input_dim) Z = XW^T + b
        return torch.matmul(x, self.weights.t()) + self.bias
    
# loss function
def softmax_cross_entropy_loss(logits, labels):
    # get batch size
    batch_size = logits.shape[0]

    # Compute stable softmax
    # subtract max logit from each row for numerical stability.
    # This prevents overflow (exp(large_number)) without changing the result.
    # [0] selects the values from the torch.max() output tuple
    stable_logits = logits - torch.max(logits, dim=1, keepdim=True)[0]
    
    # Compute exponentials
    exps = torch.exp(stable_logits)
    
    # Compute probabilities by normalizing
    # Sum exponentials across the class dimension (dim=1)
    probs = exps / torch.sum(exps, dim=1, keepdim=True)

    # Select the probability of the correct class for each sample
    correct_class_probs = probs[torch.arange(batch_size), labels]

    # Compute the negative log-likelihood
    # add a small epsilon (1e-9) to prevent log(0) which would be -inf
    log_likelihood = torch.log(correct_class_probs + 1e-9)
    
    # Return the averaged negative log-likelihoods loss for the batch
    return -torch.mean(log_likelihood)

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
def train_softmax_regression_from_scratch(model, train_loader, val_loader, epochs=50, lr=0.01):
    # Set up optimizer: Stochastic Gradient Descent
    # provide model parameters (weights and biases) and learning rate to optimizer
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    # Initialize lists to store metrics for each epoch
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    device = next(model.parameters()).device

    start_time = time.time()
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
            loss = softmax_cross_entropy_loss(logits, labels) #<-- Uses our "from scratch" loss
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
    end_time = time.time() - start_time
    print(f"Training completed in: {end_time:.2f} seconds")
    # return training and validation metrics over all epochs
    return train_losses, val_losses, train_accs, val_accs

# Prediction function
def predict_softmax_regression_from_scratch(model, dataloader):
    # Set model to evaluation mode
    model.eval()
    # Initialize lists to store true labels and predictions
    y_true, y_pred = [], []
    all_images = []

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

            all_images.extend(inputs.cpu().numpy())
    # return numpy arrays of true labels and predictions
    return np.array(all_images), np.array(y_true), np.array(y_pred)