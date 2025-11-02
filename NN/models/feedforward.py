import torch
import torch.nn as nn

class FeedForwardNN(nn.Module):
    """
    Flexible Feedforward Neural Network
    Minimum: Input → Hidden1 → Hidden2 → Output
    """
    def __init__(self, input_size=784, hidden_sizes=[256, 128], num_classes=10):
        super(FeedForwardNN, self).__init__()
        layers = []
        prev_size = input_size
        
        # Build hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        self.network = nn.Sequential(*layers)
        
        # He initialization for ReLU
        self._initialize_weights()
    
    def _initialize_weights(self):
        """He/Kaiming initialization for ReLU networks"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Flatten if needed (handles both flat and conv inputs)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)