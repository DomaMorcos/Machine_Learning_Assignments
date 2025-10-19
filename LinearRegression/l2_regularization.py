import numpy as np

class L2RegularizationModel:

    # Before calling fit() or predict(), input feature matrix (X) must be:
    # - scaled (standardized)
    # - augmented with a column of ones for the bias term 
    def __init__(self, method='closed_form', lambda_=0.1, learning_rate=0.01, epochs=1000):
        # Store hyperparameters
        self.method = method
        self.lambda_ = lambda_
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = None
        
        # Internal attributes for data (set during fit)
        self.X = None 
        self.y = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Trains the model using the specified method (closed_form or gradient_descent).
        # Returns: np.array: The trained weight vector (w).

        # Store training data
        self.X = X
        self.y = y 

        if self.method == 'closed_form':
            self.__closed_form()
        elif self.method == 'gradient_descent':
            self.__gradient_descent()
        else:
            raise ValueError("Method must be either 'closed_form' or 'gradient_descent'!")
        
        return self.w

    def __closed_form(self):
        # Calculates the closed-form soln: w = (X^T X + lambda * I)^-1 X^T y
        D = self.X.shape[1]
        lambda_term = self.lambda_ * np.eye(D)

        # Compute weights
        w_matrix = self.X.T @ self.X + lambda_term
        self.w = np.linalg.inv(w_matrix) @ self.X.T @ self.y

    def __gradient_descent(self):
        # Trains the model using Gradient Descent with L2 penalty.
        # Cost function gradient: -(1/N) * X^T * (y - y_pred) + lambda * w
        
        # Initialize weights
        self.w = np.zeros(self.X.shape[1])
        N = len(self.y)

        # Gradient descent loop
        for _ in range(self.epochs):
            # Compute predictions
            y_pred = self.X @ self.w

            # Compute gradients
            gradient_mse = (-1 / N) * (self.X.T @ (self.y - y_pred))
            gradient_reg = self.lambda_ * self.w 
            gradient = gradient_mse + gradient_reg

            # Update weights
            self.w -= self.learning_rate * gradient

    def predict(self, w=None, X: np.ndarray=None) -> np.ndarray:
        # Predicts target values for the given feature matrix X using the trained weights.
        if w is None:
            raise RuntimeError("Model must be fitted before predicting.")
        
        return X @ w
