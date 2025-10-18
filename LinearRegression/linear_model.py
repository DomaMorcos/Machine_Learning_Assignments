import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import data_split

LEARNING_RATE = 0.01
ITERATIONS = 1000


class LinearRegressionModel:

    def __init__(
        self, mode="normal", learning_rate=LEARNING_RATE, iterations=ITERATIONS
    ):
        # keep global LEARNING_RATE available; instance can also use it directly
        self.learning_rate = learning_rate
        self.mode = mode
        self.iterations = iterations

    def fit(self, X, y):

        # Calculate weights based on selected mode
        if self.mode == "gradient_descent":
            W = self.gradient_descent(X, y)
            return W
        elif self.mode == "normal":
            W = self.calculate_normal_form(X, y)
            return W

    def predict(self, W, X):
        X = np.c_[np.ones((X.shape[0], 1)), X]
        return X @ W

    def calculate_normal_form(self, X, y):
        W = np.linalg.inv(X.T @ X) @ X.T @ y

        return W

    def gradient_descent(self, X, y):
        # Add the extra 1s column
        X = np.c_[np.ones((X.shape[0], 1)), X]
        m, n = X.shape
        W = np.zeros((n, 1))  # initialize weights

        cost_history = []
        for i in range(self.iterations):
            # get predictions
            y_pred = X @ W

            # get error
            error = y_pred - y  # y_pred -> predicted value , y -> Target

            # get gradient
            gradient = (1 / m) * (X.T @ error)

            # update weights
            W = W - self.learning_rate * gradient

        return W
