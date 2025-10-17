import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import data_split

LEARNING_RATE = 0.001


def train_model():
    X_train, X_val, X_test, y_train, y_val, y_test = data_split.split_data(
        "California_Houses.csv"
    )

    X_train_scaled = StandardScaler().fit_transform(X_train)
    X_val_scaled = StandardScaler().fit_transform(X_val)
    X_test_scaled = StandardScaler().fit_transform(X_test)

    print(X_train.describe())

    # Calculate the Weights
    W = calculate_normal_form(X_train_scaled, y_train)

    return W, X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test


def predict(W, X):
    X = np.c_[np.ones((X.shape[0], 1)), X]
    return X @ W


def calculate_normal_form(X, y):
    y = y.to_numpy().reshape(-1, 1)  # make sure y is a column vector

    # Add the extra 1s column
    X = np.c_[np.ones((X.shape[0], 1)), X]

    # Get Transpose
    X_T = X.T

    # Multiply Matrix By its Transpose (let's call the result B)
    B = X_T @ X

    # Get inverse
    B = np.linalg.inv(B)

    # Multiply by X^T (Call the result C)
    C = B @ X_T

    # Multiply By target
    W = C @ y

    # all this can be replaced by W = np.linalg.inv(X.T @ X) @ X.T @ y

    return W


def gradient_descent(X, y, learning_rate=LEARNING_RATE, iterations=100):
    y = y.to_numpy().reshape(-1, 1)  # make sure y is a column vector

    # Add the extra 1s column
    X = np.c_[np.ones((X.shape[0], 1)), X]
    m, n = X.shape
    W = np.zeros((n, 1))  # initialize weights

    cost_history = []
    for i in range(iterations):
        # get predictions
        y_pred = X @ W

        # get error
        error = y_pred - y  # y_pred -> predicted value , y -> Target

        # get gradient
        gradient = (1 / m) * (X.T @ error)

        # update weights
        W = W - learning_rate * gradient

        # Compute cost
        cost = (1 / (2 * m)) * np.sum(error**2)
        cost_history.append(cost)

    return W, cost_history


# W, X_train, y_train, X_val, y_val, X_test, y_test = train_model()
# y_pred = predict(W, X_val)
# print("Predictions from Normal equation (first 5):", y_pred[:5])

# W = gradient_descent(X_train, y_train)
# y_pred = predict(W, X_val)
# print("Predictions from Gradient Descent (first 5):", y_pred[:5])

train_model()
