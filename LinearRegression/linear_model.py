import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import data_split

LEARNING_RATE = 0.001


def train_model():
    X_train, X_val, X_test, y_train, y_val, y_test = data_split.split_data(
        "California_Houses.csv"
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(X_train.describe())

    # Calculate the Weights
    W = calculate_normal_form(X_train_scaled, y_train)

    return W, X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test


def predict(W, X):
    X = np.c_[np.ones((X.shape[0], 1)), X]
    return X @ W


def calculate_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    return mse, mae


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

    # Handle both pandas Series and numpy arrays
    if hasattr(y, "to_numpy"):
        y = y.to_numpy().reshape(-1, 1)
    else:
        y = y.reshape(-1, 1)  # Already numpy array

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


W, X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test = train_model()
y_pred = predict(W, X_val_scaled)
print("Predictions from Normal equation (first 5):", y_pred[:5])

W, cost_history = gradient_descent(
    X_train_scaled, y_train, learning_rate=0.01, iterations=1000
)
y_pred_gd = predict(W, X_val_scaled)
print("Predictions from Gradient Descent (first 5):", y_pred_gd[:5])
# print("Cost in gradient descent", cost_history)


# Plot cost history
plt.plot(cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Reduction over Time")
plt.show()
