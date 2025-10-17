import numpy as np
from collections import Counter
from scipy.stats import mode


class KNNV:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        # Vectorized distance computation: shape (num_test, num_train)
        distances = np.sqrt(
            ((X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]) ** 2).sum(axis=2)
        )

        # Get indices of k nearest neighbors for each test point
        k_indices = np.argsort(distances, axis=1)[:, : self.k]

        # Get the labels of the nearest neighbors
        k_nearest_labels = self.y_train[k_indices]

        # Perform majority vote for each test sample

        most_common = mode(k_nearest_labels, axis=1).mode

        return most_common.flatten()


"""
Explanation of the vectorization
Example:
    X_train =
    [[1, 2],     ← sample 1
    [3, 1],     ← sample 2
    [4, 2],     ← sample 3
    [6, 1],     ← sample 4
    [5, 3]]     ← sample 5

    X_test =
    [[2, 1],     ← sample A
    [5, 2],     ← sample B
    [4, 4]]     ← sample C

We want the distances between every test sample (rows of X_test) and every train sample (rows of X_train).

That means we want a matrix of distances like this:

            Train1  Train2  Train3  Train4  Train5
    TestA  →   dA1     dA2     dA3     dA4     dA5
    TestB  →   dB1     dB2     dB3     dB4     dB5
    TestC  →   dC1     dC2     dC3     dC4     dC5

X_test → (3, 2)

X_train → (5, 2)

broadcasting is needed for element wise subtraction
X_test[:, np.newaxis, :] → (3, 1, 2)
X_train[np.newaxis, :, :] → (1, 5, 2)

3 vs 1 → broadcast to 3
1 vs 5 → broadcast to 5
2 vs 2 → same
Result of subtraction → (3, 5, 2)

Test samples (rows) × Train samples (columns)

                 Train1     Train2     Train3     Train4     Train5
TestA  (2,1) →  [A1diff]   [A2diff]   [A3diff]   [A4diff]   [A5diff]
TestB  (5,2) →  [B1diff]   [B2diff]   [B3diff]   [B4diff]   [B5diff]
TestC  (4,4) →  [C1diff]   [C2diff]   [C3diff]   [C4diff]   [C5diff]

((X_test[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)


"""