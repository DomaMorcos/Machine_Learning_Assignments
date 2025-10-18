import numpy as np
from collections import Counter
from scipy.stats import mode


class KNNV:
    def __init__(self, k=3, distance_metric="euclidean"):
        self.k = k
        self.distance_metric = distance_metric
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        # Vectorized distance computation: shape (num_test, num_train)
        if self.distance_metric == "euclidean":
            distances = np.sqrt(
                ((X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]) ** 2).sum(axis=2)
            )
        elif self.distance_metric == "manhattan":
            distances = np.abs(X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]).sum(axis=2)
        else:
            raise ValueError("Unknown distance metric")

        # distances = np.abs(X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]).sum(axis=2)
        # Get indices of k nearest neighbors for each test point
        k_indices = np.argsort(distances, axis=1)[:, : self.k]

        # Get the labels of the nearest neighbors
        k_nearest_labels = self.y_train[k_indices]

        # Perform majority vote for each test sample

        most_common = mode(k_nearest_labels, axis=1).mode

        return most_common.flatten()


