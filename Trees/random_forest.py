import numpy as np
from decision_tree import DecisionTree
from collections import Counter

def bootstrap_sample(X, y):
    """
    Generate a bootstrap sample (sampling with replacement) from X, y.
    Args:
        X (np.ndarray): Feature matrix.
        y (np.ndarray): Label array.
    Returns:
        tuple: (X_sample, y_sample)
    """
    n_samples = X.shape[0]
    idxs = np.random.choice(n_samples, size=n_samples, replace=True)
    return X[idxs], y[idxs]



def most_common_label(y):
    """
    Return the most common label in y (majority vote).
    Args:
        y (np.ndarray): Array of labels.
    Returns:
        int: Most frequent label.
    """
    counter = Counter(y)
    most_common = counter.most_common(1)[0][0]
    return most_common


class RandomForest:
    """
    Random Forest classifier using custom DecisionTree.
    Trains T trees on bootstrap samples, each split considers random subset of features.
    Final prediction by majority vote.
    """
    def __init__(self, n_trees=100, min_samples_split=2, max_depth=100, n_feats=None):
        """
        Args:
            n_trees (int): Number of trees in the forest.
            min_samples_split (int): Minimum samples to split a node.
            max_depth (int): Maximum tree depth.
            n_feats (int or None): Number of features to consider at each split.
        """
        self.n_trees = n_trees
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_feats = n_feats
        self.trees = []

    def fit(self, X, y):
        """
        Train the random forest on data X, y.
        Each tree is trained on a bootstrap sample.
        """
        self.trees = []
        for _ in range(self.n_trees):
            tree = DecisionTree(min_samples_split=self.min_samples_split,
                                max_depth=self.max_depth,
                                n_feats=self.n_feats)
            X_sample, y_sample = bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        """
        Predict class labels for samples in X using majority vote over all trees.
        Args:
            X (np.ndarray): Feature matrix.
        Returns:
            np.ndarray: Predicted labels.
        """
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)  # shape: (n_samples, n_trees)
        y_pred = [most_common_label(tree_pred) for tree_pred in tree_preds]
        return np.array(y_pred)
