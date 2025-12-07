"""
Decision Tree implementation for binary classification with continuous features.
Splits on single features and thresholds using entropy and information gain.
Stopping criteria: max depth, min samples, pure nodes.
Used for breast cancer diagnosis (binary classification).
"""
import numpy as np
from collections import Counter

def entropy(y):
    # Compute the entropy of a label array y.
    # Entropy quantifies impurity: H(y) = -sum(p * log2(p)) for all classes.
    hist = np.bincount(y)
    ps = hist / len(y)
    return -np.sum([p * np.log2(p) for p in ps if p > 0])


class Node:
    
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        """
        Internal node: stores feature, threshold, left/right children.
        Leaf node: stores value (class label).
        """
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        """Return True if node is a leaf (stores a class label)."""
        return self.value is not None
    
class DecisionTree:


    def __init__(self, min_samples_split=2, max_depth=100, n_feats=None):
        """
        Args:
            min_samples_split (int): Minimum samples to split a node.
            max_depth (int): Maximum tree depth.
            n_feats (int or None): Number of features to consider at each split (None = all).
        """
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_feats = n_feats
        self.root = None

    def fit(self, X, y):
        """
        Build the decision tree from training data.
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Label array.
        """
        self.n_feats = X.shape[1] if not self.n_feats else min(self.n_feats, X.shape[1])
        self.root = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        """
        Recursively build the tree.
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Label array.
            depth (int): Current tree depth.
        Returns:
            Node: Root node of the subtree.
        """
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        # Stopping criteria
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        # Randomly select features for split (for RF compatibility)
        feat_idxs = np.random.choice(n_features, self.n_feats, replace=False)

        # Find best split
        best_feat, best_thresh = self._best_criteria(X, y, feat_idxs)

        # Split data
        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(best_feat, best_thresh, left, right)
    
    
    # def _best_criteria(self,X,y,feat_idxs):
    #     for feat_idx in feat_idxs:
    #         X_column = X[:,feat_idx]
    #         thresholds = np.unique(X_column)
    #         for threshold in thresholds:
    #             gain = self._information_gain(y,X_column,threshold)
    #             if gain > best_gain:
    #                 best_gain  = gain
    #                 split_idx = feat_idx
    #                 split_thresh = threshold

    
    def _best_criteria(self, X, y, feat_idxs):
        """
        Find the best (feature, threshold) split by maximizing information gain.
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Label array.
            feat_idxs (list): Indices of features to consider.
        Returns:
            tuple: (best_feature_idx, best_threshold)
        """
        best_gain = -1
        split_idx, split_thresh = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            # Sort feature and labels together
            sort_idx = np.argsort(X_column)
            X_sorted = X_column[sort_idx]
            y_sorted = y[sort_idx]

            # Find possible split points (midpoints between unique values)
            unique_vals = np.unique(X_sorted)
            if len(unique_vals) == 1:
                continue  # No split possible

            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2

            # For each threshold, split y_sorted into left/right
            # Use broadcasting to compare all thresholds at once
            mask = X_sorted[:, None] <= thresholds  # shape (n_samples, n_thresholds)

            # Compute left/right indices for each threshold
            left_counts = mask.sum(axis=0)
            right_counts = (~mask).sum(axis=0)

            # Only consider splits that have at least one sample on each side
            valid = (left_counts > 0) & (right_counts > 0)
            if not np.any(valid):
                continue

            # Compute entropies for left/right splits
            gains = np.zeros(thresholds.shape)
            parent_entropy = entropy(y_sorted)
            for i, thr in enumerate(thresholds):
                if not valid[i]:
                    continue
                left_y = y_sorted[X_sorted <= thr]
                right_y = y_sorted[X_sorted > thr]
                n = len(y_sorted)
                n_l, n_r = len(left_y), len(right_y)
                e_l, e_r = entropy(left_y), entropy(right_y)
                child_entropy = (n_l / n) * e_l + (n_r / n) * e_r
                gains[i] = parent_entropy - child_entropy

            # Find best gain for this feature
            if np.max(gains) > best_gain:
                best_gain = np.max(gains)
                split_idx = feat_idx
                split_thresh = thresholds[np.argmax(gains)]

        return split_idx, split_thresh
            

    def _information_gain(self, y, X_column, split_thresh):
        """
        Compute information gain for a split on X_column at split_thresh.
        Args:
            y (np.ndarray): Label array.
            X_column (np.ndarray): Feature column.
            split_thresh (float): Threshold value.
        Returns:
            float: Information gain value.
        """
        parent_entropy = entropy(y)
        left_idxs, right_idxs = self._split(X_column, split_thresh)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0
        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        e_l, e_r = entropy(y[left_idxs]), entropy(y[right_idxs])
        child_entropy = (n_l / n) * e_l + (n_r / n) * e_r
        ig = parent_entropy - child_entropy
        return ig

    def _split(self, X_column, split_thresh):
        """
        Split indices of X_column by threshold.
        Args:
            X_column (np.ndarray): Feature column.
            split_thresh (float): Threshold value.
        Returns:
            tuple: (left_indices, right_indices)
        """
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs
    
    def predict(self, X):
        """
        Predict class labels for samples in X.
        Args:
            X (np.ndarray): Feature matrix.
        Returns:
            np.ndarray: Predicted labels.
        """
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        """
        Traverse the tree to predict the label for a single sample x.
        Args:
            x (np.ndarray): Feature vector.
            node (Node): Current node.
        Returns:
            int: Predicted class label.
        """
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def _most_common_label(self, y):
        """
        Return the most common label in y (majority class).
        Args:
            y (np.ndarray): Label array.
        Returns:
            int: Most frequent class label.
        """
        counter = Counter(y)
        most_common = counter.most_common(1)[0][0]
        return most_common