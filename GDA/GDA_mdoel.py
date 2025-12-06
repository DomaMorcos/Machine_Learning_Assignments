import numpy as np


class GaussianGenerativeModel:
    """
    A Gaussian Generative Classifier with a shared covariance matrix.
    Models p(y) and p(x|y) ~ N(mu_k, Sigma) and predicts using Bayes' rule.
    """

    def __init__(self):
        self.classes = None
        self.priors = None  # Shape: (n_classes,)
        self.means = None  # Shape: (n_classes, n_features)
        self.shared_cov = None  # Shape: (n_features, n_features)

    # To get the mean, prior, and shared covariance
    def fit(self, X, y):
        """
        Estimates parameters pi_k, mu_k, and shared Sigma from training data.
        """
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        # Initialize
        self.priors = np.zeros(n_classes)
        self.means = np.zeros((n_classes, n_features))

        # 1. Estimate Priors and Means
        for idx, k in enumerate(self.classes):
            X_k = X[y == k]
            # Prior: pi_k = count(k) / total_samples
            self.priors[idx] = X_k.shape[0] / n_samples
            # Mean: mu_k = average of samples in class k
            self.means[idx] = np.mean(X_k, axis=0)

        # 2. Estimate Shared Covariance Matrix
        # We need to subtract the specific class mean from each sample
        # Construct a matrix of means corresponding to y
        # First, map class labels to indices (0 to 9)
        class_to_idx = {k: i for i, k in enumerate(self.classes)}
        y_indices = np.array([class_to_idx[label] for label in y])

        # Create a matrix M where M[i] is the mean vector for the class of sample i
        mu_matrix = self.means[y_indices]

        # Center the data: (x_i - mu_{y_i})
        X_centered = X - mu_matrix

        # Calculate covariance: accumulates the outer products sum((x-mu)(x-mu)^T)
        self.shared_cov = (X_centered.T @ X_centered) / n_samples

    def predict(self, X, lambda_reg=0.01):
        """
        Predicts class labels for X using regularized covariance.
        """
        n_samples, n_features = X.shape
        n_classes = len(self.classes)

        # 1. Regularize Covariance: Sigma_lambda = Sigma + lambda * I
        sigma_lambda = self.shared_cov + lambda_reg * np.eye(n_features)

        # Precompute the inverse (or pseudo-inverse) for efficiency
        # We use pinv for numerical stability
        sigma_inv = np.linalg.pinv(sigma_lambda)

        # We calculate the score for each class k for all samples
        # Score_k = log(pi_k) + log(N(x; mu_k, sigma))
        # Since Sigma is shared, we can ignore the determinant term (-0.5 * log|Sigma|)
        # The term we need is: log(pi_k) - 0.5 * (x - mu_k)^T Sigma^-1 (x - mu_k)

        scores = np.zeros((n_samples, n_classes))

        # Loop over each class to compute distances between samples and class means
        for idx, k in enumerate(self.classes):
            # Get mean for this class
            mu_k = self.means[idx]

            # This is to center the new point (the test image)
            X_centered_k = X - mu_k

            # Calculate Mahalanobis distance term: (x-mu)^T Sigma^-1 (x-mu)
            # Mahalanobis Distance—which measures "how far is x from the mean mu_k"
            mahalanobis_term = np.sum((X_centered_k @ sigma_inv) * X_centered_k, axis=1)

            # Final score for class k
            # we calculate the log likelihood score to ease computation and avoid underflow
            scores[:, idx] = np.log(self.priors[idx]) - 0.5 * mahalanobis_term

        # Select class with highest score
        best_indices = np.argmax(scores, axis=1)
        return self.classes[best_indices]
