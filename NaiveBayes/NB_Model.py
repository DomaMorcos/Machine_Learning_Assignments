import numpy as np

class ManualNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = None
        self.priors = {} # P(C_k)
        self.likelihoods = {} # P(X_i | C_k)
        self.feature_counts = [] # Store unique value counts for each features
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        # calculate feature value counts for Laplacian smoothing
        self.feature_counts = [len(np.unique(X[:, i])) for i in range(n_features)]

        for c in self.classes:
            # calculate Priors P(C_k)
            #! (count(class_k) + alpha) / (total_samples + alpha * num_classes)
            class_count = np.sum(y == c)
            self.priors[c] = (class_count + self.alpha) / (n_samples + self.alpha * n_classes)

            # calculate Likelihoods P(X_i | C_k)
            #! (count(feature=val, class=k) + alpha) / (count(class=k) + alpha * num_feature_values)
            self.likelihoods[c] = []
            X_c = X[y == c] # samples with label c
            
            for i in range(n_features):
                # count occurences of each feature for class c
                feature_vals = X_c[:, i]
                # use bincount for speed (since values are integers)
                val_counts = np.bincount(feature_vals, minlength=self.feature_counts[i]) 

                # apply smoothing
                smoothed_p = (val_counts + self.alpha) / (class_count + self.alpha * self.feature_counts[i])
                self.likelihoods[c].append(smoothed_p)
    
    def predict_prob(self, X): # return log probs for stability
        n_samples, n_features = X.shape
        preds = np.zeros((n_samples, len(self.classes)))

        epsilon = 1e-10 # to prevent log(0)

        for idx, c in enumerate(self.classes):
            # Log Prior
            preds[:, idx] = np.log(self.priors[c] + epsilon)

            # add Log Likelihoods
            for i in range(n_features):
                # look up prob for specific feature value in X
                feature_vals = X[:, i]

                # default prob for unseen values
                prob_values = np.full(n_samples, epsilon)

                # check for unseen values in validation set (fallback to small prob)
                # clip to bounds of known feature values
                max_valid_index = len(self.likelihoods[c][i])
                valid_mask = feature_vals < max_valid_index 

                # retrieve the actual probability from likelihoods for valid values
                valid_vals = feature_vals[valid_mask]

                # get probs
                fetched_probs = self.likelihoods[c][i][valid_vals]
                prob_values[valid_mask] = fetched_probs

                # ensure no zero probabilities  
                prob_values = np.maximum(prob_values, epsilon)

                preds[:, idx] += np.log(prob_values)
        return preds
    
    def predict(self, X):
        log_probs = self.predict_prob(X)
        return self.classes[np.argmax(log_probs, axis=1)]
    