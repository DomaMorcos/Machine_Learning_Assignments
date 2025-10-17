import numpy as np

class l2_regularization:
    def __init__(self, X_train, y_train, X_val, y_val, lambda_, method='closed_form', learning_rate=0.01, epochs=1000):
        # Handles the case where non-augmented data is passed
        def add_bias_term(X):
            N, D = X.shape
            # If the first column is NOT all ones, augment
            if D == 0 or not np.all(X[:, 0] == 1):
                return np.hstack((np.ones((N, 1)), X))
            return X

        self.X_train = add_bias_term(X_train)
        self.y_train = y_train
        self.X_val = add_bias_term(X_val)
        self.y_val = y_val
        self.lambda_ = lambda_
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.method = method
        self.w = None
        self.train_mse = None
        self.train_mae = None
        self.val_mse = None
        self.val_mae = None

    def fit(self):
        if self.method == 'closed_form':
            self.__closed_form()
        elif self.method == 'gradient_descent':
            self.__gradient_descent()
        else:
            raise ValueError("Method must be either 'closed_form' or 'gradient_descent'!")
        
        return self.w, self.train_mse, self.train_mae, self.val_mse, self.val_mae

    def __closed_form(self):
        # Closed-form solution: w = (X^T X + lambda * I)^-1 X^T y
        lambda_term = self.lambda_ * np.eye(self.X_train.shape[1])
        # Do not regularize the bias term
        if self.X_train.shape[1] > 0:
             lambda_term[0, 0] = 0
        # Compute weights
        self.w = self.X_train.T @ self.X_train + lambda_term
        self.w = np.linalg.inv(self.w) @ self.X_train.T @ self.y_train

        # Calculate training and validation metrics
        self.__calculate_and_store_metrics(self.w)

    def __gradient_descent(self):
        # Initialize weights
        self.w = np.zeros(self.X_train.shape[1])
        N = len(self.y_train)

        # Gradient descent loop
        for i in range(self.epochs):
            # Compute predictions
            y_pred = self.X_train @ self.w

            w_reg = self.w.copy()
            if self.X_train.shape[1] > 0:
                w_reg[0] = 0 # Do not penalize the bias term
            
            # Compute gradients
            gradient_mse = (-1 / N) * (self.X_train.T @ (self.y_train - y_pred))
            gradient_reg = self.lambda_ * w_reg
            gradient = gradient_mse + gradient_reg

            # Update weights
            self.w -= self.learning_rate * gradient

        # Calculate training and validation metrics
        self.__calculate_and_store_metrics(self.w)
    
    def __calculate_and_store_metrics(self, w):
        # Calculate training metrics
        self.train_mse, self.train_mae = self.__calculate_metrics(self.X_train, self.y_train, w)
        # Calculate validation metrics
        self.val_mse, self.val_mae = self.__calculate_metrics(self.X_val, self.y_val, w)

    def __calculate_metrics(self, X, y, w):
        # Calculate Mean Squared Error (MSE) and Mean Absolute Error (MAE)
        y_pred = X @ w
        mse = np.mean((y - y_pred) ** 2)
        mae = np.mean(np.abs(y - y_pred))
        return mse, mae
