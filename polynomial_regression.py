
import numpy as np


class PolynomialRegression:

    def __init__(self, degree=2, learning_rate=0.01, iterations=1000):
        self.degree = degree
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = 0

    def polynomial_features(self, X):
        X = np.asarray(X)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        features = [X ** i for i in range(1, self.degree + 1)]

        return np.concatenate(features, axis=1)

    def fit(self, X, y):
        X_poly = self.polynomial_features(X)
        y = np.asarray(y).reshape(-1)

        n_samples, n_features = X_poly.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.iterations):

            y_pred = X_poly @ self.weights + self.bias

            dw = (2 / n_samples) * (X_poly.T @ (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        X_poly = self.polynomial_features(X)

        return X_poly @ self.weights + self.bias
