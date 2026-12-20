
import numpy as np


class SoftmaxRegression:

    def __init__(self):
        self.W = None
        self.b = None

    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        sums = np.sum(exp_z, axis=1, keepdims=True)
        return exp_z / sums

    def compute_loss(self, y_true, y_pred):
        correct_probs = []

        for i in range(len(y_true)):
            correct_probs.append(y_pred[i, y_true[i]])

        correct_probs = np.clip(correct_probs, 1e-15, 1.0)

        loss = -np.mean(np.log(correct_probs))

        return loss

    def fit(
        self,
        X,
        y,
        learning_rate=0.001,
        iterations=2000,
        lambda_=1.5
    ):

        n = X.shape[1]
        k = len(np.unique(y))

        self.W = np.zeros((n, k))
        self.b = np.zeros(k)

        m = X.shape[0]

        # Calculate controlled class weights
        

        for _ in range(iterations):

            Z = X @ self.W + self.b

            y_pred = self.softmax(Z)

            errors = np.copy(y_pred)

            for i in range(m):
                errors[i, y[i]] -= 1

            # Apply controlled class weights
            

            dW = (X.T @ errors) / m

            db = np.mean(errors, axis=0)

            self.W -= learning_rate * (
                dW + lambda_ * self.W
            )

            self.b -= learning_rate * db

    def predict_proba(self, X):

        Z = X @ self.W + self.b

        return self.softmax(Z)

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return np.argmax(probabilities, axis=1)

