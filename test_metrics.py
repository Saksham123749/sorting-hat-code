
import numpy as np

from utils.train_test_split import train_test_split
from classification.softmax_regression import SoftmaxRegression


# 1. Generate dataset of 60 examples

np.random.seed(42)

X1 = np.random.randn(20, 2) + [-3, -2]
X2 = np.random.randn(20, 2) + [3, -2]
X3 = np.random.randn(20, 2) + [0, 3]

X = np.vstack((X1, X2, X3))

y = np.array([0]*20 + [1]*20 + [2]*20)


# 2. Check dataset

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)


# 3. Split into training and validation data

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("\nTraining examples:", X_train.shape[0])
print("Validation examples:", X_val.shape[0])


# 4. Create and train model

model = SoftmaxRegression()

model.fit(
    X_train,
    y_train,
    learning_rate=0.1,
    iterations=1000
)


# 5. Make predictions

predictions = model.predict(X_val)

print("\nPredictions:", predictions)
print("Actual:", y_val)


# 6. Calculate validation accuracy

accuracy = np.mean(predictions == y_val)

print("\nValidation Accuracy:", accuracy * 100, "%")


# 7. Display predicted probabilities

probabilities = model.predict_pro(X_val)

print("\nPredicted Probabilities:")
print(probabilities)
