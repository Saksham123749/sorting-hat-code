import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import numpy as np
import pandas as pd

from pre_processing.imputer import MeanImputer
from pre_processing.scaler import StandardScaler
from utils.label_encoder import LabelEncoder
from utils.train_test_split import train_test_split
from classification.softmax_regression import SoftmaxRegression


# 1. Load dataset
data = pd.read_csv(
    os.path.join(os.path.dirname(__file__), "train.csv")
)


# 2. Check missing values
X_raw = data.drop(columns=["id", "target"]).values

missing_counts = np.isnan(X_raw).sum(axis=0)
missing_per_row = np.isnan(X_raw).sum(axis=1)

print("\n--- MISSING VALUE ANALYSIS ---")
print("Total missing values:", missing_counts.sum())
print("Columns with missing values:", (missing_counts > 0).sum())
print(
    "Columns with more than 50% missing:",
    (missing_counts > len(data) * 0.5).sum()
)
print("Average missing values per row:", np.mean(missing_per_row))
print("Maximum missing values in a row:", np.max(missing_per_row))
print("Minimum missing values in a row:", np.min(missing_per_row))


# 3. Check class distribution
print("\n--- CLASS DISTRIBUTION ---")
print(data["target"].value_counts())
print("\nClass percentages:")
print(data["target"].value_counts(normalize=True) * 100)


# 4. Separate features and target
X = X_raw
y = data["target"].values


# 5. Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 6. Handle missing values
imputer = MeanImputer()

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)


# 7. Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# 8. Check zero-variance columns
zero_variance = np.sum(scaler.std == 0)

print("\n--- FEATURE ANALYSIS ---")
print("Zero variance columns:", zero_variance)


# 9. Encode labels
encoder = LabelEncoder()

encoder.fit(y_train)

y_train = encoder.transform(y_train)
y_val = encoder.transform(y_val)


# 10. Train model
model = SoftmaxRegression()

model.fit(
    X_train,
    y_train,
    learning_rate=0.001,
    iterations=2000,
    
    
)


# 11. Training accuracy
train_predictions = model.predict(X_train)

train_accuracy = np.mean(
    train_predictions == y_train
) * 100


# 12. Validation predictions
val_predictions = model.predict(X_val)

val_accuracy = np.mean(
    val_predictions == y_val
) * 100


# 13. Overall results
print("\n--- MODEL PERFORMANCE ---")
print("Training Accuracy:", round(train_accuracy, 2), "%")
print("Validation Accuracy:", round(val_accuracy, 2), "%")


# 14. Accuracy for each class
print("\n--- CLASS-WISE VALIDATION ACCURACY ---")

for i, class_name in enumerate(encoder.classes):

    mask = y_val == i

    if np.sum(mask) == 0:
        print(class_name, ": No validation examples")
        continue

    class_accuracy = np.mean(
        val_predictions[mask] == y_val[mask]
    ) * 100

    print(
        class_name,
        ":",
        round(class_accuracy, 2),
        "%"
    )