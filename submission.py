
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
from classification.softmax_regression import SoftmaxRegression


# File paths
folder = os.path.dirname(os.path.abspath(__file__))

train_data = pd.read_csv(os.path.join(folder, "train.csv"))
test_data = pd.read_csv(os.path.join(folder, "test.csv"))
sample_submission = pd.read_csv(
    os.path.join(folder, "sample_submission.csv")
)


# Separate features and target
X_train = train_data.drop(columns=["id", "target"]).values
y_train = train_data["target"].values

X_test = test_data.drop(columns=["id"]).values


# Handle missing values
imputer = MeanImputer()
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)


# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Encode labels
encoder = LabelEncoder()
encoder.fit(y_train)
y_train = encoder.transform(y_train)


# Train model
model = SoftmaxRegression()

model.fit(
    X_train,
    y_train,
    learning_rate=0.001,
    iterations=2000,
    lambda_=1.5
)


# Predict
predictions = model.predict(X_test)
predicted_labels = encoder.inverse_transform(predictions)


# Fill submission template
if len(sample_submission) != len(predicted_labels):
    raise ValueError("Submission row count does not match test data.")

sample_submission["target"] = predicted_labels


# Save submission
output_path = os.path.join(folder, "submission.csv")

sample_submission.to_csv(output_path, index=False)

print("Submission created successfully!")
print("Shape:", sample_submission.shape)
print(sample_submission.head())
