#%%
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load data
data = pd.read_csv(
    'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv')

# Clean data
data = data.drop(columns=['customerID'])

# Convert TotalCharges to numeric
data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'],
    errors='coerce'
)

# Remove missing values
data = data.dropna()

# Convert categorical columns
data = pd.get_dummies(data, drop_first=True)

# Features and target
X = data.drop(columns=['Churn_Yes'])
y = data['Churn_Yes']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced'
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Set global display limits
pd.set_option('display.max_columns', None)  # Use None or a very large number like 1000
pd.set_option('display.max_rows', None)     # Use None or a very large number like 1000
pd.set_option('display.max_colwidth', None) # Useful for preventing cell content truncation
pd.set_option('display.width', 1000)        # Set console width for wrapping control

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(data.head())
#%%