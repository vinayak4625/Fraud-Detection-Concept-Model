# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully!")

# ==========================================
# 2. GENERATE SYNTHETIC DATASET
# ==========================================
np.random.seed(42)

n_transactions = 1000

data = {
    'Transaction_Amount': np.random.uniform(10, 5000, n_transactions),
    'Transaction_Time': np.random.randint(0, 24, n_transactions),
    'Location_Change': np.random.choice([0, 1], n_transactions),
    'Previous_Fraud_History': np.random.choice([0, 1], n_transactions),
    'Multiple_Transactions': np.random.choice([0, 1], n_transactions)
}

df = pd.DataFrame(data)

# Create Fraud Labels
fraud_probability = (
    (df['Transaction_Amount'] > 3000).astype(int) +
    (df['Location_Change'] == 1).astype(int) +
    (df['Previous_Fraud_History'] == 1).astype(int) +
    (df['Multiple_Transactions'] == 1).astype(int)
)

df['Fraud'] = np.where(fraud_probability >= 3, 1, 0)

print("\n--- First 5 Rows of Dataset ---")
print(df.head())

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS
# ==========================================
plt.figure(figsize=(15, 5))

# Transaction Amount Distribution
plt.subplot(1, 3, 1)
sns.histplot(
    df['Transaction_Amount'],
    bins=20,
    kde=True,
    color='blue'
)
plt.title('Transaction Amount Distribution')

# Fraud Count
plt.subplot(1, 3, 2)
sns.countplot(
    x='Fraud',
    data=df,
    palette='Set2'
)
plt.title('Fraud vs Non-Fraud Transactions')

# Fraud by Location Change
plt.subplot(1, 3, 3)
sns.countplot(
    x='Location_Change',
    hue='Fraud',
    data=df,
    palette='coolwarm'
)
plt.title('Location Change vs Fraud')

plt.tight_layout()
plt.show()

# ==========================================
# 4. DATA PREPROCESSING
# ==========================================
X = df.drop('Fraud', axis=1)
y = df['Fraud']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n--- Data Splitting ---")
print(f"Training Data Shape: {X_train.shape}")
print(f"Testing Data Shape: {X_test.shape}")

# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("\nModel Training Complete!")

# ==========================================
# 6. MODEL EVALUATION
# ==========================================
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Accuracy Score: {accuracy:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\n--- Confusion Matrix ---")
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

# ==========================================
# 7. VISUALIZE CONFUSION MATRIX
# ==========================================
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

plt.show()

# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n--- Feature Importance ---")
print(importance)

# ==========================================
# 9. SAMPLE FRAUD PREDICTION
# ==========================================
sample_transaction = pd.DataFrame({
    'Transaction_Amount': [4500],
    'Transaction_Time': [2],
    'Location_Change': [1],
    'Previous_Fraud_History': [1],
    'Multiple_Transactions': [1]
})

prediction = model.predict(sample_transaction)

print("\n--- Sample Fraud Prediction ---")

if prediction[0] == 1:
    print("Fraudulent Transaction Detected!")
else:
    print("Transaction is Legitimate.")