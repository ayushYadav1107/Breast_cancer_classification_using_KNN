import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ========================== TASK 1 : Data Understanding ==========================

df = pd.read_csv("data.csv")

print("=" * 70)
print("TASK 1 : Data Understanding")
print("=" * 70)

print("\n--- First Five Records ---")
print(df.head())

numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\n--- Numerical Features ({len(numerical_features)}) ---")
print(numerical_features)

print("\n--- Target Variable ---")
print("Target Variable : diagnosis")
print(f"Unique values   : {df['diagnosis'].unique()}")
print(f"Value counts    :\n{df['diagnosis'].value_counts()}")

print("\n--- Dataset Information ---")
print(f"Shape : {df.shape}")
df.info()

print("\n--- Summary Statistics ---")
print(df.describe())

# ========================== TASK 2 : Data Preprocessing ==========================

print("\n" + "=" * 70)
print("TASK 2 : Data Preprocessing")
print("=" * 70)

print("\n--- Missing Values ---")
print(df.isnull().sum())
print(f"\nTotal missing values : {df.isnull().sum().sum()}")

columns_to_drop = ["id"]
if "Unnamed: 32" in df.columns:
    columns_to_drop.append("Unnamed: 32")

print(f"\nDropping unnecessary columns : {columns_to_drop}")
df.drop(columns=columns_to_drop, inplace=True)
print(f"Shape after dropping : {df.shape}")

print("\n--- Encoding Target Variable ---")
label_encoder = LabelEncoder()
df["diagnosis"] = label_encoder.fit_transform(df["diagnosis"])
print("Mapping : B -> 0, M -> 1")
print(f"Encoded value counts :\n{df['diagnosis'].value_counts()}")

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

print("\n--- Feature Standardization (StandardScaler) ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features have been standardized (mean=0, std=1).")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n--- Train / Test Split (80-20) ---")
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ========================== TASK 3 : Model Development ==========================

print("\n" + "=" * 70)
print("TASK 3 : Model Development")
print("=" * 70)

k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)
print(f"\nKNN classifier trained with K = {k}")

y_pred = knn.predict(X_test)
print(f"Predictions generated for {len(y_pred)} test samples.")
print(f"Sample predictions (first 10) : {y_pred[:10]}")
print(f"Actual labels      (first 10) : {y_test.values[:10]}")

# ========================== TASK 4 : Model Evaluation ==========================

print("\n" + "=" * 70)
print("TASK 4 : Model Evaluation")
print("=" * 70)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print(f"\nAccuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print(f"\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=["Benign (0)", "Malignant (1)"]))

# --- Confusion Matrix Heatmap ---
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign (0)", "Malignant (1)"],
            yticklabels=["Benign (0)", "Malignant (1)"])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - KNN (K=5)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# --- Metrics Bar Chart ---
metrics_names  = ["Accuracy", "Precision", "Recall", "F1-Score"]
metrics_values = [accuracy, precision, recall, f1]

plt.figure(figsize=(7, 5))
bars = plt.bar(metrics_names, metrics_values, color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"])
for bar, val in zip(bars, metrics_values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.4f}", ha="center", fontweight="bold")
plt.ylim(0, 1.15)
plt.ylabel("Score")
plt.title("Model Evaluation Metrics - KNN (K=5)")
plt.tight_layout()
plt.savefig("metrics_chart.png", dpi=150)
plt.show()

# Observations
print("--- Observations ---")
print("""
1. The KNN model achieves a high accuracy of {:.2f}%, indicating that it can
   effectively distinguish between Malignant and Benign tumors using the
   given diagnostic measurements.

2. Precision ({:.4f}) and Recall ({:.4f}) are both high, meaning the model
   has a low rate of false positives and false negatives -- critical in
   medical diagnosis where missing a malignant tumor can be life-threatening.

3. The confusion matrix shows only {} misclassifications out of {} test
   samples, confirming the robustness of KNN with K=5 on standardized data.
""".format(accuracy*100, precision, recall,
           cm[0][1] + cm[1][0], len(y_test)))

# ========================== TASK 5 : Conclusion ==========================

print("=" * 70)
print("TASK 5 : Conclusion")
print("=" * 70)
print("""
In this assignment, a K-Nearest Neighbors (KNN) classifier was developed to
predict whether a breast tumor is Malignant or Benign using 30 diagnostic
features from the Wisconsin Breast Cancer dataset. After preprocessing --
which included dropping irrelevant columns, encoding the target variable,
and standardizing features -- the model was trained with K=5 and evaluated
on a 20% held-out test set. The model achieved high accuracy, precision,
recall, and F1-score, demonstrating strong classification performance.

Feature scaling (standardization) is crucial for KNN because the algorithm
relies on distance calculations; without scaling, features with larger
magnitudes would disproportionately influence the distance metric, leading
to biased predictions.

One key limitation of KNN is its computational cost at prediction time: it
must compute the distance to every training sample for each new prediction,
making it slow on large datasets.
""")

print("=" * 70)
print("Assignment-4 Completed Successfully!")
print("=" * 70)
