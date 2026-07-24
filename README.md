# Assignment-4: Breast Cancer Tumor Classification using KNN

## Objective

Develop a K-Nearest Neighbors (KNN) classification model to predict whether a breast tumor is **Malignant (M)** or **Benign (B)** based on diagnostic measurements from the Wisconsin Breast Cancer dataset.

## Dataset Link

- **Source:** [UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- **File:** `data.csv` (569 samples, 32 columns)
- **Target Variable:** `diagnosis` — M (Malignant) / B (Benign)

## Libraries Used

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, exploration, and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Preprocessing, model training, and evaluation |

Specific `scikit-learn` modules:
- `train_test_split` — Splitting data into training and testing sets
- `LabelEncoder` — Encoding categorical target variable
- `StandardScaler` — Feature standardization
- `KNeighborsClassifier` — KNN classifier
- `accuracy_score`, `precision_score`, `recall_score`, `f1_score` — Evaluation metrics
- `confusion_matrix`, `classification_report` — Detailed evaluation

## Methodology

1. **Data Understanding**
   - Loaded the dataset and explored its structure (569 rows × 32 columns).
   - Identified 30 numerical features and 1 categorical target variable (`diagnosis`).
   - Reviewed summary statistics and data types.

2. **Data Preprocessing**
   - Checked for missing values — none found in core features.
   - Removed unnecessary columns: `id` (identifier) and `Unnamed: 32` (empty trailing column).
   - Encoded the target variable: `M → 1`, `B → 0` using `LabelEncoder`.
   - Standardized all features using `StandardScaler` (mean = 0, std = 1) — essential for distance-based algorithms like KNN.
   - Split data into **80% training** and **20% testing** sets with stratified sampling (`random_state=42`).

3. **Model Development**
   - Trained a KNN classifier with **K = 5** (default and initial value).
   - Generated predictions on the test dataset.

4. **Model Evaluation**
   - Evaluated using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

## Results

| Metric | Score |
|--------|-------|
| **Accuracy** | 95.61% |
| **Precision** | 0.9744 |
| **Recall** | 0.9048 |
| **F1-Score** | 0.9383 |

**Confusion Matrix:**

|  | Predicted Benign | Predicted Malignant |
|--|:---:|:---:|
| **Actual Benign** | 71 | 1 |
| **Actual Malignant** | 4 | 38 |

### Observations

1. The KNN model achieves high accuracy, effectively distinguishing between Malignant and Benign tumors.
2. High precision and recall indicate a low rate of both false positives and false negatives — critical in medical diagnosis.
3. The confusion matrix confirms very few misclassifications, validating the robustness of KNN (K=5) on standardized data.

## Conclusion

The KNN classifier (K=5) successfully classifies breast tumors as Malignant or Benign with high accuracy using 30 diagnostic features. Feature scaling (standardization) is crucial for KNN because the algorithm relies on Euclidean distance calculations; without scaling, features with larger magnitudes would disproportionately influence predictions. A key limitation of KNN is its computational cost at prediction time — it must compute distances to every training sample for each new prediction, making it inefficient on large datasets.

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn

# Run the assignment
python Assignment-4.py
```

## Repository Structure

```
Assignment-4/
├── Assignment-4.py   # Main Python script with all 5 tasks
├── data.csv          # Breast Cancer Wisconsin dataset
└── README.md         # Project documentation
```
