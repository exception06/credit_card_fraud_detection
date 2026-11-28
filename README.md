
# Credit Card Fraud Detection Using Logistic Regression

## Project Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning.

The dataset contains highly imbalanced transaction data, where legitimate transactions significantly outnumber fraudulent transactions.

To handle this class imbalance, Random Undersampling is applied only to the training dataset. A Logistic Regression model is then trained using a Scikit-learn Pipeline that combines feature scaling and classification.

The model is evaluated on the original untouched imbalanced test dataset to understand its real-world fraud detection performance.

## Objectives

- Analyze and understand credit card transaction data.
- Identify class imbalance in the dataset.
- Apply stratified train-test splitting.
- Handle class imbalance using Random Undersampling.
- Build a Logistic Regression classification model.
- Apply feature scaling using StandardScaler.
- Evaluate model performance using classification metrics.
- Save and reuse the complete preprocessing and prediction pipeline.

## Dataset

**Dataset:** Credit Card Fraud Detection

The dataset contains anonymized credit card transactions made by European cardholders.

- `Time`: Time elapsed between transactions.
- `V1` to `V28`: Anonymized numerical features obtained using PCA.
- `Amount`: Transaction amount.
- `Class`: Target variable.

### Target Variable

| Class | Description |
|---|---|
| 0 | Legitimate Transaction |
| 1 | Fraudulent Transaction |

**Note:** The dataset is highly imbalanced, with fraudulent transactions representing a very small percentage of all transactions.

Place the dataset inside the `data` directory.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Pickle
- Jupyter Notebook

## Project Workflow

### 1. Data Loading and Exploration

- Imported the required Python libraries.
- Loaded the credit card transaction dataset.
- Examined dataset shape, data types and statistical information.
- Checked for missing values.
- Analyzed class distribution.

### 2. Stratified Train-Test Split

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

Stratified sampling is used to maintain the original fraud-to-legitimate transaction ratio in both datasets.

### 3. Random Undersampling

Since the dataset is highly imbalanced, Random Undersampling is applied only to the training dataset.

- All fraudulent training transactions are retained.
- Legitimate training transactions are randomly reduced to match the number of fraudulent transactions.
- The resulting training dataset contains equal numbers of both classes.

**Important:** The test dataset remains untouched and retains its original class distribution.

### 4. Model Building

A Scikit-learn Pipeline is created using:

1. StandardScaler – Standardizes the input features.
2. Logistic Regression – Classifies transactions as legitimate or fraudulent.

The pipeline ensures that preprocessing and prediction are performed consistently.

### 5. Model Evaluation

The model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The final evaluation is performed on the untouched imbalanced test dataset.

### 6. Model Saving

The complete preprocessing and classification pipeline is saved using Pickle.

**Saved Model:** `model/model_pipeline.pkl`

The saved pipeline is loaded again to verify that it produces identical predictions.

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/
│   └── creditcard.csv
│
├── notebooks/
│   └── credit_card_fraud_detection.ipynb
│
├── model/
│   └── model_pipeline.pkl
│
├── requirements.txt
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/exception06/credit-card-fraud-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd credit-card-fraud-detection
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Notebook

Open Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook inside the `notebooks` directory and execute the cells.

## Using the Saved Model

The trained pipeline can be loaded and used for predictions.

```python
import pickle
import pandas as pd

with open("model/model_pipeline.pkl", "rb") as file:
    loaded_pipeline = pickle.load(file)

# Example: predict using a transaction
# transaction must contain the same feature columns
# in the same order as the training data.

prediction = loaded_pipeline.predict(transaction)

print("Fraudulent Transaction" if prediction[0] == 1
      else "Legitimate Transaction")
```

## Evaluation Results

The model is evaluated on the original untouched imbalanced test dataset.

| Metric | Training Set | Test Set |
|---|---:|---:|
| Accuracy | 95.43% | 97.69% |
| Recall | 92.64% | 90.82% |

**Note:** Training metrics are calculated on the undersampled training data and are provided only as a sanity check. Test metrics are more relevant for evaluating performance on the original imbalanced distribution.

Despite the high test accuracy, the relatively low precision, recall and F1-score indicate that the model still needs improvement in identifying fraudulent transactions.

## Future Improvements

- Experiment with different classification algorithms.
- Optimize the classification threshold.
- Apply hyperparameter tuning.
- Compare Random Undersampling with SMOTE.
- Evaluate Precision-Recall curves and ROC-AUC.
- Improve fraud detection performance while controlling false positives.

## Author

**Your Name**

Machine Learning | Python | Data Science
