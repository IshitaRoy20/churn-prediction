# Customer Churn Prediction

Predicting bank customer churn using an Artificial Neural Network (Keras/TensorFlow),
benchmarked against classical machine learning models, with model explainability via SHAP.

## Overview

This project walks through a full churn-prediction pipeline:

1. **Data cleaning & feature engineering** — dropping identifier columns, one-hot encoding categoricals
2. **Preprocessing** — train/test split and feature scaling
3. **Modeling** — a feed-forward neural network (Keras Sequential API)
4. **Evaluation** — accuracy, classification report, confusion matrix, ROC-AUC
5. **Benchmarking** — comparison against Logistic Regression, Random Forest, and XGBoost
6. **Explainability** — SHAP summary plots for feature importance on the XGBoost model

## Dataset

This project uses the [Credit Card Customer Churn Prediction](https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction) dataset from Kaggle.

The dataset isn't included in this repo. To run the notebook:

1. Download `Churn_Modelling.csv` from the Kaggle link above (requires a free Kaggle account).
2. Place it at `data/Churn_Modelling.csv` in the project root.

```
churn-project/
├── data/
│   └── Churn_Modelling.csv   # <- place downloaded file here
├── customer_churn_prediction.ipynb
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd churn-project
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook customer_churn_prediction.ipynb
```

## Results

The notebook reports ROC-AUC for the ANN alongside Logistic Regression, Random Forest, and
XGBoost, so you can compare a deep learning approach against classical baselines on the
same train/test split. SHAP summary plots highlight which features (e.g. age, number of
products, account balance) most influence churn predictions.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn
- TensorFlow / Keras
- XGBoost
- SHAP
- Matplotlib


