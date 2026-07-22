# Telecom Customer Churn Prediction

## Project Overview

This project develops an end-to-end Machine Learning pipeline to predict customer churn for a telecommunications company. The objective is to identify customers who are likely to discontinue the service, enabling businesses to take proactive retention measures.

The project covers the complete machine learning lifecycle, including data preprocessing, feature engineering, model training, evaluation, visualization, and model persistence.

## Key Features

- End-to-End Machine Learning Pipeline
- Feature Engineering with Business-Driven Features
- Data Preprocessing using Scikit-learn Pipeline
- Model Comparison across Multiple Algorithms
- Automated Model Evaluation
- ROC Curve & Confusion Matrix Visualization
- Feature Importance Analysis
- Model Serialization using Joblib
- Modular Project Structure


## Dataset

**Source**

**Kaggle Creator:** aadityabansalcodes

Dataset Link:
https://www.kaggle.com/datasets/aadityabansalcodes/telecommunications-industry-customer-churn-dataset


**Dataset Size**

- 7,043 customer records
- 33 original features
- Binary Target Variable: Churn Value

Target Variable:

- 0 → Customer Retained
- 1 → Customer Churned

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Matplotlib
- Joblib

---

## Project Structure

```
Telecom Customer Churn Prediction
│
├── dataset
│   └── WithNewFeature_Dataset.csv
│
├── models
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── lightgbm.pkl
│   └── preprocessor.pkl
│
├── reports
│   ├── model_comparison.csv
│   └── plots
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── feature_importance.png
│
├── src
│   ├── config.py
│   ├── evaluate.py
│   ├── model.py
│   ├── utils.py
│   └── visualization.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|--------|----------|-----------|---------|-----------|---------|
| **Random Forest** | **76.08%** | **53.38%** | **78.07%** | **63.41%** | **85.26%** |
| Logistic Regression | 74.45% | 51.20% | **79.95%** | 62.42% | 85.04% |
| XGBoost | 77.00% | 55.21% | 70.86% | 62.06% | 84.93% |
| LightGBM | 76.15% | 53.70% | 73.80% | 62.16% | 84.29% |

Random Forest was selected as the final model based on its balanced performance across ROC-AUC, Recall, and F1 Score.

---

## Feature Engineering

Custom business-driven features were created:

- Is_New_Customer
- Has_Family
- Total_Services
- High_Monthly_Charge
- Long_Term_Customer

---

## Data Preprocessing

- Missing Value Handling
- One-Hot Encoding
- Standard Scaling
- ColumnTransformer Pipeline

The preprocessing pipeline is saved using Joblib for consistent inference.

---

## Visualizations

### Confusion Matrix

![Confusion Matrix](reports/plots/confusion_matrix.png)

---

### ROC Curve

![ROC Curve](reports/plots/roc_curve.png)

---

### Feature Importance

![Feature Importance](reports/plots/feature_importance.png)

---


## Future Improvements

- Hyperparameter Tuning using GridSearchCV
- SHAP Explainability
- Streamlit Web Application
- Model Deployment using FastAPI
---

## Author

**Ketaki Sathe**

Data Analyst | Python | SQL | Power BI | Machine Learning