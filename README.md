# House Price Prediction (Classical Machine Learning)

## Overview
End-to-end machine learning project for predicting house prices using structured tabular data.  
Focuses on data preprocessing, feature engineering, model comparison, and generalization rather than model complexity.

## Dataset
- Ames Housing Dataset
- 1,460 samples, 80 features
- Target variable: `SalePrice`

## Approach
- Exploratory Data Analysis (EDA) to understand distributions, missing values, and feature relationships
- Leakage-safe preprocessing using scikit-learn pipelines
- Log transformation of target variable
- Model comparison across:
  - Linear Regression
  - Ridge Regression
  - Lasso Regression
  - Random Forest
  - Gradient Boosting

## Results (Log RMSE)
| Model | Test RMSE |
|-----|-----------|
| Linear Regression | 0.132 |
| Ridge Regression | **0.128** |
| Lasso Regression | 0.129 |
| Random Forest | 0.145 |
| Gradient Boosting | 0.132 |

Final model selected: **Ridge Regression**, due to best generalization performance.

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn

## Notes
This project emphasizes correct ML workflow, model evaluation, and bias–variance tradeoffs on real-world tabular data.
