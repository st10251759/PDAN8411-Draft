# PDAN8411 - Part 1: Linear Regression
### Predicting Medical Insurance Charges Using OLS Regression

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14.x-4B8BBE?style=flat)
![Status](https://img.shields.io/badge/Status-Complete-2ea44f?style=flat)
![Assessment](https://img.shields.io/badge/Assessment-POE%20Part%201-blueviolet?style=flat)

---

## Overview

This repository contains the full submission for Part 1 of the PDAN8411
Portfolio of Evidence. The objective was to build a proof-of-concept OLS
linear regression model that predicts annual medical insurance charges for
individual policyholders based on their demographic and lifestyle
characteristics.

The analysis was conducted in Python using a structured, reproducible Jupyter
notebook. It covers the full data science pipeline from raw data ingestion
through to residual diagnostics, model comparison, and business interpretation.
All findings are documented in the accompanying report.

---

## Business Context

The analysis was commissioned on behalf of a medical aid scheme that wanted to
move beyond flat-rate premium pricing toward a risk-adjusted model grounded in
statistical evidence. The model identifies which policyholder characteristics
drive insurance charges most strongly and quantifies their individual
contributions, providing the scheme with an actuarial basis for differentiating
premiums by smoking status, age bracket, BMI tier, and regional location.

---

## Repository Contents

| File | Type | Description |
|---|---|---|
| `PDAN8411_Part1_LinearRegression.ipynb` | Notebook | Full analysis notebook covering all five pipeline stages |
| `Cameron Chetty - PDAN8411 - POE - PART 1 - REPORT Q5.pdf` | Report | Written report documenting methodology, findings, and business recommendations |
| `insurance.csv` | Data | Source dataset containing 1 338 policyholder records |
| `graph1_univariate_histograms.png` | Figure | Distribution of all numeric features |
| `graph2_log_transformation.png` | Figure | Before and after log transformation of charges |
| `graph3_categorical_distributions.png` | Figure | Count distributions for sex, smoker, and region |
| `graph4_scatter_vs_charges.png` | Figure | Scatter plots of numeric features against log(charges) |
| `graph5_boxplots_categorical.png` | Figure | Charges by categorical variable groups |
| `graph6_pairplot.png` | Figure | Pairwise relationships coloured by smoker status |
| `graph7_correlation_heatmap.png` | Figure | Pearson correlation heatmap of all numeric features |
| `graph8_outlier_boxplots.png` | Figure | IQR-based outlier detection across numeric features |
| `graph9_vif_chart.png` | Figure | Variance Inflation Factor check for multicollinearity |
| `graph10_feature_importance.png` | Figure | Standardised coefficients ranked by absolute magnitude |
| `graph11_12_actual_vs_predicted.png` | Figure | Actual vs predicted log(charges) for training and test sets |
| `graph13_14_residual_diagnostics.png` | Figure | Residual histogram and residuals vs fitted values |
| `graph15_cooks_distance.png` | Figure | Cook's Distance influential observation detection |
| `graph16_algorithm_comparison.png` | Figure | R2 and error metric comparison across three model versions |
| `graph17_hyperparameter_tuning.png` | Figure | Ridge regression cross-validated alpha selection |
| `section4_metrics_comparison.png` | Figure | Final model metric summary table |

---

## Analysis Pipeline

The notebook is structured across five sequential stages:

**Stage 1: Dataset Suitability Evaluation**
Assessment of whether the dataset is appropriate for linear regression,
including feature types, target variable distribution, record count, and
missing value audit.

**Stage 2: Analysis Planning**
Documentation of the planned pipeline, feature engineering decisions, and
the business questions the model is designed to answer.

**Stage 3: Exploratory Data Analysis**
Univariate distributions, log transformation of the target, categorical
breakdowns, scatter plots, pairplot, correlation heatmap, and outlier
detection across all features.

**Stage 4: Feature Engineering and Model Training**
One-hot encoding of categorical variables, creation of the smoker-BMI
interaction term, backward elimination of non-significant features, VIF
multicollinearity check, train-test split, StandardScaler feature scaling,
OLS model fitting, and standardised coefficient analysis.

**Stage 5: Model Evaluation and Diagnostics**
Training vs test performance metrics (R2, MAE, MSE, RMSE), overfitting
diagnosis, actual vs predicted plots, residual diagnostics, Cook's Distance
analysis, model retraining on cleaned data, Ridge regression with
cross-validated alpha, and final model selection.

---

## Key Findings

| Finding | Result |
|---|---|
| Final model test R2 | 0.8366 |
| Final model test MAE | 0.2484 log-charge units |
| Final model test RMSE | 0.3894 log-charge units |
| Features retained after backward elimination | 7 of 9 |
| Features removed | `bmi` (p = 0.246), `smoker_yes` (p = 0.284) |
| Dominant cost driver | `smoker_bmi` interaction term (standardised coefficient 0.643) |
| Second strongest driver | `age` (standardised coefficient 0.490) |
| Multicollinearity | No issues detected; all VIF scores below 5 |
| Overfitting diagnosis | No overfitting; test R2 exceeds training R2 due to split composition |

---

## Technology Stack

| Library | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core language |
| pandas | 2.x | Data manipulation and one-hot encoding |
| numpy | 1.x | Numerical operations and log transformation |
| matplotlib | 3.x | Chart generation |
| seaborn | 0.13.x | Statistical visualisation |
| statsmodels | 0.14.x | OLS regression, p-value extraction, VIF calculation |
| scikit-learn | 1.x | Train-test split, StandardScaler, Ridge regression, metrics |

---

## How to Run

1. Clone this repository or download all files to a local directory.
2. Ensure the following libraries are installed:
   ```
   pip install pandas numpy matplotlib seaborn statsmodels scikit-learn jupyter
   ```
3. Open `PDAN8411_Part1_LinearRegression.ipynb` in Jupyter Notebook or
   JupyterLab.
4. Select **Kernel > Restart and Run All** to execute all cells in order.
5. All charts will be saved as PNG files in the working directory.

> All cells must be run in sequential order. Running an individual cell
> without running the preceding cells will raise a NameError because earlier
> variables will not be in memory.

---

## Dataset

**Source:** Choi, M., 2018. *Medical Cost Personal Datasets.* Kaggle.
Available at: https://www.kaggle.com/datasets/mirichoi0218/insurance

**Records:** 1 338 policyholders  
**Features:** age, sex, BMI, children, smoker status, region, charges  
**Target variable:** Annual insurance charges (USD), log-transformed for modelling  
**Missing values:** 1 duplicate record removed; no missing values present

> This dataset is sourced from a United States insurance context. Coefficient
> magnitudes, particularly for regional variables and the charges scale, are
> directionally informative for a South African medical aid scheme but should
> not be treated as numerically precise until the model is retrained on local
> policyholder data.

---

## Author

**Cameron Chetty**  
PDAN8411 - Programming for Data Analytics 1  
The Independent Institute of Education (The IIE)  
Submitted: April 2026
