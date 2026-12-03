Laptop Price Prediction Using Machine Learning

Project Overview

This project focuses on predicting laptop prices using machine learning regression algorithms.

The objective is to analyze laptop specifications, perform data cleaning and feature engineering, compare multiple regression models, and identify the best-performing model for laptop price prediction.

The project uses XGBoost Regressor as the final model, with a Scikit-learn Pipeline and One-Hot Encoding for categorical feature preprocessing.

Dataset

Dataset: Laptop Price Prediction Dataset

Initial Records: 1,303

Target Variable: Price

Problem Type: Regression

Features Used

Feature

Description

Company

Laptop manufacturer

TypeName

Laptop category

Ram

RAM capacity in GB

OpSys

Operating system

Weight

Laptop weight in kg

Touchscreen

Whether the laptop supports touchscreen

IPS

Whether the display has an IPS panel

ppi

Pixels per inch

Cpu_brand

Processor category

HDD

HDD storage capacity

Hybrid

Hybrid storage capacity

SSD

SSD storage capacity

Flash_Storage

Flash storage capacity

Gpu_Brand

GPU manufacturer

Target: Price – Laptop price.

Technologies and Libraries

Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

XGBoost

Streamlit

Pickle

Project Workflow

1. Data Loading and Cleaning

Loaded the laptop dataset using Pandas.

Inspected dataset dimensions, data types, and missing values.

Checked duplicate records.

Removed the unnecessary index column.

Cleaned RAM and Weight columns by removing units.

Converted RAM and Weight into numerical data types.

2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the relationship between laptop specifications and prices.

Analyzed laptop prices using distribution plots.

Examined price variations across different laptop companies.

Analyzed laptop types and their average prices.

Investigated touchscreen and IPS display features.

Used correlation analysis to understand relationships between numerical features.

Examined the distribution of laptop prices and identified right skewness.

3. Feature Engineering

Created meaningful numerical features from existing categorical columns.

Screen Resolution:

Extracted horizontal resolution (X_res) and vertical resolution (Y_res).

Calculated Pixels Per Inch (PPI) using screen resolution and screen size.

Created a Touchscreen indicator.

Created an IPS display indicator.

CPU:

Extracted processor information from the original CPU column.

Grouped processors into categories such as Intel Core i3, i5, i7, other Intel processors, and AMD processors.

Created the Cpu_brand feature.

Memory:

Standardized storage capacities into GB.

Separated primary and secondary storage devices.

Identified HDD, SSD, Hybrid, and Flash Storage types.

Created separate numerical storage-capacity features:

HDD

SSD

Hybrid

Flash_Storage

GPU:

Extracted GPU brand information from the original GPU column.

Created the Gpu_Brand feature.

Removed records with ARM GPU branding.

Operating System:

Grouped operating systems into broader categories:

Windows

Mac

Others

Removed the original columns after extracting the required features.

4. Target Transformation

The laptop price distribution was right-skewed.

Applied natural logarithmic transformation to the target variable:

y = np.log(df['Price'])

This transformation compresses large price values and can help reduce skewness.

5. Data Preprocessing

Separated the dataset into independent variables (X) and target variable (y).

Used an 88:12 train-test split with random_state=2.

Applied One-Hot Encoding to categorical features using Scikit-learn's ColumnTransformer.

OneHotEncoder(
    sparse_output=False,
    drop='first'
)

Used remainder='passthrough' to retain the remaining numerical features.

Implemented preprocessing and model training together using Scikit-learn Pipelines.

6. Model Building and Comparison

Trained and evaluated five regression algorithms:

Linear Regression

Ridge Regression

Decision Tree Regressor

Random Forest Regressor

XGBoost Regressor

Evaluation metrics:

R² Score: Measures the proportion of variance in the target variable explained by the model. Higher is better.

MAE: Measures the average absolute prediction error. Lower is better.

Model Evaluation Results

Model

R² Score

MAE

Linear Regression

0.8134

0.2070

Ridge Regression

0.8164

0.2077

Decision Tree

0.8170

0.1914

Random Forest

0.8829

0.1618

XGBoost

0.8965

0.1460

Observation: XGBoost achieved the best performance among the evaluated models, with the highest R² score and lowest MAE.

Note: MAE values are calculated on the logarithmically transformed target variable, not the original price scale.

7. Final Model: XGBoost Regressor

Selected XGBoost based on its performance on the test dataset.

The following hyperparameters were used:

Hyperparameter

Value

n_estimators

100

max_depth

20

learning_rate

0.1

subsample

1.0

colsample_bytree

0.7

The final model was implemented using a Scikit-learn Pipeline containing:

ColumnTransformer

OneHotEncoder

XGBoost Regressor

Final Performance

Metric

Result

R² Score

0.8965

MAE

0.1460

The model explains approximately 89.65% of the variation in the log-transformed laptop prices on the test dataset.

Key Findings

Laptop specifications have an important relationship with laptop prices.

Feature engineering helped convert complex specifications such as CPU, GPU, screen resolution, and storage into meaningful numerical features.

Log transformation was applied to address the right-skewed target distribution.

Ensemble models performed better than the linear regression models in this experiment.

XGBoost achieved the best test performance among the five evaluated algorithms.

Conclusion

This project demonstrates an end-to-end machine learning regression workflow, including data exploration, feature engineering, target transformation, preprocessing, model comparison, and prediction.

Among the five evaluated algorithms, XGBoost achieved the best performance, with an R² score of 0.8965 and an MAE of 0.1460 on the log-transformed target.

The project provided practical experience in applying machine learning techniques to a real-world laptop price prediction problem.

Project Type: Machine Learning – Regression
Best Model: XGBoost Regressor
Evaluation Metrics: R² Score and MAE
