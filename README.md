# 01-loan-default-prediction
# Loan Default Prediction Using Machine Learning

## Project Overview

This project focuses on developing machine learning models to predict
the likelihood of loan default based on borrower characteristics and
loan-related information.

The objective is to explore how supervised machine learning can
support credit risk assessment by identifying borrowers who may be
more likely to default on their loans.

The project was completed as part of the Data Science & AI program
at Xaltius Academy.

## Problem Statement

Loan defaults can create significant financial risks for lending
institutions. Identifying potentially high-risk borrowers is an
important aspect of credit risk management.

This project investigates whether historical borrower and loan
information can be used to predict loan default outcomes.

## Project Objectives

- Explore and understand the loan dataset.
- Clean and preprocess the data for machine learning.
- Identify relationships between borrower characteristics and defaults.
- Develop Logistic Regression and Random Forest classification models.
- Evaluate model performance using appropriate classification metrics.
- Compare model performance and identify limitations.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib

## Methodology

The project followed a structured machine learning workflow,
covering data preparation, exploratory analysis, model development,
and performance evaluation.

### 1. Data Understanding

The first stage involved examining the loan dataset to understand
its structure, features, and target variable.

The dataset included financial and demographic information such as:

- Loan Amount
- Interest Rate
- Loan Term
- Income Level
- Credit Score
- Loan Type
- Employment Type
- Education Level
- Marital Status
- Loan Default Status

The target variable was Loan Default Status, representing whether
a borrower defaulted on their loan.

### 2. Data Cleaning and Preprocessing

Data preprocessing was performed to prepare the dataset for
machine learning.

The workflow included:

- Inspecting missing values and duplicate records.
- Checking and correcting data types.
- Encoding categorical variables into numerical representations.
- Creating additional features from date-related information.
- Preparing numerical features for model training.

### 3. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was used to understand the distribution
of variables and investigate relationships between borrower
characteristics and loan default outcomes.

The analysis focused on:

- Distributions of financial and demographic variables.
- Relationships between credit scores, income levels, and defaults.
- Potential patterns associated with loan characteristics.
- Correlations between numerical features.
- Distribution of the target variable.

### 4. Multicollinearity Analysis

Variance Inflation Factor (VIF) analysis was used to investigate
multicollinearity among the predictor variables.

This helped identify features that might contain overlapping
information and affect model interpretation.

### 5. Machine Learning Model Development

Two supervised classification algorithms were used:

**Logistic Regression**

A statistical classification model used to estimate the
probability of loan default.

**Random Forest Classifier**

An ensemble learning algorithm that combines multiple decision
trees to generate classification predictions.

Both models were evaluated to compare their ability to identify
loan default cases.

### 6. Model Performance Evaluation

The models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

These metrics provided a more comprehensive assessment than
accuracy alone, particularly when evaluating the detection
of loan defaults.

### 7. Model Comparison and Interpretation

The final stage involved comparing the performance of Logistic
Regression and Random Forest.

Particular attention was given to:

- Overall classification performance.
- The ability to identify actual default cases.
- Differences between accuracy, precision, and recall.
- Limitations of the models.
- Potential improvements to predictive performance.
- Seaborn
- Scikit-learn
- Jupyter Notebook
