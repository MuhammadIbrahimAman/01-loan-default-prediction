# Loan Default Prediction Using Machine Learning
This is the first Xaltius project based on Python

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
- Seaborn
- scikit-learn
- Jupyter Notebook

## Methodology

The project followed a structured machine learning workflow,
covering data preparation, exploratory analysis, model development,
and performance evaluation.

### 1. Data Understanding

The project used a loan dataset containing:

- 5,000 records
- 17 original columns
- Financial, demographic, and loan-related features

The target variable was **default_status**, indicating whether
a borrower defaulted on their loan.

Key features included:

- Loan amount
- Interest rate
- Loan term
- Income level
- Credit score
- Loan type
- Employment type
- Gender
- Marital status
- Education level
- Loan application and repayment dates

Initial inspection confirmed that all 17 columns contained
5,000 non-null values.

The dataset contained approximately 19.98% default cases,
indicating an imbalanced classification problem.

### 2. Data Cleaning and Preprocessing

The dataset was prepared for machine learning through
the following steps:

- Inspected data types, missing values, and dataset structure.
- Removed identifier columns such as `customer_id` and `loan_id`.
- Converted date columns into appropriate datetime formats.
- Created additional features from loan-related dates.
- Encoded categorical variables into numerical representations.
- Converted the binary target variable into integer format.

Feature engineering included:

- approval_days
- disbursement_days
- totalpayment_days
- application_month
- application_year

The income_level feature was ordinally encoded:

- Low = 1
- Medium = 2
- High = 3

Other categorical features were encoded using one-hot encoding.

The prepared dataset contained 21 predictor features
used for model development.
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

Two supervised machine learning models were developed
to predict loan default.

#### Logistic Regression

Logistic Regression was implemented using a pipeline
containing:

- StandardScaler
- LogisticRegression

Model configuration included:

- max_iter=1000
- solver='lbfgs'
- class_weight='balanced'
- random_state=42

#### Random Forest Classifier

Random Forest was configured using:

- n_estimators=200
- class_weight='balanced_subsample'
- random_state=42
- n_jobs=-1

A classification threshold of **0.30** was evaluated
for the Random Forest model.

#### Train-Test Split

The dataset was divided using stratified sampling:

- Training data: 80% (4,000 records)
- Testing data: 20% (1,000 records)
- Random state: 42

Stratification preserved the target class proportions
across the training and testing datasets.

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

## Model Results and Performance Comparison

Two machine learning classification models were evaluated:
Logistic Regression and Random Forest Classifier.

The models were compared using five classification metrics
to assess their predictive performance.

### Performance Metrics

| Evaluation Metric | Logistic Regression | Random Forest |
|-------------------|--------------------:|--------------:|
| Accuracy          | 51.50%              | 77.00%        |
| Precision         | 18.82%              | 5.88%         |
| Recall            | 43.00%              | 1.00%         |
| F1 Score          | 26.18%              | 1.71%         |
| ROC-AUC           | 0.4986              | 0.4634        |

### Key Observations

**1. Accuracy Comparison**

Random Forest achieved a higher accuracy of **77%** compared
to Logistic Regression's **51.50%**.

However, higher accuracy did not necessarily indicate
better performance in identifying loan defaults.

**2. Precision and Recall**

Logistic Regression achieved better precision and recall
than Random Forest.

- Logistic Regression Recall: 43%
- Random Forest Recall: 1%

This indicates that Logistic Regression identified a
greater proportion of actual default cases.

**3. F1 Score**

Logistic Regression achieved an F1 Score of **26.18%**,
compared to **1.71%** for Random Forest.

This suggests that Logistic Regression provided a
better balance between precision and recall.

**4. ROC-AUC Performance**

Both models achieved ROC-AUC scores below 0.50.

This indicates poor discrimination between default
and non-default cases under the reported evaluation.

### Feature Importance Analysis

Random Forest feature importance was examined to
understand which variables contributed most strongly
to the model's predictions.

The highest-ranked features included:

| Feature | Importance |
|---------|-----------:|
| Loan Amount | 0.1138 |
| Interest Rate | 0.1136 |
| Credit Score | 0.1127 |
| Total Payment Days | 0.1034 |

These values represent the relative importance assigned
by the Random Forest model.

Feature importance does not establish causal relationships
between these variables and loan defaults.

### Overall Model Comparison

Although Random Forest achieved higher overall accuracy,
Logistic Regression demonstrated better performance
in identifying loan default cases.

However, neither model demonstrated sufficiently strong
predictive performance to support reliable credit risk
decisions without further improvement and validation.

### Final Model Selection

**Logistic Regression** was selected as the preferred model
based on the evaluation results.

Although Random Forest achieved higher overall accuracy,
its recall for loan default cases was extremely low.

Logistic Regression achieved:

- Recall: 43%
- F1 Score: 26.18%
- ROC-AUC: 0.4986

Random Forest achieved:

- Recall: 1%
- F1 Score: 1.71%
- ROC-AUC: 0.4634

Logistic Regression was preferred because it identified
a greater proportion of actual loan defaults.

However, the ROC-AUC results indicate that neither model
demonstrated strong predictive discrimination.

Therefore, the selected model should be considered
an experimental baseline rather than a production-ready
credit risk prediction system.

## Key Findings

The evaluation of Logistic Regression and Random Forest
revealed several important observations.

### 1. Higher Accuracy Does Not Guarantee Better Classification

Random Forest achieved an accuracy of 77%, compared to
51.5% for Logistic Regression.

However, Random Forest demonstrated significantly lower
recall and F1 scores.

This highlights the importance of evaluating classification
models using multiple performance metrics rather than
relying exclusively on accuracy.

### 2. Logistic Regression Performed Better at Detecting Defaults

Logistic Regression achieved:

- Precision: 18.82%
- Recall: 43.00%
- F1 Score: 26.18%

Although its overall accuracy was lower, Logistic Regression
identified a greater proportion of actual loan defaults.

### 3. Both Models Demonstrated Limited Predictive Performance

The ROC-AUC scores were:

- Logistic Regression: 0.4986
- Random Forest: 0.4634

These results indicate that neither model demonstrated
strong discriminatory performance on the reported evaluation.

Further improvements would be necessary before considering
either model for practical credit risk assessment.

## Project Limitations

Several limitations were identified from the model
evaluation results.

### 1. Weak Detection of Loan Defaults

Random Forest achieved only 1% recall, indicating that
most actual default cases were not identified.

### 2. Low Precision

Both models demonstrated relatively low precision,
indicating that many predicted defaults were incorrect.

### 3. Limited Discriminatory Ability

ROC-AUC values below 0.50 suggest that the models
were not effectively distinguishing between default
and non-default cases.

### 4. Potential Class Imbalance

The difference between accuracy and recall suggests
that class imbalance may have affected model evaluation.

The target distribution should be examined to determine
the extent of this issue.

## Future Improvements

The following approaches could be investigated to improve
predictive performance.

### 1. Address Class Imbalance

Explore techniques such as:

- Class weighting
- Random oversampling
- SMOTE
- Random undersampling

These approaches may help improve the detection of
underrepresented default cases.

### 2. Hyperparameter Optimization

Use techniques such as GridSearchCV or RandomizedSearchCV
to explore suitable model configurations.

### 3. Decision Threshold Optimization

Investigate alternative classification thresholds to
improve recall while monitoring precision and false positives.

### 4. Feature Selection and Engineering

Explore additional predictive features and examine
redundant or highly correlated variables.

### 5. Additional Model Evaluation

Use stratified cross-validation and precision-recall
analysis to assess model stability and performance.

### 6. Investigate Alternative Algorithms

Compare the existing models against other classification
approaches, such as gradient boosting.

These are proposed future improvements which could improve the predictions generated by the models in the project overall.
## Reproducibility

The original Jupyter Notebook is available in:

`notebooks/Finance project.ipynb`

The project was developed using Python and the following
libraries:

- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

### Dataset Access

The dataset was provided by Xaltius Academy for
educational purposes.

It is not publicly distributed with this repository
while redistribution permission is being confirmed.

To execute the notebook, an authorized copy of the
dataset is required. The dataset path must also be
updated to match the user's local environment.

### Running the Project

1. Download or clone this repository.
2. Install the required dependencies using "pip install -r requirements.txt"
3. Open the notebook in Jupyter Notebook or JupyterLab.
4. Obtain the original loan dataset.
5. Update the dataset path in the notebook.
6. Execute the notebook cells sequentially.

## Project Structure

The repository is organized as follows:

- `notebooks/` - Jupyter Notebook containing the machine learning workflow.
- `data/` - Dataset or instructions for accessing the data.
- `presentation/` - Final project presentation.
- `README.md` - Project documentation.
- `requirements.txt` - Provide necessary Python libraries to download.

## Project Files

The original project files are available below:

### 1. Jupyter Notebook

[View Jupyter Notebook](notebooks/Finance%20project.ipynb)

Contains the complete Python implementation, including:

- Data preprocessing and feature engineering
- Exploratory Data Analysis (EDA)
- Logistic Regression and Random Forest models
- Model evaluation and comparison
- Visualizations and saved execution results

### 2. Project Presentation

[View PowerPoint Presentation](presentation/Financial%20project%20presentation.pptx)

Summarizes the project objectives, methodology, model evaluation,
key findings, and conclusions.

### Dataset Availability

The dataset was provided by Xaltius Academy for educational purposes.

It is currently excluded from this repository while public
redistribution permission is being confirmed.

## Acknowledgments

This Capstone project was completed as part of the
Data Science & AI program at Xaltius Academy.

