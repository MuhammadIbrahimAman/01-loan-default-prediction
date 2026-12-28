# 01-loan-default-prediction
Xaltius Academy Python capstone: loan default classification portfolio documentation

## Methodology

The project followed a supervised machine learning workflow to investigate whether borrower and loan attributes could help classify loan default outcomes.

1. **Data understanding:** Inspected loan records and the binary default-status target. Reviewed loan amount, interest rate, loan term, income level, credit score, loan type, employment type, and borrower demographic fields.
2. **Data preparation:** Checked data types, missing values, and duplicate records. Prepared categorical features for modeling and derived date-related fields such as application month/year and loan processing durations.
3. **Exploratory data analysis:** Examined variable distributions, relationships between loan characteristics and default status, and potential class imbalance.
4. **Multicollinearity assessment:** Used Variance Inflation Factor (VIF) analysis to examine correlated predictors. The project discussion noted an infinite VIF for `interest_rate`, requiring careful interpretation.
5. **Model development:** Built **Logistic Regression** and **Random Forest Classifier** models for the binary classification task.
6. **Evaluation and comparison:** Compared accuracy, precision, recall, F1 score, and ROC-AUC. Considered why accuracy alone may be misleading when default cases are relatively uncommon.
7. **Interpretation:** Reviewed model limitations and the trade-off between identifying defaults and generating false alerts.

> **Documentation note:** This methodology is reconstructed from the project discussion. The original notebook and dataset still need to be uploaded and checked before claiming the repository is fully reproducible.
