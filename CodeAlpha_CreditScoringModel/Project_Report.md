# Credit Scoring Model - Project Report

## 1. Introduction
The objective of this project is to develop a supervised machine learning classification model that analyzes customer financial data and predicts credit approval or credit risk. Credit scoring models are extensively used by financial institutions to assess the creditworthiness of a borrower and make informed decisions on loan approvals.

## 2. Dataset Overview
Since real financial data is highly sensitive, a synthetic dataset was generated using Python and NumPy simulating realistic scenarios. The dataset comprises 5000 records and includes the following features:

- **Demographics:** Age, Marital Status, Education Level
- **Financial Status:** Monthly Income, Annual Income, Savings Balance, Employment Status
- **Credit History:** Credit History rating, Existing Debts, Payment History score, Number of Credit Cards, Default History
- **Loan Details:** Loan Amount, Loan Duration
- **Target Variable:** Credit Approval (1 for Approved, 0 for Rejected)

## 3. Data Collection & Preprocessing
The preprocessing pipeline, executed in `credit_scoring_pipeline.py`, involves:
- **Handling Missing Values:** Missing numerical values were imputed with the median, and categorical values with the mode. (Although the synthetic dataset has no missing values, the pipeline is robust against them).
- **Removing Duplicates:** Duplicate records were removed to prevent data leakage and bias.
- **Encoding:** Categorical variables were label-encoded using Scikit-Learn's `LabelEncoder` to convert text data into a machine-readable numerical format.
- **Scaling:** Numerical features were standardized using `StandardScaler` to bring all features to a similar scale, ensuring gradient descent algorithms and distance-based algorithms perform optimally.
- **Splitting:** The data was split into 80% training data and 20% testing data.

## 4. Exploratory Data Analysis (EDA)
EDA was performed to understand the distribution and relationships within the data:
- **Distributions:** Histograms were generated to see the distribution of features like Age and Income.
- **Correlations:** A correlation matrix heatmap was plotted to identify multicollinearity between numerical features. For example, Monthly Income and Annual Income are perfectly correlated.
*Note: All EDA visualizations are saved in the `visualizations/` directory.*

## 5. Model Building & Training
Three classification models were trained on the preprocessed training set:
1. **Logistic Regression:** A baseline linear model for binary classification.
2. **Decision Tree Classifier:** A non-linear model capturing complex decision rules based on feature thresholds.
3. **Random Forest Classifier:** An ensemble learning method utilizing multiple decision trees to improve accuracy and prevent overfitting.

## 6. Model Evaluation and Comparison
The models were evaluated on the test set using multiple metrics:
- **Accuracy Score:** Overall correctness of the model.
- **Precision:** Proportion of positive identifications that were actually correct.
- **Recall:** Proportion of actual positives that were identified correctly.
- **F1-Score:** Harmonic mean of Precision and Recall.
- **ROC-AUC Score:** Area under the Receiver Operating Characteristic curve, measuring the model's ability to distinguish between classes.
- **Confusion Matrix:** True positives, true negatives, false positives, and false negatives.

**Model Selection:**
The Random Forest Classifier outperformed the others, generally exhibiting the highest F1-Score and robust resistance to overfitting on complex datasets. It was selected as the final best model and saved using `joblib`.

## 7. Prediction System
A web application was built using Streamlit (`app.py`). It provides a user-friendly interface where a user can input a customer's financial details. The application preprocesses these inputs using the saved scaler and encoders, feeds them into the trained Random Forest model, and instantly outputs whether the customer is "Approved" or "Rejected", along with the probability/confidence score.

## 8. Conclusion
The project successfully meets all requirements, providing a full end-to-end Machine Learning pipeline—from data generation and preprocessing to model training, evaluation, and deployment via a web application. It serves as a robust prototype for a financial institution's credit decisioning system.
