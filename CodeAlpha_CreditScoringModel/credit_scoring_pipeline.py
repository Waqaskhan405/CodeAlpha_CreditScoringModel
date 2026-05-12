import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import joblib
import os

print("Starting Credit Scoring Model Pipeline...")

# 1. Data Collection & Preprocessing
print("Loading dataset...")
df = pd.read_csv('credit_dataset.csv')

print("Handling missing values...")
df.fillna(df.median(numeric_only=True), inplace=True)
for col in df.select_dtypes(include=['object']).columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("Removing duplicates...")
df.drop_duplicates(inplace=True)

# 2. Exploratory Data Analysis (EDA)
print("Performing EDA...")
os.makedirs('visualizations', exist_ok=True)

# Feature distributions
plt.figure(figsize=(10, 6))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title('Age Distribution')
plt.savefig('visualizations/age_distribution.png')
plt.close()

# Correlation Matrix
plt.figure(figsize=(12, 8))
# Only correlate numerical features
numerical_df = df.select_dtypes(include=['int64', 'float64'])
sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.savefig('visualizations/correlation_matrix.png')
plt.close()

print("Encoding categorical variables...")
categorical_cols = df.select_dtypes(include=['object']).columns

# Store label encoders for later use in prediction
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Save the label encoders and column order for the app
joblib.dump(label_encoders, 'label_encoders.pkl')
features = df.drop('Credit Approval', axis=1).columns.tolist()
joblib.dump(features, 'model_features.pkl')

print("Splitting dataset...")
X = df.drop('Credit Approval', axis=1)
y = df['Credit Approval']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Feature scaling...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, 'scaler.pkl')

# 3. Model Building
print("Building models...")
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# 4 & 5. Model Evaluation and Comparison
results = {}
best_model = None
best_score = 0
best_model_name = ""

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else "N/A"
    
    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    }
    
    print(f"Results for {name}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    if roc_auc != "N/A":
        print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    
    # Simple selection based on F1-Score
    if f1 > best_score:
        best_score = f1
        best_model = model
        best_model_name = name

print(f"\nBest Model: {best_model_name} with F1-Score: {best_score:.4f}")

# Save the best model
joblib.dump(best_model, 'best_model.pkl')
print(f"Saved {best_model_name} to 'best_model.pkl'")

print("\nPipeline completed successfully.")
