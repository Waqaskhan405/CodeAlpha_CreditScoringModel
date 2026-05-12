import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 5000

# Generate features
data = {
    'Age': np.random.randint(18, 70, n_samples),
    'Monthly Income': np.random.randint(2000, 15000, n_samples),
    'Employment Status': np.random.choice(['Employed', 'Unemployed', 'Self-Employed'], n_samples, p=[0.7, 0.1, 0.2]),
    'Loan Amount': np.random.randint(1000, 50000, n_samples),
    'Credit History': np.random.choice(['Poor', 'Fair', 'Good', 'Excellent'], n_samples, p=[0.15, 0.25, 0.4, 0.2]),
    'Existing Debts': np.random.randint(0, 20000, n_samples),
    'Payment History': np.random.randint(0, 100, n_samples), # 0-100 score
    'Number of Credit Cards': np.random.randint(0, 5, n_samples),
    'Loan Duration': np.random.choice([12, 24, 36, 48, 60], n_samples), # in months
    'Savings Balance': np.random.randint(0, 50000, n_samples),
    'Marital Status': np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], n_samples),
    'Education Level': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
    'Default History': np.random.choice(['Yes', 'No'], n_samples, p=[0.2, 0.8])
}

# Calculate Annual Income based on Monthly Income
data['Annual Income'] = data['Monthly Income'] * 12

df = pd.DataFrame(data)

# Create Target Variable 'Credit Approval' based on some logic
# 1 = Approved, 0 = Rejected
approval_score = (
    (df['Monthly Income'] > 4000).astype(int) * 2 +
    (df['Credit History'].isin(['Good', 'Excellent'])).astype(int) * 3 -
    (df['Existing Debts'] > 10000).astype(int) * 2 +
    (df['Savings Balance'] > 5000).astype(int) * 1 -
    (df['Default History'] == 'Yes').astype(int) * 4 +
    (df['Employment Status'] == 'Employed').astype(int) * 1 +
    (df['Payment History'] > 70).astype(int) * 2
)

# Convert score to binary outcome with some random noise
probabilities = 1 / (1 + np.exp(- (approval_score - 2.5))) # Sigmoid like function
df['Credit Approval'] = (np.random.rand(n_samples) < probabilities).astype(int)

# Save to CSV
df.to_csv('credit_dataset.csv', index=False)
print("Dataset 'credit_dataset.csv' generated successfully with 5000 rows.")
