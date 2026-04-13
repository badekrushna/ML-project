import sys
sys.stdout.reconfigure(encoding='utf-8')
# =========================================
# ðŸ“š Import Libraries
# =========================================
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# =========================================
# ðŸ“‚ Load Dataset
# =========================================
# (Updated path to match the project structure)
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, '..', 'data', 'train_u6lujuX_CVtuZ9i.csv')

df = pd.read_csv(data_path)

print("âœ… Original Data:")
print(df.head())

# =========================================
# ðŸ§¹ Data Cleaning
# =========================================

# Drop Loan_ID
if 'Loan_ID' in df.columns:
    df.drop('Loan_ID', axis=1, inplace=True)

# Fill Missing Values

# Categorical â†’ mode
cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed']
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Numerical
df['LoanAmount'].fillna(df['LoanAmount'].mean(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)
df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

# =========================================
# ðŸ”§ Fix Data Issues
# =========================================

# Convert Dependents
df['Dependents'] = df['Dependents'].replace('3+', 3)
df['Dependents'] = pd.to_numeric(df['Dependents'])

# =========================================
# ðŸ· Encoding using LabelEncoder
# =========================================

le = LabelEncoder()

categorical_cols = [
    'Gender',
    'Married',
    'Education',
    'Self_Employed',
    'Property_Area'
]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# =========================================
# ðŸŽ¯ Create Target Variable
# =========================================
df['Loan_Status'] = df['Credit_History'].apply(lambda x: 1 if x == 1 else 0)

# =========================================
# âœ… Final Check
# =========================================
print("\nâœ… Cleaned Data:")
print(df.head())

print("\nâœ… Missing Values:")
print(df.isnull().sum())

print("\nâœ… Data Types:")
print(df.dtypes)

# =========================================
# ðŸ’¾ Save Cleaned Data
# =========================================
out_path = os.path.join(current_dir, '..', 'processed_data', 'cleaned_loan_data.csv')
df.to_csv(out_path, index=False)

print(f"\nâœ… Cleaned dataset saved as 'cleaned_loan_data.csv' to {out_path}")

