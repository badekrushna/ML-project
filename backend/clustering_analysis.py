import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import os
import sys

# Force UTF-8 encoding for prints
sys.stdout.reconfigure(encoding='utf-8')

# Ensure directories exist
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, 'data', 'train_u6lujuX_CVtuZ9i.csv')
out_dir = os.path.join(base_dir, 'outputs')
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

print("--- Loading Dataset ---")
df = pd.read_csv(data_path)
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())

print("\n--- Analyzing Dataset ---")
print("Data Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nSummary Statistics:\n", df.describe())

print("\n--- Data Preprocessing ---")
if 'Loan_ID' in df.columns:
    df.drop('Loan_ID', axis=1, inplace=True)

df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

df['Dependents'] = df['Dependents'].replace('3+', 3)
df['Dependents'] = pd.to_numeric(df['Dependents'])

le = LabelEncoder()
cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# Handle potential Loan_Status String values to prevent Heatmap errors
if 'Loan_Status' in df.columns and df['Loan_Status'].dtype == 'object':
    df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0}).fillna(df['Loan_Status'])
    if df['Loan_Status'].dtype == 'object':
        df['Loan_Status'] = le.fit_transform(df['Loan_Status'].astype(str))

print("Remaining Missing Values:", df.isnull().sum().sum())

print("\n--- Data Visualization ---")
# 1. Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
heatmap_path = os.path.join(out_dir, 'correlation_heatmap.png')
plt.savefig(heatmap_path)
print(f"Saved Correlation Heatmap to {heatmap_path}")
plt.close()

# 2. Pair Plot
important_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History']
sns.pairplot(df[important_features])
pairplot_path = os.path.join(out_dir, 'pair_plot.png')
plt.savefig(pairplot_path)
print(f"Saved Pair Plot to {pairplot_path}")
plt.close()

print("\n--- Applying Feature Scaling and Clustering ---")
cluster_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History', 'Dependents']
X_cluster = df[cluster_features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# Elbow Method
inertias = []
K = range(1, 11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K, inertias, 'bx-', color='blue')
plt.xlabel('Values of K')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
elbow_path = os.path.join(out_dir, 'elbow_graph.png')
plt.savefig(elbow_path)
print(f"Saved Elbow Graph to {elbow_path}")
plt.close()

# KMeans with K=3
km = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Risk_Group'] = km.fit_predict(X_scaled)

# Visualize Clusters
plt.figure(figsize=(10, 6))
# Using astype(str) for Risk_Group to force qualitative colormap
sns.scatterplot(
    x='ApplicantIncome', y='LoanAmount', 
    hue=df['Risk_Group'].astype(str), palette='Set1', 
    data=df, s=100, alpha=0.7
)
plt.title('Clustering: ApplicantIncome vs LoanAmount (K=3)')
plt.legend(title='Risk Group')
cluster_plot_path = os.path.join(out_dir, 'cluster_scatter_plot.png')
plt.savefig(cluster_plot_path)
print(f"Saved Cluster Scatter Plot to {cluster_plot_path}")
plt.close()

print("\n--- Final Dataset with Cluster Labels ---")
print(df[['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History', 'Dependents', 'Risk_Group']].head())

# Save Final Dataset
final_data_path = os.path.join(base_dir, 'processed_data', 'clustered_loan_data.csv')
if not os.path.exists(os.path.dirname(final_data_path)):
    os.makedirs(os.path.dirname(final_data_path))
df.to_csv(final_data_path, index=False)
print(f"\nClustered dataset saved to {final_data_path}")
