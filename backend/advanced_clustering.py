import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

def run_advanced_clustering():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'train_u6lujuX_CVtuZ9i.csv')

    print("--- Loading Dataset ---")
    df = pd.read_csv(data_path)
    
    # Initial outputs
    print("\nFirst 5 rows:")
    print(df.head())
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumn Names: {df.columns.tolist()}")
    print("\nMissing Values Count:")
    print(df.isnull().sum())

    # Preprocess the data
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)

    df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
    df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
    df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
    df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

    df['Dependents'] = df['Dependents'].replace('3+', 3)
    df['Dependents'] = pd.to_numeric(df['Dependents'])

    # Encode categorical variables
    le = LabelEncoder()
    cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Feature engineering
    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Income_Loan_Ratio'] = df['Total_Income'] / df['LoanAmount']

    # For safety in heatmap corr calculation
    if 'Loan_Status' in df.columns and df['Loan_Status'].dtype == 'object':
        df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0}).fillna(0).astype(int)

    print("\n--- Cleaned Dataset ---")
    print("First 5 rows:")
    print(df.head())
    print("\nMissing values (should be zero):")
    print(df.isnull().sum())

    # Plot Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.show()

    # Plot Pairplot
    important_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History']
    sns.pairplot(df[important_features])
    plt.show()

    # Select features for clustering
    cluster_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History', 'Dependents', 'Total_Income', 'Income_Loan_Ratio']
    X = df[cluster_features]

    # Apply StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("\nSample of scaled data:")
    print(X_scaled[:5])

    # Determine optimal clusters
    wcss = []
    silhouette_scores = []
    K = range(2, 11)
    
    for k in K:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        wcss.append(km.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, km.labels_))

    # Plot combined graph
    fig, ax1 = plt.subplots(figsize=(8,6))

    ax1.plot(K, wcss, 'bo-', label='WCSS')
    ax1.set_xlabel('Number of clusters (k)')
    ax1.set_ylabel('WCSS', color='b')
    ax1.tick_params('y', colors='b')

    ax2 = ax1.twinx()
    ax2.plot(K, silhouette_scores, 'rx-', label='Silhouette Score')
    ax2.set_ylabel('Silhouette Score', color='r')
    ax2.tick_params('y', colors='r')

    plt.title('WCSS and Silhouette Score vs. k')
    fig.tight_layout()
    plt.show()

    # Apply KMeans clustering (k=3)
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

    # Plot cluster count
    plt.figure(figsize=(6, 4))
    sns.countplot(x='KMeans_Cluster', data=df, palette=["red", "blue", "yellow", "green"], hue='KMeans_Cluster', legend=False)
    plt.title("KMeans Cluster Count")
    plt.show()

    # Apply Hierarchical Clustering
    hc = AgglomerativeClustering(n_clusters=optimal_k)
    df['Hierarchical_Cluster'] = hc.fit_predict(X_scaled)

    # Plot Dendrogram
    plt.figure(figsize=(10, 7))
    linked = linkage(X_scaled, method='ward')
    dendrogram(linked, truncate_mode='level', p=5)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.show()

    # Apply PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    df['PCA1'] = X_pca[:, 0]
    df['PCA2'] = X_pca[:, 1]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='PCA1', y='PCA2', hue='KMeans_Cluster', palette='viridis', data=df, s=100)
    plt.title("PCA - 2 Components (Colored by KMeans Cluster)")
    plt.legend(title="Cluster")
    plt.show()

    # Evaluate models
    km_score = silhouette_score(X_scaled, df['KMeans_Cluster'])
    hc_score = silhouette_score(X_scaled, df['Hierarchical_Cluster'])
    
    print("\n--- Evaluate Models ---")
    print(f"Silhouette Score for KMeans: {km_score:.4f}")
    print(f"Silhouette Score for Hierarchical: {hc_score:.4f}")

    print("\n--- Compare Models ---")
    if km_score > hc_score:
        print("KMeans Clustering is better based on Silhouette Score.")
    elif hc_score > km_score:
        print("Hierarchical Clustering is better based on Silhouette Score.")
    else:
        print("Both perform equally well.")

    # Final output
    print("\nDataset with Cluster Labels:")
    print(df[['ApplicantIncome', 'LoanAmount', 'KMeans_Cluster', 'Hierarchical_Cluster']].head())

if __name__ == "__main__":
    run_advanced_clustering()
