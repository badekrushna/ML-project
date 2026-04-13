import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram
from kneed import KneeLocator
import os

st.set_page_config(
    page_title="Loan Risk Segmentation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Replace dark aesthetics with light modern native visualizations
sns.set_theme(style="whitegrid")

st.markdown("""
<style>
/* Modern Light/Grey Aesthetic removing all pure black backgrounds */
body {
    background-color: #F3F4F6;
    color: #1F2937;
}
.stMetric {
    background: #FFFFFF;
    border-radius: 12px;
    padding: 15px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}
.css-1d391kg {
    background-color: #FFFFFF;
}
.plot-container {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 20px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}
</style>
""", unsafe_allow_html=True)

st.title("🚀 Loan Risk Analyzer & Customer Segmentation Dashboard")
st.markdown("Advanced Machine Learning UI integrating complete visual analytics, automated PCA, and Loan Applicant Clustering diagnostics.")
st.divider()

# Core Data Pipeline (Leveraging st.cache_data for performance per spec)
@st.cache_data
def load_and_preprocess():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'train_u6lujuX_CVtuZ9i.csv')
    df = pd.read_csv(data_path)
    
    if 'Loan_ID' in df.columns:
        df.drop('Loan_ID', axis=1, inplace=True)
        
    df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
    df['Married'].fillna(df['Married'].mode()[0], inplace=True)
    df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
    df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
    
    df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
    df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median(), inplace=True)
    df['Credit_History'].fillna(df['Credit_History'].median(), inplace=True)
    
    df['Dependents'] = df['Dependents'].replace('3+', 3)
    df['Dependents'] = pd.to_numeric(df['Dependents'])
    
    # Handle Outliers via IQR Clipping securely limiting variance
    for col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower_bound, upper_bound)
        
    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Income_Loan_Ratio'] = df['Total_Income'] / df['LoanAmount']
    
    return df

df_raw = load_and_preprocess()

df_encoded = df_raw.copy()
le = LabelEncoder()
cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
if 'Loan_Status' in df_encoded.columns and df_encoded['Loan_Status'].dtype == 'object':
    df_encoded['Loan_Status'] = df_encoded['Loan_Status'].map({'Y': 1, 'N': 0}).fillna(0).astype(int)

cluster_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Credit_History', 'Dependents', 'Total_Income', 'Income_Loan_Ratio']
X = df_encoded[cluster_features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
silhouette_scores = []
k_range = list(range(2, 11))

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, km.labels_))

knee = KneeLocator(k_range, wcss, curve="convex", direction="decreasing")
optimal_k = knee.elbow if knee.elbow is not None else 3

# Apply active ML model assignments targeting exact field names 
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df_raw['kmeans_cluster'] = kmeans.fit_predict(X_scaled)
df_encoded['kmeans_cluster'] = df_raw['kmeans_cluster']

hc = AgglomerativeClustering(n_clusters=optimal_k)
df_raw['hierarchical_cluster'] = hc.fit_predict(X_scaled)
df_encoded['hierarchical_cluster'] = df_raw['hierarchical_cluster']

# Sidebar
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio("Sections:", ["Dashboard", "EDA", "Clustering", "📈 Model Evaluation", "🎯 Predicted Output"])

if page == "Dashboard":
    st.header("🏠 Global Loan Applicant Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Active Applicants", len(df_raw))
    col2.metric("Optimal Segmentation Profiles", optimal_k)
    col3.metric("Missing Financial Values", 0)
    col4.metric("Active Risk Features", len(cluster_features))
    
    st.subheader("📊 Loan Applicant Dataset Overview")
    st.dataframe(df_raw.head(15), height=300)

elif page == "EDA":
    st.header("📊 Financial Data Exploratory Analysis")
    
    # Needs purely raw data for missing values
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'train_u6lujuX_CVtuZ9i.csv')
    df_pure_raw = pd.read_csv(data_path)

    # STEP 1: DATASET OVERVIEW
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📊 Loan Dataset Overview")
    st.write("Shape:", df_pure_raw.shape)
    st.write("Columns:", df_pure_raw.columns.tolist())
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 2: DATA TYPES & INFO
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📋 Data Types & Information")
    st.dataframe(df_pure_raw.dtypes.astype(str))
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 3: MISSING VALUES
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("❌ Missing Value Analysis")
    missing = df_pure_raw.isnull().sum()
    st.write("**Missing Values Count:**")
    st.dataframe(missing)
    st.write("**Missing Values Percentage:**")
    st.dataframe((df_pure_raw.isnull().mean() * 100).round(2))
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 4: STATISTICAL SUMMARY
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📈 Statistical Summary")
    st.dataframe(df_pure_raw.describe())
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 5: DUPLICATE CHECK
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("🔁 Duplicate Records")
    duplicates = df_pure_raw.duplicated().sum()
    st.write("Total duplicates:", duplicates)
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 6: CORRELATION HEATMAP
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("🔥 Correlation Analysis")
    fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='RdBu', fmt=".2f", ax=ax_corr, linewidths=0.5)
    ax_corr.set_title("Correlation Mapping of Applicant Financial Indices")
    st.pyplot(fig_corr)
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 7: OUTLIER DETECTION
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📦 Outlier Detection (Before & After Handling)")
    def plot_outliers_boxplot(data_before, data_after):
        numeric_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']
        fig, axs = plt.subplots(1, 2, figsize=(15, 6))
        
        sns.boxplot(data=data_before[numeric_cols], ax=axs[0], palette="pastel")
        axs[0].set_title("Before Outlier Handling (Raw Dataset)")
        axs[0].set_ylabel("Values")
        axs[0].tick_params(axis='x', rotation=45)
        
        sns.boxplot(data=data_after[numeric_cols], ax=axs[1], palette="viridis")
        axs[1].set_title("After Outlier Handling (IQR Clipped)")
        axs[1].tick_params(axis='x', rotation=45)
        
        return fig
    fig_box = plot_outliers_boxplot(df_pure_raw, df_raw)
    st.pyplot(fig_box)
    st.info("""
    Boxplot helps detect outliers in numerical features.
    Extreme values (outliers) were actively detected and clipped using the IQR (Interquartile Range) algorithm. This preserves dataset variance while entirely preventing massive deviations from ruining Machine Learning constraints mapping risk.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 8 & 9: CATEGORICAL ANALYSIS (Feature Distribution)
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📊 Categorical Feature Analysis")
    c_cat1, c_cat2 = st.columns(2)
    with c_cat1:
        fig_cat1, ax_cat1 = plt.subplots(figsize=(6,5))
        sns.countplot(x=df_pure_raw["Gender"], palette="pastel", ax=ax_cat1, hue=df_pure_raw["Gender"], legend=False)
        ax_cat1.set_title("Gender Distribution")
        st.pyplot(fig_cat1)
    with c_cat2:
        fig_cat2, ax_cat2 = plt.subplots(figsize=(6,5))
        sns.countplot(x=df_pure_raw["Property_Area"], palette="pastel", ax=ax_cat2, hue=df_pure_raw["Property_Area"], legend=False)
        ax_cat2.set_title("Property Area Distribution")
        st.pyplot(fig_cat2)
    st.markdown("</div>", unsafe_allow_html=True)

    # SCATTER PLOT ANALYSIS (ADDED PER REQUEST)
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📍 Income vs Loan Amount Validation")
    fig_scatter, ax_scatter = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x="ApplicantIncome", y="LoanAmount", hue="Education", data=df_pure_raw, palette="Set1", ax=ax_scatter, s=70, alpha=0.7)
    ax_scatter.set_title("Scatter Representation: Applicant Income vs Requested Loan Amount")
    st.pyplot(fig_scatter)
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 10: PAIRPLOT
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("🔗 Feature Relationship (Pairplot)")
    important_vars = ['Total_Income', 'LoanAmount', 'Credit_History', 'kmeans_cluster']
    fig_pair = sns.pairplot(df_encoded[important_vars], hue='kmeans_cluster', palette='viridis')
    fig_pair.fig.suptitle("Pairwise Correlation Density (Loan Applicant Analysis)", y=1.02)
    st.pyplot(fig_pair.fig)
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 11: INSIGHTS SECTION
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("🧠 Key Insights from EDA")
    st.info("""
    - Applicants with higher income tend to have lower risk
    - Credit history strongly impacts loan approval
    - Some features contain missing values which were handled
    - Outliers exist in income and loan amount
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    # STEP 12: POST-EDA CLEANED DATASET RESULTS
    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("🧹 Cleaned Dataset Attributes (Post-EDA)")
    st.write("After exploratory evaluation, all missing states were securely imputed and engineered features actively merged constructing the definitive clean numerical matrix.")
    
    c_clean1, c_clean2 = st.columns([1, 2])
    with c_clean1:
        st.write("**Remaining Missing Values:**")
        st.dataframe(df_raw.isnull().sum())
    with c_clean2:
        st.write("**Processed Pipeline Validation First 5 Rows:**")
        st.dataframe(df_raw.head(5))
        st.write(f"**Final Processed Shape Targeting Engine:** {df_raw.shape}")
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "Clustering":
    st.header("🤖 Financial Clustering Diagnostics & Profiling")
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
        st.subheader("📊 Loan Applicant Risk Cluster Distribution")
        fig_count, ax_count = plt.subplots(figsize=(6, 4))
        base_colors = ["red", "blue", "yellow", "green", "purple", "orange"]
        safe_palette = base_colors[:optimal_k]
        sns.countplot(x=df_encoded["kmeans_cluster"], palette=safe_palette, hue=df_encoded["kmeans_cluster"], legend=False, ax=ax_count)
        ax_count.set_title("Distribution Volume of Assessed Applicant Clusters")
        st.pyplot(fig_count)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
        st.subheader("📈 2D Projection of Loan Applicant Segments (PCA)")
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig_pca, ax_pca = plt.subplots(figsize=(6, 4))
        sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df_encoded['kmeans_cluster'].astype(str), palette='viridis', s=100, ax=ax_pca)
        ax_pca.set_title("PCA Decomposition Mapping of Financial Risks")
        plt.xlabel("PC1 (Primary Financial Variance)")
        plt.ylabel("PC2 (Secondary Financial Variance)")
        plt.legend(title="Risk Cluster")
        st.pyplot(fig_pca)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("🌳 Hierarchical Linkage of Applicant Profiles")
    fig_dendro, ax_dendro = plt.subplots(figsize=(10, 6))
    linked = linkage(X_scaled, method='ward')
    dendrogram(linked, truncate_mode='lastp', p=30, ax=ax_dendro)
    ax_dendro.set_title("Hierarchical Scaling Linkage (Ward Method on Loan Data)")
    st.pyplot(fig_dendro)
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "📈 Model Evaluation":
    st.header("📈 Clustering Model Evaluation for Loan Dataset")
    
    st.info('''
    **Loan Metric Mapping Equivalencies:**
    - **Silhouette Score** → Measures applicant cluster separation *(Higher is better)*
    - **Davies-Bouldin** → Measures profile similarity *(Lower is better)*
    - **Calinski-Harabasz** → Measures borrower density grouping *(Higher is better)*
    ''')

    @st.cache_data
    def calculate_eval_metrics():
        k_s = silhouette_score(X_scaled, df_encoded['kmeans_cluster'])
        k_d = davies_bouldin_score(X_scaled, df_encoded['kmeans_cluster'])
        k_c = calinski_harabasz_score(X_scaled, df_encoded['kmeans_cluster'])

        h_s = silhouette_score(X_scaled, df_encoded['hierarchical_cluster'])
        h_d = davies_bouldin_score(X_scaled, df_encoded['hierarchical_cluster'])
        h_c = calinski_harabasz_score(X_scaled, df_encoded['hierarchical_cluster'])
        return k_s, k_d, k_c, h_s, h_d, h_c

    k_sil, k_db, k_ch, h_sil, h_db, h_ch = calculate_eval_metrics()

    st.subheader("1. KMeans Applicant Risk Diagnostics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Score (Higher is better)", round(k_sil, 3))
    m2.metric("Davies-Bouldin (Lower is better)", round(k_db, 3))
    m3.metric("Calinski-Harabasz (Higher is better)", int(k_ch))
    
    st.subheader("2. Hierarchical Applicant Linkage Diagnostics")
    m4, m5, m6 = st.columns(3)
    m4.metric("Silhouette Score (Higher is better)", round(h_sil, 3))
    m5.metric("Davies-Bouldin (Lower is better)", round(h_db, 3))
    m6.metric("Calinski-Harabasz (Higher is better)", int(h_ch))

    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("📈 Optimal Customer Base Detection Mechanics (Dual-Axis)")
    fig_opt, ax1 = plt.subplots(figsize=(8,6))

    ax1.plot(k_range, wcss, marker="o", color="blue")
    ax1.set_xlabel("Volume of Assigned Risk Profiles (K)")
    ax1.set_ylabel("WCSS Array Scaling")
    ax1.axvline(x=optimal_k, color='cyan', linestyle='-', label=f'Optimal K={optimal_k}')

    ax2 = ax1.twinx()
    ax2.plot(k_range, silhouette_scores, marker="x", color="red", linestyle="--")
    ax2.set_ylabel("Profile Separation Variance (Silhouette)")
    
    ax1.set_title("Dual Axis Evaluation Mapping K-Selection constraints vs. Silhouette Validation")

    st.pyplot(fig_opt)
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("📊 Financial Matrix Profile Superiority Matchup")
    eval_df = pd.DataFrame({
        "Model": ["KMeans", "Hierarchical"],
        "Silhouette": [k_sil, h_sil],
        "Davies-Bouldin": [k_db, h_db],
        "Calinski-Harabasz": [k_ch, h_ch]
    })
    st.dataframe(eval_df)

    st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
    st.subheader("Visual Evaluation of Financial Risk Grouping Efficiencies")
    
    # Separate Bar Chart visualizations for each array vs Model
    f_bar, axs = plt.subplots(1, 3, figsize=(15, 5))
    sns.barplot(x="Model", y="Silhouette", data=eval_df, ax=axs[0], palette="Blues")
    axs[0].set_title("Silhouette Performance vs Base")
    
    sns.barplot(x="Model", y="Davies-Bouldin", data=eval_df, ax=axs[1], palette="Reds")
    axs[1].set_title("Davies-Bouldin Matchup vs Base")
    
    sns.barplot(x="Model", y="Calinski-Harabasz", data=eval_df, ax=axs[2], palette="Greens")
    axs[2].set_title("Calinski-Harabasz Index Evaluation")

    plt.tight_layout()
    st.pyplot(f_bar)
    st.markdown("</div>", unsafe_allow_html=True)

    k_points = sum([k_sil > h_sil, k_db < h_db, k_ch > h_ch])
    h_points = sum([h_sil > k_sil, h_db < k_db, h_ch > k_ch])
    
    best_algorithm = "KMeans" if k_points > h_points else ("Hierarchical Clustering" if h_points > k_points else "Tie")
    
    st.success(f"🏆 {best_algorithm} is the best architectural model bounding Loan Applicants based on evaluation metrics.")

elif page == "🎯 Predicted Output":
    st.header("⚠️ Loan Applicant Risk Segmentation Outputs")
    st.markdown("Contains all core dimensional Loan Features seamlessly appended dynamically traversing the final predictive cluster classifications mapping applicant risk architectures.")
    
    st.success(f"Successfully generated predictive Loan Profile boundaries evaluating exactly {len(df_raw)} unique banking applicants.")
    
    # Translate Machine Clusters specifically into Business Logics for BOTH Algorithms
    risk_mapping = {0: "Low", 1: "Medium", 2: "High"}
    df_raw["kmeans_risk"] = df_raw["kmeans_cluster"].map(risk_mapping).fillna("Unclassified Risk")
    df_raw["hc_risk"] = df_raw["hierarchical_cluster"].map(risk_mapping).fillna("Unclassified Risk")
    
    color_map = {"Low": "green", "Medium": "orange", "High": "red", "Unclassified Risk": "gray"}
    
    def plot_risk_distributions(risk_col, title_prefix):
        st.markdown("<div class='plot-container'>", unsafe_allow_html=True)
        st.subheader(f"📊 {title_prefix} Distribution Analysis")
        
        risk_counts = df_raw[risk_col].value_counts()
        colors = [color_map.get(x, 'gray') for x in risk_counts.index]
        
        c_bar, c_pie, c_count = st.columns(3)
        
        with c_bar:
            # Standard Configuration Bar Chart
            fig_bar, ax_bar = plt.subplots(figsize=(6, 5))
            ax_bar.bar(risk_counts.index, risk_counts.values, color=colors)
            ax_bar.set_title(f"{title_prefix} Applicant Risk Overview")
            ax_bar.set_xlabel("Risk Level")
            ax_bar.set_ylabel("Number of Applicants")
            st.pyplot(fig_bar)
            
        with c_pie:
            # Pie Component Rendering percentage spread 
            fig_pie, ax_pie = plt.subplots(figsize=(6, 5))
            ax_pie.pie(risk_counts.values, labels=risk_counts.index, autopct="%1.1f%%", colors=colors, startangle=140)
            ax_pie.set_title("Risk Percentage Array")
            st.pyplot(fig_pie)
            
        with c_count:
            # Seaborn Count Component matching constraints explicitly 
            fig_sns, ax_sns = plt.subplots(figsize=(6, 5))
            order_list = risk_counts.index.tolist()
            pal = [color_map.get(x, 'gray') for x in order_list]
            sns.countplot(x=df_raw[risk_col], order=order_list, palette=pal, hue=df_raw[risk_col], legend=False, ax=ax_sns)
            ax_sns.set_title(f"Risk Countplot Matrix")
            ax_sns.set_xlabel("Risk Level")
            ax_sns.set_ylabel("Count")
            st.pyplot(fig_sns)
            
        st.info('''
        **Risk Level Insights:**
        - High Risk → Applicants with higher financial risk  
        - Medium Risk → Moderate risk customers  
        - Low Risk → Safe customers with good financial profile
        ''')
        st.markdown("</div>", unsafe_allow_html=True)

    # Automatically generate full visual block rendering separately for Models
    plot_risk_distributions("kmeans_risk", "KMeans Algorithm")
    plot_risk_distributions("hc_risk", "Hierarchical Algorithm")
    
    front_cols = ['kmeans_risk', 'hc_risk', 'kmeans_cluster', 'hierarchical_cluster']
    other_cols = [c for c in df_raw.columns if c not in front_cols]
    ordered_df = df_raw[front_cols + other_cols]
        
    st.dataframe(ordered_df, height=500)
    
    csv = df_raw.to_csv(index=False).encode('utf-8')
    st.download_button("📤 Download Processed Loan Customer Segmentation Database (CSV)", data=csv, file_name="predicted_loan_clusters.csv", mime="text/csv")
