import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

def train_xgboost():
    # Load the cleaned dataset
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'processed_data', 'cleaned_loan_data.csv')
    
    print("--- Loading Cleaned Dataset ---")
    df = pd.read_csv(data_path)
    print("First 5 rows:")
    print(df.head())
    print()
    print("Dataset loaded successfully. Shape:", df.shape)
    
    # Separate features and target variable
    print("\n--- Separating Features and Target ---")
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']
    
    # Split the dataset
    print("--- Splitting Dataset ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Initialize XGBoost model
    print("\n--- Initializing XGBoost Model ---")
    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    # Train the model
    print("--- Training the Model ---")
    xgb_model.fit(X_train, y_train)
    print("Model training successful!")
    
    # Make predictions
    print("\n--- Making Predictions ---")
    y_pred = xgb_model.predict(X_test)
    
    # Evaluate the model
    print("\n--- Model Evaluation ---")
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {acc * 100:.2f}%\n")
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature Importance Plot
    print("\n--- Plotting Feature Importance ---")
    importances = xgb_model.feature_importances_
    features = X.columns
    
    plt.figure(figsize=(10, 6))
    plt.barh(features, importances, color='skyblue')
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.title("XGBoost Feature Importance")
    plt.gca().invert_yaxis()
    
    plot_path = os.path.join(base_dir, 'processed_data', 'feature_importance.png')
    plt.savefig(plot_path)
    print(f"Feature importance plot saved to: {plot_path}")
    
    # Save the model
    model_path = os.path.join(base_dir, 'backend', 'xgboost_model.pkl')
    import pickle
    with open(model_path, 'wb') as f:
        pickle.dump(xgb_model, f)
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    train_xgboost()
