import os
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from data_preprocessing import load_data, clean_data
from feature_engineering import engineer_features

def evaluate():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'train_u6lujuX_CVtuZ9i.csv')
    model_path = os.path.join(current_dir, 'model.pkl')

    with open(model_path, 'rb') as f:
        pipeline = pickle.load(f)

    df = load_data(data_path)
    df = clean_data(df)
    df = engineer_features(df)

    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status'].map({'Y': 1, 'N': 0})

    y_pred = pipeline.predict(X)

    print("=== Model Evaluation ===")
    print(f"Accuracy: {accuracy_score(y, y_pred) * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y, y_pred))

if __name__ == '__main__':
    evaluate()
