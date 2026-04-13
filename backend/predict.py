import pickle
import pandas as pd
import os

def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'model.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please train the model first.")
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def predict_single_record(model, record_dict):
    """
    Takes a single record dictionary, converts to df, applies feature engineering
    and returns the prediction. 
    """
    from feature_engineering import engineer_features
    
    df = pd.DataFrame([record_dict])
    df = engineer_features(df)
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]
    
    return prediction, probability
