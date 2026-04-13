import pandas as pd
import numpy as np

def engineer_features(df):
    """Creates new features like TotalIncome and log transforms."""
    df = df.copy()
    
    if 'ApplicantIncome' in df.columns and 'CoapplicantIncome' in df.columns:
        df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
        df['TotalIncome_log'] = np.log1p(df['TotalIncome'])
        
    if 'LoanAmount' in df.columns:
        df['LoanAmount_log'] = np.log1p(df['LoanAmount'].astype(float).fillna(0))
        
    return df
