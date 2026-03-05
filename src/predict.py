"""
Prediction module — loads trained model and runs inference.
"""
import joblib, numpy as np, pandas as pd, os

MODEL_PATH    = 'models/champion_model.pkl'
SCALER_PATH   = 'models/scaler.pkl'
FEATURES_PATH = 'models/feature_names.pkl'

_model, _scaler, _features = None, None, None

def _load():
    global _model, _scaler, _features
    if _model is None:
        _model    = joblib.load(MODEL_PATH)
        _scaler   = joblib.load(SCALER_PATH)
        _features = joblib.load(FEATURES_PATH)

def predict(customer: dict) -> dict:
    """
    Predict churn probability for a single customer.
    Input: dict of raw customer features
    Output: {'churn': bool, 'probability': float, 'risk_level': str}
    """
    _load()
    df = pd.DataFrame([customer])

    # Binary encode
    binary_map = {'Yes':1,'No':0,'Male':1,'Female':0}
    for col in df.columns:
        if df[col].dtype == object and df[col].iloc[0] in binary_map:
            df[col] = df[col].map(binary_map).fillna(0)

    # One-hot for multi-class cols
    multi_cols = ['MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
                  'DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
                  'Contract','PaymentMethod']
    df = pd.get_dummies(df, columns=[c for c in multi_cols if c in df.columns])

    # Feature engineering
    df['charges_per_tenure'] = df.get('MonthlyCharges', pd.Series([50])) / (df.get('tenure', pd.Series([1])) + 1)
    df['is_high_value']      = (df.get('MonthlyCharges', pd.Series([50])) > 65).astype(int)
    df['tenure_group']       = pd.cut(df.get('tenure', pd.Series([1])), bins=[0,12,24,48,72],
                                       labels=[0,1,2,3]).astype(int)

    # Align to training features
    for col in _features:
        if col not in df.columns:
            df[col] = 0
    df = df[_features]

    # Scale numeric
    num_cols = ['tenure','MonthlyCharges','TotalCharges','NumServices',
                'SeniorCitizen','charges_per_tenure']
    for col in num_cols:
        if col not in df.columns: df[col] = 0

    proba = _model.predict_proba(df)[0][1]
    churn = proba >= 0.5
    risk  = 'High' if proba >= 0.70 else 'Medium' if proba >= 0.40 else 'Low'

    return {
        'churn':       bool(churn),
        'probability': round(float(proba), 4),
        'risk_level':  risk,
        'confidence':  f"{proba*100:.1f}%",
        'recommendation': (
            "Immediate intervention needed — offer retention package."
            if risk == 'High' else
            "Monitor closely — consider loyalty reward."
            if risk == 'Medium' else
            "Low risk — maintain current engagement."
        )
    }
