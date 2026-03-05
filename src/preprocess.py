"""
Preprocessing pipeline for Customer Churn Predictor.
Handles encoding, scaling, and feature engineering.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib, os

BINARY_COLS = ['gender','Partner','Dependents','PhoneService','PaperlessBilling','Churn']
MULTI_COLS  = ['MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
               'DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
               'Contract','PaymentMethod']
NUM_COLS    = ['tenure','MonthlyCharges','TotalCharges','NumServices','SeniorCitizen']
DROP_COLS   = ['customerID']

def load_and_preprocess(csv_path: str = 'data/churn_data.csv'):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=DROP_COLS, errors='ignore')

    # Binary encoding
    le = LabelEncoder()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # One-hot encode multi-class
    df = pd.get_dummies(df, columns=MULTI_COLS, drop_first=True)

    # Feature engineering
    df['charges_per_tenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)
    df['is_high_value']      = (df['MonthlyCharges'] > df['MonthlyCharges'].median()).astype(int)
    df['tenure_group']       = pd.cut(df['tenure'], bins=[0,12,24,48,72],
                                       labels=[0,1,2,3]).astype(int)

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    num_features = [c for c in NUM_COLS + ['charges_per_tenure'] if c in X.columns]
    X_train[num_features] = scaler.fit_transform(X_train[num_features])
    X_test[num_features]  = scaler.transform(X_test[num_features])

    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(list(X.columns), 'models/feature_names.pkl')

    print(f"Train: {X_train.shape} | Test: {X_test.shape} | Features: {X_train.shape[1]}")
    return X_train, X_test, y_train, y_test, scaler, list(X.columns)
