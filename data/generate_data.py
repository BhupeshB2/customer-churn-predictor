"""
Synthetic Telco Customer Churn Dataset Generator
Generates realistic customer churn data for model training.
Run: python data/generate_data.py
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

tenure         = np.random.randint(1, 73, N)
contract       = np.random.choice(['Month-to-month','One year','Two year'], N, p=[0.55, 0.25, 0.20])
internet       = np.random.choice(['DSL','Fiber optic','No'], N, p=[0.34, 0.44, 0.22])
monthly        = np.where(internet == 'Fiber optic',
                    np.random.normal(85, 18, N),
                    np.where(internet == 'DSL', np.random.normal(55, 14, N),
                    np.random.normal(28, 10, N))).clip(18, 120)
total_charges  = (tenure * monthly + np.random.normal(0, 50, N)).clip(0)
tech_support   = np.random.choice(['Yes','No','No internet service'], N, p=[0.29, 0.49, 0.22])
online_backup  = np.random.choice(['Yes','No','No internet service'], N, p=[0.28, 0.50, 0.22])
senior         = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner        = np.random.choice(['Yes','No'], N, p=[0.48, 0.52])
dependents     = np.random.choice(['Yes','No'], N, p=[0.30, 0.70])
paperless      = np.random.choice(['Yes','No'], N, p=[0.59, 0.41])
payment        = np.random.choice(
    ['Electronic check','Mailed check','Bank transfer','Credit card'], N,
    p=[0.34, 0.23, 0.22, 0.21])
num_services   = np.random.randint(0, 9, N)
phone_service  = np.random.choice(['Yes','No'], N, p=[0.90, 0.10])
multiple_lines = np.where(phone_service == 'Yes',
                    np.random.choice(['Yes','No'], N, p=[0.42, 0.58]), 'No phone service')
streaming_tv   = np.random.choice(['Yes','No','No internet service'], N, p=[0.38, 0.40, 0.22])
streaming_mov  = np.random.choice(['Yes','No','No internet service'], N, p=[0.39, 0.39, 0.22])

# Churn probability (business logic)
churn_prob = (
    0.03 * (contract == 'Month-to-month').astype(float) * 10
  + 0.015 * (internet == 'Fiber optic').astype(float) * 5
  + 0.04 * (tenure < 12).astype(float) * 5
  - 0.03 * (tech_support == 'Yes').astype(float) * 3
  - 0.02 * (online_backup == 'Yes').astype(float) * 2
  + 0.01 * senior
  + 0.005 * (payment == 'Electronic check').astype(float) * 5
  + 0.002 * (monthly - 50) / 10
)
churn_prob = 1 / (1 + np.exp(-churn_prob + 1.5))  # sigmoid
churn = (np.random.uniform(0, 1, N) < churn_prob).astype(int)

df = pd.DataFrame({
    'customerID':     [f'CUST-{i:05d}' for i in range(N)],
    'gender':         np.random.choice(['Male','Female'], N),
    'SeniorCitizen':  senior,
    'Partner':        partner,
    'Dependents':     dependents,
    'tenure':         tenure,
    'PhoneService':   phone_service,
    'MultipleLines':  multiple_lines,
    'InternetService': internet,
    'OnlineSecurity': np.random.choice(['Yes','No','No internet service'], N, p=[0.28,.50,.22]),
    'OnlineBackup':   online_backup,
    'DeviceProtection': np.random.choice(['Yes','No','No internet service'], N, p=[0.29,.49,.22]),
    'TechSupport':    tech_support,
    'StreamingTV':    streaming_tv,
    'StreamingMovies': streaming_mov,
    'Contract':       contract,
    'PaperlessBilling': paperless,
    'PaymentMethod':  payment,
    'MonthlyCharges': monthly.round(2),
    'TotalCharges':   total_charges.round(2),
    'NumServices':    num_services,
    'Churn':          churn,
})

df.to_csv('data/churn_data.csv', index=False)
print(f"Dataset saved: {len(df)} rows | Churn rate: {df['Churn'].mean():.1%}")
