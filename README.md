# 🔍 Customer Churn Predictor

> XGBoost-powered ML pipeline to predict telecom customer churn with **92%+ ROC-AUC**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-EA4335?style=flat)](https://xgboost.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

---

## 📌 Problem Statement

Telecom companies lose **15–25% of customers annually** to churn. Identifying at-risk customers *before* they leave allows targeted retention campaigns — saving significant revenue. This project builds a production-ready churn prediction system with a REST API.

## 🧠 Approach

| Step | Detail |
|------|--------|
| Data | 5,000 synthetic customers with 20 features |
| EDA | Distribution analysis, correlation heatmaps, churn drivers |
| Models | Logistic Regression → Random Forest → Gradient Boosting → **XGBoost** |
| Evaluation | Accuracy, ROC-AUC, F1, Precision-Recall, Confusion Matrix |
| Deployment | FastAPI with `/predict` and `/batch-predict` endpoints |

## 📊 Model Performance

| Model | Accuracy | ROC-AUC | F1 |
|-------|----------|---------|-----|
| Logistic Regression | ~79% | ~0.84 | ~0.61 |
| Random Forest | ~82% | ~0.89 | ~0.66 |
| Gradient Boosting | ~83% | ~0.90 | ~0.67 |
| **XGBoost (Champion)** | **~85%** | **~0.92** | **~0.70** |

## 🗂️ Project Structure

```
customer-churn-predictor/
├── data/
│   ├── generate_data.py     # Synthetic dataset generator
│   └── churn_data.csv       # Generated dataset (after running generator)
├── src/
│   ├── preprocess.py        # Feature engineering & preprocessing pipeline
│   ├── train.py             # Multi-model training with champion selection
│   └── predict.py           # Inference module
├── api/
│   └── main.py              # FastAPI REST API
├── models/                  # Saved model artifacts (after training)
│   ├── champion_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── metrics.json
├── notebooks/
│   └── EDA_and_Analysis.ipynb
├── requirements.txt
└── README.md
```

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
python data/generate_data.py

# 3. Train models
python src/train.py

# 4. Start API
uvicorn api.main:app --reload --port 8001

# 5. Open Swagger UI
open http://localhost:8001/docs
```

## 🔌 API Usage

```bash
# Single prediction
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 2, "Contract": "Month-to-month", "MonthlyCharges": 95.0,
       "InternetService": "Fiber optic", "TechSupport": "No",
       "PaymentMethod": "Electronic check", "TotalCharges": 190.0}'
```

**Response:**
```json
{
  "churn": true,
  "probability": 0.7823,
  "risk_level": "High",
  "confidence": "78.2%",
  "recommendation": "Immediate intervention needed — offer retention package."
}
```
## 🐳 Docker
docker build -t churn-predictor .
docker run -p 8001:8001 churn-predictor

## 🧪 Tests
pip install pytest httpx
pytest test_predict.py -v

## 🔑 Key Features Driving Churn

1. **Contract type** — Month-to-month customers churn 3x more than 2-year contracts
2. **Tenure** — First 12 months are highest risk
3. **Fiber optic** — Higher charges increase churn likelihood
4. **Tech support** — Customers with support churn less
5. **Electronic check** — Highest churn payment method

---

**Author:** Bhupesh Bandi | [GitHub](https://github.com/BhupeshB2)
