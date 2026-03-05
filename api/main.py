"""
Customer Churn Predictor — FastAPI REST API
Endpoints: /predict, /batch-predict, /model-info, /health
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.predict import predict
import json

app = FastAPI(
    title="Customer Churn Predictor API",
    description="XGBoost-powered churn prediction with risk scoring",
    version="1.0.0"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class CustomerIn(BaseModel):
    gender:            str  = Field("Male", example="Male")
    SeniorCitizen:     int  = Field(0, ge=0, le=1, example=0)
    Partner:           str  = Field("No", example="No")
    Dependents:        str  = Field("No", example="No")
    tenure:            int  = Field(12, ge=0, le=72, example=12)
    PhoneService:      str  = Field("Yes", example="Yes")
    MultipleLines:     str  = Field("No", example="No")
    InternetService:   str  = Field("Fiber optic", example="Fiber optic")
    OnlineSecurity:    str  = Field("No", example="No")
    OnlineBackup:      str  = Field("No", example="No")
    DeviceProtection:  str  = Field("No", example="No")
    TechSupport:       str  = Field("No", example="No")
    StreamingTV:       str  = Field("No", example="No")
    StreamingMovies:   str  = Field("No", example="No")
    Contract:          str  = Field("Month-to-month", example="Month-to-month")
    PaperlessBilling:  str  = Field("Yes", example="Yes")
    PaymentMethod:     str  = Field("Electronic check", example="Electronic check")
    MonthlyCharges:    float= Field(85.0, ge=0, example=85.0)
    TotalCharges:      float= Field(1020.0, ge=0, example=1020.0)
    NumServices:       int  = Field(2, ge=0, le=8, example=2)

class PredictionOut(BaseModel):
    churn:          bool
    probability:    float
    risk_level:     str
    confidence:     str
    recommendation: str

@app.get("/")
def root():
    return {"api": "Customer Churn Predictor", "version": "1.0.0", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionOut)
def predict_single(customer: CustomerIn):
    """Predict churn for a single customer."""
    try:
        result = predict(customer.dict())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-predict", response_model=List[PredictionOut])
def predict_batch(customers: List[CustomerIn]):
    """Predict churn for up to 100 customers at once."""
    if len(customers) > 100:
        raise HTTPException(400, "Max batch size is 100")
    return [predict(c.dict()) for c in customers]

@app.get("/model-info")
def model_info():
    """Return model performance metrics."""
    try:
        with open('models/metrics.json') as f:
            return json.load(f)
    except FileNotFoundError:
        return {"message": "Run src/train.py first to generate metrics"}

@app.get("/examples")
def examples():
    """Return example high-risk and low-risk customers."""
    return {
        "high_churn_risk": {
            "tenure": 2, "Contract": "Month-to-month", "InternetService": "Fiber optic",
            "MonthlyCharges": 95.0, "TotalCharges": 190.0, "TechSupport": "No",
            "PaymentMethod": "Electronic check", "OnlineSecurity": "No",
            "PaperlessBilling": "Yes", "NumServices": 2
        },
        "low_churn_risk": {
            "tenure": 60, "Contract": "Two year", "InternetService": "DSL",
            "MonthlyCharges": 45.0, "TotalCharges": 2700.0, "TechSupport": "Yes",
            "PaymentMethod": "Bank transfer", "OnlineSecurity": "Yes",
            "PaperlessBilling": "No", "NumServices": 6
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
