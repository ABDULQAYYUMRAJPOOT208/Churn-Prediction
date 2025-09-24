from pydantic import BaseModel, Field
from typing import Optional

class CustomerData(BaseModel):
    """Customer data model for churn prediction"""
    
    gender: str = Field(..., example="Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    
    tenure: int = Field(..., ge=0, example=12)
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="DSL")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    
    MonthlyCharges: float = Field(..., ge=0, example=65.5)
    TotalCharges: float = Field(..., ge=0, example=780.0)
    
    class Config:
        schema_extra = {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "MonthlyCharges": 65.5,
                "TotalCharges": 780.0
            }
        }

class PredictionResponse(BaseModel):
    """Response model for churn prediction"""
    churn_probability: float = Field(..., ge=0, le=1, example=0.85)
    will_churn: bool = Field(..., example=True)
    risk_level: str = Field(..., example="High")
    confidence: str = Field(..., example="High")
    
    class Config:
        schema_extra = {
            "example": {
                "churn_probability": 0.85,
                "will_churn": True,
                "risk_level": "High",
                "confidence": "High"
            }
        }