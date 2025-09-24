from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
import numpy as np
import os
from .models import CustomerData, PredictionResponse
from .prediction import predict_churn

app = FastAPI(
    title="Customer Churn Prediction API",
    description="A machine learning API to predict customer churn probability",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def load_model():
    """Load the trained model and preprocessing objects"""
    try:
        model_path = "models/best_churn_model.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        print(f"Loading model from {model_path}...")
        global model_artifacts
        model_artifacts = joblib.load(model_path)
        
        print("Testing model...")
        test_features = np.zeros((1, len(model_artifacts['feature_names'])))
        test_prediction = model_artifacts['model'].predict_proba(test_features)
        print(f"Model test prediction shape: {test_prediction.shape}")
        
        print("✅ Model loaded and tested successfully")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Files in models directory: {os.listdir('models') if os.path.exists('models') else 'Directory not found'}")
        raise
@app.get("/")
async def root():
    return {
        "message": "Customer Churn Prediction API",
        "status": "healthy",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "API is running"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(customer_data: CustomerData):
    """
    Predict customer churn probability based on customer data
    
    - **customer_data**: Customer information including demographics, services, and contract details
    - **returns**: Churn probability and risk assessment
    """
    try:
        prediction_result = predict_churn(customer_data, model_artifacts)
        return prediction_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(customers_data: list[CustomerData]):
    """
    Predict churn probability for multiple customers at once
    """
    try:
        results = []
        for customer_data in customers_data:
            prediction_result = predict_churn(customer_data, model_artifacts)
            results.append(prediction_result)
        return {"predictions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)