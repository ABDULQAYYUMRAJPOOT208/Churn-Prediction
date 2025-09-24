import pandas as pd
import numpy as np
from .models import CustomerData, PredictionResponse

def create_features_from_input(customer_data: CustomerData) -> pd.DataFrame:
    """Convert customer data into features for model prediction"""
    
    data = customer_data.dict()
    
    data['AvgMonthlySpend'] = (data['TotalCharges'] / data['tenure'] 
                              if data['tenure'] > 0 else data['MonthlyCharges'])
    
    avg_monthly = 64.76 
    avg_tenure = 32.37  
    data['HighValueCustomer'] = 1 if (data['MonthlyCharges'] > avg_monthly and 
                                     data['tenure'] > avg_tenure) else 0
    
    service_columns = ['PhoneService', 'MultipleLines', 'OnlineSecurity',
                      'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                      'StreamingTV', 'StreamingMovies']
    
    data['NumberOfServices'] = sum(1 for service in service_columns 
                                  if data.get(service) in ['Yes', 'DSL', 'Fiber optic'])
    
    tenure = data['tenure']
    if tenure <= 12:
        data['TenureGroup'] = 'New'
    elif tenure <= 24:
        data['TenureGroup'] = 'Regular'
    elif tenure <= 48:
        data['TenureGroup'] = 'Established'
    else:
        data['TenureGroup'] = 'Veteran'
    
    df = pd.DataFrame([data])
    
    return df

def predict_churn(customer_data: CustomerData, model_artifacts: dict) -> PredictionResponse:
    """Main prediction function"""
    
    features_df = create_features_from_input(customer_data)
    
    categorical_columns = features_df.select_dtypes(include=['object']).columns.tolist()
    features_encoded = pd.get_dummies(features_df, columns=categorical_columns, 
                                     drop_first=True, prefix_sep='_')
    
  
    expected_columns = model_artifacts['feature_names']
    for col in expected_columns:
        if col not in features_encoded.columns:
            features_encoded[col] = 0
    
    features_encoded = features_encoded[expected_columns]
    
    scaled_features = model_artifacts['scaler'].transform(features_encoded)
    
    model = model_artifacts['model']
    churn_probability = model.predict_proba(scaled_features)[0, 1]
    
    will_churn = churn_probability > 0.5
    
    if churn_probability < 0.3:
        risk_level = "Low"
        confidence = "High" if churn_probability < 0.1 else "Medium"
    elif churn_probability < 0.7:
        risk_level = "Medium"
        confidence = "Medium"
    else:
        risk_level = "High"
        confidence = "High" if churn_probability > 0.9 else "Medium"
    
    return PredictionResponse(
        churn_probability=round(churn_probability, 4),
        will_churn=will_churn,
        risk_level=risk_level,
        confidence=confidence
    )