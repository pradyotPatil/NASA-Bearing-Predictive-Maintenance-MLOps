from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib


app = FastAPI(
    title="Bearing Predictive Maintenance API",
    description="Real-time Health Index and RUL Estimation Service",
    version="1.0"
)


try:
    model = joblib.load('bearing_xgboost_model.pkl')
    feature_cols = joblib.load('model_features.pkl')
    print(" Model and Feature metadata loaded successfully.")
except Exception as e:
    print(f" Error loading model: {e}")


class SensorData(BaseModel):
    rms_roll_mean: float
    rms_roll_std: float
    kurtosis_roll_mean: float
    kurtosis_roll_std: float
    peak_roll_mean: float
    peak_roll_std: float
    std_roll_mean: float
    std_roll_std: float


@app.get("/")
def home():
    return {"message": "Bearing Health Monitoring API is Live!"}


@app.post("/predict")
def predict_health(data: SensorData):
    try:
        
        input_data = pd.DataFrame([data.dict()])
        
        
        input_data = input_data[feature_cols]
        
        
        predicted_hi = float(model.predict(input_data)[0])
        predicted_hi = max(0.0, min(1.0, predicted_hi)) 
        
       
        predicted_rul = float(predicted_hi * 35.0)
        
        
        if predicted_hi > 0.8:
            status = "HEALTHY"
            action = "Normal Operations"
        elif predicted_hi > 0.5:
            status = "WARNING"
            action = "Schedule Maintenance Soon"
        else:
            status = "CRITICAL"
            action = "SHUTDOWN IMMEDIATELY - Bearing Replacement Required"
            
        return {
            "health_index": round(predicted_hi, 3),
            "rul_hours": round(predicted_rul, 1),
            "status": status,
            "recommended_action": action
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))