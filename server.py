
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import math

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "aqi_rf_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

FEATURE_COLUMNS = [
    "pm",
    "MQ135",
    "co",
    "temperature",
    "humidity"
]


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Ecopredict AQI API",
    description="Live Air Quality Monitoring and Random Forest Prediction",
    version="2.0"
)


# ==========================================
# LOAD MODEL AND SCALER
# ==========================================

model = None
scaler = None

model_error = None
scaler_error = None

print("Current directory:", BASE_DIR)
print("Available files:", list(BASE_DIR.iterdir()))

try:
    print("Loading Random Forest model...")

    model = joblib.load(MODEL_PATH)

    print("Random Forest model loaded successfully!")

except Exception as e:
    model_error = str(e)
    print("MODEL ERROR:", model_error)


try:
    print("Loading scaler...")

    scaler = joblib.load(SCALER_PATH)

    print("Scaler loaded successfully!")

except Exception as e:
    scaler_error = str(e)
    print("SCALER ERROR:", scaler_error)


# ==========================================
# SENSOR INPUT VALIDATION
# ==========================================

class SensorData(BaseModel):

    temperature: float = Field(allow_inf_nan=False)

    humidity: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False
    )

    dust: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    mq135: float = Field(allow_inf_nan=False)

    mq2: float = Field(allow_inf_nan=False)


# ==========================================
# LATEST DATA STORAGE
# ==========================================

latest_data = {}

data_lock = Lock()


# ==========================================
# AQI CATEGORY
# ==========================================

def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Satisfactory"

    elif aqi <= 200:
        return "Moderate"

    elif aqi <= 300:
        return "Poor"

    elif aqi <= 400:
        return "Very Poor"

    else:
        return "Severe"


# ==========================================
# HOME ROUTE
# ==========================================

@app.get("/")
def home():

    return {
        "status": "success",
        "message": "Ecopredict AQI API is running",
        "health": "/health",
        "latest": "/latest",
        "prediction": "/predict",
        "docs": "/docs"
    }


# ==========================================
# HEALTH CHECK ROUTE
# ==========================================

@app.get("/health")
def health():

    ready = model is not None and scaler is not None

    return {
        "status": "healthy" if ready else "degraded",

        "model_loaded": model is not None,

        "scaler_loaded": scaler is not None,

        "model_error": model_error,

        "scaler_error": scaler_error
    }


# ==========================================
# LATEST SENSOR DATA ROUTE
# ==========================================

@app.get("/latest")
def get_latest():

    with data_lock:

        if not latest_data:

            return {
                "status": "waiting",
                "message": "No sensor prediction received yet"
            }

        return latest_data.copy()


# ==========================================
# AQI PREDICTION ROUTE
# ==========================================

@app.post("/predict")
def predict(data: SensorData):

    if model is None or scaler is None:

        raise HTTPException(
            status_code=503,
            detail={
                "message": "Model or scaler failed to load",
                "model_error": model_error,
                "scaler_error": scaler_error
            }
        )

    try:

        # Prepare sensor features in training order

        features = pd.DataFrame(
            [[
                data.dust,
                data.mq135,
                data.mq2,
                data.temperature,
                data.humidity
            ]],
            columns=FEATURE_COLUMNS
        )

        # Scale sensor readings

        scaled_features = scaler.transform(features)

        # Random Forest prediction

        predicted_aqi = float(
            model.predict(scaled_features)[0]
        )

        if not math.isfinite(predicted_aqi):

            raise ValueError(
                "Model returned an invalid AQI prediction"
            )

        current_aqi = max(0.0, predicted_aqi)

        # Illustrative estimate, not a trained forecast

        future_aqi = current_aqi * 1.05

        # AQI category

        category = get_aqi_category(current_aqi)

        # Prepare response

        reading = {

            "status": "success",

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "temperature": data.temperature,

            "humidity": data.humidity,

            "dust": data.dust,

            "mq135": data.mq135,

            "mq2": data.mq2,

            "current_aqi": round(current_aqi, 2),

            "future_aqi": round(future_aqi, 2),

            "category": category,

            "forecast_type": "illustrative_plus_5_percent"
        }

        # Store latest prediction

        with data_lock:

            latest_data.clear()

            latest_data.update(reading)

        return reading

    except Exception as e:

        print("PREDICTION ERROR:", str(e))

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
