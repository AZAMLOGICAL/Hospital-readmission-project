"""
app.py — Stage 4.1: FastAPI inference service.
Implement GET /health and POST /predict, then demonstrate it from the operations notebook.

Run:  uvicorn app:app --reload
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.pkl"
COLUMNS_PATH = ARTIFACTS / "input_columns.json"
LOG_PATH = ARTIFACTS / "predictions.log"
THRESHOLD = 0.5

app = FastAPI(title="Hospital Readmission Predictor", version="1.0")

# ---------------------------------------------------
# Lazy-loaded globals
# ---------------------------------------------------
model = None
input_columns = None


def load_artifacts():
    """Load model and input columns only once (lazy loading)."""
    global model, input_columns

    if model is None:
        model = joblib.load(MODEL_PATH)

    if input_columns is None:
        with open(COLUMNS_PATH, "r") as f:
            input_columns = json.load(f)

class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")
    
# ---------------------------------------------------
# Health Endpoint
# ---------------------------------------------------
@app.get("/health")
def health():
    
    # Lazy loading
    load_artifacts()

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }
    
# ---------------------------------------------------
# Prediction Endpoint
# ---------------------------------------------------
@app.post("/predict")
def predict(request: PredictRequest):

    # Validate empty payload
    if not request.features:
        raise HTTPException(
            status_code=422,
            detail="Features dictionary cannot be empty."
        )
    
    # Lazy loading
    load_artifacts()
        
    unknown = set(request.features.keys()) - set(input_columns)

    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown feature(s): {list(unknown)}"
        )


    # Convert to dataframe
    df = pd.DataFrame([request.features])

    # Align with training columns
    df = df.reindex(
        columns=input_columns,
        fill_value=None
    )

    # Prediction
    probability = float(
        model.predict_proba(df)[0][1]
    )

    prediction = int(
        probability >= THRESHOLD
    )

    response = {
        "readmission_probability": round(probability, 4),
        "readmitted_30d": prediction,
        "threshold": THRESHOLD
    }

    # -----------------------------------------
    # Log prediction
    # -----------------------------------------
    with open(LOG_PATH, "a") as f:

        log = {
            "input": request.features,
            "output": response
        }

        f.write(json.dumps(log) + "\n")

    return response


# TODO (Stage 4.1):
# - Lazily load artifacts/best_model.pkl and artifacts/input_columns.json.
# - GET  /health  -> {"status": ..., "model_loaded": bool}.
# - POST /predict -> align the incoming features to the training columns (missing -> NaN; the
#   pipeline imputes), return {"readmission_probability", "readmitted_30d", "threshold"}.
#   Validate the payload (reject an empty features dict with 422) and log every prediction to
#   artifacts/predictions.log (governance). Note: JSON has no NaN, so clients send null / omit fields.
