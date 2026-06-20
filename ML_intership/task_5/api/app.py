"""
End-to-End ML Pipeline — FastAPI REST API
Serves predictions from the trained NumPy Random Forest model.
"""
import os
import sys
import pickle
from pathlib import Path
from typing import Optional

# Add task_3/src to path so the model classes can be unpickled
task3_src = Path(__file__).resolve().parents[2] / "task_3" / "src"
sys.path.insert(0, str(task3_src))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import numpy as np

# ─── App Setup ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Titanic Survival Predictor API",
    description="End-to-End ML Pipeline — predicts Titanic passenger survival using a trained Random Forest model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load Model ──────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model_params.pkl"

_model_payload: dict = {}

def load_model():
    global _model_payload
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run train_model.py first.")
    with open(MODEL_PATH, "rb") as f:
        _model_payload = pickle.load(f)

try:
    load_model()
    print(f"✅  Model loaded — Test Accuracy: {_model_payload.get('test_accuracy', 'N/A'):.4f}")
except Exception as e:
    print(f"⚠️  Warning: Could not load model — {e}")

# ─── Schemas ─────────────────────────────────────────────────────────────────
class PassengerInput(BaseModel):
    Pclass: int = Field(..., ge=1, le=3, description="Passenger class (1 = First, 2 = Second, 3 = Third)")
    Age: float = Field(..., ge=0, le=100, description="Age in years (can be decimal)")
    SibSp: int = Field(..., ge=0, le=8, description="Number of siblings/spouses aboard")
    Parch: int = Field(..., ge=0, le=6, description="Number of parents/children aboard")
    Fare: float = Field(..., ge=0, description="Passenger fare paid")
    Sex: str = Field(..., description="'male' or 'female'")
    Embarked: str = Field(..., description="Port: 'C' = Cherbourg, 'Q' = Queenstown, 'S' = Southampton")
    Title: str = Field(..., description="Title: 'Mr', 'Miss', 'Mrs', 'Master', or 'Rare'")
    HasCabin: int = Field(0, ge=0, le=1, description="1 if cabin number was recorded, else 0")

    class Config:
        json_schema_extra = {
            "example": {
                "Pclass": 1,
                "Age": 28.0,
                "SibSp": 0,
                "Parch": 0,
                "Fare": 72.5,
                "Sex": "female",
                "Embarked": "C",
                "Title": "Miss",
                "HasCabin": 1
            }
        }


class PredictionResponse(BaseModel):
    survived: bool
    survival_probability: float
    confidence: str
    model_version: str = "1.0.0"


# ─── Feature Engineering ─────────────────────────────────────────────────────
def engineer_features(p: PassengerInput) -> np.ndarray:
    """
    Transform raw PassengerInput into the feature vector expected by the model.
    Feature order must match task_1 preprocessing output exactly.
    Columns: Pclass, Age, SibSp, Parch, Fare, FamilySize, IsAlone, HasCabin,
             Sex_male, Embarked_Q, Embarked_S,
             Title_Miss, Title_Mr, Title_Mrs, Title_Rare
    """
    family_size = p.SibSp + p.Parch + 1
    is_alone = 1 if family_size == 1 else 0
    sex_male = 1 if p.Sex.lower() == "male" else 0
    embarked_q = 1 if p.Embarked.upper() == "Q" else 0
    embarked_s = 1 if p.Embarked.upper() == "S" else 0
    title_miss = 1 if p.Title.capitalize() == "Miss" else 0
    title_mr   = 1 if p.Title.capitalize() == "Mr" else 0
    title_mrs  = 1 if p.Title.capitalize() == "Mrs" else 0
    title_rare = 1 if p.Title.capitalize() == "Rare" else 0

    # Scale Age and Fare using approximate training set stats (from EDA)
    # (These are rough normalization constants matching task_1 preprocessing)
    age_mean, age_std = 29.64, 12.93
    fare_mean, fare_std = 32.20, 49.69

    age_scaled  = (p.Age - age_mean) / age_std
    fare_scaled = (p.Fare - fare_mean) / fare_std
    fs_mean, fs_std = 1.88, 1.58
    fs_scaled = (family_size - fs_mean) / fs_std

    return np.array([[
        p.Pclass, age_scaled, p.SibSp, p.Parch, fare_scaled,
        fs_scaled, is_alone, p.HasCabin,
        sex_male, embarked_q, embarked_s,
        title_miss, title_mr, title_mrs, title_rare
    ]])


# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check", tags=["System"])
def health():
    model_loaded = bool(_model_payload)
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
    }


@app.get("/model-info", summary="Model metadata", tags=["System"])
def model_info():
    if not _model_payload:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {
        "algorithm": "Random Forest (NumPy from-scratch)",
        "best_params": _model_payload.get("best_params"),
        "test_accuracy": round(_model_payload.get("test_accuracy", 0), 4),
        "test_f1_macro": round(_model_payload.get("test_f1_macro", 0), 4),
        "features": _model_payload.get("feature_names"),
        "dataset": "Titanic (task_1 preprocessed, 891 rows)",
        "train_survival_rate": round(_model_payload.get("survival_rate_train", 0), 4),
    }


@app.post("/predict", response_model=PredictionResponse, summary="Predict survival", tags=["Prediction"])
def predict(passenger: PassengerInput):
    if not _model_payload:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run train_model.py first.")

    model = _model_payload["model"]
    X = engineer_features(passenger)

    proba = model.predict_proba(X)[0]   # [prob_not_survived, prob_survived]
    survival_prob = float(proba[1])
    survived = survival_prob >= 0.5

    if survival_prob >= 0.75:
        confidence = "High"
    elif survival_prob >= 0.55 or survival_prob <= 0.45:
        confidence = "Medium"
    else:
        confidence = "Low"

    return PredictionResponse(
        survived=survived,
        survival_probability=round(survival_prob, 4),
        confidence=confidence,
    )


# ─── Serve Web Frontend ──────────────────────────────────────────────────────
web_dir = Path(__file__).resolve().parent.parent / "web"
if web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(str(web_dir / "index.html"))
