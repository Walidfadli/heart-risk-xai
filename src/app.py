"""API FastAPI : probabilité de risque + top-3 facteurs SHAP."""

import shap
import mlflow.xgboost
import numpy as np
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

from src.config import ARTIFACTS, FEATURES


# Chargement dynamique du modèle MLflow
MODEL_URI = (ARTIFACTS / "model_uri.txt").read_text(
    encoding="utf-8"
).strip()

model = mlflow.xgboost.load_model(MODEL_URI)
explainer = shap.TreeExplainer(model)


class Patient(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


app = FastAPI(title="Risque cardiaque - XAI")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_uri": MODEL_URI
    }


@app.post("/predict")
def predict(p: Patient):

    X = pd.DataFrame([p.model_dump()])[FEATURES]

    prob = float(
        model.predict_proba(X)[0, 1]
    )

    sv = np.asarray(
        explainer.shap_values(X)
    )[0]

    top = np.argsort(-np.abs(sv))[:3]

    return {
        "probability": prob,
        "top_factors": [
            {
                "feature": FEATURES[i],
                "value": float(X.iloc[0, i]),
                "shap": float(sv[i])
            }
            for i in top
        ]
    }