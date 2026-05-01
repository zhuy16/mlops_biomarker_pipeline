from __future__ import annotations

import os
from typing import Any

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_URI = os.getenv("MODEL_URI", "models:/tcga-biomarker-classifier/Production")
model: mlflow.pyfunc.PyFuncModel | None = None


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Feature dictionary matching training columns (gene expression biomarkers)",
    )


app = FastAPI(title="TCGA Biomarker Classifier API", version="1.0.0")


def get_model() -> mlflow.pyfunc.PyFuncModel:
    global model
    if model is None:
        try:
            model = mlflow.pyfunc.load_model(MODEL_URI)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Model is not available at URI: {MODEL_URI}. Error: {exc}",
            )
    return model


@app.get("/health")
def health() -> dict[str, str]:
    try:
        get_model()
        return {"status": "ok", "model_uri": MODEL_URI}
    except HTTPException:
        return {"status": "degraded", "model_uri": MODEL_URI}


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, Any]:
    loaded_model = get_model()
    frame = pd.DataFrame([payload.features])
    pred = loaded_model.predict(frame)
    label_map = {0: "Basal", 1: "Her2", 2: "LumA"}
    pred_raw = pred[0]
    subtype = label_map.get(int(pred_raw), str(pred_raw))
    return {"prediction": subtype}
