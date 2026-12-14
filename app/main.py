from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import CarPredictionRequest, CarPredictionResponse
from src.features import REFERENCE_YEAR

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ModelRegistry:
    model = None
    metadata: dict = {}


registry = ModelRegistry()


def load_artifacts() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        from src.train import train_and_export

        train_and_export()
    registry.model = joblib.load(MODEL_PATH)
    registry.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="CarPrice Valuation API",
    description="Used car price prediction REST API & interactive valuation dashboard.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_panel() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "model_loaded": registry.model is not None,
        "best_model": registry.metadata.get("best_model"),
    }


@app.get("/api/metadata")
def get_metadata() -> dict:
    if not registry.metadata:
        load_artifacts()
    return registry.metadata


@app.post("/api/predict", response_model=CarPredictionResponse)
def predict_price(payload: CarPredictionRequest) -> CarPredictionResponse:
    if registry.model is None:
        load_artifacts()

    row = {
        "brand": payload.brand,
        "model": payload.model,
        "model_year": payload.model_year,
        "milage": payload.milage,
        "fuel_type": payload.fuel_type,
        "transmission": payload.transmission,
        "horsepower": payload.horsepower,
        "engine_size": payload.engine_size,
        "cylinders": payload.cylinders,
        "is_turbo": 1.0 if payload.is_turbo else 0.0,
        "accident": payload.accident,
        "clean_title": payload.clean_title,
        "ext_col": payload.ext_col,
        "engine": payload.engine or "",
    }

    try:
        pred = float(registry.model.predict(pd.DataFrame([row]))[0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}") from exc

    pred = max(pred, 1000.0)
    band = float(registry.metadata.get("interval_rel_80", 0.16))
    low = max(1000.0, pred * (1.0 - band))
    high = pred * (1.0 + band)

    age = max(REFERENCE_YEAR - payload.model_year, 0)
    miles_per_year = payload.milage / max(age, 1)
    usage_level = "Low" if miles_per_year < 9000 else ("Normal" if miles_per_year <= 14000 else "High")

    return CarPredictionResponse(
        predicted_price=round(pred, 2),
        price_low=round(low, 2),
        price_high=round(high, 2),
        model_used=str(registry.metadata.get("best_model", "Ensemble")),
        insights={
            "vehicle_age": age,
            "miles_per_year": round(miles_per_year, 0),
            "usage_level": usage_level,
        },
    )
