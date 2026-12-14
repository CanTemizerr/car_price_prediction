from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class CarPredictionRequest(BaseModel):
    brand: str = Field(..., min_length=1, max_length=60, examples=["Audi"])
    model: str = Field(..., min_length=1, max_length=120, examples=["Q3 45 S line Premium Plus"])
    model_year: int = Field(..., ge=1970, le=2026, examples=[2021])
    milage: float = Field(..., ge=0, le=1_000_000, description="Vehicle mileage in miles", examples=[18500])
    fuel_type: str = Field(default="Gasoline", max_length=40, examples=["Gasoline"])
    transmission: str = Field(default="Automatic", max_length=60, examples=["Automatic"])
    horsepower: float | None = Field(default=None, ge=30, le=2000, examples=[228])
    engine_size: float | None = Field(default=None, ge=0.0, le=12.0, examples=[2.0])
    cylinders: int | None = Field(default=None, ge=0, le=16, examples=[4])
    is_turbo: bool = Field(default=False, examples=[True])
    accident: Literal["None", "Reported", "Unknown"] = Field(default="None")
    clean_title: Literal["Yes", "No", "Unknown"] = Field(default="Yes")
    ext_col: str = Field(default="Black", max_length=40, examples=["White"])
    engine: str | None = Field(default=None, max_length=160, description="Optional raw engine text")


class CarPredictionResponse(BaseModel):
    predicted_price: float
    price_low: float
    price_high: float
    currency: str = "USD"
    model_used: str
    insights: dict[str, float | int | str]
