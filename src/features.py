from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

REFERENCE_YEAR = 2025

HP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*HP", re.IGNORECASE)
LITER_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:L|Liter)\b", re.IGNORECASE)
CYL_WORD_RE = re.compile(r"(\d{1,2})\s*(?:Cylinder|Cyl)\b", re.IGNORECASE)
CYL_CODE_RE = re.compile(r"\b(?:V|I|W|H|Flat\s*|Straight\s*)-?(\d{1,2})\b", re.IGNORECASE)
GEAR_RE = re.compile(r"(\d{1,2})\s*-\s*Speed", re.IGNORECASE)
TURBO_RE = re.compile(r"\b(?:Turbo|Twin\s*Turbo|Biturbo|Supercharged)\b", re.IGNORECASE)
ELECTRIC_RE = re.compile(
    r"\b(?:Electric|Battery|Dual\s*Motor|Standard\s*Range|Long\s*Range|\d+\s*kW|\d+(?:\.\d+)?\s*Ah)\b",
    re.IGNORECASE,
)
HYBRID_RE = re.compile(r"\b(?:Hybrid|Plug-In|Gas/Electric)\b", re.IGNORECASE)


def clean_currency_or_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("mi.", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_fuel_type(raw_fuel: object, raw_engine: object) -> str:
    fuel = "" if pd.isna(raw_fuel) else str(raw_fuel).strip()
    engine = "" if pd.isna(raw_engine) else str(raw_engine).strip()

    if fuel in {"", "–", "-", "not supported", "Unkown", "Unknown", "nan", "None"}:
        if ELECTRIC_RE.search(engine) and not HYBRID_RE.search(engine):
            return "Electric"
        if HYBRID_RE.search(engine):
            return "Hybrid"
        return "Unknown"
    if fuel.lower() == "electric":
        return "Electric"
    return fuel


def normalize_transmission(raw_tx: object) -> str:
    tx = "" if pd.isna(raw_tx) else str(raw_tx).strip().lower()
    if not tx or tx in {"–", "-", "f", "nan"}:
        return "Automatic"
    if "cvt" in tx or "variable" in tx:
        return "CVT"
    if "dual" in tx or "dct" in tx or "pdk" in tx or "auto-shift" in tx:
        return "Dual-Clutch"
    if "m/t" in tx or "manual" in tx:
        return "Manual"
    if "a/t" in tx or "automatic" in tx or "auto" in tx or "overdrive" in tx or "speed" in tx:
        return "Automatic"
    return "Other"


def normalize_accident(raw_acc: object) -> str:
    if pd.isna(raw_acc):
        return "Unknown"
    val = str(raw_acc).strip().lower()
    if "at least 1" in val or "reported" in val and "none" not in val:
        return "Reported"
    if "none" in val or val in {"no", "clean"}:
        return "None"
    return "Unknown"


def normalize_clean_title(raw_title: object) -> str:
    if pd.isna(raw_title):
        return "Unknown"
    val = str(raw_title).strip().lower()
    if val in {"yes", "true", "1"}:
        return "Yes"
    if val in {"no", "false", "0"}:
        return "No"
    return "Unknown"


def extract_cylinders(engine_text: str) -> float:
    if not engine_text:
        return np.nan
    match = CYL_WORD_RE.search(engine_text) or CYL_CODE_RE.search(engine_text)
    if match:
        val = float(match.group(1))
        if 2 <= val <= 16:
            return val
    return np.nan


class CarFeatureBuilder(BaseEstimator, TransformerMixin):
    """Transforms raw car listing fields into structured numeric and categorical features."""

    NUMERIC_FEATURES = [
        "model_year",
        "vehicle_age",
        "milage",
        "log_milage",
        "miles_per_year",
        "horsepower",
        "engine_size",
        "cylinders",
        "hp_per_liter",
        "gear_count",
        "is_turbo",
        "is_electric",
    ]
    LOW_CARD_CAT_FEATURES = [
        "brand",
        "fuel_type",
        "transmission_group",
        "accident",
        "clean_title",
    ]
    HIGH_CARD_CAT_FEATURES = [
        "brand_model",
        "ext_col_group",
    ]

    TOP_COLORS = {"black", "white", "gray", "grey", "silver", "blue", "red", "green", "brown", "beige", "gold", "orange", "yellow"}

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CarFeatureBuilder":
        df = self._parse_base(X)
        # Store brand-level and global medians strictly from training split to impute missing engine specs
        self.brand_medians_ = (
            df.groupby("brand")[["horsepower", "engine_size", "cylinders", "gear_count"]]
            .median()
            .to_dict(orient="index")
        )
        self.global_medians_ = (
            df[["horsepower", "engine_size", "cylinders", "gear_count"]]
            .median()
            .fillna({"horsepower": 285.0, "engine_size": 3.0, "cylinders": 6.0, "gear_count": 7.0})
            .to_dict()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._parse_base(X)

        for col in ("horsepower", "engine_size", "cylinders", "gear_count"):
            brand_fill = df["brand"].map(
                lambda b: self.brand_medians_.get(b, {}).get(col, np.nan)
            )
            df[col] = df[col].fillna(brand_fill).fillna(self.global_medians_[col])

        df["hp_per_liter"] = np.where(
            df["engine_size"] > 0.1,
            df["horsepower"] / df["engine_size"],
            df["horsepower"],
        )

        ordered_cols = self.NUMERIC_FEATURES + self.LOW_CARD_CAT_FEATURES + self.HIGH_CARD_CAT_FEATURES
        return df[ordered_cols]

    def _normalize_color(self, val: object) -> str:
        if pd.isna(val):
            return "other"
        low = str(val).strip().lower()
        for c in self.TOP_COLORS:
            if c in low:
                return "gray" if c == "grey" else c
        return "other"

    def _parse_base(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        df["brand"] = df.get("brand", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str).str.strip()
        df["model"] = df.get("model", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str).str.strip()
        df["brand_model"] = df["brand"] + "::" + df["model"]

        df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce").fillna(2018.0).clip(1970, REFERENCE_YEAR + 1)
        df["vehicle_age"] = np.maximum(REFERENCE_YEAR - df["model_year"], 0.0)

        df["milage"] = clean_currency_or_number(df["milage"]).fillna(50000.0).clip(lower=0.0)
        df["log_milage"] = np.log1p(df["milage"])
        df["miles_per_year"] = df["milage"] / np.maximum(df["vehicle_age"], 1.0)

        engine_series = df.get("engine", pd.Series("", index=df.index)).fillna("").astype(str)
        raw_fuel = df.get("fuel_type", pd.Series("Unknown", index=df.index))
        df["fuel_type"] = [
            normalize_fuel_type(f, e) for f, e in zip(raw_fuel, engine_series)
        ]

        df["is_electric"] = (
            (df["fuel_type"] == "Electric")
            | (engine_series.str.contains(ELECTRIC_RE) & ~engine_series.str.contains(HYBRID_RE))
        ).astype(float)

        parsed_hp = engine_series.str.extract(HP_RE, expand=False).astype(float)
        parsed_liter = engine_series.str.extract(LITER_RE, expand=False).astype(float)
        parsed_cyl = engine_series.map(extract_cylinders)

        df["horsepower"] = (
            pd.to_numeric(df["horsepower"], errors="coerce").combine_first(parsed_hp)
            if "horsepower" in df.columns
            else parsed_hp
        )
        df["engine_size"] = (
            pd.to_numeric(df["engine_size"], errors="coerce").combine_first(parsed_liter)
            if "engine_size" in df.columns
            else parsed_liter
        )
        df["cylinders"] = (
            pd.to_numeric(df["cylinders"], errors="coerce").combine_first(parsed_cyl)
            if "cylinders" in df.columns
            else parsed_cyl
        )

        # Electric cars have 0 displacement and 0 cylinders instead of median gas values
        elec_mask = df["is_electric"] == 1.0
        df.loc[elec_mask & df["engine_size"].isna(), "engine_size"] = 0.0
        df.loc[elec_mask & df["cylinders"].isna(), "cylinders"] = 0.0

        if "is_turbo" in df.columns:
            explicit_turbo = pd.to_numeric(df["is_turbo"], errors="coerce")
            inferred_turbo = engine_series.str.contains(TURBO_RE).astype(float)
            df["is_turbo"] = explicit_turbo.combine_first(inferred_turbo)
        else:
            df["is_turbo"] = engine_series.str.contains(TURBO_RE).astype(float)

        tx_series = df.get("transmission", pd.Series("Automatic", index=df.index)).fillna("Automatic").astype(str)
        df["transmission_group"] = tx_series.map(normalize_transmission)
        parsed_gears = tx_series.str.extract(GEAR_RE, expand=False).astype(float)
        df["gear_count"] = (
            pd.to_numeric(df["gear_count"], errors="coerce").combine_first(parsed_gears)
            if "gear_count" in df.columns
            else parsed_gears
        )
        df.loc[elec_mask & df["gear_count"].isna(), "gear_count"] = 1.0

        df["accident"] = df.get("accident", pd.Series("Unknown", index=df.index)).map(normalize_accident)
        df["clean_title"] = df.get("clean_title", pd.Series("Unknown", index=df.index)).map(normalize_clean_title)
        df["ext_col_group"] = df.get("ext_col", pd.Series("other", index=df.index)).map(self._normalize_color)

        return df
