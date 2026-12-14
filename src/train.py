from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBRegressor

from src.features import CarFeatureBuilder, clean_currency_or_number, normalize_fuel_type, normalize_transmission

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "used_cars.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_ARTIFACT = MODELS_DIR / "model.joblib"
METADATA_ARTIFACT = MODELS_DIR / "metadata.json"


def build_col_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CarFeatureBuilder.NUMERIC_FEATURES),
            (
                "low_cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CarFeatureBuilder.LOW_CARD_CAT_FEATURES,
            ),
            (
                "high_cat",
                TargetEncoder(
                    target_type="continuous",
                    smooth="auto",
                    cv=KFold(n_splits=5, shuffle=True, random_state=42),
                ),
                CarFeatureBuilder.HIGH_CARD_CAT_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_candidate_models() -> dict[str, TransformedTargetRegressor]:
    regressors = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=22,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.05,
            max_depth=8,
            l2_regularization=1.0,
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.5,
            n_jobs=-1,
            random_state=42,
        ),
    }
    return {
        name: TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("features", CarFeatureBuilder()),
                    ("encode", build_col_transformer()),
                    ("reg", reg),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        for name, reg in regressors.items()
    }


def load_and_clean_dataset(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(csv_path)
    raw_count = len(raw_df)

    df = raw_df.copy()
    df["price"] = clean_currency_or_number(df["price"])
    df = df.dropna(subset=["price", "accident"]).copy()

    # Same 1.5 * IQR outlier threshold used in exploratory phase for fair benchmark comparison
    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = float(q3 + 1.5 * iqr)
    lower_bound = float(max(2000.0, q1 - 1.5 * iqr))

    clean_df = df[(df["price"] >= lower_bound) & (df["price"] <= upper_bound)].copy()

    summary = {
        "raw_rows": int(raw_count),
        "trained_rows": int(len(clean_df)),
        "min_price": float(clean_df["price"].min()),
        "max_price": float(clean_df["price"].max()),
        "median_price": float(clean_df["price"].median()),
        "mean_price": round(float(clean_df["price"].mean()), 2),
        "brand_count": int(clean_df["brand"].nunique()),
        "model_count": int(clean_df["model"].nunique()),
        "year_min": int(clean_df["model_year"].min()),
        "year_max": int(clean_df["model_year"].max()),
    }
    return clean_df, summary


def extract_feature_importances(
    fitted_ttr: TransformedTargetRegressor,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    top_k: int = 12,
) -> list[dict]:
    inner_pipe: Pipeline = fitted_ttr.regressor_
    feat_df = inner_pipe.named_steps["features"].transform(X_eval)
    X_trans = inner_pipe.named_steps["encode"].transform(feat_df)
    feature_names = list(inner_pipe.named_steps["encode"].get_feature_names_out())
    reg = inner_pipe.named_steps["reg"]

    perm = permutation_importance(
        reg, X_trans, np.log1p(y_eval), n_repeats=8, random_state=42, scoring="r2"
    )
    raw_imp = np.maximum(perm.importances_mean, 0.0)
    total = float(raw_imp.sum()) or 1.0
    norm_imp = raw_imp / total

    pairs = sorted(zip(feature_names, norm_imp), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        {"feature": name, "importance": round(float(score), 4)}
        for name, score in pairs
        if score > 0
    ]


def build_ui_catalog(df: pd.DataFrame) -> dict:
    parsed = CarFeatureBuilder().fit_transform(df, df["price"])
    enriched = df.copy()
    enriched["horsepower_num"] = parsed["horsepower"]
    enriched["engine_size_num"] = parsed["engine_size"]
    enriched["cylinders_num"] = parsed["cylinders"]
    enriched["is_turbo_num"] = parsed["is_turbo"]
    enriched["fuel_clean"] = [
        normalize_fuel_type(f, e) for f, e in zip(df["fuel_type"], df["engine"])
    ]
    enriched["tx_clean"] = df["transmission"].map(normalize_transmission)

    brands_map: dict[str, list[dict]] = {}
    for brand, group in enriched.groupby("brand"):
        top_models = (
            group.groupby("model")
            .agg(
                count=("price", "count"),
                hp=("horsepower_num", "median"),
                liters=("engine_size_num", "median"),
                cyl=("cylinders_num", "median"),
                turbo=("is_turbo_num", "median"),
                fuel=("fuel_clean", lambda s: s.mode().iloc[0] if not s.mode().empty else "Gasoline"),
                tx=("tx_clean", lambda s: s.mode().iloc[0] if not s.mode().empty else "Automatic"),
            )
            .sort_values("count", ascending=False)
            .head(35)
        )
        brands_map[str(brand)] = [
            {
                "model": str(model_name),
                "hp": round(float(row["hp"]), 0),
                "engine_size": round(float(row["liters"]), 1),
                "cylinders": int(round(float(row["cyl"]))),
                "is_turbo": bool(row["turbo"] >= 0.5),
                "fuel_type": str(row["fuel"]),
                "transmission": str(row["tx"]),
            }
            for model_name, row in top_models.iterrows()
        ]

    sample_presets = [
        {
            "label": "2021 Audi Q3 45 S line",
            "brand": "Audi",
            "model": "Q3 45 S line Premium Plus",
            "model_year": 2021,
            "milage": 18500,
            "fuel_type": "Gasoline",
            "transmission": "Automatic",
            "horsepower": 228,
            "engine_size": 2.0,
            "cylinders": 4,
            "is_turbo": True,
            "accident": "None",
            "clean_title": "Yes",
            "ext_col": "White",
        },
        {
            "label": "2020 Ford F-150 Raptor",
            "brand": "Ford",
            "model": "F-150 Raptor",
            "model_year": 2020,
            "milage": 33000,
            "fuel_type": "Gasoline",
            "transmission": "Automatic",
            "horsepower": 450,
            "engine_size": 3.5,
            "cylinders": 6,
            "is_turbo": True,
            "accident": "None",
            "clean_title": "Yes",
            "ext_col": "Blue",
        },
        {
            "label": "2020 Tesla Model X Long Range",
            "brand": "Tesla",
            "model": "Model X Long Range Plus",
            "model_year": 2020,
            "milage": 34000,
            "fuel_type": "Electric",
            "transmission": "Automatic",
            "horsepower": 534,
            "engine_size": 0.0,
            "cylinders": 0,
            "is_turbo": False,
            "accident": "None",
            "clean_title": "Yes",
            "ext_col": "Black",
        },
        {
            "label": "2016 Honda Civic EX",
            "brand": "Honda",
            "model": "Civic EX",
            "model_year": 2016,
            "milage": 89000,
            "fuel_type": "Gasoline",
            "transmission": "CVT",
            "horsepower": 174,
            "engine_size": 1.5,
            "cylinders": 4,
            "is_turbo": True,
            "accident": "None",
            "clean_title": "Yes",
            "ext_col": "Silver",
        },
    ]

    return {
        "brands": dict(sorted(brands_map.items())),
        "fuel_types": ["Gasoline", "Hybrid", "Plug-In Hybrid", "Electric", "Diesel", "E85 Flex Fuel"],
        "transmissions": ["Automatic", "Dual-Clutch", "CVT", "Manual"],
        "colors": ["Black", "White", "Gray", "Silver", "Blue", "Red", "Green", "Brown", "Beige", "Yellow", "Orange"],
        "presets": sample_presets,
    }


def train_and_export() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df, dataset_summary = load_and_clean_dataset()

    feature_cols = [c for c in df.columns if c != "price"]
    X = df[feature_cols]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = build_candidate_models()
    benchmarks: list[dict] = []
    fitted_models: dict[str, TransformedTargetRegressor] = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in candidates.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        mape = float(mean_absolute_percentage_error(y_test, preds)) * 100.0

        benchmarks.append(
            {
                "model": name,
                "r2": round(r2, 4),
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape_pct": round(mape, 2),
            }
        )
        fitted_models[name] = model
        print(f"[{name}] Test R²={r2:.4f} | CV R²={cv_scores.mean():.4f} | MAE=${mae:,.0f} | RMSE=${rmse:,.0f} | MAPE={mape:.1f}%")

    benchmarks.sort(key=lambda b: (-b["r2"], b["mae"]))
    best_entry = benchmarks[0]
    best_name = best_entry["model"]
    best_model = fitted_models[best_name]

    # Compute empirical 80% relative error band on holdout set for honest prediction intervals
    best_preds = best_model.predict(X_test)
    rel_errors = np.abs(y_test.to_numpy() - best_preds) / np.maximum(best_preds, 1.0)
    rel_band_80 = float(np.quantile(rel_errors, 0.80))

    metadata = {
        "best_model": best_name,
        "best_metrics": best_entry,
        "interval_rel_80": round(rel_band_80, 4),
        "benchmarks": benchmarks,
        "notebook_baseline": {
            "note": "Initial notebook baseline (Linear / RF / XGBoost with manual OHE & pre-split median imputation)",
            "r2": 0.8668,
            "mae": 5236.68,
            "rmse": 7789.49,
        },
        "feature_importances": extract_feature_importances(best_model, X_test, y_test),
        "dataset": dataset_summary,
        "catalog": build_ui_catalog(df),
    }

    joblib.dump(best_model, MODEL_ARTIFACT)
    METADATA_ARTIFACT.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved best model ({best_name}) -> {MODEL_ARTIFACT}")
    print(f"Saved metadata -> {METADATA_ARTIFACT}")
    return metadata


if __name__ == "__main__":
    train_and_export()
