"""Phase 3: Model training and 5-fold cross-validation comparison."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.data_setup import detect_target_column, ensure_datasets
from src.preprocess import build_preprocessor, should_use_log_target

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _build_candidate_models(use_log_target: bool) -> Dict[str, Any]:
    """Instantiate baseline and ensemble candidate regressors wrapped in leak-free pipelines."""
    # Adjust alpha slightly if target is on raw dollar scale vs log1p scale
    lasso_alpha = 0.0005 if use_log_target else 50.0
    enet_alpha = 0.0005 if use_log_target else 50.0

    base_estimators = {
        "Ridge": (Ridge(alpha=10.0, random_state=42), True),
        "Lasso": (Lasso(alpha=lasso_alpha, max_iter=15000, random_state=42), True),
        "ElasticNet": (ElasticNet(alpha=enet_alpha, l1_ratio=0.5, max_iter=15000, random_state=42), True),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=250,
                max_depth=18,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=350,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                random_state=42,
            ),
            False,
        ),
        "LightGBM": (
            LGBMRegressor(
                n_estimators=450,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbosity=-1,
                n_jobs=-1,
            ),
            False,
        ),
        "XGBoost": (
            XGBRegressor(
                n_estimators=450,
                learning_rate=0.04,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.05,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                verbosity=0,
            ),
            False,
        ),
    }

    wrapped: Dict[str, Any] = {}
    for name, (estimator, scale_num) in base_estimators.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                ("regressor", estimator),
            ]
        )
        if use_log_target:
            wrapped[name] = TransformedTargetRegressor(
                regressor=pipe,
                func=np.log1p,
                inverse_func=np.expm1,
            )
        else:
            wrapped[name] = pipe
    return wrapped


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_pred_clipped = np.maximum(0.0, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_clipped)))
    mae = float(mean_absolute_error(y_true, y_pred_clipped))
    r2 = float(r2_score(y_true, y_pred_clipped))
    if (y_true >= 0).all() and (y_pred_clipped >= 0).all():
        rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred_clipped))))
    else:
        rmsle = float("nan")
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "RMSLE": rmsle}


def train_and_select() -> Dict[str, Any]:
    """Run 5-fold CV across candidate models, pick the best by CV RMSE, and persist artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path, _, is_synthetic = ensure_datasets()
    train_df = pd.read_csv(train_path)
    target_col = detect_target_column(train_df)

    # Drop rows with missing target if any
    train_df = train_df.dropna(subset=[target_col]).reset_index(drop=True)
    y = train_df[target_col].astype(float)
    X = train_df.drop(columns=[target_col])

    use_log = should_use_log_target(y)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    candidates = _build_candidate_models(use_log_target=use_log)

    results = []
    oof_store: Dict[str, np.ndarray] = {}

    print(f"=== Phase 3: 5-Fold Cross-Validation (log1p target={use_log}) ===")
    for name, model in candidates.items():
        t0 = time.perf_counter()
        oof_pred = cross_val_predict(clone(model), X, y, cv=cv, n_jobs=1)
        elapsed = time.perf_counter() - t0
        metrics = _compute_regression_metrics(y.to_numpy(), oof_pred)
        oof_store[name] = np.maximum(0.0, oof_pred)
        row = {
            "Model": name,
            "CV_RMSE": round(metrics["RMSE"], 2),
            "CV_MAE": round(metrics["MAE"], 2),
            "CV_R2": round(metrics["R2"], 5),
            "CV_RMSLE": round(metrics["RMSLE"], 5) if not np.isnan(metrics["RMSLE"]) else None,
            "Train_CV_Seconds": round(elapsed, 2),
        }
        results.append(row)
        print(
            f"  {name:<22} | RMSE: {row['CV_RMSE']:>10,.2f} | "
            f"MAE: {row['CV_MAE']:>9,.2f} | R2: {row['CV_R2']:.4f} | "
            f"RMSLE: {row['CV_RMSLE']:.4f} | {elapsed:.1f}s"
        )

    comparison_df = pd.DataFrame(results).sort_values("CV_RMSE", ascending=True).reset_index(drop=True)
    comparison_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    best_name = str(comparison_df.iloc[0]["Model"])
    best_model = clone(candidates[best_name])
    best_model.fit(X, y)

    model_path = MODELS_DIR / "best_house_price_model.joblib"
    joblib.dump(best_model, model_path)

    # Save out-of-fold predictions for the winning model for Phase 4 diagnostics
    id_series = train_df["Id"] if "Id" in train_df.columns else pd.Series(np.arange(1, len(train_df) + 1), name="Id")
    oof_df = pd.DataFrame(
        {
            "Id": id_series,
            "Actual": y.to_numpy(),
            "Predicted": oof_store[best_name],
        }
    )
    oof_df.to_csv(OUTPUTS_DIR / "oof_predictions.csv", index=False)

    # Extract feature defaults for the Streamlit UI
    feature_cols = [c for c in X.columns if c not in {"Id", "id", "ID"}]
    defaults: Dict[str, Any] = {}
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(X[c]):
            val = X[c].median()
            defaults[c] = float(val) if pd.notna(val) else 0.0
        else:
            mode_vals = X[c].dropna().mode()
            defaults[c] = str(mode_vals.iloc[0]) if not mode_vals.empty else "Missing"

    metrics_payload = {
        "best_model": best_name,
        "target_col": target_col,
        "use_log_target": use_log,
        "is_synthetic": is_synthetic,
        "cv_folds": 5,
        "n_train_rows": int(len(train_df)),
        "best_metrics": comparison_df.iloc[0].to_dict(),
        "model_comparison": comparison_df.to_dict(orient="records"),
        "feature_columns": feature_cols,
        "feature_defaults": defaults,
    }
    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nBest Model: {best_name} (CV RMSE = {comparison_df.iloc[0]['CV_RMSE']:,.2f})")
    print(f"Saved model artifact -> {model_path}")
    print(f"Saved CV comparison  -> {OUTPUTS_DIR / 'model_comparison.csv'}")
    print(f"Saved metrics JSON   -> {OUTPUTS_DIR / 'metrics.json'}")
    return metrics_payload


if __name__ == "__main__":
    train_and_select()

