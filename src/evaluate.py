"""Phase 4a: Evaluation diagnostics, residual plots, and feature importance."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_setup import detect_target_column, ensure_datasets

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _unwrap_pipeline(model: Any) -> Any:
    if isinstance(model, TransformedTargetRegressor):
        return model.regressor_
    return model


def _extract_feature_importance(model: Any, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Extract native feature importance/coefficients or fall back to permutation importance."""
    pipe = _unwrap_pipeline(model)
    preprocessor = pipe.named_steps["preprocessor"]
    regressor = pipe.named_steps["regressor"]
    col_transformer = preprocessor.named_steps["column_transformer"]

    try:
        feature_names: List[str] = list(col_transformer.get_feature_names_out())
    except Exception:
        X_trans = preprocessor.transform(X.iloc[:5])
        feature_names = [f"feature_{i}" for i in range(X_trans.shape[1])]

    if hasattr(regressor, "feature_importances_"):
        importances = np.asarray(regressor.feature_importances_, dtype=float)
        imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    elif hasattr(regressor, "coef_"):
        coefs = np.abs(np.asarray(regressor.coef_, dtype=float)).ravel()
        imp_df = pd.DataFrame({"Feature": feature_names, "Importance": coefs})
    else:
        perm = permutation_importance(
            model, X, y, n_repeats=5, random_state=42, scoring="neg_root_mean_squared_error", n_jobs=1
        )
        raw_cols = [c for c in X.columns if c not in {"Id", "id", "ID"}]
        imp_df = pd.DataFrame({"Feature": raw_cols, "Importance": perm.importances_mean[: len(raw_cols)]})

    imp_df = imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    return imp_df


def run_evaluation() -> Dict[str, Any]:
    """Compute RMSE/MAE/R2 from out-of-fold predictions and save diagnostic plots."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_house_price_model.joblib"
    oof_path = OUTPUTS_DIR / "oof_predictions.csv"
    metrics_path = OUTPUTS_DIR / "metrics.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run src/train.py first.")

    model = joblib.load(model_path)
    train_path, _, _ = ensure_datasets()
    train_df = pd.read_csv(train_path)
    target_col = detect_target_column(train_df)
    train_df = train_df.dropna(subset=[target_col]).reset_index(drop=True)

    X = train_df.drop(columns=[target_col])
    y = train_df[target_col].astype(float)

    if oof_path.exists():
        oof_df = pd.read_csv(oof_path)
        y_true = oof_df["Actual"].to_numpy(dtype=float)
        y_pred = oof_df["Predicted"].to_numpy(dtype=float)
    else:
        y_true = y.to_numpy(dtype=float)
        y_pred = np.maximum(0.0, model.predict(X))

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    residuals = y_true - y_pred

    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Predicted vs Actual plot
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(y_true, y_pred, alpha=0.5, s=26, color="#2b6cb0", edgecolor="none")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction (y = x)")
    ax.set_xlabel(f"Actual {target_col}")
    ax.set_ylabel(f"Predicted {target_col} (5-Fold OOF)")
    ax.set_title(f"Predicted vs Actual {target_col}\nRMSE={rmse:,.0f} | MAE={mae:,.0f} | R²={r2:.4f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. Residuals plot (Residuals vs Predicted + Residual Histogram)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred, residuals, alpha=0.5, s=25, color="#805ad5")
    axes[0].axhline(0.0, color="red", linestyle="--", lw=1.5)
    axes[0].set_xlabel(f"Predicted {target_col}")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    axes[0].set_title("Residuals vs Predicted Values")

    sns.histplot(residuals, kde=True, bins=40, ax=axes[1], color="#38a169")
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_title(f"Residual Distribution (Std = {np.std(residuals):,.0f})")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "residuals.png", dpi=150)
    plt.close(fig)

    # 3. Feature Importance plot (Top 20)
    imp_df = _extract_feature_importance(model, X, y)
    imp_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)
    top_imp = imp_df.head(20).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_imp["Feature"], top_imp["Importance"], color="#3182ce")
    ax.set_xlabel("Relative Importance")
    ax.set_title("Top 20 Feature Drivers of House Price Predictions")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Update metrics.json with top features & evaluation summary
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
    else:
        metrics_data = {}

    metrics_data["evaluation"] = {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 5),
        "residual_mean": round(float(np.mean(residuals)), 2),
        "residual_std": round(float(np.std(residuals)), 2),
        "top_10_features": imp_df.head(10).to_dict(orient="records"),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)

    print("=== Phase 4: Evaluation Diagnostics ===")
    print(f"OOF RMSE : {rmse:,.2f}")
    print(f"OOF MAE  : {mae:,.2f}")
    print(f"OOF R2   : {r2:.5f}")
    print("Top 5 feature drivers:")
    for _, row in imp_df.head(5).iterrows():
        print(f"  - {row['Feature']}: {row['Importance']:.4f}")
    print(f"Saved evaluation plots to {OUTPUTS_DIR}")
    return metrics_data["evaluation"]


if __name__ == "__main__":
    run_evaluation()

