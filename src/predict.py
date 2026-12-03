"""Phase 4b: Generate Kaggle submission CSV using the trained best model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.data_setup import detect_target_column, ensure_datasets

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def generate_submission() -> Path:
    """Load best trained pipeline, predict on test.csv, and write outputs/submission.csv."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_house_price_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact missing at {model_path}. Run src/train.py first.")

    train_path, test_path, _ = ensure_datasets()
    test_df = pd.read_csv(test_path)

    target_col = "SalePrice"
    metrics_path = OUTPUTS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            target_col = json.load(f).get("target_col", "SalePrice")
    else:
        target_col = detect_target_column(pd.read_csv(train_path))

    model = joblib.load(model_path)

    # Drop target column if test_df accidentally contains it
    X_test = test_df.drop(columns=[target_col]) if target_col in test_df.columns else test_df.copy()
    preds = np.maximum(0.0, model.predict(X_test))

    id_col = "Id" if "Id" in test_df.columns else ("id" if "id" in test_df.columns else None)
    ids = test_df[id_col] if id_col is not None else np.arange(1, len(test_df) + 1)

    submission = pd.DataFrame({
        "Id": ids,
        target_col: np.round(preds, 2),
    })

    out_path = OUTPUTS_DIR / "submission.csv"
    submission.to_csv(out_path, index=False)

    print("=== Phase 4: Submission Generated ===")
    print(f"Rows written : {len(submission)}")
    print(f"Pred summary : min={preds.min():,.2f}, median={np.median(preds):,.2f}, max={preds.max():,.2f}")
    print(f"Saved file   -> {out_path}")
    return out_path


if __name__ == "__main__":
    generate_submission()

