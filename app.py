"""Phase 5: Interactive Streamlit UI for House Price Prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_setup import detect_target_column, ensure_datasets
from src.evaluate import run_evaluation
from src.train import train_and_select

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = MODELS_DIR / "best_house_price_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"

st.set_page_config(
    page_title="House Price Regression Studio",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource
def load_model_and_context() -> Dict[str, Any]:
    """Load trained model and metadata; run fallback training if artifacts are missing."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_select()
        run_evaluation()

    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    train_path, _, is_synthetic = ensure_datasets()
    train_df = pd.read_csv(train_path)
    target_col = metrics.get("target_col") or detect_target_column(train_df)

    comparison_df = pd.read_csv(COMPARISON_PATH) if COMPARISON_PATH.exists() else pd.DataFrame(metrics.get("model_comparison", []))
    importance_df = pd.read_csv(IMPORTANCE_PATH) if IMPORTANCE_PATH.exists() else pd.DataFrame()

    return {
        "model": model,
        "metrics": metrics,
        "train_df": train_df,
        "target_col": target_col,
        "is_synthetic": is_synthetic,
        "comparison_df": comparison_df,
        "importance_df": importance_df,
    }


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(round(float(val)))
    except Exception:
        return default


def _build_input_dataframe(user_overrides: Dict[str, Any], metrics: Dict[str, Any], train_df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    feature_cols = metrics.get("feature_columns") or [c for c in train_df.columns if c not in {target_col, "Id", "id", "ID"}]
    defaults = metrics.get("feature_defaults", {})

    row: Dict[str, Any] = {}
    for col in feature_cols:
        if col in user_overrides:
            row[col] = user_overrides[col]
        elif col in defaults:
            row[col] = defaults[col]
        elif col in train_df.columns:
            if pd.api.types.is_numeric_dtype(train_df[col]):
                row[col] = float(train_df[col].median())
            else:
                mode = train_df[col].dropna().mode()
                row[col] = str(mode.iloc[0]) if not mode.empty else "Missing"
        else:
            row[col] = np.nan

    return pd.DataFrame([row])


def main() -> None:
    ctx = load_model_and_context()
    model = ctx["model"]
    metrics = ctx["metrics"]
    train_df = ctx["train_df"]
    target_col = ctx["target_col"]
    comparison_df = ctx["comparison_df"]
    importance_df = ctx["importance_df"]

    st.title("🏠 House Price Regression Predictor")
    st.caption(
        f"Best Model: **{metrics.get('best_model', 'N/A')}** | "
        f"5-Fold Cross-Validation | Target: `{target_col}`"
    )

    if ctx["is_synthetic"] or metrics.get("is_synthetic"):
        st.info(
            "Running with the auto-generated synthetic housing dataset (`data/train.csv`). "
            "Drop real Kaggle `train.csv` and `test.csv` into `data/` and re-run `src/train.py` to update."
        )

    # Top KPI strip
    best_metrics = metrics.get("best_metrics", {})
    eval_metrics = metrics.get("evaluation", {})
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Winning Model", str(metrics.get("best_model", "N/A")))
    kpi2.metric("CV RMSE", f"${best_metrics.get('CV_RMSE', eval_metrics.get('RMSE', 0)):,.0f}")
    kpi3.metric("CV MAE", f"${best_metrics.get('CV_MAE', eval_metrics.get('MAE', 0)):,.0f}")
    kpi4.metric("CV R²", f"{best_metrics.get('CV_R2', eval_metrics.get('R2', 0)):.4f}")

    st.divider()

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        st.subheader("Configure Property Features")
        defaults = metrics.get("feature_defaults", {})
        overrides: Dict[str, Any] = {}

        # Standard Kaggle / housing controls rendered cleanly when columns exist
        c1, c2, c3 = st.columns(3)
        if "OverallQual" in train_df.columns:
            overrides["OverallQual"] = c1.slider(
                "Overall Quality (1–10)", 1, 10, _safe_int(defaults.get("OverallQual", 6), 6)
            )
        if "OverallCond" in train_df.columns:
            overrides["OverallCond"] = c2.slider(
                "Overall Condition (1–9)", 1, 9, _safe_int(defaults.get("OverallCond", 5), 5)
            )
        if "Neighborhood" in train_df.columns:
            nbs = sorted(train_df["Neighborhood"].dropna().astype(str).unique().tolist())
            default_nb = str(defaults.get("Neighborhood", nbs[0]))
            nb_idx = nbs.index(default_nb) if default_nb in nbs else 0
            overrides["Neighborhood"] = c3.selectbox("Neighborhood", nbs, index=nb_idx)

        c4, c5, c6 = st.columns(3)
        if "GrLivArea" in train_df.columns:
            overrides["GrLivArea"] = c4.number_input(
                "Above-Ground Living Area (sq ft)",
                min_value=300,
                max_value=6000,
                value=_safe_int(defaults.get("GrLivArea", 1500), 1500),
                step=50,
            )
        if "TotalBsmtSF" in train_df.columns:
            overrides["TotalBsmtSF"] = c5.number_input(
                "Total Basement Area (sq ft)",
                min_value=0,
                max_value=4000,
                value=_safe_int(defaults.get("TotalBsmtSF", 950), 950),
                step=50,
            )
        if "LotArea" in train_df.columns:
            overrides["LotArea"] = c6.number_input(
                "Lot Area (sq ft)",
                min_value=1000,
                max_value=100000,
                value=_safe_int(defaults.get("LotArea", 9000), 9000),
                step=250,
            )

        # Keep 1stFlrSF / 2ndFlrSF consistent with GrLivArea if present
        if "1stFlrSF" in train_df.columns and "GrLivArea" in overrides:
            if "2ndFlrSF" in train_df.columns and float(defaults.get("2ndFlrSF", 0)) > 0:
                overrides["1stFlrSF"] = int(round(overrides["GrLivArea"] * 0.58))
                overrides["2ndFlrSF"] = int(overrides["GrLivArea"] - overrides["1stFlrSF"])
            else:
                overrides["1stFlrSF"] = int(overrides["GrLivArea"])
                if "2ndFlrSF" in train_df.columns:
                    overrides["2ndFlrSF"] = 0

        c7, c8, c9 = st.columns(3)
        if "YearBuilt" in train_df.columns:
            overrides["YearBuilt"] = c7.slider(
                "Year Built", 1880, 2025, _safe_int(defaults.get("YearBuilt", 1980), 1980)
            )
        if "YearRemodAdd" in train_df.columns:
            min_remod = overrides.get("YearBuilt", 1950)
            default_remod = max(min_remod, _safe_int(defaults.get("YearRemodAdd", 1995), 1995))
            overrides["YearRemodAdd"] = c8.slider(
                "Year Remodeled", min_remod, 2025, min(2025, default_remod)
            )
        if "GarageCars" in train_df.columns:
            overrides["GarageCars"] = c9.selectbox(
                "Garage Capacity (Cars)",
                [0, 1, 2, 3, 4],
                index=min(4, max(0, _safe_int(defaults.get("GarageCars", 2), 2))),
            )
            if "GarageArea" in train_df.columns:
                overrides["GarageArea"] = overrides["GarageCars"] * 245

        c10, c11, c12, c13 = st.columns(4)
        if "FullBath" in train_df.columns:
            overrides["FullBath"] = c10.selectbox("Full Baths", [0, 1, 2, 3, 4], index=min(4, _safe_int(defaults.get("FullBath", 2), 2)))
        if "HalfBath" in train_df.columns:
            overrides["HalfBath"] = c11.selectbox("Half Baths", [0, 1, 2], index=min(2, _safe_int(defaults.get("HalfBath", 0), 0)))
        if "BedroomAbvGr" in train_df.columns:
            overrides["BedroomAbvGr"] = c12.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=min(5, max(0, _safe_int(defaults.get("BedroomAbvGr", 3), 3) - 1)))
        if "Fireplaces" in train_df.columns:
            overrides["Fireplaces"] = c13.selectbox("Fireplaces", [0, 1, 2, 3], index=min(3, _safe_int(defaults.get("Fireplaces", 1), 1)))

        c14, c15, c16 = st.columns(3)
        if "KitchenQual" in train_df.columns:
            kq_opts = sorted(train_df["KitchenQual"].dropna().astype(str).unique().tolist())
            default_kq = str(defaults.get("KitchenQual", kq_opts[0]))
            overrides["KitchenQual"] = c14.selectbox("Kitchen Quality", kq_opts, index=kq_opts.index(default_kq) if default_kq in kq_opts else 0)
        if "ExterQual" in train_df.columns:
            eq_opts = sorted(train_df["ExterQual"].dropna().astype(str).unique().tolist())
            default_eq = str(defaults.get("ExterQual", eq_opts[0]))
            overrides["ExterQual"] = c15.selectbox("Exterior Quality", eq_opts, index=eq_opts.index(default_eq) if default_eq in eq_opts else 0)
        if "CentralAir" in train_df.columns:
            ca_opts = sorted(train_df["CentralAir"].dropna().astype(str).unique().tolist())
            default_ca = str(defaults.get("CentralAir", "Y"))
            overrides["CentralAir"] = c16.selectbox("Central Air", ca_opts, index=ca_opts.index(default_ca) if default_ca in ca_opts else 0)

        # Fallback dynamic controls if custom non-Ames CSV is provided
        if not overrides:
            num_cols = [c for c in train_df.select_dtypes(include=[np.number]).columns if c not in {target_col, "Id", "id"}][:6]
            for idx, col in enumerate(num_cols):
                col_min = float(train_df[col].min())
                col_max = float(train_df[col].max())
                col_med = float(train_df[col].median())
                overrides[col] = st.slider(col, col_min, col_max, col_med)

    input_df = _build_input_dataframe(overrides, metrics, train_df, target_col)
    predicted_price = float(np.maximum(0.0, model.predict(input_df)[0]))

    with right_col:
        st.subheader("Estimated Property Valuation")
        st.markdown(
            f"""
            <div style="padding: 1.5rem; border-radius: 0.75rem; background: linear-gradient(135deg, #1a365d, #2b6cb0); color: white; text-align: center;">
                <div style="font-size: 0.95rem; opacity: 0.9; text-transform: uppercase; letter-spacing: 0.05em;">Predicted {target_col}</div>
                <div style="font-size: 2.75rem; font-weight: 700; margin: 0.25rem 0;">${predicted_price:,.0f}</div>
                <div style="font-size: 0.85rem; opacity: 0.85;">Estimated via {metrics.get('best_model', 'Best Model')} (5-Fold CV)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Derived engineered features summary
        total_sf = float(overrides.get("GrLivArea", defaults.get("GrLivArea", 0))) + float(overrides.get("TotalBsmtSF", defaults.get("TotalBsmtSF", 0)))
        total_bath = (
            float(overrides.get("FullBath", defaults.get("FullBath", 0)))
            + 0.5 * float(overrides.get("HalfBath", defaults.get("HalfBath", 0)))
            + float(defaults.get("BsmtFullBath", 0))
            + 0.5 * float(defaults.get("BsmtHalfBath", 0))
        )
        prop_age = max(0, int(defaults.get("YrSold", 2010)) - int(overrides.get("YearBuilt", defaults.get("YearBuilt", 1980))))
        st.markdown("#### Engineered Feature Snapshot")
        s1, s2, s3 = st.columns(3)
        s1.metric("Total SF", f"{total_sf:,.0f}")
        s2.metric("Total Baths", f"{total_bath:.1f}")
        s3.metric("Property Age", f"{prop_age} yrs")

        if not importance_df.empty:
            st.markdown("#### Top Feature Drivers")
            top_drv = importance_df.head(8).copy()
            top_drv["Importance"] = top_drv["Importance"].round(4)
            st.dataframe(top_drv, width="stretch", hide_index=True)

    st.divider()
    tab1, tab2 = st.tabs(["Model Comparison (5-Fold CV)", "Diagnostic Plots"])

    with tab1:
        if not comparison_df.empty:
            st.dataframe(comparison_df, width="stretch", hide_index=True)
        else:
            st.write("No model comparison table found.")

    with tab2:
        p1, p2 = st.columns(2)
        pred_img = OUTPUTS_DIR / "pred_vs_actual.png"
        imp_img = OUTPUTS_DIR / "feature_importance.png"
        res_img = OUTPUTS_DIR / "residuals.png"
        tgt_img = OUTPUTS_DIR / "target_distribution.png"
        if pred_img.exists():
            p1.image(str(pred_img), caption="Predicted vs Actual (5-Fold OOF)", width="stretch")
        if imp_img.exists():
            p2.image(str(imp_img), caption="Top 20 Feature Drivers", width="stretch")
        p3, p4 = st.columns(2)
        if res_img.exists():
            p3.image(str(res_img), caption="Residual Diagnostics", width="stretch")
        if tgt_img.exists():
            p4.image(str(tgt_img), caption="Target Distribution (Raw vs log1p)", width="stretch")


if __name__ == "__main__":
    main()

