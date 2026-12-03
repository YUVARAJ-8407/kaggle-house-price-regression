"""Phase 2: Leak-free preprocessing and domain feature engineering."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless domain feature transformer for housing tabular data.

    Creates living-area, bathroom, age, and quality-area interaction features
    using only row-wise operations so no cross-row or target leakage occurs.
    """

    def __init__(self, drop_cols: Optional[List[str]] = None) -> None:
        self.drop_cols = drop_cols

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Drop identifier columns if present
        cols_to_drop = set(self.drop_cols or []) | {"Id", "id", "ID"}
        existing_drop = [c for c in cols_to_drop if c in df.columns]
        if existing_drop:
            df = df.drop(columns=existing_drop)

        # Convert numeric-looking MSSubClass to categorical string if present
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        def _num(col: str, default: float = 0.0) -> pd.Series:
            if col in df.columns:
                return pd.to_numeric(df[col], errors="coerce").fillna(default)
            return pd.Series(default, index=df.index, dtype=float)

        # 1. Total living + basement area
        if any(c in df.columns for c in ("GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF")):
            gr_liv = _num("GrLivArea") if "GrLivArea" in df.columns else (_num("1stFlrSF") + _num("2ndFlrSF"))
            bsmt = _num("TotalBsmtSF")
            df["TotalSF"] = gr_liv + bsmt
            df["HasBasement"] = (bsmt > 0).astype(int)

        # 2. Total bathrooms (full + 0.5 * half, above grade + basement)
        if any(c in df.columns for c in ("FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath")):
            df["TotalBath"] = (
                _num("FullBath")
                + 0.5 * _num("HalfBath")
                + _num("BsmtFullBath")
                + 0.5 * _num("BsmtHalfBath")
            )

        # 3. Property age & remodel recency
        if "YearBuilt" in df.columns:
            ref_year = _num("YrSold", default=2010.0) if "YrSold" in df.columns else pd.Series(2010.0, index=df.index)
            yb = _num("YearBuilt", default=1970.0)
            df["PropertyAge"] = np.maximum(0.0, ref_year - yb)
            if "YearRemodAdd" in df.columns:
                yr = _num("YearRemodAdd", default=1970.0)
                df["YearsSinceRemod"] = np.maximum(0.0, ref_year - yr)
                df["IsRemodeled"] = (yr > yb).astype(int)

        # 4. Porch & outdoor amenity area
        porch_cols = ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
        if any(c in df.columns for c in porch_cols):
            df["TotalPorchSF"] = sum((_num(c) for c in porch_cols), pd.Series(0.0, index=df.index))

        # 5. Quality x Area interactions
        if "OverallQual" in df.columns:
            qual = _num("OverallQual", default=5.0)
            if "TotalSF" in df.columns:
                df["QualTotalSF"] = qual * df["TotalSF"]
            if "GrLivArea" in df.columns:
                df["QualGrLivArea"] = qual * _num("GrLivArea")
            if "OverallCond" in df.columns:
                df["QualCondScore"] = qual + _num("OverallCond", default=5.0)

        # 6. Binary amenity indicators & ratios
        if "GarageArea" in df.columns or "GarageCars" in df.columns:
            df["HasGarage"] = ((_num("GarageArea") > 0) | (_num("GarageCars") > 0)).astype(int)
        if "Fireplaces" in df.columns:
            df["HasFireplace"] = (_num("Fireplaces") > 0).astype(int)
        if "PoolArea" in df.columns:
            df["HasPool"] = (_num("PoolArea") > 0).astype(int)
        if "GrLivArea" in df.columns and "LotArea" in df.columns:
            df["LivingToLotRatio"] = _num("GrLivArea") / np.maximum(1.0, _num("LotArea", default=1.0))

        return df


def should_use_log_target(y: pd.Series, skew_threshold: float = 0.5) -> bool:
    """Return True when target is strictly >-1 and skewed enough to benefit from log1p."""
    y_clean = pd.Series(y).dropna()
    if y_clean.empty or (y_clean <= -1).any():
        return False
    return bool(abs(float(y_clean.skew())) > skew_threshold)


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Create a leak-free preprocessing pipeline combining domain features and ColumnTransformer."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_transformer, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", DomainFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )

