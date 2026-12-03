"""Dataset discovery, validation, and realistic synthetic housing data generator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def find_dataset_files(data_dir: Path = DATA_DIR) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate train and test CSV files in `data/` or project root."""
    candidates_train = [
        data_dir / "train.csv",
        PROJECT_ROOT / "train.csv",
    ]
    candidates_test = [
        data_dir / "test.csv",
        PROJECT_ROOT / "test.csv",
    ]

    train_path = next((p for p in candidates_train if p.exists()), None)
    test_path = next((p for p in candidates_test if p.exists()), None)

    if train_path is None:
        csvs = sorted(data_dir.glob("*.csv"))
        if csvs:
            train_path = csvs[0]
            if len(csvs) > 1:
                test_path = csvs[1]

    return train_path, test_path


def detect_target_column(df: pd.DataFrame) -> str:
    """Detect the regression target column (`SalePrice` preferred, else numeric candidate)."""
    preferred = ["SalePrice", "sale_price", "price", "Price", "target", "Target", "medv", "MEDV"]
    for col in preferred:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return col

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c.lower() not in {"id", "index"}
    ]
    if not numeric_cols:
        raise ValueError("No numeric target column found in training dataset.")
    return numeric_cols[-1]


def _generate_housing_frame(n_rows: int, start_id: int, rng: np.random.Generator, is_train: bool) -> pd.DataFrame:
    """Generate realistic Ames/Kaggle-style housing records with nonlinear price dynamics."""
    neighborhoods = np.array([
        "NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "Gilbert",
        "NridgHt", "Sawyer", "NWAmes", "SawyerW", "BrkSide", "Crawfor",
        "Mitchel", "NoRidge", "Timber", "IDOTRR", "ClearCr", "StoneBr",
    ])
    nb_weights = np.array([
        0.15, 0.10, 0.08, 0.07, 0.06, 0.06,
        0.05, 0.05, 0.05, 0.04, 0.04, 0.04,
        0.04, 0.04, 0.04, 0.03, 0.03, 0.03,
    ])
    nb_effects = {
        "NoRidge": 0.28, "NridgHt": 0.26, "StoneBr": 0.27, "Timber": 0.16,
        "Somerst": 0.15, "Crawfor": 0.13, "ClearCr": 0.11, "CollgCr": 0.10,
        "Gilbert": 0.07, "NWAmes": 0.05, "SawyerW": 0.04, "NAmes": -0.02,
        "Mitchel": -0.03, "Sawyer": -0.08, "BrkSide": -0.10, "Edwards": -0.14,
        "OldTown": -0.16, "IDOTRR": -0.24,
    }

    neighborhood = rng.choice(neighborhoods, size=n_rows, p=nb_weights)
    ms_zoning = rng.choice(["RL", "RM", "FV", "RH", "C (all)"], size=n_rows, p=[0.78, 0.15, 0.04, 0.02, 0.01])
    bldg_type = rng.choice(["1Fam", "TwnhsE", "Duplex", "Twnhs", "2fmCon"], size=n_rows, p=[0.83, 0.08, 0.04, 0.03, 0.02])
    house_style = rng.choice(["1Story", "2Story", "1.5Fin", "SLvl", "SFoyer"], size=n_rows, p=[0.49, 0.31, 0.11, 0.05, 0.04])
    ms_subclass = np.where(house_style == "2Story", 60, np.where(house_style == "1.5Fin", 50, 20))
    ms_subclass = np.where(bldg_type == "TwnhsE", 120, ms_subclass)

    # Quality correlates modestly with neighborhood tier
    nb_tier = np.array([nb_effects[nb] for nb in neighborhood])
    overall_qual = np.clip(np.round(6.0 + nb_tier * 6.5 + rng.normal(0, 1.15, n_rows)), 1, 10).astype(int)
    overall_cond = np.clip(np.round(5.5 + rng.normal(0, 1.05, n_rows)), 1, 9).astype(int)

    yr_sold = rng.choice([2006, 2007, 2008, 2009, 2010], size=n_rows, p=[0.21, 0.22, 0.21, 0.23, 0.13])
    mo_sold = rng.integers(1, 13, size=n_rows)
    year_built = np.clip(np.round(1972 + nb_tier * 60 + rng.normal(0, 24, n_rows)), 1885, 2010).astype(int)
    remod_delta = np.where(rng.random(n_rows) < 0.45, rng.integers(5, 45, size=n_rows), 0)
    year_remod = np.minimum(yr_sold, np.maximum(year_built, year_built + remod_delta))

    lot_area = np.clip(np.round(np.exp(9.1 + rng.normal(0, 0.42, n_rows))), 1500, 55000).astype(int)
    lot_frontage = np.clip(np.round(30 + np.sqrt(lot_area) * 0.42 + rng.normal(0, 9, n_rows)), 21, 180).astype(float)

    first_flr_sf = np.clip(np.round(750 + overall_qual * 85 + rng.normal(0, 210, n_rows)), 400, 3200).astype(int)
    has_second = np.isin(house_style, ["2Story", "1.5Fin"])
    second_flr_sf = np.where(
        has_second,
        np.clip(np.round(first_flr_sf * rng.uniform(0.55, 0.95, n_rows)), 250, 1900),
        0,
    ).astype(int)
    gr_liv_area = first_flr_sf + second_flr_sf

    has_bsmt = rng.random(n_rows) < 0.975
    total_bsmt_sf = np.where(
        has_bsmt,
        np.clip(np.round(first_flr_sf * rng.uniform(0.75, 1.05, n_rows)), 200, 3000),
        0,
    ).astype(int)

    full_bath = np.clip(np.round(1 + (gr_liv_area - 1100) / 850 + rng.normal(0, 0.4, n_rows)), 1, 3).astype(int)
    half_bath = np.where((gr_liv_area > 1450) & (rng.random(n_rows) < 0.48), 1, 0).astype(int)
    bsmt_full_bath = np.where(has_bsmt & (rng.random(n_rows) < 0.40), 1, 0).astype(int)
    bsmt_half_bath = np.where(has_bsmt & (rng.random(n_rows) < 0.06), 1, 0).astype(int)

    bedroom_abv = np.clip(np.round(2 + gr_liv_area / 800 + rng.normal(0, 0.55, n_rows)), 1, 6).astype(int)
    kitchen_abv = np.where(bldg_type == "2fmCon", 2, 1).astype(int)
    tot_rms = np.clip(bedroom_abv + 2 + np.round(gr_liv_area / 650).astype(int), 3, 13)

    garage_cars = np.where(
        rng.random(n_rows) < 0.055,
        0,
        np.clip(np.round(1 + overall_qual * 0.22 + rng.normal(0, 0.5, n_rows)), 1, 4),
    ).astype(int)
    garage_area = np.where(
        garage_cars == 0,
        0,
        np.clip(np.round(garage_cars * 245 + rng.normal(0, 55, n_rows)), 180, 1200),
    ).astype(int)
    garage_yr_blt = np.where(garage_cars == 0, np.nan, year_built.astype(float))

    fireplaces = np.where(overall_qual >= 6, rng.choice([0, 1, 2], size=n_rows, p=[0.30, 0.58, 0.12]), rng.choice([0, 1], size=n_rows, p=[0.75, 0.25]))
    wood_deck_sf = np.where(rng.random(n_rows) < 0.48, np.clip(np.round(rng.exponential(160, n_rows)), 20, 650), 0).astype(int)
    open_porch_sf = np.where(rng.random(n_rows) < 0.55, np.clip(np.round(rng.exponential(75, n_rows)), 10, 400), 0).astype(int)
    pool_area = np.where(rng.random(n_rows) < 0.015, rng.integers(350, 650, size=n_rows), 0).astype(int)

    def map_qual_label(score_arr: np.ndarray) -> np.ndarray:
        return np.where(score_arr >= 8, "Ex", np.where(score_arr >= 6, "Gd", np.where(score_arr >= 4, "TA", "Fa")))

    exter_qual = map_qual_label(overall_qual + rng.normal(0, 0.5, n_rows))
    kitchen_qual = map_qual_label(overall_qual + rng.normal(0, 0.6, n_rows))
    heating_qc = map_qual_label(overall_qual + (year_remod - 1960) / 30.0 + rng.normal(0, 0.7, n_rows))
    bsmt_qual = np.where(has_bsmt, map_qual_label(overall_qual + rng.normal(0, 0.6, n_rows)).astype(object), np.nan)
    fireplace_qu = np.where(fireplaces > 0, map_qual_label(overall_qual + rng.normal(0, 0.8, n_rows)).astype(object), np.nan)

    garage_type_vals = np.where(
        year_built > 1965,
        rng.choice(["Attchd", "BuiltIn", "Detchd"], size=n_rows, p=[0.75, 0.10, 0.15]),
        rng.choice(["Detchd", "Attchd", "CarPort"], size=n_rows, p=[0.65, 0.30, 0.05]),
    ).astype(object)
    garage_type = np.where(garage_cars == 0, np.nan, garage_type_vals)

    garage_finish_vals = np.where(
        overall_qual >= 7,
        rng.choice(["Fin", "RFn", "Unf"], size=n_rows, p=[0.55, 0.35, 0.10]),
        rng.choice(["Unf", "RFn", "Fin"], size=n_rows, p=[0.60, 0.28, 0.12]),
    ).astype(object)
    garage_finish = np.where(garage_cars == 0, np.nan, garage_finish_vals)

    foundation = np.where(year_built >= 1985, "PConc", np.where(year_built >= 1945, "CBlock", "BrkTil"))
    central_air = np.where((year_built >= 1960) | (overall_qual >= 5), "Y", "N")
    exterior_1st = rng.choice(["VinylSd", "HdBoard", "MetalSd", "Wd Sdng", "Plywood", "BrkFace"], size=n_rows, p=[0.36, 0.16, 0.15, 0.14, 0.10, 0.09])
    sale_type = rng.choice(["WD", "New", "COD", "ConLD"], size=n_rows, p=[0.87, 0.08, 0.03, 0.02])
    sale_condition = np.where(sale_type == "New", "Partial", rng.choice(["Normal", "Abnorml", "Family"], size=n_rows, p=[0.85, 0.10, 0.05]))

    # Inject realistic missingness in LotFrontage (~17%) and minor random missingness
    lot_frontage[rng.random(n_rows) < 0.17] = np.nan
    ms_zoning = ms_zoning.astype(object)
    if not is_train:
        ms_zoning[rng.random(n_rows) < 0.003] = np.nan

    df = pd.DataFrame({
        "Id": np.arange(start_id, start_id + n_rows),
        "MSSubClass": ms_subclass,
        "MSZoning": ms_zoning,
        "LotFrontage": lot_frontage,
        "LotArea": lot_area,
        "Neighborhood": neighborhood,
        "BldgType": bldg_type,
        "HouseStyle": house_style,
        "OverallQual": overall_qual,
        "OverallCond": overall_cond,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remod,
        "Exterior1st": exterior_1st,
        "ExterQual": exter_qual,
        "Foundation": foundation,
        "BsmtQual": bsmt_qual,
        "TotalBsmtSF": total_bsmt_sf,
        "HeatingQC": heating_qc,
        "CentralAir": central_air,
        "1stFlrSF": first_flr_sf,
        "2ndFlrSF": second_flr_sf,
        "GrLivArea": gr_liv_area,
        "BsmtFullBath": bsmt_full_bath,
        "BsmtHalfBath": bsmt_half_bath,
        "FullBath": full_bath,
        "HalfBath": half_bath,
        "BedroomAbvGr": bedroom_abv,
        "KitchenAbvGr": kitchen_abv,
        "KitchenQual": kitchen_qual,
        "TotRmsAbvGrd": tot_rms,
        "Fireplaces": fireplaces,
        "FireplaceQu": fireplace_qu,
        "GarageType": garage_type,
        "GarageYrBlt": garage_yr_blt,
        "GarageFinish": garage_finish,
        "GarageCars": garage_cars,
        "GarageArea": garage_area,
        "WoodDeckSF": wood_deck_sf,
        "OpenPorchSF": open_porch_sf,
        "PoolArea": pool_area,
        "MoSold": mo_sold,
        "YrSold": yr_sold,
        "SaleType": sale_type,
        "SaleCondition": sale_condition,
    })

    if is_train:
        qual_map = {"Ex": 0.09, "Gd": 0.04, "TA": 0.0, "Fa": -0.05}
        k_eff = df["KitchenQual"].map(qual_map).fillna(0.0).to_numpy()
        e_eff = df["ExterQual"].map(qual_map).fillna(0.0).to_numpy()
        age = np.maximum(0, df["YrSold"].to_numpy() - df["YearRemodAdd"].to_numpy())
        total_sf = df["GrLivArea"].to_numpy() + 0.55 * df["TotalBsmtSF"].to_numpy()
        total_bath = (
            df["FullBath"].to_numpy()
            + 0.5 * df["HalfBath"].to_numpy()
            + df["BsmtFullBath"].to_numpy()
            + 0.5 * df["BsmtHalfBath"].to_numpy()
        )
        air_eff = np.where(df["CentralAir"] == "Y", 0.05, -0.04)

        log_price = (
            10.55
            + 0.095 * df["OverallQual"].to_numpy()
            + 0.018 * (df["OverallCond"].to_numpy() - 5)
            + 0.34 * np.log1p(total_sf / 1000.0)
            + 0.00018 * df["GrLivArea"].to_numpy()
            + 0.065 * np.log1p(df["LotArea"].to_numpy() / 5000.0)
            + 0.035 * total_bath
            + 0.045 * df["GarageCars"].to_numpy()
            + 0.00015 * df["GarageArea"].to_numpy()
            + 0.03 * np.minimum(df["Fireplaces"].to_numpy(), 2)
            + 0.00012 * (df["WoodDeckSF"].to_numpy() + df["OpenPorchSF"].to_numpy())
            - 0.0028 * age
            + nb_tier
            + k_eff
            + e_eff
            + air_eff
            + 0.008 * (df["OverallQual"].to_numpy() * (df["GrLivArea"].to_numpy() / 1000.0))
            + rng.normal(0, 0.085, n_rows)
        )
        sale_price = np.round(np.exp(log_price), -2).astype(int)

        # Inject 2 classic high-GrLivArea low-price outliers similar to Ames Housing for EDA insight
        if n_rows >= 500:
            outlier_idx = [125, 480]
            df.loc[outlier_idx, "GrLivArea"] = [4476, 4676]
            df.loc[outlier_idx, "1stFlrSF"] = [2524, 2400]
            df.loc[outlier_idx, "2ndFlrSF"] = [1952, 2276]
            sale_price[outlier_idx] = [184750, 160000]

        df["SalePrice"] = sale_price

    return df


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_datasets(data_dir: Path = DATA_DIR, seed: int = 42) -> Tuple[Path, Path, bool]:
    """Ensure `train.csv` and `test.csv` exist; generate synthetic ones if none are found.

    Returns (train_path, test_path, is_synthetic).
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / ".synthetic_meta.json"
    train_path, test_path = find_dataset_files(data_dir)
    if train_path is not None and test_path is not None:
        is_synth = False
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                is_synth = meta.get("train_sha256") == _file_sha256(train_path)
            except Exception:
                is_synth = False
        return train_path, test_path, is_synth

    if train_path is not None and test_path is None:
        # Single CSV found: split 80/20 into train.csv and test.csv inside data/
        full_df = pd.read_csv(train_path)
        target_col = detect_target_column(full_df)
        train_df = full_df.sample(frac=0.8, random_state=seed)
        test_df = full_df.drop(train_df.index).drop(columns=[target_col])
        out_train = data_dir / "train.csv"
        out_test = data_dir / "test.csv"
        train_df.to_csv(out_train, index=False)
        test_df.to_csv(out_test, index=False)
        if meta_path.exists():
            meta_path.unlink()
        return out_train, out_test, False

    rng = np.random.default_rng(seed)
    train_df = _generate_housing_frame(n_rows=1460, start_id=1, rng=rng, is_train=True)
    test_df = _generate_housing_frame(n_rows=1459, start_id=1461, rng=rng, is_train=False)

    out_train = data_dir / "train.csv"
    out_test = data_dir / "test.csv"
    train_df.to_csv(out_train, index=False)
    test_df.to_csv(out_test, index=False)
    meta_path.write_text(json.dumps({"train_sha256": _file_sha256(out_train)}), encoding="utf-8")
    return out_train, out_test, True


if __name__ == "__main__":
    tr, te, synthetic = ensure_datasets()
    kind = "SYNTHETIC (temporary fallback)" if synthetic else "EXISTING CSV"
    print(f"Dataset ready [{kind}]: train={tr} ({pd.read_csv(tr).shape}), test={te} ({pd.read_csv(te).shape})")

