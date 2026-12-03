"""Phase 1: Exploratory Data Analysis (EDA) for House Price Regression."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_setup import detect_target_column, ensure_datasets

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def run_eda() -> dict:
    """Run full EDA on training and test datasets and save visual diagnostics."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    train_path, test_path, is_synthetic = ensure_datasets()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    target_col = detect_target_column(train_df)

    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Dimensions, types, duplicates
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = train_df.select_dtypes(exclude=[np.number]).columns.tolist()
    dup_train = int(train_df.duplicated().sum())
    dup_test = int(test_df.duplicated().sum())

    # 2. Missing value percentages
    missing_pct = (train_df.isna().mean() * 100.0).sort_values(ascending=False)
    missing_nonzero = missing_pct[missing_pct > 0]

    # 3. Target skewness & summary stats
    target = train_df[target_col].dropna()
    raw_skew = float(target.skew())
    log_skew = float(np.log1p(target).skew()) if (target > -1).all() else float("nan")
    target_stats = target.describe().to_dict()

    # 4. Correlations & IQR/z-score outliers
    feature_num_cols = [c for c in num_cols if c not in {target_col, "Id", "id"}]
    corr_with_target = (
        train_df[feature_num_cols + [target_col]]
        .corr(numeric_only=True)[target_col]
        .drop(target_col)
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    q1, q3 = target.quantile(0.25), target.quantile(0.75)
    iqr = q3 - q1
    upper_fence = float(q3 + 1.5 * iqr)
    n_target_outliers = int((target > upper_fence).sum())

    # Detect high-area low-price outliers if GrLivArea exists
    area_outliers_count = 0
    if "GrLivArea" in train_df.columns:
        area_outliers = train_df[(train_df["GrLivArea"] > 4000) & (train_df[target_col] < 300000)]
        area_outliers_count = int(len(area_outliers))

    # --- Plot 1: Target distribution (raw vs log1p) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(target, kde=True, bins=40, ax=axes[0], color="#2b6cb0")
    axes[0].set_title(f"{target_col} Distribution (Skewness = {raw_skew:.3f})")
    axes[0].set_xlabel(target_col)

    if (target > -1).all():
        sns.histplot(np.log1p(target), kde=True, bins=40, ax=axes[1], color="#2f855a")
        axes[1].set_title(f"log1p({target_col}) Distribution (Skewness = {log_skew:.3f})")
        axes[1].set_xlabel(f"log1p({target_col})")
    else:
        axes[1].text(0.5, 0.5, "Non-positive target values present", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Missing values ---
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * max(len(missing_nonzero), 1))))
    if len(missing_nonzero) > 0:
        top_missing = missing_nonzero.head(20).iloc[::-1]
        bars = ax.barh(top_missing.index, top_missing.values, color="#dd6b20")
        ax.set_xlabel("Missing Values (%)")
        ax.set_title("Missing Value Percentage by Column (Train Set)")
        for bar, val in zip(bars, top_missing.values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, max(top_missing.values) * 1.15)
    else:
        ax.text(0.5, 0.5, "No missing values detected in training dataset.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "missing_values.png", dpi=150)
    plt.close(fig)

    # --- Plot 3: Correlation heatmap ---
    top_corr_cols = corr_with_target.head(12).index.tolist() + [target_col]
    corr_matrix = train_df[top_corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(f"Top Numeric Feature Correlations with {target_col}")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: Top features vs. target ---
    top_4 = corr_with_target.head(4).index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.ravel()
    for i, col in enumerate(top_4):
        ax = axes[i]
        unique_cnt = train_df[col].nunique(dropna=True)
        if unique_cnt <= 15:
            sns.boxplot(data=train_df, x=col, y=target_col, ax=ax, color="#63b3ed")
            ax.set_title(f"{col} vs {target_col} (r = {corr_with_target[col]:.3f})")
        else:
            sns.scatterplot(data=train_df, x=col, y=target_col, alpha=0.55, s=28, ax=ax, color="#3182ce")
            if col == "GrLivArea" and area_outliers_count > 0:
                out_df = train_df[(train_df["GrLivArea"] > 4000) & (train_df[target_col] < 300000)]
                ax.scatter(out_df[col], out_df[target_col], color="#e53e3e", s=70, label="High-area/low-price outliers", zorder=5)
                ax.legend()
            ax.set_title(f"{col} vs {target_col} (r = {corr_with_target[col]:.3f})")
    for j in range(len(top_4), 4):
        axes[j].set_axis_off()
    plt.suptitle(f"Top Correlated Features vs {target_col}", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "top_features_vs_target.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "is_synthetic": is_synthetic,
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "target_col": target_col,
        "num_features": len(feature_num_cols),
        "cat_features": len(cat_cols),
        "duplicate_train_rows": dup_train,
        "duplicate_test_rows": dup_test,
        "missing_columns_count": int(len(missing_nonzero)),
        "missing_top5": {k: round(float(v), 2) for k, v in missing_nonzero.head(5).items()},
        "target_stats": {k: round(float(v), 2) for k, v in target_stats.items()},
        "target_skew_raw": round(raw_skew, 4),
        "target_skew_log1p": round(log_skew, 4) if not np.isnan(log_skew) else None,
        "target_iqr_upper_outliers": n_target_outliers,
        "grlivarea_lowprice_outliers": area_outliers_count,
        "top_correlations": {k: round(float(v), 4) for k, v in corr_with_target.head(8).items()},
    }

    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Phase 1: EDA Summary ===")
    print(f"Dataset source : {'Synthetic fallback' if is_synthetic else 'Real CSV'}")
    print(f"Train shape    : {train_df.shape} | Test shape: {test_df.shape}")
    print(f"Target column  : {target_col}")
    print(f"Feature types  : {len(feature_num_cols)} numeric, {len(cat_cols)} categorical")
    print(f"Duplicates     : train={dup_train}, test={dup_test}")
    print(f"Missing cols   : {len(missing_nonzero)} columns with missing values")
    if len(missing_nonzero) > 0:
        print("  Top missing  : " + ", ".join(f"{k} ({v:.1f}%)" for k, v in missing_nonzero.head(5).items()))
    print(
        f"Target stats   : min={target_stats['min']:,.0f}, median={target_stats['50%']:,.0f}, "
        f"mean={target_stats['mean']:,.0f}, max={target_stats['max']:,.0f}"
    )
    print(f"Target skew    : raw={raw_skew:.3f} -> log1p={log_skew:.3f}")
    print(
        f"Outliers       : {n_target_outliers} upper-IQR target outliers (>{upper_fence:,.0f}); "
        f"{area_outliers_count} high-GrLivArea (>4000 sf) & low-price (<$300k) anomalies"
    )
    print("Top correlated : " + ", ".join(f"{k} ({v:.3f})" for k, v in corr_with_target.head(5).items()))
    print(f"Saved EDA plots to {OUTPUTS_DIR}")
    return summary


if __name__ == "__main__":
    run_eda()
