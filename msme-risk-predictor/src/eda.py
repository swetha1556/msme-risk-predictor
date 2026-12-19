"""Exploratory data analysis plots (saved to reports/). Useful for the project report.

Usage:  python -m src.eda
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import (DATA_PATH, DISPLAY_NAMES, FEATURE_COLS, LABELS, NUMERIC_COLS,  # noqa: E402
                     REPORT_DIR, TARGET)
from .preprocess import clean_data  # noqa: E402

COLORS = {"Low": "#2E9E6B", "Medium": "#E8A33D", "High": "#D64545"}


def make_plots(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. class distribution
    counts = clean[TARGET].value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.bar(LABELS, counts.values, color=[COLORS[l] for l in LABELS])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}\n({v / counts.sum():.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("Risk class distribution")
    ax.set_ylabel("Number of MSMEs")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. missing values in the raw data
    miss = raw[FEATURE_COLS].isna().mean().mul(100).sort_values()
    miss = miss[miss > 0]
    if len(miss):
        fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(miss) + 1.4))
        ax.barh([DISPLAY_NAMES[c] for c in miss.index], miss.values, color="#4C78A8")
        ax.set_xlabel("Missing values (%)")
        ax.set_title("Missing data in the raw dataset")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "eda_missing_values.png", dpi=150)
        plt.close(fig)

    # 3. correlation heat-map
    corr = clean[NUMERIC_COLS].corr()
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    names = [DISPLAY_NAMES[c] for c in corr.columns]
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("Correlation between numeric indicators")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "eda_correlation.png", dpi=150)
    plt.close(fig)

    # 4. key indicators by risk class
    key = ["debt_to_equity", "net_profit_margin_pct", "current_ratio",
           "loan_overdue_days", "cash_reserve_months", "revenue_growth_pct"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.ravel(), key):
        data = [clean.loc[clean[TARGET] == l, col].dropna() for l in LABELS]
        box = ax.boxplot(data, patch_artist=True, showfliers=False)
        for patch, l in zip(box["boxes"], LABELS):
            patch.set_facecolor(COLORS[l])
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(LABELS) + 1))
        ax.set_xticklabels(LABELS)
        ax.set_title(DISPLAY_NAMES[col], fontsize=10)
    fig.suptitle("Key indicators by risk class")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "eda_key_indicators.png", dpi=150)
    plt.close(fig)


def main():
    raw = pd.read_csv(DATA_PATH)
    clean, _ = clean_data(raw)
    make_plots(raw, clean)
    print(f"EDA plots saved in {REPORT_DIR}")


if __name__ == "__main__":
    main()
