"""Data cleaning and the scikit-learn preprocessing pipeline.

Two stages:
1. clean_data()      - row-level cleaning done once before training (duplicates,
                       invalid values, unknown categories, missing targets).
2. build_preprocessor() - imputation, outlier clipping, scaling and one-hot
                       encoding, packaged so it is saved *inside* the model and
                       applied identically at prediction time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (CATEGORICAL_COLS, CATEGORICAL_SPECS, FEATURE_COLS, ID_COLUMN, LABELS,
                     NUMERIC_COLS, SPEC, TARGET)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] percentile learned on training data."""

    def __init__(self, lower=1.0, upper=99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanpercentile(X, self.lower, axis=0)
        self.high_ = np.nanpercentile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return None if input_features is None else np.asarray(input_features, dtype=object)


def clean_data(df: pd.DataFrame):
    """Return (clean_df, report). The report is shown in the project write-up."""
    df = df.copy()
    report = {"rows_raw": int(len(df))}

    n = len(df)
    df = df.drop_duplicates()
    report["duplicate_rows_removed"] = int(n - len(df))

    if ID_COLUMN in df.columns:
        df = df.drop(columns=ID_COLUMN)

    n = len(df)
    df = df[df[TARGET].isin(LABELS)]
    report["rows_without_valid_target_removed"] = int(n - len(df))

    invalid = 0
    for col in NUMERIC_COLS:
        s = pd.to_numeric(df[col], errors="coerce")
        bad = s.notna() & ((s < SPEC[col]["min"]) | (s > SPEC[col]["max"]))
        invalid += int(bad.sum())
        df[col] = s.mask(bad)  # impossible value -> treated as missing
    report["impossible_values_set_to_missing"] = invalid

    unknown = 0
    for col, spec in CATEGORICAL_SPECS.items():
        ok = df[col].isin(spec["options"])
        unknown += int((df[col].notna() & ~ok).sum())
        df[col] = df[col].where(ok)
    report["unknown_categories_set_to_missing"] = unknown

    report["missing_cells_to_impute"] = int(df[FEATURE_COLS].isna().sum().sum())
    report["rows_clean"] = int(len(df))
    return df.reset_index(drop=True), report


def validate_input(df: pd.DataFrame):
    """Make user-supplied data (e.g. an uploaded CSV) safe for the model.

    Missing columns are added as empty, out-of-range numbers and unknown
    categories become missing - the pipeline then imputes them.
    """
    df = df.copy()
    report = {"missing_columns": [], "out_of_range_values": 0, "unknown_categories": 0}
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = np.nan
            report["missing_columns"].append(col)
    for col in NUMERIC_COLS:
        s = pd.to_numeric(df[col], errors="coerce")
        bad = s.notna() & ((s < SPEC[col]["min"]) | (s > SPEC[col]["max"]))
        report["out_of_range_values"] += int(bad.sum())
        df[col] = s.mask(bad)
    for col, spec in CATEGORICAL_SPECS.items():
        s = df[col].astype(object)
        ok = s.isin(spec["options"])
        report["unknown_categories"] += int((s.notna() & ~ok).sum())
        df[col] = s.where(ok, np.nan)
    return df[FEATURE_COLS], report


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip_outliers", Winsorizer(1.0, 99.0)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_COLS), ("cat", categorical, CATEGORICAL_COLS)],
        sparse_threshold=0.0,
    )


def make_pipeline(classifier) -> Pipeline:
    """Preprocessing + classifier as one object (this is what gets saved)."""
    return Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
