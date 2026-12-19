"""Loading the trained model and making predictions."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import FEATURE_COLS, LABELS, META_PATH, MODEL_PATH, RISK_WEIGHTS
from .preprocess import validate_input


def load_metadata() -> dict:
    with open(META_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def load_model():
    """Load the saved pipeline. Raises if missing or built with another scikit-learn version."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("No trained model found - run `python -m src.train` first.")
    meta = load_metadata()
    if meta.get("sklearn_version") != sklearn.__version__:
        raise RuntimeError(
            f"Model was trained with scikit-learn {meta.get('sklearn_version')}, "
            f"but {sklearn.__version__} is installed - retrain with `python -m src.train`."
        )
    return joblib.load(MODEL_PATH)


def _risk_index(proba) -> float:
    """0 (safe) - 100 (very risky): probability-weighted risk class."""
    return float(100.0 * np.dot(proba, RISK_WEIGHTS))


def predict_one(model, values: dict) -> dict:
    row = {c: values.get(c, np.nan) for c in FEATURE_COLS}
    proba = model.predict_proba(pd.DataFrame([row], columns=FEATURE_COLS))[0]
    top = int(np.argmax(proba))
    return {
        "label": LABELS[top],
        "confidence": float(proba[top]),
        "proba": {name: float(p) for name, p in zip(LABELS, proba)},
        "risk_index": _risk_index(proba),
        # log-odds of High vs Low: keeps changing even when probabilities saturate at 0 / 1,
        # which makes it a better yardstick for ranking what-if changes
        "risk_logit": float(np.log(max(proba[-1], 1e-300)) - np.log(max(proba[0], 1e-300))),
    }


def predict_batch(model, df: pd.DataFrame):
    """Predict for many rows. Returns (results_df, validation_report)."""
    X, report = validate_input(df)
    proba = model.predict_proba(X)
    out = df.copy()
    out["predicted_risk"] = [LABELS[i] for i in proba.argmax(axis=1)]
    for i, name in enumerate(LABELS):
        out[f"prob_{name.lower()}_pct"] = (proba[:, i] * 100).round(1)
    out["risk_index"] = (proba @ np.array(RISK_WEIGHTS) * 100).round(1)
    return out, report
