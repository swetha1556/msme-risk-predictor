"""Basic tests for the pipeline.  Run with:  python -m pytest -q   (or: python tests/test_core.py)"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.config import (FEATURE_COLS, LABEL_TO_ID, LABELS, NUMERIC_COLS, PRESETS, SPEC,  # noqa: E402
                        TARGET, preset_values)
from src.generate_data import generate  # noqa: E402
from src.predict import predict_batch, predict_one  # noqa: E402
from src.preprocess import clean_data, make_pipeline, validate_input  # noqa: E402
from src.recommend import generate_recommendations  # noqa: E402


@lru_cache(maxsize=1)
def _trained():
    raw = generate(2000, seed=1)
    df, report = clean_data(raw)
    model = make_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced"))
    model.fit(df[FEATURE_COLS], df[TARGET].map(LABEL_TO_ID))
    return model, raw, df, report


def test_generator_shape_and_classes():
    raw = _trained()[1]
    assert set(FEATURE_COLS + [TARGET, "msme_id"]).issubset(raw.columns)
    assert set(raw[TARGET].unique()) == set(LABELS)
    assert raw[FEATURE_COLS].isna().any().any()  # deliberately messy


def test_cleaning_removes_problems():
    _, raw, df, report = _trained()
    assert report["duplicate_rows_removed"] > 0
    assert len(df) == report["rows_clean"] == 2000
    for col in NUMERIC_COLS:
        s = df[col].dropna()
        assert s.between(SPEC[col]["min"], SPEC[col]["max"]).all(), col
    assert df[TARGET].isin(LABELS).all()


def test_predict_one_returns_valid_probabilities():
    model = _trained()[0]
    out = predict_one(model, preset_values("Average business"))
    assert out["label"] in LABELS
    assert abs(sum(out["proba"].values()) - 1) < 1e-6
    assert 0 <= out["risk_index"] <= 100


def test_healthy_scores_lower_than_struggling():
    model = _trained()[0]
    healthy = predict_one(model, preset_values("Healthy business"))
    struggling = predict_one(model, preset_values("Struggling business"))
    assert healthy["risk_index"] < struggling["risk_index"]
    assert healthy["label"] == "Low" and struggling["label"] == "High"


def test_batch_handles_bad_input():
    model = _trained()[0]
    df = pd.DataFrame([preset_values(n) for n in PRESETS])
    df.loc[0, "debt_to_equity"] = 999          # out of range
    df.loc[1, "sector"] = "Spaceships"         # unknown category
    df = df.drop(columns=["current_ratio"])    # missing column
    out, report = predict_batch(model, df)
    assert report["missing_columns"] == ["current_ratio"]
    assert report["out_of_range_values"] == 1 and report["unknown_categories"] == 1
    assert out["predicted_risk"].isin(LABELS).all() and len(out) == 3


def test_validate_input_keeps_feature_order():
    X, _ = validate_input(pd.DataFrame({"sector": ["Services"]}))
    assert list(X.columns) == FEATURE_COLS


def test_recommendations_are_ranked_and_consistent():
    model = _trained()[0]
    result = generate_recommendations(model, preset_values("Struggling business"))
    recs = result["recommendations"]
    assert recs, "a struggling business must get recommendations"
    actionable = [r for r in recs if r["delta"] is not None]
    assert [r["delta"] for r in actionable] == sorted((r["delta"] for r in actionable), reverse=True)
    assert all(r["delta"] is None for r in recs[len(actionable):])  # external factors last
    assert 95 <= sum(r["share"] or 0 for r in actionable) <= 105
    assert result["combined"]["index_after"] < result["combined"]["index_before"]
    healthy = generate_recommendations(model, preset_values("Healthy business"))
    assert len(healthy["recommendations"]) < len(recs) and healthy["strengths"]


if __name__ == "__main__":  # run without pytest
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
