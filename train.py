"""Train, compare and select the best machine-learning model.

Workflow
  1. load / generate data  2. clean  3. stratified train/test split
  4. compare several algorithms with 5-fold cross-validation (training data only)
  5. pick the best by cross-validated macro F1, tune its hyper-parameters
  6. evaluate once on the untouched test set (Accuracy, Precision, Recall, F1)
  7. save model + metadata + plots

Usage (from the project root):
    python -m src.train                # full run
    python -m src.train --fast         # quick run: 3 models, no tuning
    python -m src.train --regenerate   # rebuild the synthetic dataset first
"""
import argparse
import json
import time
import warnings
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,  # noqa: E402
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from .config import (COMPARISON_PATH, DATA_DIR, DATA_PATH, DISPLAY_NAMES, FEATURE_COLS,  # noqa: E402
                     LABEL_TO_ID, LABELS, META_PATH, MODEL_DIR, MODEL_PATH, RANDOM_STATE,
                     REPORT_DIR, TARGET)
from .generate_data import generate  # noqa: E402
from .preprocess import clean_data, make_pipeline  # noqa: E402

RS = RANDOM_STATE
SCORING = {"accuracy": "accuracy", "precision": "precision_macro",
           "recall": "recall_macro", "f1": "f1_macro"}

PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.05, 0.1, 0.5, 1, 2, 5, 10]},
    "Decision Tree": {"clf__max_depth": [4, 6, 8, 10], "clf__min_samples_leaf": [5, 10, 20]},
    "K-Nearest Neighbors": {"clf__n_neighbors": [5, 9, 15, 25, 35]},
    "SVM (RBF)": {"clf__C": [0.5, 1, 2, 5, 10], "clf__gamma": ["scale", 0.01, 0.03]},
    "Random Forest": {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [None, 10, 16],
                      "clf__min_samples_leaf": [1, 2, 4], "clf__max_features": ["sqrt", 0.5]},
    "Gradient Boosting": {"clf__n_estimators": [100, 150, 250],
                          "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
                          "clf__max_depth": [2, 3, 4], "clf__subsample": [0.7, 0.85, 1.0]},
}


def get_models(fast: bool = False) -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=10,
                                                class_weight="balanced", random_state=RS),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "Naive Bayes": GaussianNB(),
        "SVM (RBF)": SVC(C=2.0, probability=True, class_weight="balanced", random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=RS),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                                        max_depth=3, random_state=RS),
    }
    try:  # optional: pip install xgboost
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08,
                                          subsample=0.9, colsample_bytree=0.9,
                                          eval_metric="mlogloss", random_state=RS, n_jobs=-1)
        PARAM_GRIDS.setdefault("XGBoost", {"clf__n_estimators": [150, 250, 400],
                                           "clf__max_depth": [3, 4, 6],
                                           "clf__learning_rate": [0.03, 0.06, 0.1]})
    except Exception:
        pass
    if fast:
        keep = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
        models = {k: v for k, v in models.items() if k in keep}
    return models


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, average="macro", zero_division=0),
        "f1": f1_score(y, pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y, pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
    }
    try:
        out["roc_auc_ovr"] = roc_auc_score(y, model.predict_proba(X), multi_class="ovr",
                                           average="macro")
    except Exception:
        out["roc_auc_ovr"] = float("nan")
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


# ----------------------------------------------------------------------------- plots
def plot_model_comparison(comp: pd.DataFrame, path):
    d = comp.sort_values("cv_f1")
    fig, ax = plt.subplots(figsize=(8, 0.65 * len(d) + 1.6))
    y, h = np.arange(len(d)), 0.38
    ax.barh(y - h / 2, d["cv_f1"], h, label="5-fold cross-validation F1 (training data)", color="#4C78A8")
    ax.barh(y + h / 2, d["test_f1"], h, label="Hold-out test F1", color="#F58518")
    for i, (a, b) in enumerate(zip(d["cv_f1"], d["test_f1"])):
        ax.text(a + 0.003, i - h / 2, f"{a:.3f}", va="center", fontsize=8)
        ax.text(b + 0.003, i + h / 2, f"{b:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(d["model"])
    lo = max(0.0, np.floor((min(d["cv_f1"].min(), d["test_f1"].min()) - 0.05) * 10) / 10)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("Macro F1-score")
    ax.set_title("Model comparison (higher is better)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Actual risk")
    ax.set_title(title)
    row_sum = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / row_sum[i, 0]:.0%})", ha="center",
                    va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, path, top=12):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(d) + 1.4))
    ax.barh([DISPLAY_NAMES[f] for f in d["feature"]], d["importance"], color="#4C78A8")
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
    ax.set_title("What drives the risk prediction (permutation importance)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(n_samples: int = 6000, fast: bool = False, regenerate: bool = False, verbose: bool = True):
    def log(*a):
        if verbose:
            print(*a, flush=True)

    warnings.filterwarnings("ignore")
    for d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1-2. data
    if regenerate or not DATA_PATH.exists():
        log(f"[1/6] Generating synthetic dataset ({n_samples} MSMEs) ...")
        generate(n_samples).to_csv(DATA_PATH, index=False)
    else:
        log(f"[1/6] Using existing dataset {DATA_PATH.name}")
    raw = pd.read_csv(DATA_PATH)
    df, cleaning = clean_data(raw)
    log("[2/6] Cleaning report:", json.dumps(cleaning))
    if not fast:
        try:
            from .eda import make_plots
            make_plots(raw, df)
        except Exception as exc:  # plots are a bonus - never block training
            log("      (EDA plots skipped:", exc, ")")

    X, y = df[FEATURE_COLS], df[TARGET].map(LABEL_TO_ID)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RS)
    log(f"[3/6] Split: {len(X_train)} train / {len(X_test)} test rows")

    # 4. compare algorithms
    log("[4/6] Comparing algorithms (5-fold CV on training data, then test set) ...")
    cv = StratifiedKFold(5 if not fast else 3, shuffle=True, random_state=RS)
    rows, fitted = [], {}
    for name, est in get_models(fast).items():
        t0 = time.time()
        try:
            pipe = make_pipeline(est)
            scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
            pipe.fit(X_train, y_train)
            test = evaluate(pipe, X_test, y_test)
        except Exception as exc:
            log(f"      {name:<22} skipped ({exc})")
            continue
        fitted[name] = pipe
        row = {"model": name}
        row.update({f"cv_{k}": float(np.mean(scores[f"test_{k}"])) for k in SCORING})
        row["cv_f1_std"] = float(np.std(scores["test_f1"]))
        row.update({f"test_{k}": float(test[k]) for k in ("accuracy", "precision", "recall", "f1")})
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        log(f"      {name:<22} CV F1 {row['cv_f1']:.3f} | test F1 {row['test_f1']:.3f} "
            f"| test acc {row['test_accuracy']:.3f} ({row['seconds']}s)")

    comp = pd.DataFrame(rows).sort_values("cv_f1", ascending=False).reset_index(drop=True)
    comp.round(4).to_csv(COMPARISON_PATH, index=False)

    # 5. choose + tune (selection uses cross-validation only, never the test set)
    best_name = comp.loc[0, "model"]
    log(f"[5/6] Best by cross-validated F1: {best_name}")
    best_params = {}
    if not fast and best_name in PARAM_GRIDS:
        grid = PARAM_GRIDS[best_name]
        size = int(np.prod([len(v) for v in grid.values()]))
        search = RandomizedSearchCV(
            make_pipeline(clone(get_models()[best_name])), grid, n_iter=min(12, size),
            scoring="f1_macro", cv=StratifiedKFold(3, shuffle=True, random_state=RS),
            random_state=RS, n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        final = search.best_estimator_
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        log(f"      tuned parameters: {best_params} (CV F1 {search.best_score_:.3f})")
    else:
        final = fitted[best_name]

    # 6. final evaluation on the untouched test set
    pred = final.predict(X_test)
    metrics = evaluate(final, X_test, y_test)
    per_class = classification_report(y_test, pred, target_names=LABELS,
                                      output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, pred)
    log("[6/6] FINAL TEST-SET RESULTS "
        f"-> accuracy {metrics['accuracy']:.3f} | precision {metrics['precision']:.3f} | "
        f"recall {metrics['recall']:.3f} | F1 {metrics['f1']:.3f}")

    imp = permutation_importance(final, X_test, y_test, scoring="f1_macro",
                                 n_repeats=3 if fast else 8, random_state=RS, n_jobs=1)
    importance = (pd.DataFrame({"feature": FEATURE_COLS, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    plot_model_comparison(comp, REPORT_DIR / "model_comparison.png")
    plot_confusion(cm, REPORT_DIR / "confusion_matrix.png", f"{best_name} - test set")
    plot_importance(importance, REPORT_DIR / "feature_importance.png")

    joblib.dump(final, MODEL_PATH, compress=3)
    meta = {
        "best_model": best_name,
        "best_params": best_params,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "fast_mode": fast,
        "data_source": "synthetic (src/generate_data.py)",
        "n_rows_raw": cleaning["rows_raw"],
        "n_rows_clean": cleaning["rows_clean"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cleaning_report": cleaning,
        "metrics": metrics,
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": LABELS,
        "feature_importance": importance.round(5).to_dict(orient="records"),
    }
    with open(META_PATH, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(meta), fh, indent=2)
    log(f"Saved model -> {MODEL_PATH}\nSaved metadata -> {META_PATH}\nSaved plots -> {REPORT_DIR}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train the MSME risk model")
    parser.add_argument("--fast", action="store_true", help="3 models, 3-fold CV, no tuning")
    parser.add_argument("--regenerate", action="store_true", help="rebuild the synthetic dataset")
    parser.add_argument("--n", type=int, default=6000, help="rows to generate with --regenerate")
    args = parser.parse_args()
    run(n_samples=args.n, fast=args.fast, regenerate=args.regenerate)


if __name__ == "__main__":
    main()
