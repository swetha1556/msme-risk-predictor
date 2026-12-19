# MSME Business Risk Prediction & Recommendation System

A machine-learning web app that predicts the **business risk level (Low / Medium / High)** of a Micro, Small or
Medium Enterprise from its financial, operational and market indicators, and then tells the owner **what to fix
first** to bring the risk down.

Built entirely with free, open-source tools: Python, pandas, scikit-learn, matplotlib and Streamlit.

---

## Features

| Area | What it does |
|---|---|
| **Data** | 20 numeric + 2 categorical indicators (financial, operational, market). Synthetic generator included; swap in real data with the same columns. |
| **Preprocessing** | Duplicate removal, invalid-value handling, median / most-frequent imputation, outlier clipping, scaling, one-hot encoding - all packaged inside the saved model. |
| **Model selection** | Compares Logistic Regression, Decision Tree, KNN, Naive Bayes, SVM, Random Forest, Gradient Boosting (+ XGBoost if installed) with 5-fold CV, tunes the winner, evaluates once on a hold-out test set. |
| **Metrics** | Accuracy, Precision, Recall, F1-score (macro) + per-class report, confusion matrix, ROC-AUC. |
| **Recommendations** | Rule-based thresholds flag problems; the trained model then runs "what-if" simulations to rank which fix reduces risk most. |
| **Web app** | Live risk assessment, batch CSV scoring, model-performance dashboard. |

## How it fits together

```
 raw MSME data ──► clean_data() ──► train/test split
                                        │
        ┌───────────────────────────────┤
        ▼                               ▼
 5-fold CV on 7+ algorithms      (test set kept untouched)
        │
        ▼
 best by CV macro-F1 ──► hyper-parameter tuning ──► final test evaluation
        │
        ▼
 models/best_model.joblib  (preprocessing + classifier in one pipeline)
        │
        ▼
 Streamlit app ──► risk level + probabilities ──► what-if recommendations
```

## Quick start

```bash
# 1. get the code and create a virtual environment
cd msme-risk-predictor
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. (re)train the model with YOUR library versions  (~1 minute)
python -m src.train

# 4. launch the web app
streamlit run app.py
```

Other commands:

```bash
python -m src.train --fast          # quick run (3 models, no tuning)
python -m src.train --regenerate    # rebuild the synthetic dataset first
python -m src.eda                   # exploratory plots -> reports/eda_*.png
python -m pytest -q                 # run the tests (pip install -r requirements-dev.txt)
```

> A trained model is already included in `models/`. If your scikit-learn version differs, the app notices and
> trains a quick replacement on first launch - but running `python -m src.train` yourself is cleaner.

## Project structure

```
msme-risk-predictor/
├── app.py                  # Streamlit web app
├── requirements.txt
├── Dockerfile
├── DEPLOYMENT.md           # free hosting guide (read this!)
├── docs/REPORT_GUIDE.md    # report outline + viva Q&A
├── src/
│   ├── config.py           # feature definitions, valid ranges, presets (single source of truth)
│   ├── generate_data.py    # synthetic dataset generator
│   ├── preprocess.py       # cleaning + sklearn preprocessing pipeline
│   ├── train.py            # model comparison, tuning, evaluation, saving
│   ├── predict.py          # load model, single / batch prediction
│   ├── recommend.py        # rule + what-if recommendation engine
│   └── eda.py              # exploratory plots
├── data/msme_data.csv      # generated dataset (raw, deliberately messy)
├── models/                 # best_model.joblib + metadata.json
├── reports/                # comparison table + all plots
└── tests/test_core.py
```

## Results (bundled run)

Hold-out test set of 1,200 synthetic MSMEs, selected model **Logistic Regression** (tuned):

| Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) |
|---|---|---|---|
| 0.803 | 0.799 | 0.809 | 0.803 |

Cross-validated macro-F1 of the other algorithms ranged from 0.66 (Decision Tree) to 0.79 (Logistic Regression);
see `reports/model_comparison.csv` and `reports/model_comparison.png`. Most mistakes are between *neighbouring*
classes (Low↔Medium, Medium↔High); Low was almost never confused with High.

**Read these numbers honestly.** The dataset is *synthetic*: risk labels come from a weighted formula plus noise
that I wrote. A linear model wins because the generating formula is roughly linear. The scores prove the pipeline
works end to end; they say nothing about accuracy on real firms. Your numbers will differ on real data - and that
is normal.

## Using real data

Real firm-level MSME data is hard to get, so options are:

1. **Collect it yourself** - a consent-based survey of local MSMEs (e.g. a Google Form) with these indicators, plus
   a risk label (for example from a bank officer's rating, loan-default status, or business closure within N years).
2. **Use a public dataset** (Kaggle, government/RBI publications, academic repositories) and map its columns onto
   the schema in `src/config.py`, dropping the features you don't have.
3. **Partner** with a local bank, CA or MSME association for anonymised records.

Whichever you pick: put a CSV in `data/msme_data.csv` with the columns listed in `src/config.py` (`FEATURE_COLS`) plus
`risk_level` (`Low` / `Medium` / `High`), then run `python -m src.train`. To add or remove features, edit
`NUMERIC_SPECS` in `src/config.py` and the matching rules in `src/recommend.py`.

## How the recommendations work

1. **Rules** (`src/recommend.py`) compare each indicator with warning / critical thresholds (e.g. debt-to-equity
   above 2.0 is a warning, above 3.0 critical). These thresholds are rules of thumb - review them with a domain expert.
2. **What-if simulation**: for each flagged indicator the owner can act on, the model is re-run with that value set
   to a healthy target. Fixes are ranked by how much they lower the predicted risk (measured as log-odds of High vs
   Low, so the ranking still works when probabilities are close to 0 or 1).
3. Market factors (competition, demand, input inflation) get advice but no what-if number - the owner can't change them.

## Limitations

- Synthetic data (see above). Targets and thresholds are generic and not tailored to a sector.
- The model learns correlations, not causes: the "what-if" shows what the model expects, not what is guaranteed.
- Class probabilities of the tuned model can be over-confident far outside the training range.
- Educational project - not financial, credit or legal advice. References to schemes (CGTMSE, TReDS, MSME Samadhaan)
  are pointers; check current terms before relying on them.
- Tested on Python 3.13 with pandas 3, scikit-learn 1.9 and numpy 2.5; the `requirements.txt` minimum versions are
  intended to work on Python 3.10+, but only one combination was run. The Streamlit UI was verified by running the
  app code against a stub, not in a live browser - open it once locally before you present.

## Ideas for extending it

- SHAP explanations per prediction, probability calibration, class-imbalance handling (SMOTE).
- Time-series features (trend of last 4 quarters) instead of one snapshot.
- User accounts + saving past assessments (SQLite), PDF report export.
- Sector-specific thresholds; Hindi / Telugu interface.

## Deployment

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for step-by-step free hosting on Streamlit Community Cloud, Hugging Face Spaces,
or Docker (Render etc.).
