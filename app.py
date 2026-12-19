"""MSME Business Risk Predictor - Streamlit web app.

Run locally:   streamlit run app.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import (CATEGORICAL_SPECS, COMPARISON_PATH, FEATURE_COLS, GROUPS, LABELS,  # noqa: E402
                        NUMERIC_SPECS, PRESETS, REPORT_DIR, defaults, preset_values)
from src.predict import load_metadata, load_model, predict_batch  # noqa: E402
from src.recommend import generate_recommendations  # noqa: E402

st.set_page_config(page_title="MSME Risk Predictor", page_icon="📉", layout="wide")

COLORS = {"Low": "#2E9E6B", "Medium": "#E8A33D", "High": "#D64545"}
SEVERITY_ICON = {"critical": "🔴", "warning": "🟠"}


# --------------------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading model ...")
def get_model():
    """Load the saved model; if it is missing / incompatible, retrain quickly."""
    try:
        return load_model(), False
    except Exception:
        from src.train import run
        run(fast=True, verbose=False)
        return load_model(), True


model, was_retrained = get_model()


# --------------------------------------------------------------------------- inputs
def apply_preset():
    name = st.session_state.get("preset")
    if name in PRESETS:
        for key, value in preset_values(name).items():
            st.session_state[key] = value


for _k, _v in defaults().items():
    st.session_state.setdefault(_k, _v)


def numeric_widget(spec):
    cast = int if spec["dtype"] == "int" else float
    kwargs = dict(
        min_value=cast(spec["min"]), max_value=cast(spec["max"]), step=cast(spec["step"]),
        key=spec["name"], help=spec["help"] or None,
    )
    if spec["widget"] == "slider":
        st.slider(spec["label"], **kwargs)
    else:
        st.number_input(spec["label"], **kwargs)


with st.sidebar:
    st.header("Business details")
    st.selectbox("Load an example", ["Custom"] + list(PRESETS), index=2, key="preset",
                 on_change=apply_preset,
                 help="Pre-fills the form with a sample business. You can edit any value afterwards.")
    for group in GROUPS:
        with st.expander(group, expanded=(group == "Financial")):
            for key, spec in CATEGORICAL_SPECS.items():
                if spec["group"] == group:
                    st.selectbox(spec["label"], spec["options"], key=key)
            for spec in NUMERIC_SPECS:
                if spec["group"] == group:
                    numeric_widget(spec)
    st.caption("Results update instantly as you change the inputs.")
    if was_retrained:
        st.info("The saved model was missing or built with another library version, so a quick "
                "model was trained on first launch. Run `python -m src.train` for the full one.")

values = {k: st.session_state.get(k, v) for k, v in defaults().items()}


# --------------------------------------------------------------------------- helpers
def probability_chart(proba: dict):
    fig, ax = plt.subplots(figsize=(5, 1.9))
    names = LABELS[::-1]
    vals = [proba[n] * 100 for n in names]
    bars = ax.barh(names, vals, color=[COLORS[n] for n in names])
    for bar, v in zip(bars, vals):
        ax.text(min(v + 2, 80), bar.get_y() + bar.get_height() / 2, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def show_image(path, caption):
    if path.exists():
        st.image(str(path), caption=caption)


def render_recommendation(rec, expanded):
    icon = SEVERITY_ICON.get(rec["severity"], "🟠")
    with st.expander(f"{icon} {rec['title']}  ·  {rec['category']}", expanded=expanded):
        st.markdown(f"**Now:** {rec['current']}  →  **Healthy target:** {rec['target']}")
        st.write(rec["advice"])
        if rec["share"] is not None:
            st.caption(f"Model estimate: this change accounts for roughly {rec['share']}% of the "
                       "risk reduction you could achieve from all actionable items.")
        elif not rec["actionable"]:
            st.caption("External market factor - outside your direct control, so no what-if effect "
                       "is estimated. Focus on mitigation.")


# --------------------------------------------------------------------------- tabs
st.title("📉 MSME Business Risk Predictor")
st.caption("Early-warning system that predicts business risk from financial, operational and "
           "market indicators - and suggests what to fix first.")

tab_assess, tab_batch, tab_perf, tab_about = st.tabs(
    ["🔮 Risk assessment", "📂 Batch prediction", "📊 Model performance", "ℹ️ About"])

# ---- 1. single assessment
with tab_assess:
    result = generate_recommendations(model, values)
    base, recs = result["base"], result["recommendations"]

    level = base["label"]
    banner = {"Low": st.success, "Medium": st.warning, "High": st.error}[level]
    banner(f"### Predicted business risk: {level}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Risk index (0 = safe, 100 = very risky)", f"{base['risk_index']:.0f}")
    m2.metric("Model confidence", f"{base['confidence'] * 100:.0f}%")
    m3.metric("Issues flagged", f"{len(recs)}")
    st.progress(int(round(base["risk_index"])))

    left, right = st.columns(2)
    with left:
        st.subheader("Risk probabilities")
        fig = probability_chart(base["proba"])
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("What you're doing well")
        if result["strengths"]:
            for s in result["strengths"][:7]:
                st.markdown(f"✅ {s}")
        else:
            st.write("No standout strengths on the indicators entered - see the actions below.")

    st.subheader("Recommended actions")
    if not recs:
        st.success("No warning signs found on the indicators entered. Keep monitoring them regularly.")
    else:
        st.caption("Ranked by how much the model expects each fix to lower your risk. "
                   "🔴 critical · 🟠 warning")
        for i, rec in enumerate(recs[:5]):
            render_recommendation(rec, expanded=(i < 2))
        if len(recs) > 5:
            with st.expander(f"More recommendations ({len(recs) - 5})"):
                for rec in recs[5:]:
                    render_recommendation(rec, expanded=False)
        combined = result["combined"]
        if combined and combined["index_after"] < combined["index_before"] - 0.5:
            st.info(f"If you reach all the actionable targets above, the model estimates your risk "
                    f"index would fall from **{combined['index_before']:.0f}** to "
                    f"**{combined['index_after']:.0f}** (risk level: **{combined['level_after']}**).")
    st.caption("Predictions show patterns learned from the training data - they are an early-warning "
               "aid, not a guarantee, and not financial advice.")

# ---- 2. batch prediction
with tab_batch:
    st.subheader("Score many businesses at once")
    st.write("Upload a CSV with one row per MSME. Missing columns or blank cells are filled "
             "automatically; values outside the valid range are treated as missing.")
    template = pd.DataFrame([preset_values(n) for n in PRESETS])[FEATURE_COLS]
    st.download_button("⬇️ Download CSV template", template.to_csv(index=False),
                       file_name="msme_template.csv", mime="text/csv")
    upload = st.file_uploader("Upload CSV", type=["csv"])
    if upload is not None:
        try:
            data = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"Could not read that file as CSV: {exc}")
            data = None
        if data is not None:
            if len(data) > 20000:
                st.warning("Only the first 20,000 rows are scored.")
                data = data.head(20000)
            scored, report = predict_batch(model, data)
            if report["missing_columns"]:
                st.warning("Columns not found (will be imputed): " + ", ".join(report["missing_columns"]))
            if report["out_of_range_values"] or report["unknown_categories"]:
                st.warning(f"{report['out_of_range_values']} out-of-range values and "
                           f"{report['unknown_categories']} unknown categories were treated as missing.")
            counts = scored["predicted_risk"].value_counts()
            c1, c2, c3 = st.columns(3)
            for col, name in zip((c1, c2, c3), LABELS):
                col.metric(f"{name} risk", int(counts.get(name, 0)))
            st.dataframe(scored)
            st.download_button("⬇️ Download predictions", scored.to_csv(index=False),
                               file_name="msme_predictions.csv", mime="text/csv")

# ---- 3. model performance
with tab_perf:
    try:
        meta = load_metadata()
    except Exception:
        meta = None
    if not meta:
        st.info("No training metadata found. Run `python -m src.train`.")
    else:
        st.warning("These scores were measured on **synthetic** data generated by the project's own "
                   "rules, so they show the pipeline works - they are not a claim about real-world "
                   "accuracy. Re-train on real MSME data before relying on them.")
        st.markdown(f"**Selected model:** {meta['best_model']}  ·  trained {meta['trained_at']}  ·  "
                    f"{meta['n_train']} training / {meta['n_test']} test businesses"
                    + (" · *quick mode*" if meta.get("fast_mode") else ""))
        mt = meta["metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{mt['accuracy']:.3f}")
        b.metric("Precision (macro)", f"{mt['precision']:.3f}")
        c.metric("Recall (macro)", f"{mt['recall']:.3f}")
        d.metric("F1-score (macro)", f"{mt['f1']:.3f}")

        if COMPARISON_PATH.exists():
            st.subheader("Algorithm comparison")
            comp = pd.read_csv(COMPARISON_PATH)
            comp = comp.rename(columns={
                "model": "Model", "cv_accuracy": "CV accuracy", "cv_precision": "CV precision",
                "cv_recall": "CV recall", "cv_f1": "CV F1", "test_accuracy": "Test accuracy",
                "test_precision": "Test precision", "test_recall": "Test recall", "test_f1": "Test F1",
                "seconds": "Time (s)"})
            keep = ["Model", "CV F1", "Test accuracy", "Test precision", "Test recall", "Test F1", "Time (s)"]
            st.dataframe(comp[[c for c in keep if c in comp.columns]])
            st.caption("The model is chosen on cross-validated F1 (training data only); "
                       "the test set is used once, for the final report.")

        col1, col2 = st.columns(2)
        with col1:
            show_image(REPORT_DIR / "model_comparison.png", "Model comparison")
            show_image(REPORT_DIR / "feature_importance.png", "Most influential indicators")
        with col2:
            show_image(REPORT_DIR / "confusion_matrix.png", "Confusion matrix (test set)")

        st.subheader("Per-class results")
        rows = [{"Risk class": n, "Precision": meta["per_class"][n]["precision"],
                 "Recall": meta["per_class"][n]["recall"], "F1-score": meta["per_class"][n]["f1-score"],
                 "Support": int(meta["per_class"][n]["support"])} for n in LABELS]
        st.dataframe(pd.DataFrame(rows).round(3))

        with st.expander("Data-cleaning report"):
            st.json(meta["cleaning_report"])
        eda_files = sorted(REPORT_DIR.glob("eda_*.png"))
        if eda_files:
            with st.expander("Exploratory data analysis plots"):
                for f in eda_files:
                    show_image(f, f.stem.replace("eda_", "").replace("_", " ").title())

# ---- 4. about
with tab_about:
    st.markdown("""
### How it works
1. **Data** - financial, operational and market indicators of MSMEs (20 numeric + 2 categorical).
2. **Cleaning** - duplicates removed, impossible values and unknown categories set to missing, missing values
   imputed (median / most frequent), outliers clipped to the 1st-99th percentile, numbers scaled, categories
   one-hot encoded. All of this is saved *inside* the model so predictions use identical steps.
3. **Model selection** - seven algorithms are compared with 5-fold cross-validation on the training data; the best
   one by macro F1 is tuned and evaluated once on a held-out test set (Accuracy, Precision, Recall, F1-score).
4. **Prediction** - the model outputs the probability of Low / Medium / High risk, combined into a 0-100 risk index.
5. **Recommendations** - rule-based thresholds flag problem indicators; then the model is re-run with each
   problem moved to a healthy value ("what-if") to estimate which fix helps most.

### Limitations
- The bundled dataset is **synthetic**. Retrain with real data before drawing real conclusions.
- Predictions show statistical patterns, not causes; targets in the recommendations are rules of thumb.
- This is an educational project, **not financial or legal advice**.
""")
