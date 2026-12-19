# Report & viva guide

Use this to turn the code into a project report. Replace bracketed numbers with the values from *your* final run
(`models/metadata.json`, `reports/model_comparison.csv`).

## Suggested report outline

1. **Introduction** - role of MSMEs in growth and jobs; why they fail (financial instability, market shifts,
   operational problems); problem statement; objectives (early risk detection + recommendations).
2. **Literature survey** - search for: *SME bankruptcy / failure prediction*, *credit scoring machine learning*,
   *Altman Z-score*, *financial distress prediction random forest / gradient boosting*, *explainable AI in credit risk*.
   Summarise 8-10 papers: data used, algorithm, metric, gap. (Look the papers up yourself and cite them properly -
   don't copy citations from anywhere unchecked.)
3. **System design** - architecture diagram (README), module diagram, data-flow diagram, feature list by category.
4. **Implementation**
   - Dataset: schema, how it was built, why synthetic (privacy), cleaning report (`cleaning_report` in metadata).
   - Preprocessing steps and why each (imputation, clipping, scaling, one-hot).
   - Algorithms compared and their idea in 2-3 lines each.
   - Evaluation protocol: stratified 80/20 split, 5-fold CV for selection, test set used once.
   - Recommendation engine (rules + what-if).
   - Web app screenshots and tech stack.
5. **Results** - comparison table + bar chart, final metrics, confusion matrix, per-class report, feature importance;
   discuss errors (mostly neighbouring classes).
6. **Conclusion & future work** - what worked, limitations (synthetic data!), next steps (real data, SHAP, time series).

## Metric definitions (for the report)

- **Accuracy** = correct predictions / all predictions.
- **Precision** (class c) = TP / (TP + FP): of the firms flagged as c, how many truly are.
- **Recall** (class c) = TP / (TP + FN): of the firms that truly are c, how many were found.
- **F1-score** = 2·P·R / (P + R). *Macro* averages the three classes equally, so a weak "High risk" class cannot
  hide behind a big "Low risk" class.
- In risk screening, **recall of the High class** matters most (missing a failing firm is costly) - quote it from
  `per_class["High"]["recall"]` in `models/metadata.json`.

## Likely viva questions - and honest answers

**1. Why synthetic data? Isn't that cheating?**
Firm-level MSME records are private and hard to get. I built a generator with realistic correlations, noise and
data-quality problems so the *whole pipeline* could be developed and tested. The accuracy numbers describe that
data only; the code is written so real data can be dropped in and the model retrained.

**2. Why did Logistic Regression win - isn't a complex model better?**
Because my generator's risk score is roughly linear in the indicators, a linear model matches it. On real data,
tree ensembles often win on non-linear interactions. The comparison code picks the winner automatically.

**3. How did you avoid data leakage?**
Cleaning that learns from data (imputer, clipper, scaler, encoder) lives inside the sklearn `Pipeline`, so it is fitted
on training folds only. Model selection uses cross-validation on the training set; the test set is touched once.

**4. Why macro F1 for selection?**
Classes are imbalanced (about 45 / 33 / 22 %). Accuracy can look good by favouring the big class; macro F1 weighs all
classes equally.

**5. Why does the Decision Tree score so much lower than Random Forest?**
A single tree overfits and has a jagged decision boundary; averaging many trees (Random Forest, Boosting) smooths it.

**6. What does the "risk index" mean?**
Probability-weighted risk: 0·P(Low) + 0.5·P(Medium) + 1·P(High), scaled to 0-100. It turns three probabilities into
one easy-to-read number.

**7. How do the recommendations work? Are they causal?**
Rules flag indicators beyond thresholds; then the model is re-run with each indicator set to a healthy value and fixes
are ranked by the change in predicted risk. It shows what the *model* expects - it is association, not proof of cause.

**8. What is permutation importance?**
Shuffle one feature's values in the test set and measure how much macro F1 drops. A big drop means the model relies
on that feature.

**9. What would you improve with more time?**
Real labelled data, SHAP per-prediction explanations, probability calibration, time-series features, sector-specific
thresholds, and monitoring for data drift after deployment.

**10. How is the app deployed?**
Streamlit app in a GitHub repo, hosted free on Streamlit Community Cloud (also containerised with Docker). The trained
pipeline is saved with joblib and loaded at start-up.

## Before you submit

- [ ] Retrain locally (`python -m src.train`) and paste *your* metrics into the report.
- [ ] If you can, add some real or survey data and show results on it (even a small set strengthens the project a lot).
- [ ] Take screenshots of each app tab and every plot in `reports/`.
- [ ] State clearly in the report that the bundled dataset is synthetic.
- [ ] Be ready to run it live or show the hosted link.
