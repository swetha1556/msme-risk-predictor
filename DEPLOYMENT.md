# Deployment guide (free, open-source friendly)

Recommended path for a student project: **Streamlit Community Cloud** (easiest, free, built for Streamlit apps).
Free-tier limits change over time, so check each provider's current terms.

## 0. Before you deploy - run it locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train        # retrain with your versions
streamlit run app.py       # opens http://localhost:8501
```

Click through all four tabs, load each example business, and upload `msme_template.csv` (download it from the
Batch tab) to confirm everything works.

## 1. Put the code on GitHub

```bash
git init
git add .
git commit -m "MSME risk prediction system"
git branch -M main
git remote add origin https://github.com/<your-username>/msme-risk-predictor.git
git push -u origin main
```

Commit the `models/`, `data/` and `reports/` folders too (they are small) so the hosted app starts instantly
without retraining. Streamlit Community Cloud's free tier needs a public repo (private repos are available with a
different setup - check their docs).

## 2. Option A - Streamlit Community Cloud (recommended)

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app** → choose your repo, branch `main`, main file path `app.py`.
3. Open **Advanced settings** and pick a Python version (3.11 or 3.12 is a safe choice).
4. Click **Deploy**. After a couple of minutes you get a public URL like `https://<app-name>.streamlit.app`.

Notes
- Apps that get no traffic for a while are put to sleep; the first visitor wakes them up (takes under a minute). **Open
  the URL a few minutes before your demo or viva.**
- Every `git push` to `main` redeploys automatically.

## 3. Option B - Hugging Face Spaces

1. Create a free account at <https://huggingface.co> → **New Space**.
2. Pick the **Docker** SDK (uses the included `Dockerfile`) or the **Streamlit** SDK.
3. Add this block at the very top of `README.md` in the Space repo (remove it from the GitHub copy if you prefer):

   ```yaml
   ---
   title: MSME Risk Predictor
   emoji: 📉
   sdk: docker
   app_port: 8501
   ---
   ```
   (For the Streamlit SDK use `sdk: streamlit` and `app_file: app.py` instead; `app_port` is not needed.)
4. Push the project files to the Space (git, or drag-and-drop in the web UI). It builds and starts automatically.

## 4. Option C - Docker anywhere (Render, Railway, a college server, your laptop)

```bash
docker build -t msme-risk .
docker run -p 8501:8501 msme-risk          # http://localhost:8501
```

On **Render** (free web service tier): New → Web Service → connect the GitHub repo → Runtime *Docker* (or Python with
build command `pip install -r requirements.txt` and start command
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`). Free instances spin down when idle.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root (the folder containing `app.py`); use `python -m src.train`, not `python src/train.py`. |
| App says it trained a "quick model" on launch | The saved model was built with a different scikit-learn version. Run `python -m src.train` locally, commit the new `models/` folder and push. |
| Pickle / version warnings on the cloud | Pin versions: `pip freeze \| grep -iE "scikit-learn\|pandas\|numpy\|streamlit\|joblib\|matplotlib"` and paste the output into `requirements.txt`, then retrain and push. |
| Build fails on the cloud | Check the logs; usually a typo in `requirements.txt` or an unsupported Python version - pick 3.11 or 3.12 in the settings. |
| First load is slow | Normal for a cold start (waking from sleep). Keep a few screenshots as a backup for demos. |
| Widgets show odd values after editing `config.py` | Hard-refresh the browser, or restart the Streamlit server (cached session state). |

## Demo-day checklist

- [ ] Local run works offline (laptop) as a fallback.
- [ ] Hosted URL opened and warmed up 10 minutes before.
- [ ] Screenshots of all four tabs saved in case of network trouble.
- [ ] You can explain: the data is synthetic, how metrics were computed, how the recommendations work.
