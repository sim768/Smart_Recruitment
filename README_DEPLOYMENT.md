# Deployment Files for Smart Recruitment Streamlit App

This folder contains the core files needed to deploy your Streamlit application from GitHub.

## Files included

- `requirements.txt` — Python dependencies
- `runtime.txt` — Python version for cloud deployment
- `.streamlit/config.toml` — Streamlit theme and server config
- `.gitignore` — common files to exclude from Git
- `DEPLOYMENT_GUIDE.md` — deployment instructions

## Important note about your model files

Your app expects these generated files to already exist after training:

- `outputs1/models/best_classification_pipeline.joblib`
- `outputs1/models/best_classification_metadata.json`
- `outputs1/models/best_ranking_metadata.json`

Depending on your best ranking model, it may also expect:
- `outputs1/models/best_ranking_tfidf_vectorizer.joblib`
- or `outputs1/models/best_ranking_word2vec.model`

Train and save your models first, then commit those required deployment artifacts if you want the live app to work immediately after deployment.

## Main app entry point

Your repository should contain:
- `app.py`

## Recommended repository structure

your-project/
├── app.py
├── Code.py
├── requirements.txt
├── runtime.txt
├── .gitignore
├── .streamlit/
│   └── config.toml
├── outputs1/
│   ├── models/
│   ├── tables/
│   └── reports/
└── app_data/
