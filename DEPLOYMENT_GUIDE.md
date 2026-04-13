# Deployment Guide for GitHub + Streamlit Cloud

## 1. Prepare your project locally

Make sure these files are present in your project root:

- `app.py`
- `requirements.txt`
- `runtime.txt`
- `.streamlit/config.toml`

Also make sure your saved model artifacts exist inside `outputs1/models/`.

## 2. Push the project to GitHub

Initialize Git if needed:

git init
git add .
git commit -m "Initial deployment commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main

## 3. Deploy on Streamlit Community Cloud

1. Go to Streamlit Community Cloud
2. Sign in with GitHub
3. Click New app
4. Select your repository
5. Set the main file path to: app.py
6. Click Deploy

## 4. If deployment fails

Check these first:

- requirements.txt is in the repository root
- runtime.txt is in the repository root
- app.py is in the repository root
- required model files exist in outputs1/models/
- your app does not depend on files ignored by .gitignore

## 5. Important compatibility note

Your saved sklearn model should be trained and deployed with the same sklearn version.

This deployment bundle pins:
scikit-learn==1.7.2

That helps avoid model loading errors.

## 6. Optional: local test before deployment

pip install -r requirements.txt
streamlit run app.py
