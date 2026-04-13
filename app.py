# app.py
from __future__ import annotations

import os
import re
import json
import io
import base64
import hashlib
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# Optional libraries
try:
    from gensim.models import Word2Vec
    GENSIM_AVAILABLE = True
except Exception:
    GENSIM_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False
    
try:
    import pdfplumber
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False


# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="Smart Recruitment System",
    page_icon="💼",
    layout="wide",
)

APP_TITLE = "Smart Recruitment & Candidate Screening System"
APP_SUBTITLE = "A professional decision-support platform for candidate screening, semantic matching, and shortlist generation."

OUTPUT_DIR = "outputs3"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
TEXT_DIR = os.path.join(OUTPUT_DIR, "reports")

CLASSIFICATION_MODEL_PATH = os.path.join(MODEL_DIR, "best_classification_pipeline.joblib")
CLASSIFICATION_METADATA_PATH = os.path.join(MODEL_DIR, "best_classification_metadata.json")
RANKING_METADATA_PATH = os.path.join(MODEL_DIR, "best_ranking_metadata.json")

DEFAULT_MATCH_THRESHOLD = 0.70
DEFAULT_BERT_MODEL = "all-MiniLM-L6-v2"

USER_DB_DIR = "app_data"
USER_DB_PATH = os.path.join(USER_DB_DIR, "users.json")
os.makedirs(USER_DB_DIR, exist_ok=True)

# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
        :root {
            --sky-blue: #87CEEB;
            --sky-blue-deep: #4fa3d1;
            --orange: #ff8c42;
            --orange-deep: #e66f18;
            --white: #ffffff;
            --soft-bg: #f7fbfd;
            --dark: #1f2d3d;bn 
            --muted: #5f6b7a;
            --border: #d8ecf6;
            --body-text: #16324f;
            --heading-text: #10263d;
        }

        html, body, [class*="css"], .stApp, .stMarkdown, .stText, p, li, label, div {
            color: var(--body-text);
        }

        h1, h2, h3, h4, h5, h6 {
            color: var(--heading-text) !important;
        }

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span,
        label,
        .stTextInput label,
        .stTextArea label,
        .stNumberInput label,
        .stSelectbox label,
        .stRadio label,
        .stSlider label,
        .stFileUploader label {
            color: var(--body-text) !important;
        }

        .stApp {
            background: var(--soft-bg);
        }

        .hero-box {
            background: linear-gradient(135deg, var(--sky-blue), var(--white));
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 8px 20px rgba(0,0,0,0.05);
            margin-bottom: 1rem;
        }

        .hero-title {
            font-size: 2.2rem;
            font-weight: 800;
            color: var(--dark);
            margin-bottom: 0.15rem;
        }

        .hero-subtitle {
            font-size: 1rem;
            color: #4d6570;
            margin-bottom: 0.6rem;
        }

        .nav-help {
            color: #4a6572;
            font-size: 0.92rem;
            margin-bottom: 0.7rem;
        }

        .section-box {
            background: var(--white);
            border: 1px solid #ebf4f8;
            border-radius: 18px;
            padding: 1rem 1.2rem;
            box-shadow: 0 5px 16px rgba(0,0,0,0.04);
            margin-bottom: 1rem;
        }

        .metric-card {
            background: var(--white);
            border-left: 6px solid var(--orange);
            border-radius: 16px;
            padding: 1rem 1rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.05);
            margin-bottom: 0.8rem;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 0.2rem;
        }

        .metric-value {
            color: var(--dark);
            font-size: 1.45rem;
            font-weight: 700;
        }

        .info-pill {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            margin-right: 0.3rem;
            margin-bottom: 0.3rem;
            font-size: 0.82rem;
            font-weight: 600;
        }

        .pill-blue {
            background: rgba(135, 206, 235, 0.25);
            color: #1e607d;
            border: 1px solid rgba(135, 206, 235, 0.45);
        }

        .pill-orange {
            background: rgba(255, 140, 66, 0.18);
            color: #8f4b19;
            border: 1px solid rgba(255, 140, 66, 0.38);
        }

        .small-note {
            color: #607d8b;
            font-size: 0.9rem;
        }

        div.stButton > button {
            background-color: #ff8c42;
            color: white;
            border-radius: 10px;
            border: none;
            font-weight: 700;
            padding: 0.55rem 1rem;
        }

        div.stButton > button:hover {
            background-color: #e66f18;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)




# ============================================================
# HELPERS
# ============================================================

def clean_text(text: object) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s\+\#\.\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_join(values, sep=" | ") -> str:
    cleaned = [clean_text(v) for v in values if pd.notna(v) and str(v).strip() != ""]
    return sep.join(cleaned)


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_file_mtime(path: str) -> float:
    if not os.path.exists(path):
        return 0.0
    return os.path.getmtime(path)


@st.cache_resource
def load_classification_pipeline(model_path: str, model_mtime: float):
    """
    Load the saved classification pipeline.
    The model_mtime argument forces Streamlit to refresh the cache
    whenever the model file is updated.
    """
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


@st.cache_resource
def load_sentence_model(model_name: str = DEFAULT_BERT_MODEL):
    if not SBERT_AVAILABLE:
        return None
    return SentenceTransformer(model_name)


@st.cache_resource
def load_ranking_artifact():
    meta = load_json(RANKING_METADATA_PATH)
    if not meta:
        return None, None

    artifact_type = meta.get("artifact_type")
    artifact_path = meta.get("artifact_path")

    if artifact_type == "tfidf_vectorizer" and artifact_path and os.path.exists(artifact_path):
        return meta, joblib.load(artifact_path)

    if artifact_type == "word2vec_model" and artifact_path and os.path.exists(artifact_path) and GENSIM_AVAILABLE:
        return meta, Word2Vec.load(artifact_path)

    if artifact_type == "sentence_transformer":
        model = load_sentence_model(meta.get("artifact_path", DEFAULT_BERT_MODEL))
        return meta, model

    return meta, None


def render_metric_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_combined_text(skills: str, education: str, certifications: str, job_role: str) -> str:
    return safe_join([skills, education, certifications, job_role])


def predict_classification_single(
    model,
    skills: str,
    experience_years: float,
    education: str,
    certifications: str,
    job_role: str,
    salary_expectation: float,
    projects_count: int,
    ai_score: float,
) -> pd.DataFrame:
    combined_text = build_combined_text(skills, education, certifications, job_role)

    sample = pd.DataFrame([{
        "combined_text": combined_text,
        "Experience (Years)": experience_years,
        "Salary Expectation ($)": salary_expectation,
        "Projects Count": projects_count,
        "AI Score (0-100)": ai_score,
        "Education": education,
        "Job Role": job_role,
    }])

    try:
        preds = model.predict(sample)
        out = sample.copy()
        out["predicted_class"] = preds

        if hasattr(model.named_steps["model"], "predict_proba"):
            out["predicted_probability_hire"] = model.predict_proba(sample)[:, 1]

        return out

    except Exception as e:
        raise RuntimeError(
            "The saved classification pipeline is incompatible with the current sklearn version or was saved with an outdated preprocessing pipeline. "
            "Please retrain and resave the model."
        ) from e


def rank_tfidf(resume_text: str, job_text: str, vectorizer) -> float:
    resume_vec = vectorizer.transform([resume_text])
    job_vec = vectorizer.transform([job_text])
    return float(cosine_similarity(resume_vec, job_vec)[0, 0])


def average_word2vec_vector(model, text: str) -> np.ndarray:
    tokens = clean_text(text).split()
    vecs = [model.wv[token] for token in tokens if token in model.wv]
    if not vecs:
        return np.zeros(model.vector_size)
    return np.mean(vecs, axis=0)


def rank_word2vec(resume_text: str, job_text: str, model) -> float:
    rv = average_word2vec_vector(model, resume_text)
    jv = average_word2vec_vector(model, job_text)
    denom = np.linalg.norm(rv) * np.linalg.norm(jv)
    return 0.0 if denom == 0 else float(np.dot(rv, jv) / denom)


def rank_bert(resume_text: str, job_text: str, model) -> float:
    emb = model.encode([resume_text, job_text], convert_to_numpy=True, show_progress_bar=False)
    rv, jv = emb[0], emb[1]
    denom = np.linalg.norm(rv) * np.linalg.norm(jv)
    return 0.0 if denom == 0 else float(np.dot(rv, jv) / denom)


# def compute_ranking_score(resume_text: str, job_text: str) -> Tuple[Optional[float], str]:
#     meta, artifact = load_ranking_artifact()

#     if not meta:
#         return None, "Ranking metadata not found"

#     model_name = meta.get("model_name", "Unknown")
#     artifact_type = meta.get("artifact_type")

#     try:
#         if artifact_type == "tfidf_vectorizer" and artifact is not None:
#             return rank_tfidf(resume_text, job_text, artifact), model_name
#         if artifact_type == "word2vec_model" and artifact is not None:
#             return rank_word2vec(resume_text, job_text, artifact), model_name
#         if artifact_type == "sentence_transformer" and artifact is not None:
#             return rank_bert(resume_text, job_text, artifact), model_name
#         return None, "Ranking artifact unavailable"
#     except Exception as e:
#         return None, f"Ranking failed: {e}"


def match_label(score: float, threshold: float) -> str:
    return "Strong Match" if score >= threshold else "Weak / Moderate Match"


def parse_uploaded_text(file) -> str:
    if file is None:
        return ""
    try:
        content = file.read()
        try:
            return clean_text(content.decode("utf-8", errors="ignore"))
        except Exception:
            return clean_text(str(content))
    except Exception:
        return ""


def load_optional_table(path: str) -> Optional[pd.DataFrame]:
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

def init_session_state():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "user_role" not in st.session_state:
        st.session_state.user_role = None


def login_block():
    st.subheader("Recruiter Login")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        role = st.selectbox("Role", ["Admin", "Recruiter"])
        login_btn = st.form_submit_button("Login")

    if login_btn:
        # Simple demo authentication
        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
            st.session_state.user_role = role
            st.success(f"Welcome, {username}. You are logged in as {role}.")
            st.rerun()
        else:
            st.error("Invalid username or password.")


def logout_button():
    if st.session_state.logged_in:
        if st.button("Logout", key="logout_button_top_header"):
            st.session_state.logged_in = False
            st.session_state.user_role = None
            st.session_state.username = None
            st.rerun()

init_session_state()

def init_session_state():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "user_role" not in st.session_state:
        st.session_state.user_role = None
    if "username" not in st.session_state:
        st.session_state.username = None


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def load_users() -> dict:
    if not os.path.exists(USER_DB_PATH):
        return {}
    try:
        with open(USER_DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_users(users: dict) -> None:
    with open(USER_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=4)


def register_user(full_name: str, username: str, email: str, password: str, role: str) -> tuple[bool, str]:
    users = load_users()

    username_key = username.strip().lower()
    email_key = email.strip().lower()

    if not full_name.strip():
        return False, "Full name is required."
    if not username_key:
        return False, "Username is required."
    if not email_key:
        return False, "Email is required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    # Check duplicate username
    if username_key in users:
        return False, "Username already exists."

    # Check duplicate email
    for _, user_data in users.items():
        if user_data.get("email", "").lower() == email_key:
            return False, "Email already exists."

    users[username_key] = {
        "full_name": full_name.strip(),
        "username": username_key,
        "email": email_key,
        "password_hash": hash_password(password),
        "role": role,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_users(users)
    return True, "Registration successful. You can now log in."


def authenticate_user(username: str, password: str) -> tuple[bool, str, str]:
    users = load_users()
    username_key = username.strip().lower()

    if username_key not in users:
        return False, "", ""

    user = users[username_key]
    if user["password_hash"] != hash_password(password):
        return False, "", ""

    return True, user.get("role", "Recruiter"), user.get("full_name", username_key)


def logout_user():
    st.session_state.logged_in = False
    st.session_state.user_role = None
    st.session_state.username = None


def protect_page():
    if not st.session_state.logged_in:
        st.warning("Please log in to access this page.")
        st.stop()

def parse_uploaded_resume(file) -> str:
    if file is None:
        return ""

    file_name = file.name.lower()

    try:
        if file_name.endswith(".txt"):
            return clean_text(file.read().decode("utf-8", errors="ignore"))

        if file_name.endswith(".pdf"):
            if not PDF_AVAILABLE:
                return ""
            text = []
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text.append(extracted)
            return clean_text(" ".join(text))

        return ""
    except Exception:
        return ""

def registration_page():
    st.subheader("Register")

    st.markdown(
        """
        Create an account to access the protected recruitment modules of the system.
        """
    )

    with st.form("registration_form"):
        col1, col2 = st.columns(2)

        with col1:
            full_name = st.text_input("Full Name")
            username = st.text_input("Username")
            email = st.text_input("Email Address")

        with col2:
            role = st.selectbox("Account Role", ["Recruiter", "Admin"])
            password = st.text_input("Password", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")

        register_btn = st.form_submit_button("Create Account")

    if register_btn:
        if password != confirm_password:
            st.error("Passwords do not match.")
        else:
            success, message = register_user(full_name, username, email, password, role)
            if success:
                st.success(message)
            else:
                st.error(message)

def login_page():
    st.subheader("Login")

    st.markdown(
        """
        Log in with your registered account to access candidate screening, semantic matching, and batch prediction modules.
        """
    )

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        login_btn = st.form_submit_button("Login")

    if login_btn:
        authenticated, role, display_name = authenticate_user(username, password)
        if authenticated:
            st.session_state.logged_in = True
            st.session_state.user_role = role
            st.session_state.username = display_name
            st.success(f"Welcome, {display_name}. You are now logged in as {role}.")
            st.rerun()
        else:
            st.error("Invalid username or password.")

def compute_ranking_score(resume_text: str, job_text: str) -> Tuple[Optional[float], str]:
    meta, artifact = load_ranking_artifact()

    # Fallback if no metadata was saved
    if not meta:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
            vectorizer.fit([resume_text, job_text])
            resume_vec = vectorizer.transform([resume_text])
            job_vec = vectorizer.transform([job_text])
            score = float(cosine_similarity(resume_vec, job_vec)[0, 0])
            return score, "Fallback TF-IDF"
        except Exception as e:
            return None, f"Ranking metadata not found and fallback failed: {e}"

    model_name = meta.get("model_name", "Unknown")
    artifact_type = meta.get("artifact_type")

    try:
        if artifact_type == "tfidf_vectorizer" and artifact is not None:
            return rank_tfidf(resume_text, job_text, artifact), model_name
        if artifact_type == "word2vec_model" and artifact is not None:
            return rank_word2vec(resume_text, job_text, artifact), model_name
        if artifact_type == "sentence_transformer" and artifact is not None:
            return rank_bert(resume_text, job_text, artifact), model_name

        return None, "Ranking artifact unavailable"
    except Exception as e:
        return None, f"Ranking failed: {e}"
    

# ============================================================
# HEADER + TOP NAV
# ============================================================

classification_meta = load_json(CLASSIFICATION_METADATA_PATH)
ranking_meta = load_json(RANKING_METADATA_PATH)
cls_model = load_classification_pipeline(
    CLASSIFICATION_MODEL_PATH,
    get_file_mtime(CLASSIFICATION_MODEL_PATH),
)

best_cls_name = classification_meta.get("model_name", "Not Available") if classification_meta else "Not Available"
best_rank_name = ranking_meta.get("model_name", "Not Available") if ranking_meta else "Not Available"

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">{APP_TITLE}</div>
        <div class="hero-subtitle">{APP_SUBTITLE}</div>
        <span class="info-pill pill-blue">Classification Model: {best_cls_name}</span>
        <span class="info-pill pill-orange">Ranking Model: {best_rank_name}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="nav-help">Use the menu below to navigate through the application modules.</div>',
    unsafe_allow_html=True,
)

        
page = st.radio(
    "Navigation",
    [
        "Home",
        "Register",
        "Login",
        "Single Candidate Screening",
        "Resume-Job Matching",
        "Batch Prediction",
        "Reports & Downloads",
        "About App",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

init_session_state()

top_left, top_right = st.columns([4, 1])

with top_right:
    if st.session_state.logged_in:
        st.success(f"Logged in: {st.session_state.username}")
        if st.button("Logout", key="logout_button_main_header"):
            logout_user()
            st.rerun()
    else:
        st.info("Guest Mode")


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":
    # st.subheader("Overview")

    # c1, c2, c3 = st.columns(3)
    # with c1:
    #     render_metric_card("This application supports the full workflow of an AI-based recruitment system:candidate screening, semantic matching of resumes against job descriptions, batch prediction, and downloadable recruiter outputs.The classificatioon model use", best_cls_name)
    # # with c2:
    # #     render_metric_card("Ranking Model", best_rank_name)
    # with c3:
    #     render_metric_card("Default Match Threshold", f"{ranking_meta.get('threshold', DEFAULT_MATCH_THRESHOLD):.2f}" if ranking_meta else f"{DEFAULT_MATCH_THRESHOLD:.2f}")

    st.markdown("### Overview")
    st.markdown(
        f"""
        <div class="hero-box">
        <span class="info-pill pill-orange">This application supports the full workflow of an AI-based recruitment system:
        candidate screening, semantic matching of resumes against job descriptions, batch prediction, and downloadable recruiter outputs.
        </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Core Modules")
    a, b, c = st.columns(3)
    with a:
        st.markdown(
            """
            <div class="section-box">
                <h4>📄 Candidate Screening</h4>
                <p>Predict whether a candidate is likely to be hired or rejected using the saved best classification model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
            <div class="section-box">
                <h4>🔍 Resume-Job Matching</h4>
                <p>Measure semantic similarity between resume text and job description text using the saved best ranking model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            """
            <div class="section-box">
                <h4>📦 Batch Prediction</h4>
                <p>Upload CSV files to process multiple candidates or multiple resume-job pairs at once.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    classification_results = load_optional_table(os.path.join(TABLE_DIR, "classification_model_results.csv"))
    ranking_results = load_optional_table(os.path.join(TABLE_DIR, "ranking_model_results.csv"))

    if classification_results is not None:
        st.markdown("### Classification Model Results")
        st.dataframe(classification_results, use_container_width=True)

    if ranking_results is not None:
        st.markdown("### Ranking Model Results")
        st.dataframe(ranking_results, use_container_width=True)

    st.markdown("### Home Page Analytics")
    
    classification_results = load_optional_table(os.path.join(TABLE_DIR, "classification_model_results.csv"))
    ranking_results = load_optional_table(os.path.join(TABLE_DIR, "ranking_model_results.csv"))
    
    if classification_results is not None:
        st.markdown("#### Classification Model Performance")
        st.bar_chart(
            classification_results.set_index("model")[["accuracy", "precision", "recall", "f1"]]
        )
    
    if ranking_results is not None:
        st.markdown("#### Ranking Model Performance")
        ranking_plot_cols = [c for c in ["rmse", "mae", "f1"] if c in ranking_results.columns]
        if ranking_plot_cols:
            st.bar_chart(ranking_results.set_index("model")[ranking_plot_cols])
    
    st.markdown("### Candidate Shortlist Leaderboard")
    
    sample_pred_path = os.path.join(OUTPUT_DIR, "best_model_sample_predictions.csv")
    leaderboard_df = load_optional_table(sample_pred_path)
    
    if leaderboard_df is not None:
        if "predicted_probability_hire" in leaderboard_df.columns:
            leaderboard_df = leaderboard_df.sort_values(by="predicted_probability_hire", ascending=False)
        st.dataframe(leaderboard_df.head(10), use_container_width=True)
    else:
        st.info("Leaderboard will appear after the training script generates sample predictions.")




# ============================================================
# LOGIN
# ============================================================

elif page == "Register":
    registration_page()

elif page == "Login":
    if st.session_state.logged_in:
        st.success(f"You are already logged in as {st.session_state.username} ({st.session_state.user_role}).")
    else:
        login_page()


# ============================================================
# SINGLE CANDIDATE SCREENING
# ============================================================


elif page == "Single Candidate Screening":
    protect_page()
    st.subheader("Single Candidate Screening")

    if cls_model is None:
        st.error("Saved classification model not found. Please train and save the model first.")
    else:
        with st.form("single_candidate_form"):
            left, right = st.columns(2)

            with left:
                skills = st.text_area("Skills", placeholder="e.g. Python, SQL, Tableau, Power BI, Machine Learning")
                education = st.text_input("Education", placeholder="e.g. BSc Computer Science")
                certifications = st.text_input("Certifications", placeholder="e.g. Google Data Analytics, AWS Cloud Practitioner")
                job_role = st.text_input("Target Job Role", placeholder="e.g. Data Analyst")

            with right:
                experience_years = st.number_input("Experience (Years)", min_value=0.0, max_value=50.0, value=3.0, step=0.5)
                salary_expectation = st.number_input("Salary Expectation ($)", min_value=0.0, max_value=1000000.0, value=50000.0, step=1000.0)
                projects_count = st.number_input("Projects Count", min_value=0, max_value=200, value=3, step=1)
                ai_score = st.slider("AI Score (0-100)", min_value=0, max_value=100, value=75)

            submit_screening = st.form_submit_button("Submit Candidate Screening")

        if submit_screening:
            result = predict_classification_single(
                cls_model,
                skills=skills,
                experience_years=experience_years,
                education=education,
                certifications=certifications,
                job_role=job_role,
                salary_expectation=salary_expectation,
                projects_count=projects_count,
                ai_score=ai_score,
            )

            pred_class = int(result["predicted_class"].iloc[0])
            pred_label = "Hire" if pred_class == 1 else "Reject"
            pred_prob = float(result["predicted_probability_hire"].iloc[0]) if "predicted_probability_hire" in result.columns else None

            x1, x2 = st.columns(2)
            with x1:
                render_metric_card("Prediction", pred_label)
            with x2:
                render_metric_card("Probability of Hire", f"{pred_prob:.4f}" if pred_prob is not None else "N/A")

            st.markdown("### Prediction Output")
            st.dataframe(result, use_container_width=True)

            csv = result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Screening Result",
                data=csv,
                file_name="single_candidate_screening_result.csv",
                mime="text/csv",
            )


# ============================================================
# RESUME-JOB MATCHING
# ============================================================

elif page == "Resume-Job Matching":
    protect_page()
    st.subheader("Resume-Job Matching")

    threshold = st.slider(
        "Select Match Threshold",
        min_value=0.10,
        max_value=0.95,
        value=float(ranking_meta.get("threshold", DEFAULT_MATCH_THRESHOLD)) if ranking_meta else DEFAULT_MATCH_THRESHOLD,
        step=0.01,
    )

    with st.form("matching_form"):
        left, right = st.columns(2)

        with left:
            st.markdown("### Resume Input")
            st.markdown("Choose whether to **paste** the resume text manually or **upload** a text file.")
            resume_mode = st.radio("Resume Input Mode", ["Paste Resume Text", "Upload Resume File"], horizontal=True)
            resume_text = ""
            
            if resume_mode == "Paste Resume Text":
                resume_text = st.text_area("Paste Resume Text", height=260, placeholder="Paste candidate resume content here...")
            else:
                resume_file = st.file_uploader("Upload Resume File", type=["txt", "pdf"], key="resume_upload")
                resume_text = parse_uploaded_resume(resume_file)
        with right:
            st.markdown("### Job Description Input")
            st.markdown("Choose whether to **paste** the job description manually or **upload** a text file.")
            job_mode = st.radio("Job Description Input Mode", ["Paste Job Description", "Upload Job Description File"], horizontal=True)
            job_text = ""
            
            if job_mode == "Paste Job Description":
                job_text = st.text_area("Paste Job Description", height=260, placeholder="Paste job description here...")
            else:
                job_file = st.file_uploader("Upload Job Description File", type=["txt", "pdf"], key="job_upload")
                job_text = parse_uploaded_resume(job_file)

        submit_matching = st.form_submit_button("Compute Match Score")

    if submit_matching:
        if not resume_text.strip() or not job_text.strip():
            st.warning("Please provide both the resume text and the job description.")
        else:
            score, model_name = compute_ranking_score(clean_text(resume_text), clean_text(job_text))

            if score is None:
                st.error(model_name)
            else:
                verdict = match_label(score, threshold)

                m1, m2, m3 = st.columns(3)
                with m1:
                    render_metric_card("Ranking Model", str(model_name))
                with m2:
                    render_metric_card("Match Score", f"{score:.4f}")
                with m3:
                    render_metric_card("Verdict", verdict)

                result_df = pd.DataFrame([{
                    "ranking_model": model_name,
                    "match_score": score,
                    "threshold": threshold,
                    "verdict": verdict,
                }])

                st.markdown("### Matching Output")
                st.dataframe(result_df, use_container_width=True)

                csv = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Matching Result",
                    data=csv,
                    file_name="resume_job_matching_result.csv",
                    mime="text/csv",
                )


# ============================================================
# BATCH PREDICTION
# ============================================================

elif page == "Batch Prediction":
    protect_page()
    st.subheader("Batch Prediction")

    batch_mode = st.radio(
        "Choose Batch Task",
        ["Classification Batch Screening", "Ranking Batch Matching"],
        horizontal=True,
    )

    if batch_mode == "Classification Batch Screening":
        st.markdown(
            """
            Upload a CSV containing the following columns:

            - `combined_text`
            - `Experience (Years)`
            - `Salary Expectation ($)`
            - `Projects Count`
            - `AI Score (0-100)`
            - `Education`
            - `Job Role`
            """
        )

        uploaded_csv = st.file_uploader("Upload Classification Batch CSV", type=["csv"], key="batch_cls")

        if uploaded_csv is not None:
            batch_df = pd.read_csv(uploaded_csv)
            st.dataframe(batch_df.head(), use_container_width=True)

            if st.button("Run Batch Screening"):
                if cls_model is None:
                    st.error("Saved classification model not found.")
                else:
                    try:
                        preds = cls_model.predict(batch_df)
                        result_df = batch_df.copy()
                        result_df["predicted_class"] = preds
                        result_df["predicted_label"] = result_df["predicted_class"].map({1: "Hire", 0: "Reject"})

                        if hasattr(cls_model.named_steps["model"], "predict_proba"):
                            result_df["predicted_probability_hire"] = cls_model.predict_proba(batch_df)[:, 1]

                        st.success("Batch screening completed successfully.")
                        st.dataframe(result_df.head(20), use_container_width=True)

                        csv = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Download Batch Screening Output",
                            data=csv,
                            file_name="batch_screening_results.csv",
                            mime="text/csv",
                        )
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

    else:
        threshold = st.slider(
            "Batch Match Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(ranking_meta.get("threshold", DEFAULT_MATCH_THRESHOLD)) if ranking_meta else DEFAULT_MATCH_THRESHOLD,
            step=0.01,
            key="batch_threshold",
        )

        st.markdown(
            """
            Upload a CSV containing:

            - `resume_text`
            - `job_text`
            """
        )

        uploaded_csv = st.file_uploader("Upload Ranking Batch CSV", type=["csv"], key="batch_rank")

        if uploaded_csv is not None:
            batch_df = pd.read_csv(uploaded_csv)
            st.dataframe(batch_df.head(), use_container_width=True)

            if st.button("Run Batch Matching"):
                if "resume_text" not in batch_df.columns or "job_text" not in batch_df.columns:
                    st.error("CSV must contain both 'resume_text' and 'job_text' columns.")
                else:
                    scores = []
                    model_names = []
                    errors = []

                    for _, row in batch_df.iterrows():
                        score, model_name = compute_ranking_score(
                            clean_text(row["resume_text"]),
                            clean_text(row["job_text"]),
                        )
                        scores.append(score if score is not None else np.nan)
                        model_names.append(model_name if score is not None else "Error")
                        errors.append("" if score is not None else model_name)

                    result_df = batch_df.copy()
                    result_df["ranking_model"] = model_names
                    result_df["match_score"] = scores
                    result_df["verdict"] = result_df["match_score"].apply(
                        lambda x: match_label(x, threshold) if pd.notna(x) else "Error"
                    )
                    result_df["error_note"] = errors

                    st.success("Batch matching completed successfully.")
                    st.dataframe(result_df.head(20), use_container_width=True)

                    csv = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Batch Matching Output",
                        data=csv,
                        file_name="batch_matching_results.csv",
                        mime="text/csv",
                    )


# ============================================================
# REPORTS & DOWNLOADS
# ============================================================

elif page == "Reports & Downloads":
    protect_page()
    st.subheader("Reports & Downloads")

    files_to_check = [
        os.path.join(TABLE_DIR, "classification_model_results.csv"),
        os.path.join(TABLE_DIR, "ranking_model_results.csv"),
        os.path.join(TABLE_DIR, "group_fairness_analysis.csv"),
        os.path.join(TEXT_DIR, "dataset_summary.txt"),
        os.path.join(TEXT_DIR, "final_summary_report.txt"),
        os.path.join(MODEL_DIR, "sample_deployment_demo.py"),
    ]

    available = False
    for file_path in files_to_check:
        if os.path.exists(file_path):
            available = True
            st.markdown(f"**{os.path.basename(file_path)}**")
            with open(file_path, "rb") as f:
                st.download_button(
                    label=f"Download {os.path.basename(file_path)}",
                    data=f,
                    file_name=os.path.basename(file_path),
                )

    if not available:
        st.info("No downloadable reports were found yet. Run the training pipeline first to generate outputs.")


# ============================================================
# ABOUT APP
# ============================================================

elif page == "About App":
    st.subheader("About the Application")

    st.markdown("""
    This professional web application deploys an **AI-Based Smart Recruitment and Candidate Screening System**
    designed to support faster, more transparent, and more data-driven hiring decisions.

    The platform combines:
    - machine learning for candidate suitability screening
    - semantic NLP-based resume–job matching
    - batch recruiter workflows
    - downloadable recruiter outputs
    - deployment-ready model integration
    """)

    st.markdown("### Why This Application Matters")
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Recruitment Challenge", "Manual screening is slow and inconsistent")
    with c2:
        render_metric_card("System Benefit", "Faster and smarter candidate filtering")
    with c3:
        render_metric_card("Strategic Goal", "Support evidence-based hiring decisions")

    st.markdown("### Infographic-Style Workflow")
    i1, i2, i3, i4 = st.columns(4)
    with i1:
        render_metric_card("1", "Input Resume / Candidate Data")
    with i2:
        render_metric_card("2", "Preprocess & Extract Features")
    with i3:
        render_metric_card("3", "Predict / Match / Rank")
    with i4:
        render_metric_card("4", "Recruiter Decision Support")

    st.markdown("### Main Functional Modules")
    st.markdown("""
    - **Home Page:** Overview of the platform, charts, and leaderboard
    - **Single Candidate Screening:** Predicts hire/reject outcome for one candidate
    - **Resume–Job Matching:** Computes semantic match score between candidate and vacancy
    - **Batch Prediction:** Handles recruiter CSV uploads for larger workflows
    - **Reports & Downloads:** Makes outputs available for recruiter use and thesis evidence
    - **Login:** Simulated recruiter/admin access flow
    """)

st.success("This application is suitable as a decision-support prototype and can be extended into a full enterprise recruitment platform.")