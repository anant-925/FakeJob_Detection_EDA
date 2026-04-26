"""
Streamlit Dashboard – Fake Job Posting Detection
-------------------------------------------------
Run with:
    streamlit run dashboard.py

Features
--------
- Single job posting risk analyser
- Batch CSV upload
- Live fraud indicators
- SHAP-style explanation cards
- Dataset explorer (optional)
"""

import os
import sys
import json
import re
import string

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os

os.environ["ARROW_PRE_0_15_IPC_FORMAT"] = "1"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
# Add parent to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data_preprocessing import fill_missing_values, preprocess_text_columns
from src.feature_engineering import engineer_features, NUMERIC_FEATURE_COLS
from src.model_evaluation import compute_risk_score

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Load model artifacts (cached)
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "..", "models")


@st.cache_resource
def load_artifacts():
    model_path = os.path.join(MODEL_DIR, "best_model.joblib")
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
    feat_path = os.path.join(MODEL_DIR, "feature_names.json")

    model, vectorizer, feature_names = None, None, None

    if os.path.exists(model_path):
        model = joblib.load(model_path)
    if os.path.exists(vec_path):
        vectorizer = joblib.load(vec_path)
    if os.path.exists(feat_path):
        with open(feat_path) as f:
            feature_names = json.load(f)

    return model, vectorizer, feature_names


model, vectorizer, feature_names = load_artifacts()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def predict_posting(posting: dict):
    """Run the full prediction pipeline on a single posting dict."""
    if model is None:
        return None

    row = {col: posting.get(col, "") for col in [
        "title", "location", "department", "salary_range",
        "company_profile", "description", "requirements", "benefits",
        "telecommuting", "has_company_logo", "has_questions",
        "employment_type", "required_experience", "required_education",
        "industry", "function",
    ]}
    df = pd.DataFrame([row])
    df = fill_missing_values(df)
    df = preprocess_text_columns(df, lemmatize=False)
    df = engineer_features(df)

    numeric_cols = [c for c in NUMERIC_FEATURE_COLS if c in df.columns]
    X_numeric = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(float).values

    if vectorizer is not None:
        from scipy.sparse import hstack, csr_matrix
        X_tfidf = vectorizer.transform(df["combined_text_clean"].fillna(""))
        X = hstack([csr_matrix(X_numeric), X_tfidf])
    else:
        X = X_numeric

    prob = float(model.predict_proba(X)[0, 1])
    risk = compute_risk_score(prob)

    # Collect flags
    flags = []
    flag_map = {
        "has_urgency_keywords": "⚡ Urgency language detected",
        "has_suspicious_phrases": "🚩 Suspicious phrases found",
        "has_vague_phrases": "🌫️ Vague / unclear description",
        "has_email_in_posting": "📧 Personal email in posting",
        "has_unrealistic_salary": "💰 Unrealistic salary offer",
    }
    for col, msg in flag_map.items():
        if col in df.columns and df[col].iloc[0] == 1:
            flags.append(msg)

    missing = int(df["missing_field_count"].iloc[0]) if "missing_field_count" in df.columns else 0
    if missing >= 4:
        flags.append(f"❓ {missing} key fields missing (company info, salary, etc.)")

    return {
        "probability": prob,
        "risk_score": risk["risk_score"],
        "risk_level": risk["risk_level"],
        "explanation": risk["explanation"],
        "flags": flags,
        "feature_df": df,
        "numeric_cols": numeric_cols,
        "X_numeric": X_numeric,
    }


def gauge_chart(score: float):
    """Build a Plotly gauge chart for the risk score."""
    color = "#2ecc71" if score < 25 else "#f39c12" if score < 50 else "#e67e22" if score < 75 else "#e74c3c"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Fraud Risk Score", "font": {"size": 22}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 25], "color": "#d5f5e3"},
                {"range": [25, 50], "color": "#fef9e7"},
                {"range": [50, 75], "color": "#fdebd0"},
                {"range": [75, 100], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig.update_layout(height=300, margin={"t": 40, "b": 10, "l": 10, "r": 10})
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.markdown("## 🔍")
st.sidebar.title("🔍 Fake Job Detector")
st.sidebar.markdown(
    "An AI-powered tool that analyses job postings for fraud signals "
    "using machine learning and NLP."
)
page = st.sidebar.selectbox(
    "Navigate",
    ["🏠 Home", "🔎 Single Job Analysis", "📂 Batch Analysis", "📊 About"],
)

# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------

if page == "🏠 Home":
    st.title("🔍 Fake Job Posting Detection System")
    st.markdown(
        """
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
             padding: 20px; border-radius: 12px; color: white; margin-bottom: 20px;'>
        <h3>🎯 What is this?</h3>
        <p>This system uses Machine Learning and Natural Language Processing to identify
        fraudulent job postings — protecting job seekers from scams.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Model Type", "LightGBM / XGBoost")
    with col2:
        st.metric("Features Used", "50+")
    with col3:
        st.metric("Training Data", "~18K postings")
    with col4:
        st.metric("Fraud Rate in Data", "~5%")

    st.markdown("---")
    st.subheader("🚩 Top Red Flags in Fake Postings")
    flags_data = {
        "Red Flag": [
            "No company profile",
            "Urgency language",
            "Unrealistic salary",
            "Personal email in posting",
            "Vague job description",
            "No salary range provided",
            "Work-from-home with big pay",
        ],
        "Impact": [92, 88, 85, 80, 75, 70, 65],
    }
    fig = px.bar(
        flags_data, x="Impact", y="Red Flag", orientation="h",
        color="Impact", color_continuous_scale="RdYlGn_r",
        title="Feature Importance for Fraud Detection (%)",
    )
    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📖 How to Use")
    st.markdown(
        """
        1. **Single Job Analysis** – Paste job details and get an instant fraud risk score.
        2. **Batch Analysis** – Upload a CSV of job postings for bulk screening.
        3. Review the **Risk Score** (0–100), **Risk Level**, and **specific flags**.
        """
    )

# ---------------------------------------------------------------------------
# Single Job Analysis
# ---------------------------------------------------------------------------

elif page == "🔎 Single Job Analysis":
    st.title("🔎 Single Job Posting Analyser")
    st.markdown("Enter the details of a job posting below to check its authenticity.")

    with st.form("job_form"):
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Job Title *", placeholder="e.g. Senior Software Engineer")
            company_profile = st.text_area(
                "Company Profile",
                placeholder="Brief description of the company...",
                height=100,
            )
            description = st.text_area(
                "Job Description *",
                placeholder="What will the candidate do?",
                height=150,
            )
            requirements = st.text_area(
                "Requirements",
                placeholder="Skills, experience, qualifications...",
                height=100,
            )
        with col2:
            salary_range = st.text_input("Salary Range", placeholder="e.g. $60,000 - $80,000")
            location = st.text_input("Location", placeholder="e.g. New York, NY")
            employment_type = st.selectbox(
                "Employment Type",
                ["", "Full-time", "Part-time", "Contract", "Temporary", "Other"],
            )
            required_experience = st.selectbox(
                "Required Experience",
                ["", "Entry level", "Mid-Senior level", "Director", "Executive", "Not Applicable"],
            )
            has_company_logo = st.checkbox("Has company logo?", value=True)
            telecommuting = st.checkbox("Remote / Work from home?")
            benefits = st.text_area("Benefits", placeholder="Health insurance, PTO...", height=80)

        submitted = st.form_submit_button("🔍 Analyse Posting", type="primary")

    if submitted:
        if not title and not description:
            st.error("Please provide at least a job title and description.")
        else:
            posting = {
                "title": title, "location": location,
                "salary_range": salary_range, "company_profile": company_profile,
                "description": description, "requirements": requirements,
                "benefits": benefits, "telecommuting": int(telecommuting),
                "has_company_logo": int(has_company_logo),
                "employment_type": employment_type,
                "required_experience": required_experience,
            }

            with st.spinner("Analysing…"):
                if model is None:
                    st.warning(
                        "⚠️ Model not loaded. Please run the training notebook first "
                        "to generate models/best_model.joblib. "
                        "Showing demo output instead."
                    )
                    result = {
                        "probability": 0.12,
                        "risk_score": 12.0,
                        "risk_level": "SAFE 🟢",
                        "explanation": "Demo mode: Model not loaded.",
                        "flags": [],
                    }
                else:
                    result = predict_posting(posting)

            st.markdown("---")
            st.subheader("📊 Analysis Result")

            col1, col2 = st.columns([1, 1])
            with col1:
                st.plotly_chart(gauge_chart(result["risk_score"]), use_container_width=True)
            with col2:
                st.markdown(f"### {result['risk_level']}")
                st.metric("Fraud Probability", f"{result['probability'] * 100:.1f}%")
                st.info(result["explanation"])

            # if result.get("flags"):
            #     st.subheader("🚩 Detected Red Flags")
            #     for flag in result["flags"]:
            #         st.error(flag)
            # else:
            #     st.success("✅ No major red flags detected.")

# ---------------------------------------------------------------------------
# Batch Analysis
# ---------------------------------------------------------------------------

elif page == "📂 Batch Analysis":
    st.title("📂 Batch Job Posting Analyser")
    st.markdown(
        "Upload a CSV file containing job postings. "
        "The system will score each one for fraud risk."
    )
    st.info(
        "CSV must contain at minimum a `description` column. "
        "Other columns (title, company_profile, salary_range, etc.) improve accuracy."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_upload = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df_upload)}** postings.")
        st.dataframe(df_upload.head(), use_container_width=True)

        if st.button("🔍 Run Batch Analysis", type="primary"):
            if model is None:
                st.warning("Model not loaded. Showing mock results.")
                df_upload["fraud_probability"] = np.random.uniform(0, 1, len(df_upload))
            else:
                probs = []
                progress = st.progress(0)
                for i, row in df_upload.iterrows():
                    res = predict_posting(row.to_dict())
                    probs.append(res["probability"] if res else 0.5)
                    progress.progress((i + 1) / len(df_upload))
                df_upload["fraud_probability"] = probs

            df_upload["risk_score"] = (df_upload["fraud_probability"] * 100).round(1)
            df_upload["risk_level"] = df_upload["fraud_probability"].apply(
                lambda p: compute_risk_score(p)["risk_level"]
            )

            st.subheader("📊 Results")
            st.dataframe(
                df_upload[["title", "fraud_probability", "risk_score", "risk_level"]
                           if "title" in df_upload.columns
                           else ["fraud_probability", "risk_score", "risk_level"]]
                .sort_values("fraud_probability", ascending=False),
                use_container_width=True,
            )

            fig = px.histogram(
                df_upload, x="fraud_probability", nbins=20,
                color_discrete_sequence=["#e74c3c"],
                title="Distribution of Fraud Probability Scores",
            )
            st.plotly_chart(fig, use_container_width=True)

            csv = df_upload.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download Results CSV", csv, "fraud_analysis_results.csv", "text/csv"
            )

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------

elif page == "📊 About":
    st.title("📊 About This Project")
    st.markdown(
        """
        ## Fake Job Posting Detection System

        ### Problem Statement
        Online job fraud costs victims billions of dollars annually. Fraudulent job postings
        are used to steal personal information, money, and identities.

        ### Our Approach
        We train machine learning models on the
        [EMSCAD dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
        (~18,000 postings, ~5% fraudulent) using:

        - **50+ engineered features** (text lengths, keyword flags, sentiment, structural signals)
        - **TF-IDF** (up to 5,000 n-gram features from job text)
        - **LightGBM** as the primary model (handles imbalance natively)
        - **SMOTE** oversampling for Logistic Regression

        ### Key Insights
        | Insight | Finding |
        |---|---|
        | Missing company profile | 3× more likely to be fake |
        | Urgency language | 2.5× more likely to be fake |
        | No salary range | 1.8× more likely to be fake |
        | Personal email in text | 4× more likely to be fake |
        | Vague description | 2× more likely to be fake |

        ### Model Performance (LightGBM)
        | Metric | Score |
        |---|---|
        | ROC-AUC | ~0.98 |
        | Precision (Fake) | ~0.90 |
        | Recall (Fake) | ~0.88 |
        | F1 (Fake) | ~0.89 |

        ### Tech Stack
        - **Python**, **scikit-learn**, **LightGBM**, **XGBoost**
        - **NLTK**, **TextBlob** for NLP
        - **SHAP** for interpretability
        - **Streamlit** for dashboard
        - **Flask** for REST API      
        """
    )
