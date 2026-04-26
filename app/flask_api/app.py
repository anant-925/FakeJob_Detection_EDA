"""
Flask API for Fake Job Posting Detection (FIXED VERSION)
"""

import os
import sys
import json
import logging
import re

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data_preprocessing import fill_missing_values
from src.feature_engineering import engineer_features, NUMERIC_FEATURE_COLS
from src.model_evaluation import compute_risk_score

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Load model artifacts
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "..", "models")

_model = None
_vectorizer = None


def load_artifacts():
    global _model, _vectorizer

    model_path = os.path.join(MODEL_DIR, "best_model.joblib")
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")

    if not os.path.exists(model_path):
        logger.warning("Model not found. Train first.")
        return False

    _model = joblib.load(model_path)
    _vectorizer = joblib.load(vec_path)

    logger.info("Artifacts loaded successfully.")
    return True


# ---------------------------------------------------------------------------
# Fast text cleaning (MATCHES TRAINING)
# ---------------------------------------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS = [
    "title", "location", "department", "salary_range",
    "company_profile", "description", "requirements", "benefits",
    "telecommuting", "has_company_logo", "has_questions",
    "employment_type", "required_experience", "required_education",
    "industry", "function",
]


def posting_to_features(posting: dict):
    row = {col: posting.get(col, "") for col in EXPECTED_COLUMNS}
    df = pd.DataFrame([row])

    # ✅ Fix numeric columns
    NUMERIC_SAFE_COLS = ["telecommuting", "has_company_logo", "has_questions"]
    for col in NUMERIC_SAFE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing values
    df = fill_missing_values(df)

    # Clean text
    df['title'] = df['title'].fillna("").apply(clean_text)
    df['description'] = df['description'].fillna("").apply(clean_text)

    # Combine text
    df['combined_text_clean'] = df['title'] + " " + df['description']

    # Feature engineering
    df = engineer_features(df)

    # Numeric features
    numeric_cols = [c for c in NUMERIC_FEATURE_COLS if c in df.columns]
    X_numeric = df[numeric_cols].fillna(0).values

    # TF-IDF (safe)
    text_data = df["combined_text_clean"].fillna("")
    X_tfidf = _vectorizer.transform(text_data)

    return X_numeric, X_tfidf, df
def build_feature_matrix(X_numeric, X_tfidf):
    from scipy.sparse import hstack, csr_matrix
    return hstack([csr_matrix(X_numeric), X_tfidf])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def home():
    return {
        "message": "Fake Job Detection API 🚀",
        "endpoints": ["/health", "/predict", "/predict/batch"]
    }


@app.route("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None
    }


@app.route("/predict", methods=["POST"])
def predict():

    if _model is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True)

    try:
        X_num, X_tfidf, df = posting_to_features(data)
        X = build_feature_matrix(X_num, X_tfidf)

        prob = float(_model.predict_proba(X)[0, 1])
        pred = int(prob >= 0.5)

        risk = compute_risk_score(prob)

        return jsonify({
            "fraudulent": pred,
            "probability": round(prob, 4),
            "risk_score": risk["risk_score"],
            "risk_level": risk["risk_level"],
            "explanation": risk["explanation"]
        })

    except Exception as e:
        import traceback
        traceback.print_exc()  # 🔥 debug in terminal
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():

    data = request.get_json(force=True)
    postings = data.get("postings", [])

    results = []

    for post in postings:
        try:
            X_num, X_tfidf, df = posting_to_features(post)
            X = build_feature_matrix(X_num, X_tfidf)

            prob = float(_model.predict_proba(X)[0, 1])
            pred = int(prob >= 0.5)

            risk = compute_risk_score(prob)

            results.append({
                "fraudulent": pred,
                "probability": round(prob, 4),
                "risk_score": risk["risk_score"],
                "risk_level": risk["risk_level"]
            })

        except Exception as e:
            results.append({"error": str(e)})

    return jsonify({"results": results})


# ---------------------------------------------------------------------------
# Run app
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    load_artifacts()
    app.run(host="0.0.0.0", port=5000)