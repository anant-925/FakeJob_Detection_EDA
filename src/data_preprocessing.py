"""
data_preprocessing.py
---------------------
Handles loading, cleaning, and preprocessing of the fake job postings dataset.

Dataset: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
Columns: job_id, title, location, department, salary_range, company_profile,
         description, requirements, benefits, telecommuting, has_company_logo,
         has_questions, employment_type, required_experience, required_education,
         industry, function, fraudulent
"""

import re
import string
import logging

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from pyparsing import col

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NLTK Downloads
# ---------------------------------------------------------------------------

def download_nltk_resources():
    """Download required NLTK corpora if not already present."""
    resources = ["stopwords", "wordnet", "punkt", "omw-1.4"]
    for resource in resources:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the fake job postings CSV dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        Raw DataFrame.
    """
    logger.info("Loading dataset from %s", filepath)
    df = pd.read_csv(filepath)
    logger.info("Dataset shape: %s", df.shape)
    logger.info("Class distribution:\n%s", df["fraudulent"].value_counts())
    return df


# ---------------------------------------------------------------------------
# Inspection helpers
# ---------------------------------------------------------------------------

def summarize_dataset(df: pd.DataFrame) -> dict:
    """
    Return a high-level summary of the dataset.

    Returns a dict with keys: shape, dtypes, missing_counts,
    missing_pct, class_distribution, duplicates.
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    return {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "missing_counts": missing[missing > 0].to_dict(),
        "missing_pct": missing_pct[missing_pct > 0].to_dict(),
        "class_distribution": df["fraudulent"].value_counts().to_dict(),
        "class_imbalance_ratio": round(
            df["fraudulent"].value_counts()[0] / df["fraudulent"].value_counts()[1], 2
        ),
        "duplicates": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d duplicate rows", before - len(df))
    return df.reset_index(drop=True)


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values with domain-informed defaults.

    Strategy:
    - Text columns: fill with empty string (absence of text is itself a signal).
    - Binary/numeric columns: fill with 0.
    - Categorical columns: fill with 'Unknown'.
    """
    text_cols = [
        "title", "location", "department", "salary_range",
        "company_profile", "description", "requirements", "benefits",
    ]
    categorical_cols = [
        "employment_type", "required_experience", "required_education",
        "industry", "function",
    ]
    binary_cols = ["telecommuting", "has_company_logo", "has_questions"]

    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    for col in binary_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
        logger.info("Missing values handled.")
        return df


def clean_text(text: str, lemmatize: bool = True) -> str:
    """
    Clean a single text string:
    1. Lowercase
    2. Remove HTML tags
    3. Remove URLs
    4. Remove email addresses
    5. Remove punctuation and digits
    6. Remove extra whitespace
    7. Remove stopwords
    8. Lemmatize (optional)

    Args:
        text: Raw text string.
        lemmatize: Whether to apply lemmatization.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    download_nltk_resources()
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    # Lowercase
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)
    # Remove punctuation and digits
    text = text.translate(str.maketrans("", "", string.punctuation + string.digits))
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Tokenize, remove stopwords, optionally lemmatize
    tokens = text.split()
    if lemmatize:
        tokens = [
            lemmatizer.lemmatize(t)
            for t in tokens
            if t not in stop_words and len(t) > 2
        ]
    else:
        tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

    return " ".join(tokens)


def preprocess_text_columns(df: pd.DataFrame, lemmatize: bool = True) -> pd.DataFrame:
    """
    Apply clean_text to all major text columns and create combined text column.

    The combined column merges title + company_profile + description +
    requirements + benefits into one rich text feature.
    """
    text_cols = [
        "title", "company_profile", "description", "requirements", "benefits",
    ]
    for col in text_cols:
        if col in df.columns:
            logger.info("Cleaning text column: %s", col)
            df[f"{col}_clean"] = df[col].apply(
                lambda x: clean_text(x, lemmatize=lemmatize)
            )

    # Combined text feature
    df["combined_text"] = (
        df.get("title", pd.Series([""] * len(df))).fillna("") + " "
        + df.get("company_profile", pd.Series([""] * len(df))).fillna("") + " "
        + df.get("description", pd.Series([""] * len(df))).fillna("") + " "
        + df.get("requirements", pd.Series([""] * len(df))).fillna("") + " "
        + df.get("benefits", pd.Series([""] * len(df))).fillna("")
    )
    df["combined_text_clean"] = df["combined_text"].apply(
        lambda x: clean_text(x, lemmatize=lemmatize)
    )

    logger.info("Text preprocessing complete.")
    return df


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def preprocess_pipeline(filepath: str, lemmatize: bool = True) -> pd.DataFrame:
    """
    End-to-end preprocessing pipeline.

    Args:
        filepath: Path to raw CSV.
        lemmatize: Apply lemmatization in text cleaning.

    Returns:
        Cleaned and preprocessed DataFrame.
    """
    df = load_data(filepath)
    df = remove_duplicates(df)
    df = fill_missing_values(df)
    df = preprocess_text_columns(df, lemmatize=lemmatize)
    return df
