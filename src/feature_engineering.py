"""
feature_engineering.py
-----------------------
Creates rich features from the cleaned fake-job-postings dataset.

Feature groups
--------------
1. Text-length features     – lengths of key text fields
2. Structural flags         – binary indicators for missing/present fields
3. Keyword flags            – red-flag phrase detection
4. Salary features          – presence and plausibility of salary info
5. TF-IDF vectors           – bag-of-words representation of combined text
6. Sentiment / tone         – polarity & subjectivity via TextBlob
7. NER-based flags          – email / phone / URL counts in raw text
"""

import re
import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from textblob import TextBlob

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Red-flag keyword lists
# ---------------------------------------------------------------------------

URGENCY_KEYWORDS = [
    "urgent", "immediate", "asap", "right away", "start immediately",
    "no experience", "no experience needed", "work from home",
    "make money", "earn money fast", "get rich", "unlimited income",
    "be your own boss", "financial freedom", "weekly pay",
    "part time", "easy money", "100% remote", "flexible hours",
]

SUSPICIOUS_PHRASES = [
    "send your cv", "send resume", "whatsapp", "wire transfer",
    "western union", "pay registration", "registration fee",
    "training fee", "processing fee", "money back guarantee",
    "government approved", "iso certified", "guarantee",
    "no investment", "risk free", "multi-level", "mlm",
]

VAGUE_PHRASES = [
    "various", "etc", "and more", "many others", "general duties",
    "other duties", "as required", "tasks as assigned",
]


# ---------------------------------------------------------------------------
# 1. Text-length features
# ---------------------------------------------------------------------------

def add_text_length_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add character- and word-count features for key text fields."""
    fields = ["title", "company_profile", "description", "requirements", "benefits"]
    for field in fields:
        if field in df.columns:
            df[f"{field}_char_len"] = df[field].fillna("").str.len()
            df[f"{field}_word_count"] = (
                df[field].fillna("").str.split().str.len()
            )
    logger.info("Text-length features added.")
    return df


# ---------------------------------------------------------------------------
# 2. Structural binary flags
# ---------------------------------------------------------------------------

def add_structural_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Binary flags for presence/absence of key fields.
    Fraudulent postings often omit company info, salary, requirements etc.
    """
    flag_map = {
        "has_salary_range": "salary_range",
        "has_department": "department",
        "has_company_profile": "company_profile",
        "has_description": "description",
        "has_requirements": "requirements",
        "has_benefits": "benefits",
        "has_industry": "industry",
        "has_function": "function",
        "has_employment_type": "employment_type",
        "has_required_experience": "required_experience",
        "has_required_education": "required_education",
    }
    for new_col, src_col in flag_map.items():
        if src_col in df.columns:
            df[new_col] = (
                df[src_col]
                .fillna("")
                .apply(lambda x: 0 if str(x).strip() in ("", "Unknown", "nan") else 1)
            )

    # Count how many structural fields are missing (high count = suspicious)
    flag_cols = [c for c in df.columns if c.startswith("has_") and c in flag_map]
    df["missing_field_count"] = len(flag_cols) - df[flag_cols].sum(axis=1)
    logger.info("Structural flag features added.")
    return df


# ---------------------------------------------------------------------------
# 3. Keyword / phrase flags
# ---------------------------------------------------------------------------

def _contains_keyword(text: str, keywords: list) -> int:
    """Return 1 if any keyword appears in text, else 0."""
    if not isinstance(text, str):
        return 0
    text_lower = text.lower()
    return int(any(kw in text_lower for kw in keywords))


def add_keyword_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag postings that contain urgency, suspicious, or vague phrases.
    These are strong indicators of fraudulent postings.
    """
    combined = df.get("combined_text", pd.Series([""] * len(df))).fillna("")

    df["has_urgency_keywords"] = combined.apply(
        lambda t: _contains_keyword(t, URGENCY_KEYWORDS)
    )
    df["has_suspicious_phrases"] = combined.apply(
        lambda t: _contains_keyword(t, SUSPICIOUS_PHRASES)
    )
    df["has_vague_phrases"] = combined.apply(
        lambda t: _contains_keyword(t, VAGUE_PHRASES)
    )
    df["urgency_keyword_count"] = combined.apply(
        lambda t: sum(1 for kw in URGENCY_KEYWORDS if kw in t.lower())
        if isinstance(t, str) else 0
    )
    logger.info("Keyword flag features added.")
    return df


# ---------------------------------------------------------------------------
# 4. Salary features
# ---------------------------------------------------------------------------

def add_salary_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse salary_range to extract numeric bounds.
    Unrealistic salaries (e.g. $1M/year entry-level) are a red flag.
    """
    if "salary_range" not in df.columns:
        return df

    def parse_salary(s):
        if not isinstance(s, str) or not s.strip():
            return np.nan, np.nan
        nums = re.findall(r"\d+", s.replace(",", ""))
        nums = [int(n) for n in nums if n]
        if len(nums) >= 2:
            return float(min(nums)), float(max(nums))
        if len(nums) == 1:
            return float(nums[0]), float(nums[0])
        return np.nan, np.nan

    parsed = df["salary_range"].apply(parse_salary)
    df["salary_min"] = parsed.apply(lambda x: x[0])
    df["salary_max"] = parsed.apply(lambda x: x[1])
    df["salary_range_width"] = df["salary_max"] - df["salary_min"]

    # Unrealistic salary: max > $500k (potential scam bait)
    df["has_unrealistic_salary"] = (
        df["salary_max"].fillna(0).apply(lambda x: 1 if x > 500000 else 0)
    )
    logger.info("Salary features added.")
    return df


# ---------------------------------------------------------------------------
# 5. NER-based contact info flags
# ---------------------------------------------------------------------------

def add_contact_info_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count emails, phone numbers, and URLs in raw text fields.
    Fraudulent postings often embed personal contact info.
    """
    email_pattern = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE)
    phone_pattern = re.compile(
        r"(\+?\d[\d\s\-().]{7,}\d)", re.IGNORECASE
    )
    url_pattern = re.compile(
        r"https?://\S+|www\.\S+", re.IGNORECASE
    )

    combined_raw = (
        df.get("description", pd.Series([""] * len(df))).fillna("") + " "
        + df.get("requirements", pd.Series([""] * len(df))).fillna("") + " "
        + df.get("company_profile", pd.Series([""] * len(df))).fillna("")
    )

    df["email_count"] = combined_raw.apply(lambda t: len(email_pattern.findall(t)))
    df["phone_count"] = combined_raw.apply(lambda t: len(phone_pattern.findall(t)))
    df["url_count"] = combined_raw.apply(lambda t: len(url_pattern.findall(t)))
    df["has_email_in_posting"] = (df["email_count"] > 0).astype(int)
    logger.info("Contact-info flag features added.")
    return df


# ---------------------------------------------------------------------------
# 6. Sentiment features
# ---------------------------------------------------------------------------

def add_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use TextBlob to compute polarity and subjectivity of combined text.

    - High subjectivity (emotionally loaded language) is common in scams.
    - Very positive polarity ("amazing opportunity!") can be a red flag.
    """
    combined = df.get("combined_text", pd.Series([""] * len(df))).fillna("")

    def get_polarity(text):
        try:
            return TextBlob(str(text)).sentiment.polarity
        except Exception:
            return 0.0

    def get_subjectivity(text):
        try:
            return TextBlob(str(text)).sentiment.subjectivity
        except Exception:
            return 0.0

    df["sentiment_polarity"] = combined.apply(get_polarity)
    df["sentiment_subjectivity"] = combined.apply(get_subjectivity)
    logger.info("Sentiment features added.")
    return df


# ---------------------------------------------------------------------------
# 7. TF-IDF vectorizer
# ---------------------------------------------------------------------------

def build_tfidf_features(
    train_texts: pd.Series,
    test_texts: pd.Series = None,
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
) -> tuple:
    """
    Fit a TF-IDF vectorizer on train_texts, transform both sets.

    Args:
        train_texts: Series of cleaned text (training set).
        test_texts:  Series of cleaned text (test set). Optional.
        max_features: Vocabulary size cap.
        ngram_range:  Unigrams + bigrams by default.

    Returns:
        (vectorizer, X_train_tfidf, X_test_tfidf or None)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
    )
    X_train = vectorizer.fit_transform(train_texts.fillna(""))
    X_test = vectorizer.transform(test_texts.fillna("")) if test_texts is not None else None
    logger.info(
        "TF-IDF vocabulary size: %d", len(vectorizer.vocabulary_)
    )
    return vectorizer, X_train, X_test


# ---------------------------------------------------------------------------
# Full feature engineering pipeline
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature engineering steps in sequence.

    Assumes df has already been preprocessed by data_preprocessing.py.
    """
    df = add_text_length_features(df)
    df = add_structural_flags(df)
    df = add_keyword_flags(df)
    df = add_salary_features(df)
    df = add_contact_info_flags(df)
    df = add_sentiment_features(df)
    logger.info("Feature engineering complete. Shape: %s", df.shape)
    return df


# ---------------------------------------------------------------------------
# Feature list helpers
# ---------------------------------------------------------------------------

NUMERIC_FEATURE_COLS = [
    # Length features
    "title_char_len", "title_word_count",
    "company_profile_char_len", "company_profile_word_count",
    "description_char_len", "description_word_count",
    "requirements_char_len", "requirements_word_count",
    "benefits_char_len", "benefits_word_count",
    # Structural flags
    "telecommuting", "has_company_logo", "has_questions",
    "has_salary_range", "has_department", "has_company_profile",
    "has_description", "has_requirements", "has_benefits",
    "has_industry", "has_function", "has_employment_type",
    "has_required_experience", "has_required_education",
    "missing_field_count",
    # Keyword flags
    "has_urgency_keywords", "has_suspicious_phrases", "has_vague_phrases",
    "urgency_keyword_count",
    # Salary
    "has_unrealistic_salary",
    # Contact
    "email_count", "phone_count", "url_count", "has_email_in_posting",
    # Sentiment
    "sentiment_polarity", "sentiment_subjectivity",
]
