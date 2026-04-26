"""
model_training.py
-----------------
Trains and cross-validates multiple classifiers for fake-job detection.

Models trained
--------------
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Class imbalance handling
------------------------
- SMOTE oversampling (imbalanced-learn)
- class_weight='balanced' for tree models
"""

import logging
import os
import joblib

import numpy as np
import pandas as pd
from scipy.sparse import hstack, issparse

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def get_models(random_state: int = 42) -> dict:
    """
    Return a dictionary of model name -> sklearn-compatible estimator.

    All tree-based models use class_weight or scale_pos_weight to handle
    class imbalance natively.
    """
    models = {
        "logistic_regression": ImbPipeline([
            ("smote", SMOTE(random_state=random_state, k_neighbors=5)),
            ("scaler", StandardScaler(with_mean=False)),
            ("clf", LogisticRegression(
                C=1.0, max_iter=1000, random_state=random_state,
                class_weight="balanced", solver="lbfgs",
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=17,      # ratio of negatives/positives: ~16,000 real / ~900 fake ≈ 17
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
    }
    return models


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validate_models(
    X,
    y: pd.Series,
    models: dict = None,
    cv_folds: int = 5,
    random_state: int = 42,
    scoring: list = None,
) -> pd.DataFrame:
    """
    Run stratified k-fold cross-validation for all models.

    Args:
        X:            Feature matrix (dense or sparse).
        y:            Target series (0/1).
        models:       Dict of model_name -> estimator. Defaults to get_models().
        cv_folds:     Number of CV folds.
        random_state: Seed for reproducibility.
        scoring:      List of sklearn scoring strings.

    Returns:
        DataFrame with mean ± std for each metric × model.
    """
    if models is None:
        models = get_models(random_state)
    if scoring is None:
        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results = {}

    for name, model in models.items():
        logger.info("Cross-validating: %s (%d folds)", name, cv_folds)
        scores = cross_validate(
            model, X, y, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise"
        )
        row = {}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{metric}_std"] = round(float(np.std(vals)), 4)
        results[name] = row
        logger.info("%s: F1=%.4f ± %.4f", name, row["f1_mean"], row["f1_std"])

    return pd.DataFrame(results).T


# ---------------------------------------------------------------------------
# Train final model
# ---------------------------------------------------------------------------

def train_model(X_train, y_train, model_name: str = "lightgbm", random_state: int = 42):
    """
    Train a single model on the full training set.

    Args:
        X_train:     Training features.
        y_train:     Training labels.
        model_name:  Key into get_models() dict.
        random_state: Seed.

    Returns:
        Fitted estimator.
    """
    models = get_models(random_state)
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models)}")
    model = models[model_name]
    logger.info("Training final model: %s", model_name)
    model.fit(X_train, y_train)
    logger.info("Training complete.")
    return model


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(model, path: str):
    """Save a fitted model to disk using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def load_model(path: str):
    """Load a model from disk."""
    model = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return model
