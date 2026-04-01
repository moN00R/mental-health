"""
train.py
--------
Standalone training script for the Mental Health in Tech classifier.

Usage:
    python src/train.py

Trains Logistic Regression and Random Forest models on the processed dataset,
prints evaluation results, and saves all plots to reports/figures/.
"""

import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Allow imports from project root
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.data_cleaning import clean_survey_dataframe, encoding_pipeline
from src.evaluation import full_model_eval

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_DATA_PATH       = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'survey.csv')
CLEANED_DATA_PATH   = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'cleaned_survey.csv')
ENCODED_DATA_PATH   = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'encoded_survey.csv')


def load_and_prepare_data():
    """Load raw data, clean it, encode it, and return train/test splits."""
    print("── [1/3] Loading & Cleaning Data ─────────────────────────────────────")
    df_raw = pd.read_csv(RAW_DATA_PATH)
    df_clean = clean_survey_dataframe(df_raw)
    df_clean.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"  Cleaned dataset saved → {CLEANED_DATA_PATH}")

    print("── [2/3] Encoding Features ────────────────────────────────────────────")
    df_encoded = encoding_pipeline(df_clean)
    df_encoded.to_csv(ENCODED_DATA_PATH, index=False)
    print(f"  Encoded dataset saved → {ENCODED_DATA_PATH}")

    X = df_encoded.drop('treatment', axis=1)
    y = df_encoded['treatment']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Scale features and train Logistic Regression."""
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_sc, y_train)

    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='accuracy')
    print(f"\n  Cross-Val Scores : {cv_scores.round(4)}")
    print(f"  CV Mean ± Std    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    full_model_eval(model, X_train_sc, X_test_sc, y_train, y_test,
                    X_train.columns, "Logistic Regression")
    return model


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train a regularised Random Forest (anti-overfit parameters applied)."""
    # max_depth=5 and min_samples_leaf=5 prevent the 100% training accuracy overfit
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"\n  Cross-Val Scores : {cv_scores.round(4)}")
    print(f"  CV Mean ± Std    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    full_model_eval(model, X_train, X_test, y_train, y_test,
                    X_train.columns, "Random Forest")
    return model


def main():
    print("\n" + "="*65)
    print("   Mental Health in Tech — Model Training Pipeline")
    print("="*65 + "\n")

    X_train, X_test, y_train, y_test = load_and_prepare_data()

    print("\n── [3/3] Training Models ──────────────────────────────────────────────")
    print("\n▶  Logistic Regression")
    train_logistic_regression(X_train, X_test, y_train, y_test)

    print("\n▶  Random Forest (Tuned — max_depth=5, min_samples_leaf=5)")
    train_random_forest(X_train, X_test, y_train, y_test)

    print("\n" + "="*65)
    print("   Training complete. Figures saved to reports/figures/")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
