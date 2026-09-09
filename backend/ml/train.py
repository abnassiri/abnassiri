"""
SMS Phishing Detector - Model Training Pipeline
================================================
Dataset: UCI SMS Spam Collection
  Download: https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip
  Place file at: backend/ml/data/SMSSpamCollection.tsv

Usage (from backend/ directory):
  python ml/train.py
"""

import os
import sys

import pandas as pd
import numpy as np
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.preprocess import clean_text, extract_urls

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "SMSSpamCollection.tsv")
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def train():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at {DATA_PATH}")
        print("Download the UCI SMS Spam Collection and place it there.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH, sep="\t", names=["label", "text"], encoding="utf-8")
    print(f"Loaded {len(df)} messages  |  spam: {(df.label=='spam').sum()}  ham: {(df.label=='ham').sum()}")

    df["is_phishing"] = (df["label"] == "spam").astype(int)
    df["cleaned"] = df["text"].apply(clean_text)
    df["url_count"] = df["text"].apply(lambda x: len(extract_urls(x)))
    df["text_length"] = df["text"].str.len()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)
    X_text = vectorizer.fit_transform(df["cleaned"])
    X_numeric = csr_matrix(df[["url_count", "text_length"]].values)
    X = hstack([X_text, X_numeric])
    y = df["is_phishing"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{classification_report(y_test, y_pred, target_names=['ham', 'spam'])}")
    print(f"F1 Score (spam): {f1:.4f}")

    if f1 < 0.90:
        print("WARNING: F1 < 0.90 — consider adding more phishing examples.")

    joblib.dump(vectorizer, os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(clf, os.path.join(ARTIFACTS_DIR, "text_classifier.joblib"))
    print(f"\nArtifacts saved to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    train()
