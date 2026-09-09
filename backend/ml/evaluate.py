"""
Evaluate the trained model and show top suspicious keywords.

Usage (from backend/ directory):
  python ml/evaluate.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.preprocess import clean_text, extract_urls

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "SMSSpamCollection.tsv")
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def main():
    vectorizer = joblib.load(os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.joblib"))
    clf = joblib.load(os.path.join(ARTIFACTS_DIR, "text_classifier.joblib"))

    df = pd.read_csv(DATA_PATH, sep="\t", names=["label", "text"], encoding="utf-8")
    df["is_phishing"] = (df["label"] == "spam").astype(int)

    cleaned = df["text"].apply(clean_text)
    X_text = vectorizer.transform(cleaned)
    X_numeric = csr_matrix(df["text"].apply(lambda x: [len(extract_urls(x)), len(x)]).tolist())
    X = hstack([X_text, X_numeric])

    y = df["is_phishing"].values
    y_pred = clf.predict(X)

    print("Classification Report:")
    print(classification_report(y, y_pred, target_names=["ham", "spam"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y, y_pred))

    feature_names = vectorizer.get_feature_names_out().tolist() + ["url_count", "text_length"]
    coefs = clf.coef_[0]
    top_idx = np.argsort(coefs)[-20:][::-1]
    print("\nTop 20 phishing indicators (LogReg coefficient):")
    for idx in top_idx:
        if idx < len(feature_names):
            print(f"  {feature_names[idx]:30s}  coef={coefs[idx]:.4f}")


if __name__ == "__main__":
    main()
