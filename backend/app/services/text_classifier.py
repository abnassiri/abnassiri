"""TF-IDF + Logistic Regression phishing text classifier."""

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import joblib
from scipy.sparse import hstack, csr_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.preprocess import clean_text, extract_urls


@dataclass
class ClassificationResult:
    probability: float
    label: str
    suspicious_keywords: list[str] = field(default_factory=list)


class TextClassifier:
    def __init__(self, artifacts_path: str):
        self.artifacts_path = artifacts_path
        self._vectorizer = None
        self._clf = None
        self._loaded = False

    def load(self) -> None:
        vpath = os.path.join(self.artifacts_path, "tfidf_vectorizer.joblib")
        cpath = os.path.join(self.artifacts_path, "text_classifier.joblib")
        if not os.path.exists(vpath) or not os.path.exists(cpath):
            raise FileNotFoundError(
                f"Artifacts not found in '{self.artifacts_path}'. Run `python ml/train.py` first."
            )
        self._vectorizer = joblib.load(vpath)
        self._clf = joblib.load(cpath)
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def classify(self, text: str) -> ClassificationResult:
        if not self._loaded:
            raise RuntimeError("Classifier not loaded. Call load() first.")

        cleaned = clean_text(text)
        X_text = self._vectorizer.transform([cleaned])
        X_numeric = csr_matrix([[len(extract_urls(text)), len(text)]])
        X = hstack([X_text, X_numeric])

        proba = self._clf.predict_proba(X)[0]
        phishing_proba = float(proba[1])
        label = "spam" if phishing_proba >= 0.5 else "ham"

        return ClassificationResult(
            probability=phishing_proba,
            label=label,
            suspicious_keywords=self._top_keywords(cleaned),
        )

    def _top_keywords(self, cleaned_text: str, top_n: int = 10) -> list[str]:
        if not self._loaded:
            return []
        coefs = self._clf.coef_[0]
        vocab = self._vectorizer.vocabulary_
        tokens = set(cleaned_text.split())
        scored = [(t, coefs[vocab[t]]) for t in tokens if t in vocab and coefs[vocab[t]] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:top_n]]
