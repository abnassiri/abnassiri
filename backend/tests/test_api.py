"""Integration tests for the FastAPI endpoints (model mocked)."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import AnalyzeResponse, URLResult
from app.services.risk_scorer import RiskScorer
from app.services.text_classifier import TextClassifier


def _mock_scorer(risk_level="PHISHING", score=85.0):
    scorer = MagicMock(spec=RiskScorer)
    scorer._classifier = MagicMock(spec=TextClassifier)
    scorer._classifier.is_loaded = True
    scorer.score.return_value = AnalyzeResponse(
        risk_level=risk_level,
        risk_score=score,
        text_score=80.0,
        url_analysis=[URLResult(url="http://evil.tk/login", score=90.0, flags=["suspicious_tld"])],
        suspicious_keywords=["verify", "suspended"],
        confidence=0.92,
        source="sms",
    )
    return scorer


@pytest.fixture
def client():
    app.state.scorer = _mock_scorer()
    return TestClient(app)


@pytest.fixture
def client_no_model():
    app.state.scorer = None
    return TestClient(app)


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_health_no_model(client_no_model):
    r = client_no_model.get("/health")
    assert r.json()["model_loaded"] is False


def test_analyze_phishing(client):
    r = client.post("/analyze", json={
        "text": "URGENT: account suspended. Verify: http://paypal.com.tk/login",
        "source": "sms",
    })
    assert r.status_code == 200
    d = r.json()
    assert d["risk_level"] == "PHISHING"
    assert isinstance(d["suspicious_keywords"], list)


def test_analyze_empty_text(client):
    r = client.post("/analyze", json={"text": "   ", "source": "manual"})
    assert r.status_code == 422


def test_analyze_no_model(client_no_model):
    r = client_no_model.post("/analyze", json={"text": "Hello", "source": "sms"})
    assert r.status_code == 503


def test_response_schema(client):
    r = client.post("/analyze", json={"text": "Some message", "source": "manual"})
    keys = {"risk_level", "risk_score", "text_score", "url_analysis",
            "suspicious_keywords", "confidence", "source"}
    assert keys.issubset(r.json().keys())
