"""
SMS Phishing Detector - FastAPI application entry point.

Run with:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.services.text_classifier import TextClassifier
from app.services.risk_scorer import RiskScorer

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading phishing detection model...")
    classifier = TextClassifier(settings.model_artifacts_path)
    try:
        classifier.load()
        app.state.scorer = RiskScorer(classifier)
        logger.info("Model loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(f"Model not found: {e}. /analyze will return 503 until trained.")
        app.state.scorer = None
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="SMS Phishing Detector API",
    description="Detects phishing in SMS and WhatsApp messages using ML + URL heuristics.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
