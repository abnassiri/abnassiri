from typing import Literal
from pydantic import BaseModel


class AnalyzeRequest(BaseModel):
    text: str
    source: Literal["sms", "whatsapp", "manual"] = "manual"


class URLResult(BaseModel):
    url: str
    score: float
    flags: list[str]


class AnalyzeResponse(BaseModel):
    risk_level: Literal["SAFE", "SUSPICIOUS", "PHISHING"]
    risk_score: float
    text_score: float
    url_analysis: list[URLResult]
    suspicious_keywords: list[str]
    confidence: float
    source: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
