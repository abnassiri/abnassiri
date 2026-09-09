"""Combines text classifier score and URL analysis into a final risk level."""

from app.services.text_classifier import TextClassifier, ClassificationResult
from app.services.url_analyzer import URLResult, analyze_all_urls
from app.models.schemas import AnalyzeResponse, URLResult as URLResultSchema

TEXT_WEIGHT = 0.6
URL_WEIGHT = 0.4
SAFE_THRESHOLD = 35.0
PHISHING_THRESHOLD = 66.0
URL_BOOST_THRESHOLD = 61.0
URL_BOOST_MINIMUM = 70.0


def _risk_level(score: float) -> str:
    if score >= PHISHING_THRESHOLD:
        return "PHISHING"
    if score >= SAFE_THRESHOLD:
        return "SUSPICIOUS"
    return "SAFE"


class RiskScorer:
    def __init__(self, classifier: TextClassifier):
        self._classifier = classifier

    def score(self, text: str, source: str = "manual") -> AnalyzeResponse:
        classification: ClassificationResult = self._classifier.classify(text)
        url_results: list[URLResult] = analyze_all_urls(text)

        text_score = classification.probability * 100.0
        max_url_score = max((r.score for r in url_results), default=0.0)

        combined = TEXT_WEIGHT * text_score + URL_WEIGHT * max_url_score
        if max_url_score > URL_BOOST_THRESHOLD:
            combined = max(combined, URL_BOOST_MINIMUM)
        combined = min(combined, 100.0)

        return AnalyzeResponse(
            risk_level=_risk_level(combined),
            risk_score=round(combined, 2),
            text_score=round(text_score, 2),
            url_analysis=[URLResultSchema(url=r.url, score=r.score, flags=r.flags) for r in url_results],
            suspicious_keywords=classification.suspicious_keywords,
            confidence=round(abs(classification.probability - 0.5) * 2, 4),
            source=source,
        )
