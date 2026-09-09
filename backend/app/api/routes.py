from fastapi import APIRouter, Request, HTTPException

from app.models.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health(request: Request) -> HealthResponse:
    scorer = getattr(request.app.state, "scorer", None)
    model_loaded = scorer is not None and scorer._classifier.is_loaded
    return HealthResponse(status="ok", model_loaded=model_loaded)


@router.post("/analyze", response_model=AnalyzeResponse, tags=["detection"])
async def analyze(request: Request, body: AnalyzeRequest) -> AnalyzeResponse:
    scorer = getattr(request.app.state, "scorer", None)
    if scorer is None or not scorer._classifier.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python ml/train.py` first.",
        )

    if not body.text or not body.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty.")

    return scorer.score(body.text.strip(), source=body.source)
