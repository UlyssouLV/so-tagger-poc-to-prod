"""REST micro-service exposing both taggers.

Run: uvicorn so_tagger.api:app --reload   then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from so_tagger import AUTHOR, __version__, registry

app = FastAPI(
    title="Stack Overflow tag predictor",
    description=f"Predicts the primary tag of a Stack Overflow post from its title. Author: {AUTHOR}.",
    version=__version__,
)


class PredictRequest(BaseModel):
    titles: list[str] = Field(..., min_length=1, max_length=256, examples=[["How to sort a dict by value in Python?"]])
    model: Literal["ml", "dl"] = "ml"
    top_n: int = Field(3, ge=1, le=20)


class TagScore(BaseModel):
    tag: str
    score: float


class Prediction(BaseModel):
    title: str
    tags: list[TagScore]


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": {name: registry.is_available(name) for name in registry.MODEL_NAMES}}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    titles = [t.strip() for t in request.titles]
    if any(not t for t in titles):
        raise HTTPException(status_code=422, detail="Titles must not be empty.")
    try:
        model = registry.get_model(request.model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    results = model.predict(titles, top_n=request.top_n)
    return PredictResponse(
        model=request.model,
        predictions=[
            Prediction(title=title, tags=[TagScore(tag=tag, score=round(score, 4)) for tag, score in tags])
            for title, tags in zip(titles, results)
        ],
    )
