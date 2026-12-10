"""Scoring API for the published demo scorecard.

Run: ``uvicorn scorecraft.serving.api:create_app --factory``. The card is loaded once at
start-up, so a missing or incompatible card fails there, not on every request.
"""

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from scorecraft.paths import MODELS_DIR
from scorecraft.serving.applicant import Applicant, to_features
from scorecraft.serving.card import load_card

DISCLAIMER = (
    "Demo scorecard trained on synthetic applicants for illustration; not a lending decision."
)


class ScoreOut(BaseModel):
    score: int
    pd: float
    decision: Literal["approve", "decline"]
    cutoff_pd: float
    reasons: list[str]
    disclaimer: str


def create_app(card_path: str | Path | None = None) -> FastAPI:
    path = card_path or os.environ.get("SCORECRAFT_CARD") or MODELS_DIR / "demo_scorecard.json"
    card = load_card(path)
    app = FastAPI(
        title="Scorecraft scoring API",
        version=str(card.version),
        description="Credit scorecard: score, probability of default, decision and reasons.",
    )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "card_version": card.version,
            "trained_on": card.meta.get("trained_on"),
        }

    @app.post("/score", response_model=ScoreOut)
    def score(applicant: Applicant) -> ScoreOut:
        d = card.score(to_features(applicant))
        return ScoreOut(
            score=round(d.score),
            pd=round(d.pd, 4),
            decision="approve" if d.approved else "decline",
            cutoff_pd=card.cutoff_pd,
            reasons=d.reasons,
            disclaimer=DISCLAIMER,
        )

    return app
