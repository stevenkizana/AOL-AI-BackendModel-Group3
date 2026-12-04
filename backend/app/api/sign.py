"""POST /api/match/sign (SYSTEM_DESIGN.md §3.2, ADR-002, ADR-004).

Endpoint publik & stateless untuk klasifikasi sekuens landmark tangan + pose BISINDO.
Urutan proses: validasi skema & duration_ms >= 500 -> cek ketersediaan Modeling
-> cek batas max_frames -> inferensi Modeling -> keputusan threshold (0.85 / 0.60).
Payload landmark tidak pernah disimpan atau di-log (ADR-007).
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from app.errors import ModelingUnavailable, PayloadTooLarge
from app.matching.sign import decide_sign_result
from app.modeling.client import ModelingClient
from app.modeling.sequence import SignSequence

MIN_DURATION_MS = 500

router = APIRouter()


class MatchSignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence: SignSequence
    duration_ms: StrictInt = Field(ge=MIN_DURATION_MS)


class TopKPrediction(BaseModel):
    phrase_id: str
    phrase_text: str
    confidence: float


class MatchSignResponse(BaseModel):
    phrase_id: str | None
    phrase_text: str | None
    confidence: float
    action: Literal["accepted", "pending_confirmation", "rejected"]
    top_k: list[TopKPrediction] = Field(default_factory=list)


@router.post("/api/match/sign", response_model=MatchSignResponse)
async def match_sign(body: MatchSignRequest, request: Request) -> MatchSignResponse:
    """Jalankan pengenalan isyarat BISINDO pada sekuens landmark dan terapkan threshold keyakinan."""
    modeling: ModelingClient | None = request.app.state.modeling
    if modeling is None:
        raise ModelingUnavailable("Modeling is not available")

    n_frames = len(body.sequence.frames)
    if n_frames > modeling.max_frames:
        raise PayloadTooLarge(f"sequence has {n_frames} frames (max {modeling.max_frames})")

    result = await modeling.match_sign(body.sequence)
    decision = decide_sign_result(result)

    return MatchSignResponse(
        phrase_id=decision.phrase_id,
        phrase_text=decision.phrase_text,
        confidence=decision.confidence,
        action=decision.action,
        top_k=[
            TopKPrediction(
                phrase_id=item.phraseId,
                phrase_text=item.label,
                confidence=item.confidence,
            )
            for item in decision.top_k
        ],
    )
