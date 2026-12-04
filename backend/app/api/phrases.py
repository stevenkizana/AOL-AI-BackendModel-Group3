"""GET /api/phrases (SYSTEM_DESIGN.md §3.2).

Publik, read-only, stateless. Mengembalikan daftar 43 kosakata BISINDO aktif beserta
aliasnya langsung dari artefak model yang termuat (tanpa database).
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.errors import ModelingUnavailable
from app.modeling.client import ModelingClient

router = APIRouter()


class PhraseItem(BaseModel):
    phrase_id: str
    text: str
    aliases: list[str]


class PhrasesResponse(BaseModel):
    items: list[PhraseItem]


@router.get("/api/phrases", response_model=PhrasesResponse)
async def list_phrases(request: Request) -> PhrasesResponse:
    """Kembalikan daftar kosakata BISINDO terlatih yang aktif pada model."""
    modeling: ModelingClient | None = request.app.state.modeling
    if modeling is None:
        raise ModelingUnavailable("Modeling is not available")
    return PhrasesResponse(
        items=[
            PhraseItem(
                phrase_id=entry.phrase_id,
                text=entry.text,
                aliases=list(entry.aliases),
            )
            for entry in modeling.vocabulary
        ]
    )
