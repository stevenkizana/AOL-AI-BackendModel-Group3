"""GET /api/health — cek status server dan kesiapan model ONNX (SYSTEM_DESIGN.md §3.2)."""
from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/api/health")
async def health(request: Request) -> dict:
    """Kembalikan status kesehatan layanan dan metadata model yang sedang termuat."""
    modeling = request.app.state.modeling
    if modeling is None:
        return {
            "status": "ok",
            "modeling": "unavailable",
            "model_version": None,
            "vocabulary_size": 0,
            "max_frames": None,
        }
    return {
        "status": "ok",
        "modeling": "loaded",
        "model_version": modeling.model_version,
        "vocabulary_size": len(modeling.vocabulary),
        "max_frames": modeling.max_frames,
    }
