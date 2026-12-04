"""API contract test untuk POST /api/match/sign, GET /api/phrases, dan GET /api/health."""
from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.errors import ModelingTimeout, ModelingUnavailable
from app.main import create_app
from app.modeling.client import VocabularyEntry
from app.modeling.contract import ModelingSignResult, TopKItem
from app.modeling.sequence import SignSequence


class FakeModelingClient:
    def __init__(
        self,
        result: ModelingSignResult | Exception | None = None,
        *,
        max_frames: int = 10,
    ) -> None:
        self._result = result or ModelingSignResult(
            phraseId="label_10",
            label="Terima kasih",
            confidence=0.9312,
            action="accept",
            topK=[TopKItem(phraseId="label_10", label="Terima kasih", confidence=0.9312)],
        )
        self._max_frames = max_frames

    @property
    def max_frames(self) -> int:
        return self._max_frames

    @property
    def model_version(self) -> str | None:
        return "test-bilstm-v1"

    @property
    def vocabulary(self) -> list[VocabularyEntry]:
        return [
            VocabularyEntry(phrase_id="label_00", text="Air", aliases=("air minum",)),
            VocabularyEntry(phrase_id="label_10", text="Terima kasih", aliases=("makasih",)),
        ]

    async def match_sign(self, _sequence: SignSequence) -> ModelingSignResult:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def _valid_sequence(n_frames: int = 2) -> dict[str, Any]:
    hand = {
        "landmarks": [[0.5, 0.5, 0.0] for _ in range(21)],
        "handedness": "Right",
        "score": 0.95,
    }
    return {
        "frames": [
            {"t_ms": float(i * 33), "hands": [hand], "pose": None}
            for i in range(n_frames)
        ],
        "mirrored": False,
        "width": 640,
        "height": 480,
    }


def test_health_loaded_and_unavailable() -> None:
    app_ok = create_app(modeling_factory=lambda: FakeModelingClient())
    with TestClient(app_ok) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json() == {
            "status": "ok",
            "modeling": "loaded",
            "model_version": "test-bilstm-v1",
            "vocabulary_size": 2,
            "max_frames": 10,
        }

    def _fail():
        raise ModelingUnavailable("no artifact")

    app_down = create_app(modeling_factory=_fail)
    with TestClient(app_down) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["modeling"] == "unavailable"
        assert r.json()["vocabulary_size"] == 0


def test_phrases_endpoint() -> None:
    app = create_app(modeling_factory=lambda: FakeModelingClient())
    with TestClient(app) as client:
        r = client.get("/api/phrases")
        assert r.status_code == 200
        assert r.json() == {
            "items": [
                {"phrase_id": "label_00", "text": "Air", "aliases": ["air minum"]},
                {"phrase_id": "label_10", "text": "Terima kasih", "aliases": ["makasih"]},
            ]
        }


def test_match_sign_accepted_confirm_rejected() -> None:
    app = create_app(modeling_factory=lambda: FakeModelingClient())
    with TestClient(app) as client:
        r = client.post("/api/match/sign", json={"sequence": _valid_sequence(), "duration_ms": 900})
        assert r.status_code == 200
        data = r.json()
        assert data["action"] == "accepted"
        assert data["phrase_id"] == "label_10"
        assert data["phrase_text"] == "Terima kasih"
        assert len(data["top_k"]) == 1

    confirm_res = ModelingSignResult(
        phraseId="label_00", label="Air", confidence=0.72, action="confirm"
    )
    with TestClient(create_app(modeling_factory=lambda: FakeModelingClient(confirm_res))) as client:
        r = client.post("/api/match/sign", json={"sequence": _valid_sequence(), "duration_ms": 900})
        assert r.status_code == 200
        assert r.json()["action"] == "pending_confirmation"

    reject_res = ModelingSignResult(
        phraseId=None, label=None, confidence=0.31, action="reject", reason="none_class"
    )
    with TestClient(create_app(modeling_factory=lambda: FakeModelingClient(reject_res))) as client:
        r = client.post("/api/match/sign", json={"sequence": _valid_sequence(), "duration_ms": 900})
        assert r.status_code == 200
        assert r.json()["action"] == "rejected"
        assert r.json()["phrase_id"] is None
        assert r.json()["phrase_text"] is None


def test_match_sign_validation_and_error_codes() -> None:
    app = create_app(modeling_factory=lambda: FakeModelingClient(max_frames=3))
    with TestClient(app) as client:
        # duration_ms < 500 -> 422
        r1 = client.post("/api/match/sign", json={"sequence": _valid_sequence(), "duration_ms": 499})
        assert r1.status_code == 422
        assert r1.json()["error"]["code"] == "VALIDATION_ERROR"

        # extra field -> 422
        r2 = client.post(
            "/api/match/sign",
            json={"sequence": _valid_sequence(), "duration_ms": 600, "device_id": "legacy"},
        )
        assert r2.status_code == 422
        assert r2.json()["error"]["code"] == "VALIDATION_ERROR"

        # frames > max_frames -> 413
        r3 = client.post("/api/match/sign", json={"sequence": _valid_sequence(4), "duration_ms": 600})
        assert r3.status_code == 413
        assert r3.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    # timeout -> 504
    with TestClient(
        create_app(modeling_factory=lambda: FakeModelingClient(ModelingTimeout("timeout")))
    ) as client:
        r4 = client.post("/api/match/sign", json={"sequence": _valid_sequence(), "duration_ms": 600})
        assert r4.status_code == 504
        assert r4.json()["error"]["code"] == "MODELING_TIMEOUT"

    # unavailable -> 503
    def _fail():
        raise ModelingUnavailable("down")

    with TestClient(create_app(modeling_factory=_fail)) as client:
        r5 = client.post("/api/match/sign", json={"sequence": _valid_sequence(), "duration_ms": 600})
        assert r5.status_code == 503
        assert r5.json()["error"]["code"] == "MODELING_UNAVAILABLE"
