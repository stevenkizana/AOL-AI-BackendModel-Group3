"""Unit test untuk Confidence Decision Logic SIGNLY (ADR-004, AGENTS.md §7)."""
from __future__ import annotations

import pytest

from app.matching.decision import decide_action
from app.matching.sign import decide_sign_result
from app.modeling.contract import ModelingSignResult, TopKItem


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (0.00, "rejected"),
        (0.59, "rejected"),
        (0.5999, "rejected"),
        (0.60, "pending_confirmation"),
        (0.84, "pending_confirmation"),
        (0.8499, "pending_confirmation"),
        (0.85, "accepted"),
        (1.00, "accepted"),
    ],
)
def test_decide_action_boundaries(confidence: float, expected: str) -> None:
    assert decide_action(confidence) == expected


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_decide_action_rejects_invalid_values(bad) -> None:
    with pytest.raises(ValueError):
        decide_action(bad)


def test_modeling_reject_always_returns_rejected_with_null_phrase() -> None:
    res = ModelingSignResult(
        phraseId=None,
        label=None,
        confidence=0.92,
        action="reject",
        reason="none_class",
        topK=[TopKItem(phraseId="label_10", label="Terima kasih", confidence=0.72)],
    )
    decision = decide_sign_result(res)
    assert decision.action == "rejected"
    assert decision.phrase_id is None
    assert decision.phrase_text is None


def test_low_confidence_returns_rejected_with_null_phrase() -> None:
    res = ModelingSignResult(
        phraseId="label_01",
        label="Belajar",
        confidence=0.59,
        action="confirm",
    )
    decision = decide_sign_result(res)
    assert decision.action == "rejected"
    assert decision.phrase_id is None
    assert decision.phrase_text is None


def test_backend_threshold_overrides_modeling_advisory_action() -> None:
    res = ModelingSignResult(
        phraseId="label_10",
        label="Terima kasih",
        confidence=0.85,
        action="confirm",
    )
    decision = decide_sign_result(res)
    assert decision.action == "accepted"
    assert decision.phrase_id == "label_10"
    assert decision.phrase_text == "Terima kasih"
