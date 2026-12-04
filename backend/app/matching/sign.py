"""Keputusan hasil pengenalan isyarat SIGNLY (ADR-004, SYSTEM_DESIGN.md §5).

Aturan:
* Jika Modeling mengembalikan `action == "reject"` (mis. kelas `none`, terlalu pendek,
  atau kesamaan centroid di bawah ambang), Backend wajib mengembalikan `rejected`
  dengan `phrase_id = None` dan `phrase_text = None`.
* Selain itu, keputusan Backend diambil dari skor `confidence` terkalibrasi:
    >= 0.85        -> accepted
    0.60 .. < 0.85 -> pending_confirmation
    < 0.60         -> rejected (phrase_id = None, phrase_text = None)
* `top_k` hanya diteruskan sebagai metadata informatif dan tidak pernah dipakai
  untuk memaksakan prediksi saat `rejected`.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.matching.decision import SignDecisionAction, decide_action
from app.modeling.contract import ModelingAction, ModelingSignResult, TopKItem


@dataclass(frozen=True)
class SignMatchDecision:
    action: SignDecisionAction
    confidence: float
    phrase_id: str | None
    phrase_text: str | None
    top_k: list[TopKItem]
    modeling_action: ModelingAction
    reason: str | None


def _reject(result: ModelingSignResult) -> SignMatchDecision:
    return SignMatchDecision(
        action="rejected",
        confidence=result.confidence,
        phrase_id=None,
        phrase_text=None,
        top_k=list(result.topK),
        modeling_action=result.action,
        reason=result.reason,
    )


def decide_sign_result(result: ModelingSignResult) -> SignMatchDecision:
    if result.action == "reject":
        return _reject(result)

    action = decide_action(result.confidence)
    if action == "rejected":
        return _reject(result)

    assert result.phraseId is not None
    return SignMatchDecision(
        action=action,
        confidence=result.confidence,
        phrase_id=result.phraseId,
        phrase_text=result.label or result.phraseId,
        top_k=list(result.topK),
        modeling_action=result.action,
        reason=result.reason,
    )
