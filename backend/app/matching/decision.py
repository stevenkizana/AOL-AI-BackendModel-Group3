"""Aturan keputusan tingkat keyakinan SIGNLY (ADR-004, SYSTEM_DESIGN.md §5).

Ambang batas adalah konstanta bisnis milik Backend:
    confidence >= 0.85        -> accepted
    0.60 <= confidence < 0.85 -> pending_confirmation
    confidence < 0.60         -> rejected

Tidak ada silent acceptance di bawah 0.85 dan tidak ada nearest-match paksa.
"""
from __future__ import annotations

import math
from typing import Literal

ACCEPT_THRESHOLD = 0.85
CONFIRM_THRESHOLD = 0.60

SignDecisionAction = Literal["accepted", "pending_confirmation", "rejected"]


def decide_action(confidence: float) -> SignDecisionAction:
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0.0 <= confidence <= 1.0
    ):
        raise ValueError("confidence must be a finite number in [0, 1]")
    if confidence >= ACCEPT_THRESHOLD:
        return "accepted"
    if confidence >= CONFIRM_THRESHOLD:
        return "pending_confirmation"
    return "rejected"
