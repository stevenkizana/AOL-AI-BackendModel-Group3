"""Error domain terstruktur untuk SIGNLY Backend (SYSTEM_DESIGN.md §4).

Setiap error membawa kode stabil dan status HTTP:
    VALIDATION_ERROR      422
    PAYLOAD_TOO_LARGE     413
    MODELING_TIMEOUT      504
    MODELING_UNAVAILABLE  503
    INTERNAL_ERROR        500

Pesan error tidak pernah mengandung data landmark atau input kamera pengguna (ADR-007).
"""
from __future__ import annotations


class BackendError(Exception):
    code: str = "INTERNAL_ERROR"
    http_status: int = 500
    headers: dict[str, str] | None = None

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class PayloadTooLarge(BackendError):
    """Jumlah frame pada sekuens melebihi batas max_frames Modeling."""

    code = "PAYLOAD_TOO_LARGE"
    http_status = 413


class ModelingTimeout(BackendError):
    """Inferensi Modeling melebihi batas waktu 3 detik."""

    code = "MODELING_TIMEOUT"
    http_status = 504


class ModelingUnavailable(BackendError):
    """Artefak atau predictor Modeling tidak dapat dimuat."""

    code = "MODELING_UNAVAILABLE"
    http_status = 503


class ModelingInternalError(BackendError):
    """Kegagalan tak terduga saat inferensi atau pelanggaran kontrak respons Modeling."""

    code = "INTERNAL_ERROR"
    http_status = 500
