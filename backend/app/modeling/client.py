"""Modeling client SIGNLY (SYSTEM_DESIGN.md §1, ADR-002).

Satu-satunya lapisan yang memanggil paket `bisindo.predict.Predictor` secara in-process
(ONNX Runtime CPU). Predictor dimuat sekali saat startup dan digunakan ulang.

Timeout: 3 detik per panggilan pada satu worker thread agar event loop tidak terblokir.
Privasi (ADR-007): payload landmark hanya diproses di memori, tidak pernah di-log, dan
exception inferensi tidak di-chain agar koordinat landmark tidak bocor ke traceback.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from app.errors import ModelingInternalError, ModelingTimeout, ModelingUnavailable, PayloadTooLarge
from app.modeling.contract import ModelingSignResult
from app.modeling.sequence import SignSequence

MODELING_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class VocabularyEntry:
    phrase_id: str
    text: str
    aliases: tuple[str, ...]


class ModelingClient(Protocol):
    @property
    def max_frames(self) -> int: ...

    @property
    def model_version(self) -> str | None: ...

    @property
    def vocabulary(self) -> list[VocabularyEntry]: ...

    async def match_sign(self, sequence: SignSequence) -> ModelingSignResult: ...


class _Predictor(Protocol):
    max_frames: int
    version: str | None
    labels: list[int]
    label_map: dict[str, dict[str, Any]]

    def predict_json(self, payload: dict[str, Any]) -> dict[str, Any]: ...


def _extract_vocabulary(predictor: _Predictor) -> list[VocabularyEntry]:
    labels = getattr(predictor, "labels", None)
    label_map = getattr(predictor, "label_map", None)
    if isinstance(labels, list) and isinstance(label_map, dict):
        entries: list[VocabularyEntry] = []
        for lbl in labels:
            info = label_map.get(str(lbl), {})
            phrase_id = str(info.get("phraseId") or f"label_{int(lbl):02d}")
            text = str(info.get("text") or phrase_id)
            raw_aliases = info.get("aliases") or []
            aliases = tuple(str(a) for a in raw_aliases if isinstance(a, str) and a.strip())
            entries.append(VocabularyEntry(phrase_id=phrase_id, text=text, aliases=aliases))
        return entries

    # Fallback jika menggunakan mock predictor dengan method vocabulary()
    vocab_fn = getattr(predictor, "vocabulary", None)
    if callable(vocab_fn):
        entries = []
        for item in vocab_fn():
            phrase_id = str(item.get("phraseId") or "")
            text = str(item.get("text") or phrase_id)
            raw_aliases = item.get("aliases") or []
            aliases = tuple(str(a) for a in raw_aliases if isinstance(a, str) and a.strip())
            entries.append(VocabularyEntry(phrase_id=phrase_id, text=text, aliases=aliases))
        return entries
    return []


class LibraryModelingClient:
    def __init__(self, predictor: _Predictor, *, timeout_s: float = MODELING_TIMEOUT_S) -> None:
        self._predictor = predictor
        self._timeout_s = timeout_s
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="modeling")
        self._vocabulary = _extract_vocabulary(predictor)

    @classmethod
    def load(
        cls, artifacts_dir: str | Path | None = None, *, timeout_s: float = MODELING_TIMEOUT_S
    ) -> "LibraryModelingClient":
        """Muat Predictor sekali. Kegagalan apa pun berarti Modeling tidak tersedia."""
        resolved_dir = artifacts_dir or os.environ.get("MODEL_ARTIFACTS_DIR") or None
        try:
            from bisindo.predict import Predictor

            predictor = Predictor(resolved_dir) if resolved_dir is not None else Predictor()
        except Exception as exc:
            raise ModelingUnavailable(
                f"Modeling predictor could not be loaded ({type(exc).__name__})"
            ) from None
        return cls(predictor, timeout_s=timeout_s)

    @property
    def max_frames(self) -> int:
        return int(self._predictor.max_frames)

    @property
    def model_version(self) -> str | None:
        ver = getattr(self._predictor, "version", None)
        return str(ver) if ver is not None else None

    @property
    def vocabulary(self) -> list[VocabularyEntry]:
        return list(self._vocabulary)

    async def match_sign(self, sequence: SignSequence) -> ModelingSignResult:
        n_frames = len(sequence.frames)
        if n_frames > self.max_frames:
            raise PayloadTooLarge(f"sequence has {n_frames} frames (max {self.max_frames})")

        payload = sequence.model_dump(mode="python")
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self._executor, self._predictor.predict_json, payload)
        try:
            raw = await asyncio.wait_for(future, timeout=self._timeout_s)
        except TimeoutError:
            raise ModelingTimeout(f"Modeling did not respond within {self._timeout_s:g} s") from None
        except Exception as exc:
            raise ModelingInternalError(
                f"Modeling failed during inference ({type(exc).__name__})"
            ) from None

        try:
            return ModelingSignResult.model_validate(raw)
        except ValidationError as exc:
            raise ModelingInternalError("Modeling response violated the contract") from exc

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def load_modeling_client(
    artifacts_dir: str | Path | None = None, *, timeout_s: float = MODELING_TIMEOUT_S
) -> ModelingClient:
    """Muat LibraryModelingClient secara in-process dari artefak ONNX."""
    return LibraryModelingClient.load(artifacts_dir, timeout_s=timeout_s)
