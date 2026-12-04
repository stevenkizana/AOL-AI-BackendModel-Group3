"""Vercel Serverless ASGI entrypoint untuk SIGNLY Backend + Modeling.

Menambahkan `backend/` dan `ml/src/` ke `sys.path`, menyediakan stub `sklearn.metrics`
saat `scikit-learn` tidak disertakan pada bundle serverless ramping (< 250 MB),
dan memuat model ONNX sekali saat inisialisasi modul agar siap menerima request.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "backend", ROOT / "ml" / "src"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

# Stub `sklearn.metrics` jika scikit-learn/scipy dikecualikan dari bundle serverless.
try:
    import sklearn.metrics  # noqa: F401
except ModuleNotFoundError:
    _sk = types.ModuleType("sklearn")
    _sk_metrics = types.ModuleType("sklearn.metrics")
    _sk_metrics.confusion_matrix = None  # type: ignore[attr-defined]
    _sk_metrics.f1_score = None  # type: ignore[attr-defined]
    _sk_metrics.roc_auc_score = None  # type: ignore[attr-defined]
    _sk.metrics = _sk_metrics  # type: ignore[attr-defined]
    sys.modules.setdefault("sklearn", _sk)
    sys.modules.setdefault("sklearn.metrics", _sk_metrics)

from app.errors import ModelingUnavailable  # noqa: E402
from app.main import app  # noqa: E402
from app.modeling.client import load_modeling_client  # noqa: E402


def _ensure_state() -> None:
    if getattr(app.state, "modeling", None) is None:
        try:
            app.state.modeling = load_modeling_client()
        except ModelingUnavailable:
            app.state.modeling = None


_ensure_state()
