"""Aplikasi FastAPI SIGNLY (stateless, tanpa database, tanpa autentikasi).

Menjalankan 3 endpoint publik:
    POST /api/match/sign
    GET  /api/phrases
    GET  /api/health

Model ONNX (bisindo.predict.Predictor) dimuat sekali saat startup dan digunakan ulang.
Jika gagal dimuat, aplikasi tetap berjalan dan endpoint terkait menjawab 503 MODELING_UNAVAILABLE.
"""
from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.errors import from_backend_error, from_error_list, from_unexpected_error
from app.api.health import router as health_router
from app.api.phrases import router as phrases_router
from app.api.sign import router as sign_router
from app.errors import BackendError, ModelingUnavailable
from app.modeling.client import ModelingClient, load_modeling_client

ModelingFactory = Callable[[], ModelingClient]

_DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,http://localhost:5174,"
    "https://localhost:5174,http://127.0.0.1:5174,https://127.0.0.1:5174"
)


def cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", _DEFAULT_CORS_ORIGINS)
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def create_app(
    *,
    modeling_factory: ModelingFactory = load_modeling_client,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "modeling", None) is None:
            try:
                app.state.modeling = modeling_factory()
            except ModelingUnavailable:
                app.state.modeling = None
        try:
            yield
        finally:
            close = getattr(app.state.modeling, "close", None)
            if close is not None:
                close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.modeling = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_origin_regex=r"^https://([a-z0-9-]+-)?(aol-signly|aol-ai-frontend-group3|signly[a-z0-9-]*)\.vercel\.app$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        max_age=600,
    )

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        status, body = from_error_list(exc.errors())
        return JSONResponse(status_code=status, content=body)

    @app.exception_handler(BackendError)
    async def _backend(_request: Request, exc: BackendError) -> JSONResponse:
        status, body = from_backend_error(exc)
        return JSONResponse(status_code=status, content=body, headers=exc.headers)

    @app.exception_handler(Exception)
    async def _unexpected(_request: Request, exc: Exception) -> JSONResponse:
        status, body = from_unexpected_error(exc)
        return JSONResponse(status_code=status, content=body)

    app.include_router(sign_router)
    app.include_router(phrases_router)
    app.include_router(health_router)
    return app


app = create_app()
