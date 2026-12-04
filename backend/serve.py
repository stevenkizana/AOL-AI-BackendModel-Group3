"""Launcher server lokal SIGNLY Backend.

    python serve.py [--host 127.0.0.1] [--port 8000]
"""
from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run("app.main:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
