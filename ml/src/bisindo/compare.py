"""Compare LOSO runs side by side.

Usage:
    python -m bisindo.compare [run names...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import load_config, resolve


def rows(names: list[str] | None = None, runs_dir: Path | None = None) -> list[dict]:
    runs = runs_dir or resolve(load_config(), "runs_dir")
    if not runs.exists():
        return []
    out = []
    for d in sorted(runs.iterdir()):
        if not d.is_dir() or not (d / "summary.json").exists() or (names and d.name not in names):
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        t, e = s.get("test", {}), s.get("extra", {})
        out.append(
            {
                "run": d.name,
                "model": info.get("model", "-"),
                "n_known": info.get("n_known"),
                "random": info.get("random", False),
                "hidden": bool(info.get("hidden_labels")),
                "test_top1": t.get("closed", {}).get("top1"),
                "test_top3": t.get("closed", {}).get("top3"),
                "test_macro_f1": t.get("closed", {}).get("macro_f1"),
                "per_fold": {k: v["top1"] for k, v in t.get("per_fold", {}).items()},
                "extra_top1": e.get("closed", {}).get("top1"),
                "auroc_none": t.get("open", {}).get("auroc_known_vs_none"),
                "auroc_unknown": t.get("open", {}).get("auroc_known_vs_unknown_word"),
                "ece": t.get("ece"),
                "minutes": info.get("minutes"),
            }
        )
    return out


def fmt(v):
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def _fold_sort_key(name: str) -> tuple[int, str]:
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits), name) if digits else (9999, name)


def markdown(rs: list[dict]) -> str:
    if not rs:
        return "_Belum ada hasil eksperimen di `ml/runs/`._"
    fold_keys = sorted(
        {k for r in rs if not r.get("random") for k in r.get("per_fold", {})},
        key=_fold_sort_key,
    )
    fold_header = " / ".join(k.replace("signer", "s") for k in fold_keys) if fold_keys else "per-fold"
    head = (
        f"| run | model | kelas | LOSO top1 | top3 | macro-F1 | {fold_header} | "
        "extra top1 | AUROC none | AUROC unk. word | ECE |"
    )
    lines = [head, "|" + "---|" * 11]
    for r in rs:
        if r.get("random"):
            pf = "random split"
        elif fold_keys:
            pf = " / ".join(fmt(r["per_fold"].get(k)) for k in fold_keys)
        else:
            pf = "-"
        lines.append(
            f"| {r['run']} | {r.get('model', '-')} | {fmt(r.get('n_known'))} | "
            f"{fmt(r['test_top1'])} | {fmt(r['test_top3'])} | {fmt(r['test_macro_f1'])} | {pf} | "
            f"{fmt(r['extra_top1'])} | {fmt(r['auroc_none'])} | {fmt(r['auroc_unknown'])} | {fmt(r['ece'])} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown(rows(sys.argv[1:] or None)))
