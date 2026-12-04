"""Write artifacts/MODEL_REPORT.md from SIGNLY LOSO summaries and calibration.

Usage:
    python -m bisindo.report --main bilstm_loso --runs bilstm_loso gru_baseline dtw_baseline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import markdown, rows
from .config import load_config, resolve
from .evaluate import confusion, load_preds


def pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def gate_badge(val: float | None, target: float) -> str:
    if val is None:
        return "-"
    return f"{pct(val)} ({'PASS' if val >= target else 'BELUM TERCAPAI'})"


def cov_line(name: str, g: dict | None) -> str | None:
    if not g:
        return None
    s = f"- **{name}:** accept {pct(g['accept'])}, confirm {pct(g['confirm'])}, reject {pct(g['reject'])}"
    if "accept_precision_known" in g:
        s += (
            f" (presisi accept {pct(g['accept_precision_known'])}, "
            f"presisi confirm {pct(g.get('confirm_precision_known'))})"
        )
    return s


def build_report(main_name: str, compare_runs: list[str] | None = None, cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    runs = resolve(cfg, "runs_dir")
    art = resolve(cfg, "artifacts_dir")
    main_dir = Path(main_name) if Path(main_name).exists() else runs / main_name

    summary = json.loads((main_dir / "summary.json").read_text(encoding="utf-8"))
    cal = json.loads((main_dir / "calibration" / "report.json").read_text(encoding="utf-8"))
    th = json.loads((art / "thresholds.json").read_text(encoding="utf-8"))
    lm = json.loads((art / "label_map.json").read_text(encoding="utf-8"))
    version = json.loads((art / "version.json").read_text(encoding="utf-8")) if (art / "version.json").exists() else {}
    model_info = (
        json.loads((art / "model_info.json").read_text(encoding="utf-8")) if (art / "model_info.json").exists() else {}
    )

    preds, info = load_preds(main_dir)
    K = info["n_known"]
    known = info["known_labels"]
    model_type = str(info.get("model") or model_info.get("model", {}).get("type") or "bilstm").upper()
    name_of = lambda l: lm.get(str(l), {}).get("text", f"label_{l:02d}")  # noqa: E731

    closed = summary["test"]["closed"]
    f1 = closed["per_class_f1"]
    per_class = sorted(((name_of(known[int(c)]), v) for c, v in f1.items()), key=lambda kv: kv[1])
    cm = confusion(preds, K)
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], i, j) for i in range(K) for j in range(K) if cm[i, j] > 0), reverse=True)[:8]

    cov = cal["coverage"]
    ex = cal.get("coverage_extra_signer", {})
    none_reject = cov.get("none", {}).get("reject")
    acc_prec = cal.get("accept_precision_weighted")
    run_list = compare_runs if compare_runs else [main_dir.name]
    comp_rows = rows(run_list, runs_dir=runs)

    lines = [
        "# Model Report — SIGNLY BISINDO Gesture Recognizer (WL-BISINDO)",
        "",
        f"- **Versi Artefak:** `{version.get('version', '-')}`",
        f"- **Model Utama:** `{model_type} + Attention Pooling` ({model_info.get('members', '-')} seed ensemble)",
        f"- **Run Evaluasi LOSO:** `{main_dir.name}` · **Run Final:** `{version.get('source_run', '-')}`",
        f"- **Dataset:** {version.get('dataset', 'WL-BISINDO')}",
        "",
        "---",
        "",
        "## 1. Ringkasan Spesifikasi & Gerbang Kualitas (ADR-003)",
        "",
        f"Model mengenali **{K} kosakata BISINDO** dari landmark 2 tangan (2×21) + 7 titik pose tubuh atas MediaPipe "
        "(normalisasi bahu + velocity, tensor `[B, 48, 318]`) ditambah 1 kelas penolakan `none`.",
        "",
        "| Metrik | Target Gerbang Kualitas | Hasil Evaluasi LOSO |",
        "|---|---|---|",
        f"| **Top-1 Accuracy (LOSO)** | — | **{pct(closed['top1'])}** |",
        f"| **Top-3 Accuracy (LOSO)** | — | **{pct(closed['top3'])}** |",
        f"| **Macro-F1 (LOSO)** | ≥ 80.0% | **{gate_badge(closed['macro_f1'], 0.80)}** |",
        f"| **Presisi `accepted` (≥ 0,85)** | ≥ 97.0% | **{gate_badge(acc_prec, 0.97)}** |",
        f"| **Penolakan `none` (< confirm)** | ≥ 90.0% | **{gate_badge(none_reject, 0.90)}** |",
        f"| **ECE (Kalibrasi Temperature)** | Semakin rendah semakin baik | `{cal['ece_raw']:.4f}` → **`{cal['ece_calibrated']:.4f}`** |",
        f"| **ONNX Parity Max Diff** | < 1e-4 | `{version.get('onnx_parity_max_abs_diff', '-')}` |",
        "",
        f"**Daftar {K} Kosakata Terlatih:** " + ", ".join(name_of(l) for l in known) + ".",
        "",
        "---",
        "",
        "## 2. Perbandingan Eksperimen LOSO",
        "",
        markdown(comp_rows),
        "",
        "### Analisis Kelas Terendah & Pasangan Tertukar",
        f"- **Salah ditolak sebagai `none` (known words):** {pct(closed.get('predicted_none_rate'))}",
        "- **10 kelas dengan F1 terendah:** " + ", ".join(f"{n} ({v:.2f})" for n, v in per_class[:10]),
    ]
    if pairs:
        lines.append(
            "- **Pasangan paling sering tertukar (true → predicted, jumlah):** "
            + ", ".join(f"{name_of(known[i])} → {name_of(known[j])} ({n})" for n, i, j in pairs)
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Kalibrasi & Pemetaan Keputusan Keyakinan (ADR-004)",
        "",
        f"- **Temperature Scaling:** `T = {th['temperature']:.3f}`",
        f"- **Ambang mentah terkalibrasi:** accept ≥ `{th['raw_accept']}`, confirm ≥ `{th['raw_confirm']}`, "
        f"centroid cosine ≥ `{th['centroid_sim_min']:.3f}`",
        f"- **Pemetaan kontrak Backend:** `>= {th['kiosk_accept']}` → `accepted`, "
        f"`{th['kiosk_confirm']}–{th['kiosk_accept'] - 0.01:.2f}` → `pending_confirmation`, "
        f"`< {th['kiosk_confirm']}` / `none` / centroid gate → `rejected` (`phraseId = null`)",
        "",
    ]
    for label, key in [
        ("Kosakata terlatih (unseen signer)", "known"),
        ("Kata asing tidak pernah dilatih", "unknown_word"),
        ("Kata di luar kosakata (dilatih sebagai `none`)", "negative_word"),
        ("Gerakan non-isyarat (`none`)", "none"),
    ]:
        line = cov_line(label, cov.get(key))
        if line:
            lines.append(line)
    if ex:
        ex_line = cov_line("Extra test signer", ex.get("known"))
        if ex_line:
            lines.append(ex_line)
    if cal.get("open_set_auroc"):
        lines.append(
            "- **Open-Set AUROC (known vs):** "
            + ", ".join(f"{k.split('_vs_')[1]} `{v:.3f}`" for k, v in cal["open_set_auroc"].items())
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Kontrak Integrasi (`bisindo.predict.Predictor`) & Privasi (ADR-007)",
        "",
        "```python",
        "from bisindo.predict import Predictor",
        "",
        "predictor = Predictor()                 # memuat ml/artifacts/ sekali saat startup",
        "result = predictor.predict_json(payload)",
        "# -> {phraseId, label, confidence, action: accept|confirm|reject, reason, topK, debug}",
        "```",
        "",
        "- Ekstraksi MediaPipe berjalan *on-device* di browser (`mirrored: false`, sertakan `pose`, `width`, `height`).",
        "- Backend hanya memproses koordinat numerik di memori tanpa menyimpan video, gambar, atau landmark.",
        "",
        "## 5. Keterbatasan & Framing Produk (ADR-001)",
        "",
        "> *AI membantu mengenali 43 kosakata BISINDO yang telah divalidasi untuk membantu komunikasi dua arah.*",
        "",
        "- Pengenalan bersifat **tingkat kata** (43 kosakata WL-BISINDO), bukan penerjemah kalimat bebas BISINDO.",
        "- Variasi pencahayaan, sudut kamera, dan penanda tangan baru memengaruhi skor keyakinan sehingga tahap "
        "konfirmasi (`0,60–0,84`) dan penolakan jujur (`< 0,60`) wajib dipertahankan.",
    ]

    out_path = art / "MODEL_REPORT.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate ml/artifacts/MODEL_REPORT.md from SIGNLY LOSO & calibration runs.")
    ap.add_argument("--main", default="bilstm_loso", help="Nama atau path folder run LOSO utama")
    ap.add_argument("--runs", nargs="*", default=None, help="Daftar run pembanding untuk tabel eksperimen")
    ap.add_argument("--config", help="Path to YAML config (default: ml/config/default.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = build_report(args.main, args.runs, cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
