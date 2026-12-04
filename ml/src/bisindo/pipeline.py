"""Unified end-to-end SIGNLY model training & release pipeline.

Menjalankan seluruh alur pelatihan ulang BiLSTM + Attention secara terstruktur:
    1. prepare   : inventory (manifest.csv) + extract (MediaPipe landmarks) + qc (excluded.csv)
    2. loso      : evaluasi Leave-One-Signer-Out (+ opsional baseline BiGRU / DTW)
    3. hidden    : evaluasi open-set leave-labels-out (--hidden-labels)
    4. calibrate : temperature scaling + centroid cosine gate -> artifacts/thresholds.json
    5. final     : training final multi-seed ensemble pada seluruh signer
    6. export    : ekspor ONNX + verifikasi parity + version.json (backup artifacts lama otomatis)
    7. report    : generate ml/artifacts/MODEL_REPORT.md

Usage:
    python -m bisindo.pipeline --dry-run
    python -m bisindo.pipeline --stage all --model bilstm --seeds 42 43 44
    python -m bisindo.pipeline --stage all --skip-extract --baselines
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
from pathlib import Path

from .config import load_config, resolve


def _parse_overrides(items: list[str]) -> dict:
    import yaml

    out: dict = {}
    for it in items or []:
        key, val = it.split("=", 1)
        d = out
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    return out


def backup_artifacts(cfg: dict) -> Path | None:
    art = resolve(cfg, "artifacts_dir")
    if not (art / "model.onnx").exists():
        return None
    runs = resolve(cfg, "runs_dir")
    runs.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = runs / f"artifacts_backup_{ts}"
    shutil.copytree(art, dst, ignore=shutil.ignore_patterns("audio"))
    return dst


def check_environment(cfg: dict, *, need_videos: bool) -> dict:
    videos_dir = resolve(cfg, "videos_dir")
    data_dir = resolve(cfg, "data_dir")
    art_dir = resolve(cfg, "artifacts_dir")
    landmarks_dir = data_dir / "landmarks"
    n_npz = len(list(landmarks_dir.glob("*.npz"))) if landmarks_dir.exists() else 0
    return {
        "model_type": cfg["model"]["type"],
        "videos_dir": str(videos_dir),
        "videos_dir_exists": videos_dir.exists(),
        "manifest_exists": (data_dir / "manifest.csv").exists(),
        "manifest_own_exists": (data_dir / "manifest_own.csv").exists(),
        "landmark_npz_count": n_npz,
        "artifacts_dir": str(art_dir),
        "label_map_exists": (art_dir / "label_map.json").exists(),
        "need_videos": need_videos,
    }


def run_pipeline(
    cfg: dict,
    *,
    stage: str = "all",
    model_type: str = "bilstm",
    prefix: str | None = None,
    seeds: list[int] | None = None,
    loso_seeds: list[int] | None = None,
    baselines: bool = False,
    skip_extract: bool = False,
    device: str = "auto",
    dry_run: bool = False,
) -> dict:
    cfg = {**cfg, "model": {**cfg["model"], "type": model_type}}
    tag = prefix or model_type
    final_seeds = seeds or [42, 43, 44]
    runs_dir = resolve(cfg, "runs_dir")

    loso_name = f"{tag}_loso"
    hidden_name = f"{tag}_hidden"
    final_name = f"{tag}_final"
    compare_names = [loso_name]
    if baselines:
        if model_type != "gru":
            compare_names.append("gru_baseline")
        compare_names.append("dtw_baseline")

    stages_to_run = (
        ["prepare", "loso", "hidden", "calibrate", "final", "export", "report"]
        if stage == "all"
        else [stage]
    )
    if skip_extract and "prepare" in stages_to_run:
        stages_to_run = [s for s in stages_to_run if s != "prepare"]

    env_info = check_environment(cfg, need_videos="prepare" in stages_to_run)
    plan = {
        "stages": stages_to_run,
        "model": model_type,
        "device": device,
        "loso_run": loso_name,
        "hidden_run": hidden_name,
        "final_run": final_name,
        "final_seeds": final_seeds,
        "compare_runs": compare_names,
        "environment": env_info,
    }
    if dry_run:
        return plan

    if "prepare" in stages_to_run:
        from . import extract, inventory, qc

        print("[1/7] Inventory video WL-BISINDO...")
        inventory.main()
        print("[2/7] Ekstraksi landmark MediaPipe (resumable)...")
        extract.run_batch(cfg)
        print("[3/7] Quality control landmark cache...")
        qc.main()

    if "loso" in stages_to_run:
        from .train import run_experiment

        print(f"[LOSO] Melatih {loso_name} ({model_type})...")
        run_experiment(cfg, loso_name, model_type=model_type, seeds=loso_seeds, device=device)
        if baselines:
            if model_type != "gru":
                print("[LOSO Baseline] Melatih gru_baseline (gru)...")
                run_experiment(cfg, "gru_baseline", model_type="gru", seeds=loso_seeds, device=device)
            print("[LOSO Baseline] Mengevaluasi dtw_baseline (dtw)...")
            run_experiment(cfg, "dtw_baseline", model_type="dtw", device="cpu")

    if "hidden" in stages_to_run:
        from .train import run_experiment

        print(f"[Open-Set] Melatih {hidden_name} (--hidden-labels)...")
        run_experiment(cfg, hidden_name, model_type=model_type, hidden=True, seeds=loso_seeds, device=device)

    if "calibrate" in stages_to_run:
        from .calibrate import calibrate

        print(f"[Calibrate] Kalibrasi temperature & centroid gate dari {loso_name}...")
        hidden_dir = runs_dir / hidden_name
        calibrate(runs_dir / loso_name, hidden_dir if hidden_dir.exists() else None, cfg)

    if "final" in stages_to_run:
        from .train import run_final

        print(f"[Final] Melatih ensemble {len(final_seeds)} seed -> {final_name}...")
        run_final(cfg, final_name, final_seeds, device=device)

    if "export" in stages_to_run:
        from .export import export as export_onnx

        backup = backup_artifacts(cfg)
        if backup:
            print(f"[Export] Backup artefak lama -> {backup}")
        print(f"[Export] Ekspor ONNX & uji parity dari {final_name}...")
        export_onnx(runs_dir / final_name)

    if "report" in stages_to_run:
        from .report import build_report

        print(f"[Report] Menulis ml/artifacts/MODEL_REPORT.md dari {loso_name}...")
        out = build_report(loso_name, compare_names, cfg)
        print(f"[Report] Selesai: {out}")

    return plan


def main() -> None:
    import json

    ap = argparse.ArgumentParser(description="SIGNLY end-to-end BiLSTM training, calibration, export & report pipeline.")
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "prepare", "loso", "hidden", "calibrate", "final", "export", "report"],
    )
    ap.add_argument("--model", default="bilstm", choices=["bilstm", "gru"])
    ap.add_argument("--prefix", help="Prefix nama run (default mengikuti --model)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Seed untuk final ensemble")
    ap.add_argument("--loso-seeds", type=int, nargs="+", default=None, help="Opsional: multi-seed per fold LOSO")
    ap.add_argument("--baselines", action="store_true", help="Jalankan juga baseline BiGRU & DTW saat LOSO")
    ap.add_argument("--skip-extract", action="store_true", help="Lewati inventory/extract/qc jika landmark sudah ada")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--dry-run", action="store_true", help="Cek config & tampilkan rencana tanpa menjalankan training")
    ap.add_argument("--set", nargs="*", default=[], help="Override config key=value (mis. train.epochs=60)")
    ap.add_argument("--config", help="Path to YAML config (default: ml/config/default.yaml)")
    args = ap.parse_args()

    cfg = load_config(args.config, _parse_overrides(args.set))
    plan = run_pipeline(
        cfg,
        stage=args.stage,
        model_type=args.model,
        prefix=args.prefix,
        seeds=args.seeds,
        loso_seeds=args.loso_seeds,
        baselines=args.baselines,
        skip_extract=args.skip_extract,
        device=args.device,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
