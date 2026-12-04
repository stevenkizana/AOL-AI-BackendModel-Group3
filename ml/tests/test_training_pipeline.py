"""Unit tests for the cleaned-up SIGNLY training, calibration, compare, report, and pipeline modules."""
from __future__ import annotations

import json

import numpy as np
import pytest

from bisindo import calibrate as cal_mod
from bisindo import compare as cmp_mod
from bisindo import inventory as inv_mod
from bisindo import pipeline as pipe_mod
from bisindo import report as rep_mod
from bisindo.config import load_config
from bisindo.dataset import eval_features
from bisindo.features import preprocess
from bisindo.train import class_centroids, predict_rnn, select_device, train_rnn
from helpers import make_raw


def test_select_device_cpu_and_auto():
    assert select_device("cpu").type == "cpu"
    assert select_device("auto").type in {"cpu", "cuda", "mps"}


def test_inventory_handles_missing_and_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        inv_mod.build_manifest(tmp_path / "does_not_exist", probe=False)

    empty = tmp_path / "videos"
    empty.mkdir()
    (empty / "random_note.txt").write_text("hi", encoding="utf-8")
    df = inv_mod.build_manifest(empty, probe=False)
    assert df.empty
    assert list(df.columns) == ["clip_id", "path", "signer", "label", "sample"]


def test_train_rnn_small_dataset_bilstm_and_gru(cfg):
    # Dataset smaller than batch_size previously hit drop_last=True -> ZeroDivisionError
    small_cfg = {
        **cfg,
        "model": {"type": "bilstm", "hidden": 16, "layers": 1, "embed_dim": 16, "dropout": 0.0},
        "train": {**cfg["train"], "epochs": 2, "batch_size": 32},
        "augment": {**cfg["augment"], "enabled": False},
        "none_class": {**cfg["none_class"], "enabled": True, "ratio": 0.2},
    }
    seqs = [preprocess(make_raw(n=20), small_cfg["features"]) for _ in range(6)]
    y = np.array([0, 1, 2, 0, 1, 2])
    m = train_rnn(seqs, y, n_known=3, cfg=small_cfg, seed=7, log=lambda _: None, device="cpu")
    X = eval_features(seqs, small_cfg["features"])
    lg, emb = predict_rnn(m, X)
    assert lg.shape == (6, 4)
    assert emb.shape == (6, 16)
    C = class_centroids(emb, y, n_known=3)
    assert C.shape == (3, 16)


def test_calibration_helpers_and_remap():
    rng = np.random.default_rng(0)
    logits = np.zeros((40, 4), np.float32)
    y = np.array([i % 3 for i in range(30)] + [-2] * 10)
    for i in range(30):
        logits[i, y[i]] = 4.0 + rng.normal(0, 0.2)
    for i in range(30, 40):
        logits[i, 3] = 4.0
    T = cal_mod.fit_temperature(logits[:30], y[:30])
    assert 0.3 <= T <= 6.0
    assert cal_mod.fit_temperature(logits[:0], y[:0]) == 1.0

    mapped = cal_mod.remap(np.array([0.0, 0.45, 0.80, 1.0]), 0.45, 0.80, 0.60, 0.85)
    assert np.allclose(mapped, [0.0, 0.60, 0.85, 1.0], atol=1e-6)


def test_compare_dynamic_folds_and_report_generation(tmp_path, cfg):
    runs_dir = tmp_path / "runs"
    art_dir = tmp_path / "artifacts"
    run_dir = runs_dir / "bilstm_loso"
    (run_dir / "calibration").mkdir(parents=True)
    art_dir.mkdir(parents=True)

    # Create synthetic run with 6 signers (including signers beyond 1..4)
    logits = np.array(
        [
            [6.0, 0.1, 0.1, 0.1],
            [0.1, 6.0, 0.1, 0.1],
            [0.1, 0.1, 6.0, 0.1],
            [0.1, 0.1, 0.1, 6.0],
        ],
        dtype=np.float32,
    )
    preds = {
        "logits": logits,
        "emb": np.ones((4, 8), np.float32),
        "sim": np.array([0.95, 0.92, 0.93, 0.2], np.float32),
        "y": np.array([0, 1, 2, -2]),
        "split": np.array(["test", "test", "test", "test"]),
        "signer": np.array([1, 5, 8, 8]),
        "fold": np.array(["signer1", "signer5", "signer8", "signer8"]),
    }
    np.savez_compressed(run_dir / "preds.npz", **preds)
    (run_dir / "info.json").write_text(
        json.dumps({"name": "bilstm_loso", "model": "bilstm", "n_known": 3, "known_labels": [0, 1, 2]}),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "test": {
                    "closed": {"n": 3, "top1": 1.0, "top3": 1.0, "macro_f1": 1.0, "per_class_f1": {"0": 1.0, "1": 1.0, "2": 1.0}, "predicted_none_rate": 0.0},
                    "open": {"auroc_known_vs_none": 1.0},
                    "ece": 0.01,
                    "per_fold": {"signer1": {"top1": 1.0, "macro_f1": 1.0}, "signer5": {"top1": 1.0, "macro_f1": 1.0}, "signer8": {"top1": 1.0, "macro_f1": 1.0}},
                }
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "calibration" / "report.json").write_text(
        json.dumps(
            {
                "temperature": 1.0,
                "ece_raw": 0.02,
                "ece_calibrated": 0.01,
                "open_set_auroc": {"auroc_known_vs_none": 1.0},
                "accept_precision_weighted": 1.0,
                "coverage": {
                    "known": {"accept": 1.0, "confirm": 0.0, "reject": 0.0, "accept_precision_known": 1.0, "confirm_precision_known": None},
                    "none": {"accept": 0.0, "confirm": 0.0, "reject": 1.0},
                },
            }
        ),
        encoding="utf-8",
    )
    (art_dir / "thresholds.json").write_text(
        json.dumps({"temperature": 1.0, "raw_accept": 0.85, "raw_confirm": 0.45, "centroid_sim_min": 0.5, "kiosk_accept": 0.85, "kiosk_confirm": 0.6}),
        encoding="utf-8",
    )
    (art_dir / "label_map.json").write_text(
        json.dumps({"0": {"phraseId": "label_00", "text": "Air"}, "1": {"phraseId": "label_01", "text": "Belajar"}, "2": {"phraseId": "label_02", "text": "Cari"}}),
        encoding="utf-8",
    )
    (art_dir / "version.json").write_text(
        json.dumps({"version": "20261204-test", "source_run": "bilstm_final", "dataset": "WL-BISINDO", "onnx_parity_max_abs_diff": 1e-6}),
        encoding="utf-8",
    )

    rs = cmp_mod.rows(runs_dir=runs_dir)
    md = cmp_mod.markdown(rs)
    assert "s1 / s5 / s8" in md
    assert "| bilstm_loso | bilstm |" in md

    test_cfg = {**cfg, "paths": {**cfg["paths"], "runs_dir": str(runs_dir), "artifacts_dir": str(art_dir)}}
    out = rep_mod.build_report("bilstm_loso", ["bilstm_loso"], test_cfg)
    content = out.read_text(encoding="utf-8")
    assert "SIGNLY BISINDO Gesture Recognizer" in content
    assert "PASS" in content
    assert "Puskesmas" not in content


def test_pipeline_dry_run():
    cfg = load_config()
    plan = pipe_mod.run_pipeline(cfg, stage="all", model_type="bilstm", baselines=True, skip_extract=True, dry_run=True)
    assert plan["model"] == "bilstm"
    assert plan["stages"] == ["loso", "hidden", "calibrate", "final", "export", "report"]
    assert plan["compare_runs"] == ["bilstm_loso", "gru_baseline", "dtw_baseline"]
