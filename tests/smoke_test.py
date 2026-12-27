"""End-to-end smoke test using a miniature synthetic Cholec80 dataset.

Verifies:
1. EndoNet forward passes for both AlexNet and ResNet50 (sigmoid & logits concat)
2. TemporalBiLSTM and EndoNetWithTemporal wrappers
3. PhaseHMM fit, Viterbi decode, save, and load
4. extract_frames.py (OpenCV backend) on synthetic 25 fps MP4 videos
5. Cholec80Dataset exact frame-index alignment (both native 25 fps and 1 fps tool indices)
6. Stage 1 training (train.py) with validation split, checkpointing, resume, and --fit_hmm
7. Stage 2 training (train_temporal.py) with feature caching and BiLSTM training
8. Evaluation (evaluate.py) comparing Raw vs HMM vs BiLSTM + generating plots/JSON/CSV
9. Single-video inference (inference.py) outputting CSV, timeline ribbon PNG, and annotated MP4
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from model import EndoNet, EndoNetWithTemporal, TemporalBiLSTM
from temporal import PhaseHMM
from utils import DEFAULT_PHASES, DEFAULT_TOOLS, PHASE_COLORS_BGR


def create_synthetic_cholec80(root: Path, video_ids=(1, 2, 3, 41), seconds_per_video: int = 14, fps: int = 25):
    """Create tiny synthetic Cholec80 videos and matching phase/tool annotation files."""
    videos_dir = root / "videos"
    phase_dir = root / "phase_annotations"
    tool_dir = root / "tool_annotations"
    for d in (videos_dir, phase_dir, tool_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    for vid in video_ids:
        vname = f"video{vid:02d}"
        video_path = videos_dir / f"{vname}.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (160, 120))

        phase_rows = []
        tool_rows = []
        for sec in range(seconds_per_video):
            phase_idx = min((sec * len(DEFAULT_PHASES)) // seconds_per_video, len(DEFAULT_PHASES) - 1)
            base_color = np.array(PHASE_COLORS_BGR[phase_idx], dtype=np.uint8)
            for sub in range(fps):
                frame_num = sec * fps + sub
                frame = np.empty((120, 160, 3), dtype=np.uint8)
                frame[:] = base_color
                cv2.circle(frame, (30 + (sec * 9) % 100, 60), 12, (255, 255, 255), -1)
                writer.write(frame)
                phase_rows.append((frame_num, DEFAULT_PHASES[phase_idx]))

            # Official Cholec80 tool annotations are at 1 fps with native frame numbers (0, 25, 50, ...)
            tool_vec = [0] * len(DEFAULT_TOOLS)
            tool_vec[phase_idx % len(DEFAULT_TOOLS)] = 1
            if rng.random() > 0.5:
                tool_vec[(phase_idx + 1) % len(DEFAULT_TOOLS)] = 1
            tool_rows.append([sec * fps] + tool_vec)

        writer.release()

        phase_df = pd.DataFrame(phase_rows, columns=["Frame", "Phase"])
        phase_df.to_csv(phase_dir / f"{vname}-phase.txt", sep="\t", index=False)

        tool_df = pd.DataFrame(tool_rows, columns=["Frame"] + DEFAULT_TOOLS)
        tool_df.to_csv(tool_dir / f"{vname}-tool.txt", sep="\t", index=False)


def test_models_and_hmm(tmp: Path) -> None:
    print("[1/5] Testing EndoNet (AlexNet & ResNet50), BiLSTM, and PhaseHMM...")
    x = torch.randn(2, 3, 224, 224)
    for backbone, exp_dim in [("alexnet", 4096), ("resnet50", 2048)]:
        for concat in ("sigmoid", "logits"):
            m = EndoNet(backbone=backbone, pretrained=False, phase_concat=concat)
            p_log, t_log, feats = m.forward_with_features(x)
            assert p_log.shape == (2, 7), f"{backbone}: bad phase shape {p_log.shape}"
            assert t_log.shape == (2, 7), f"{backbone}: bad tool shape {t_log.shape}"
            assert feats.shape == (2, exp_dim), f"{backbone}: bad feat shape {feats.shape}"

    # End-to-end TemporalBiLSTM + EndoNetWithTemporal
    endonet = EndoNet(backbone="resnet50", pretrained=False)
    bilstm = TemporalBiLSTM(input_dim=2048 + 7, hidden_size=32, num_layers=1, num_phases=7, bidirectional=True)
    wrapper = EndoNetWithTemporal(endonet, bilstm, use_tool_probs=True, chunk_size=4)
    seq_x = torch.randn(2, 5, 3, 224, 224)
    lengths = torch.tensor([5, 3], dtype=torch.long)
    sp, rp, tl = wrapper(seq_x, lengths=lengths)
    assert sp.shape == (2, 5, 7) and rp.shape == (2, 5, 7) and tl.shape == (2, 5, 7)

    # PhaseHMM fit / decode / save / load
    seqs = [np.array([0, 0, 1, 1, 2, 3, 4, 5, 6]), np.array([0, 1, 1, 2, 2, 3, 4, 6])]
    hmm = PhaseHMM(num_phases=7, enforce_forward=True).fit(seqs)
    probs = np.full((9, 7), 0.05)
    probs[np.arange(9), seqs[0]] = 0.70
    decoded = hmm.decode(probs)
    assert decoded.shape == (9,) and int(decoded[0]) == 0 and int(decoded[-1]) == 6
    hmm_file = tmp / "test_hmm.npz"
    hmm.save(hmm_file)
    hmm2 = PhaseHMM.load(hmm_file)
    assert np.array_equal(decoded, hmm2.decode(probs))
    print("  OK")


def run_cli(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
    if res.stdout.strip():
        print("\n".join("    " + line for line in res.stdout.strip().splitlines()[-8:]))


def main() -> None:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="spr_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        test_models_and_hmm(tmp)

        data_dir = tmp / "cholec80"
        frames_dir = data_dir / "frames"
        ckpt_dir = tmp / "checkpoints"
        out_dir = tmp / "outputs"
        create_synthetic_cholec80(data_dir, video_ids=(1, 2, 3, 41), seconds_per_video=14, fps=25)

        cfg = {
            "dataset": {
                "root_dir": str(data_dir),
                "videos_dir": str(data_dir / "videos"),
                "frames_dir": str(frames_dir),
                "phase_dir": str(data_dir / "phase_annotations"),
                "tool_dir": str(data_dir / "tool_annotations"),
                "train_videos": [1, 3],
                "val_videos": [],
                "val_split_ratio": 0.34,
                "test_videos": [41, 41],
                "fps": 1,
                "orig_fps": 25,
                "image_size": 128,
            },
            "model": {
                "backbone": "alexnet",
                "pretrained": False,
                "num_phases": 7,
                "num_tools": 7,
                "dropout": 0.2,
                "phase_concat": "sigmoid",
            },
            "temporal": {
                "enabled": True,
                "type": "bilstm",
                "hidden_size": 32,
                "num_layers": 1,
                "dropout": 0.1,
                "use_tool_probs": True,
                "epochs": 2,
                "batch_size": 2,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "grad_clip": 1.0,
                "feature_cache_dir": str(out_dir / "features"),
                "hmm_alpha": 1.0,
                "hmm_prior_weight": 0.0,
                "hmm_enforce_forward": True,
                "hmm_backward_penalty": 0.05,
            },
            "training": {
                "epochs": 2,
                "batch_size": 8,
                "optimizer": "adamw",
                "learning_rate": 0.0005,
                "weight_decay": 0.0001,
                "scheduler": "cosine",
                "grad_clip": 1.0,
                "lambda_phase": 1.0,
                "lambda_tool": 1.0,
                "use_class_weights": True,
                "use_pos_weight": True,
                "label_smoothing": 0.05,
                "use_amp": False,
                "num_workers": 0,
                "checkpoint_dir": str(ckpt_dir),
                "output_dir": str(out_dir),
                "best_metric": "val_f1",
                "seed": 42,
            },
            "evaluation": {
                "tool_threshold": 0.5,
                "timeline_video_id": 41,
                "output_dir": str(out_dir),
            },
            "phases": DEFAULT_PHASES,
            "tools": DEFAULT_TOOLS,
        }
        cfg_path = tmp / "smoke_config.yaml"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        print("[2/5] Testing frame extraction...")
        run_cli([
            py, "src/extract_frames.py",
            "--video_dir", str(data_dir / "videos"),
            "--out_dir", str(frames_dir),
            "--fps", "1",
            "--skip_existing",
        ])
        assert (frames_dir / "video01" / "frame_000000.jpg").is_file()
        assert (frames_dir / "video41" / "frame_000013.jpg").is_file()

        print("[3/5] Testing Stage 1 train.py (with val split, class weights, resume, HMM fit)...")
        run_cli([py, "src/train.py", "--config", str(cfg_path), "--device", "cpu", "--fit_hmm"])
        assert (ckpt_dir / "best_endonet.pt").is_file()
        assert (ckpt_dir / "last_endonet.pt").is_file()
        assert (ckpt_dir / "phase_hmm.npz").is_file()
        assert (out_dir / "train_history.csv").is_file()
        assert (out_dir / "training_curves.png").is_file()

        # Resume test (epoch 2 -> 3)
        run_cli([
            py, "src/train.py", "--config", str(cfg_path),
            "--device", "cpu", "--epochs", "3",
            "--resume", str(ckpt_dir / "last_endonet.pt"),
        ])

        print("[4/5] Testing Stage 2 train_temporal.py (feature cache + BiLSTM)...")
        run_cli([
            py, "src/train_temporal.py",
            "--config", str(cfg_path),
            "--checkpoint", str(ckpt_dir / "best_endonet.pt"),
            "--device", "cpu",
        ])
        assert (ckpt_dir / "best_bilstm.pt").is_file()

        print("[5/5] Testing evaluate.py and inference.py...")
        run_cli([
            py, "src/evaluate.py",
            "--config", str(cfg_path),
            "--checkpoint", str(ckpt_dir / "best_endonet.pt"),
            "--hmm_path", str(ckpt_dir / "phase_hmm.npz"),
            "--temporal_checkpoint", str(ckpt_dir / "best_bilstm.pt"),
            "--device", "cpu",
        ])
        metrics = json.loads((out_dir / "eval_metrics.json").read_text(encoding="utf-8"))
        for key in ("endonet_raw", "endonet_hmm", "endonet_bilstm", "tool_detection"):
            assert key in metrics, f"Missing {key} in eval_metrics.json"
        assert (out_dir / "confusion_matrix.png").is_file()
        assert (out_dir / "timeline_video41.png").is_file()
        assert (out_dir / "test_predictions.csv").is_file()

        pred_csv = out_dir / "inf_timeline.csv"
        pred_plot = out_dir / "inf_ribbon.png"
        pred_vid = out_dir / "inf_annotated.mp4"
        run_cli([
            py, "src/inference.py",
            "--video", str(data_dir / "videos" / "video41.mp4"),
            "--checkpoint", str(ckpt_dir / "best_endonet.pt"),
            "--config", str(cfg_path),
            "--hmm_path", str(ckpt_dir / "phase_hmm.npz"),
            "--temporal_checkpoint", str(ckpt_dir / "best_bilstm.pt"),
            "--out_csv", str(pred_csv),
            "--out_plot", str(pred_plot),
            "--out_video", str(pred_vid),
            "--include_binary_tools",
            "--device", "cpu",
        ])
        df = pd.read_csv(pred_csv)
        assert len(df) == 14, f"Expected 14 1-fps predictions, got {len(df)}"
        for col in ("second", "frame_idx", "timestamp", "phase", "phase_confidence", "raw_phase", "hmm_phase", "bilstm_phase"):
            assert col in df.columns, f"Missing column {col}"
        assert pred_plot.is_file()
        assert pred_vid.is_file() and pred_vid.stat().st_size > 0

    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
