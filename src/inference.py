"""Single-video inference pipeline for Surgery Phase Recognizer (EndoNet / Cholec80).

Samples any laparoscopic video at 1 fps (configurable), runs batched inference with
optional BiLSTM / HMM temporal smoothing, and outputs:
- CSV timeline with timestamps, predicted phase, confidence, and tool probabilities
- Optional matplotlib phase timeline ribbon image (--out_plot)
- Optional annotated .mp4 video with phase banner and active tool badges (--out_video)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm import tqdm

try:
    from .dataset import get_transforms
    from .evaluate import load_temporal_model, plot_phase_timeline_ribbon
    from .model import build_endonet_from_config
    from .temporal import PhaseHMM
    from .utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        PHASE_COLORS_BGR,
        format_timestamp,
        get_device,
        load_checkpoint,
        load_config,
        make_autocast_context,
    )
except ImportError:
    from dataset import get_transforms
    from evaluate import load_temporal_model, plot_phase_timeline_ribbon
    from model import build_endonet_from_config
    from temporal import PhaseHMM
    from utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        PHASE_COLORS_BGR,
        format_timestamp,
        get_device,
        load_checkpoint,
        load_config,
        make_autocast_context,
    )


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _annotate_video(
    input_video: Path,
    output_video: Path,
    phase_ids: np.ndarray,
    phase_confs: np.ndarray,
    tool_probs: np.ndarray,
    phase_names: Sequence[str],
    tool_names: Sequence[str],
    sample_interval: int,
    tool_threshold: float = 0.5,
) -> None:
    """Write an annotated MP4 video overlaying predicted surgical phase and active tools."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for annotation: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(1.0, width / 960.0))
    thickness = max(1, int(round(scale * 2)))
    banner_h = int(max(44, height * 0.085))

    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Rendering annotated video")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            pred_idx = min(frame_idx // sample_interval, len(phase_ids) - 1)
            pid = int(phase_ids[pred_idx])
            conf = float(phase_confs[pred_idx])
            color = PHASE_COLORS_BGR[pid % len(PHASE_COLORS_BGR)]

            # Top semi-transparent banner
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, banner_h), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
            cv2.rectangle(frame, (0, 0), (10, banner_h), color, -1)

            ts = format_timestamp(frame_idx / fps)
            text = f"{ts}  |  {phase_names[pid]} ({conf * 100:.1f}%)"
            cv2.putText(frame, text, (22, int(banner_h * 0.66)), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

            # Confidence bar along bottom edge of top banner
            bar_w = int(width * max(0.0, min(1.0, conf)))
            cv2.rectangle(frame, (0, banner_h - 4), (bar_w, banner_h), color, -1)

            # Active tool pills at bottom-left
            active_tools = [t_name for t_name, p in zip(tool_names, tool_probs[pred_idx]) if p >= tool_threshold]
            if active_tools:
                x_cursor = 14
                y_bottom = height - 16
                for t_name in active_tools:
                    (tw, th), _ = cv2.getTextSize(t_name, font, scale * 0.72, 1)
                    pad_x, pad_y = 8, 6
                    if x_cursor + tw + 2 * pad_x > width - 10:
                        break
                    cv2.rectangle(frame, (x_cursor, y_bottom - th - 2 * pad_y), (x_cursor + tw + 2 * pad_x, y_bottom), (35, 35, 35), -1)
                    cv2.rectangle(frame, (x_cursor, y_bottom - th - 2 * pad_y), (x_cursor + tw + 2 * pad_x, y_bottom), color, 1)
                    cv2.putText(frame, t_name, (x_cursor + pad_x, y_bottom - pad_y), font, scale * 0.72, (255, 255, 255), 1, cv2.LINE_AA)
                    x_cursor += tw + 2 * pad_x + 8

            writer.write(frame)
            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        writer.release()


def run_video_inference(
    video_path: Path,
    cfg: dict,
    model: torch.nn.Module,
    device: torch.device,
    target_fps: int = 1,
    batch_size: int = 32,
    use_amp: bool = False,
    temporal_model=None,
    temporal_use_tools: bool = True,
    hmm: Optional[PhaseHMM] = None,
) -> Dict[str, np.ndarray]:
    """Sample frames from a video and run batched EndoNet (+ optional BiLSTM/HMM) inference."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    interval = max(int(round(video_fps / target_fps)), 1)
    transform = get_transforms(int(cfg["dataset"].get("image_size", 224)), is_train=False)

    need_feats = temporal_model is not None
    batch_tensors: List[torch.Tensor] = []
    frame_indices: List[int] = []
    all_p_logits, all_t_logits, all_feats = [], [], []

    def _flush_batch():
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device, non_blocking=(device.type == "cuda"))
        with torch.no_grad(), make_autocast_context(device, use_amp):
            if need_feats:
                p_log, t_log, feats = model.forward_with_features(x)
                all_feats.append(feats.float().cpu())
            else:
                p_log, t_log = model(x)
        all_p_logits.append(p_log.float().cpu().numpy())
        all_t_logits.append(t_log.float().cpu().numpy())
        batch_tensors.clear()

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                batch_tensors.append(transform(Image.fromarray(rgb)))
                frame_indices.append(frame_idx)
                if len(batch_tensors) >= batch_size:
                    _flush_batch()
            frame_idx += 1
        _flush_batch()
    finally:
        cap.release()

    if not all_p_logits:
        raise RuntimeError(f"No frames could be decoded from {video_path}")

    p_logits = np.concatenate(all_p_logits, axis=0)
    t_logits = np.concatenate(all_t_logits, axis=0)
    t_probs = 1.0 / (1.0 + np.exp(-np.clip(t_logits, -30, 30)))
    raw_probs = _softmax_np(p_logits)
    raw_ids = np.argmax(raw_probs, axis=1)

    results: Dict[str, np.ndarray] = {
        "frame_indices": np.asarray(frame_indices, dtype=np.int64),
        "video_fps": np.asarray([video_fps], dtype=np.float64),
        "sample_interval": np.asarray([interval], dtype=np.int64),
        "raw_ids": raw_ids,
        "raw_confs": raw_probs[np.arange(len(raw_ids)), raw_ids],
        "final_ids": raw_ids,
        "final_confs": raw_probs[np.arange(len(raw_ids)), raw_ids],
        "tool_probs": t_probs,
    }

    if hmm is not None:
        hmm_ids = hmm.decode(raw_probs)
        results["hmm_ids"] = hmm_ids
        results["final_ids"] = hmm_ids
        results["final_confs"] = raw_probs[np.arange(len(hmm_ids)), hmm_ids]

    if temporal_model is not None:
        feats_cat = torch.cat(all_feats, dim=0)
        if temporal_use_tools:
            seq_in = torch.cat([feats_cat, torch.from_numpy(t_probs).float()], dim=1)
        else:
            seq_in = feats_cat
        with torch.no_grad():
            b_logits = temporal_model(seq_in.unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
        b_probs = _softmax_np(b_logits)
        b_ids = np.argmax(b_probs, axis=1)
        results["bilstm_ids"] = b_ids
        results["final_ids"] = b_ids
        results["final_confs"] = b_probs[np.arange(len(b_ids)), b_ids]

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Surgery Phase Recognizer on a single video.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video (.mp4/.avi/.mov/.mkv)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained Stage 1 EndoNet checkpoint")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--temporal_checkpoint", type=str, default=None, help="Optional Stage 2 BiLSTM checkpoint")
    parser.add_argument("--hmm_path", type=str, default=None, help="Optional fitted PhaseHMM .npz")
    parser.add_argument("--out_csv", type=str, default="outputs/predictions.csv")
    parser.add_argument("--out_plot", type=str, default=None, help="Optional output PNG for phase timeline ribbon")
    parser.add_argument("--out_video", type=str, default=None, help="Optional output MP4 with overlaid phase & tools")
    parser.add_argument("--fps", type=int, default=None, help="Sampling FPS (defaults to config dataset.fps)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--tool_threshold", type=float, default=0.5)
    parser.add_argument("--include_binary_tools", action="store_true")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "mps", "cpu"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    phase_names = cfg.get("phases", DEFAULT_PHASES)
    tool_names = cfg.get("tools", DEFAULT_TOOLS)
    target_fps = int(args.fps or cfg["dataset"].get("fps", 1))

    device = get_device(args.device)
    use_amp = bool(cfg["training"].get("use_amp", True) and device.type == "cuda")

    model = build_endonet_from_config(cfg, pretrained=False).to(device)
    load_checkpoint(args.checkpoint, model, device)
    model.eval()

    hmm = PhaseHMM.load(args.hmm_path) if args.hmm_path else None
    temporal_model = None
    temporal_use_tools = True
    if args.temporal_checkpoint:
        temporal_model, temporal_use_tools = load_temporal_model(args.temporal_checkpoint, len(phase_names), device)

    video_path = Path(args.video)
    res = run_video_inference(
        video_path=video_path,
        cfg=cfg,
        model=model,
        device=device,
        target_fps=target_fps,
        batch_size=args.batch_size,
        use_amp=use_amp,
        temporal_model=temporal_model,
        temporal_use_tools=temporal_use_tools,
        hmm=hmm,
    )

    frame_indices = res["frame_indices"]
    video_fps = float(res["video_fps"][0])
    sample_interval = int(res["sample_interval"][0])
    raw_ids = res["raw_ids"]
    final_ids = res["final_ids"]
    final_confs = res["final_confs"]
    tool_probs = res["tool_probs"]

    rows = []
    for i in range(len(frame_indices)):
        sec = i / float(target_fps)
        row = {
            "second": round(sec, 2),
            "frame_idx": int(frame_indices[i]),
            "timestamp": format_timestamp(frame_indices[i] / video_fps),
            "phase_id": int(final_ids[i]),
            "phase": phase_names[int(final_ids[i])],
            "phase_confidence": round(float(final_confs[i]), 4),
        }
        if "hmm_ids" in res or "bilstm_ids" in res:
            row["raw_phase"] = phase_names[int(raw_ids[i])]
        if "hmm_ids" in res:
            row["hmm_phase"] = phase_names[int(res["hmm_ids"][i])]
        if "bilstm_ids" in res:
            row["bilstm_phase"] = phase_names[int(res["bilstm_ids"][i])]
        for t_name, t_prob in zip(tool_names, tool_probs[i]):
            row[t_name] = round(float(t_prob), 4)
            if args.include_binary_tools:
                row[f"{t_name}_present"] = int(t_prob >= args.tool_threshold)
        rows.append(row)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} predictions to {out_csv}")

    if args.out_plot:
        tracks: List[Tuple[str, np.ndarray]] = [("EndoNet Raw", raw_ids)]
        if "hmm_ids" in res:
            tracks.append(("EndoNet + HMM", res["hmm_ids"]))
        if "bilstm_ids" in res:
            tracks.append(("EndoNet + BiLSTM", res["bilstm_ids"]))
        plot_phase_timeline_ribbon(
            tracks,
            phase_names,
            Path(args.out_plot),
            title=f"Predicted Surgical Phase Timeline — {video_path.name}",
            fps=target_fps,
        )
        print(f"Saved timeline ribbon to {args.out_plot}")

    if args.out_video:
        _annotate_video(
            input_video=video_path,
            output_video=Path(args.out_video),
            phase_ids=final_ids,
            phase_confs=final_confs,
            tool_probs=tool_probs,
            phase_names=phase_names,
            tool_names=tool_names,
            sample_interval=sample_interval,
            tool_threshold=args.tool_threshold,
        )
        print(f"Saved annotated video to {args.out_video}")


if __name__ == "__main__":
    main()
