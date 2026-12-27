"""Evaluation suite for Surgery Phase Recognizer (EndoNet / Cholec80).

Computes:
- Phase Accuracy, Macro Precision, Macro Recall, Macro F1, Macro Jaccard (IoU)
- Per-phase breakdown table
- Tool Mean Average Precision (mAP) + per-tool AP
- Optional comparison with PhaseHMM (Viterbi) and Stage 2 TemporalBiLSTM

Generates:
- Confusion matrix PNG (raw counts + normalized)
- Phase timeline ribbon PNG (Ground Truth vs. Predicted across a full video)
- Metrics JSON and per-frame predictions CSV
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .dataset import Cholec80Dataset, get_transforms, load_phase_sequences
    from .model import TemporalBiLSTM, build_endonet_from_config
    from .temporal import PhaseHMM
    from .utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        PHASE_COLORS_HEX,
        get_device,
        get_num_workers,
        load_checkpoint,
        load_config,
        make_autocast_context,
        resolve_video_ids,
        save_json,
    )
except ImportError:
    from dataset import Cholec80Dataset, get_transforms, load_phase_sequences
    from model import TemporalBiLSTM, build_endonet_from_config
    from temporal import PhaseHMM
    from utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        PHASE_COLORS_HEX,
        get_device,
        get_num_workers,
        load_checkpoint,
        load_config,
        make_autocast_context,
        resolve_video_ids,
        save_json,
    )


def compute_phase_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    phase_names: Sequence[str],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    labels = list(range(len(phase_names)))
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    jacc_per_class = jaccard_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    present_mask = supp > 0

    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(prec[present_mask])) if present_mask.any() else 0.0,
        "macro_recall": float(np.mean(rec[present_mask])) if present_mask.any() else 0.0,
        "macro_f1": float(np.mean(f1[present_mask])) if present_mask.any() else 0.0,
        "macro_jaccard": float(np.mean(jacc_per_class[present_mask])) if present_mask.any() else 0.0,
        "macro_f1_all7": float(np.mean(f1)),
        "macro_jaccard_all7": float(np.mean(jacc_per_class)),
    }

    per_phase: List[Dict[str, float]] = []
    for i, name in enumerate(phase_names):
        per_phase.append({
            "phase": name,
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "jaccard": float(jacc_per_class[i]),
            "support": int(supp[i]),
        })
    return summary, per_phase


def compute_tool_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tool_names: Sequence[str],
) -> Tuple[float, Dict[str, Optional[float]]]:
    per_tool: Dict[str, Optional[float]] = {}
    valid_aps: List[float] = []
    for i, name in enumerate(tool_names):
        if y_true[:, i].sum() > 0:
            ap = float(average_precision_score(y_true[:, i], y_prob[:, i]))
            per_tool[name] = ap
            valid_aps.append(ap)
        else:
            per_tool[name] = None
    tool_map = float(np.mean(valid_aps)) if valid_aps else 0.0
    return tool_map, per_tool


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    phase_names: Sequence[str],
    out_path: Path,
    title: str = "Phase Confusion Matrix",
) -> None:
    """Save side-by-side raw count and row-normalized confusion matrices."""
    labels = list(range(len(phase_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1), where=True)

    short_names = [p[:12] + ("…" if len(p) > 12 else "") for p in phase_names]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, mat, fmt, subtitle in [
        (axes[0], cm, "d", "Counts"),
        (axes[1], cm_norm * 100.0, ".1f", "Normalized (%)"),
    ]:
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(short_names)))
        ax.set_yticks(range(len(short_names)))
        ax.set_xticklabels(short_names, rotation=40, ha="right", fontsize=9)
        ax.set_yticklabels(short_names, fontsize=9)
        ax.set_xlabel("Predicted Phase")
        ax.set_ylabel("True Phase")
        ax.set_title(f"{title} — {subtitle}")

        thresh = mat.max() * 0.5 if mat.size else 0.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val_str = f"{mat[i, j]:{fmt}}"
                ax.text(
                    j, i, val_str,
                    ha="center", va="center",
                    color="white" if mat[i, j] > thresh else "black",
                    fontsize=8,
                )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def plot_phase_timeline_ribbon(
    tracks: List[Tuple[str, np.ndarray]],
    phase_names: Sequence[str],
    out_path: Path,
    title: str = "Surgical Phase Timeline",
    fps: int = 1,
) -> None:
    """Plot stacked color-coded surgical phase ribbons across a full video."""
    n_tracks = len(tracks)
    fig, axes = plt.subplots(
        n_tracks, 1, figsize=(14, max(2.2, 1.05 * n_tracks + 1.2)), sharex=True
    )
    if n_tracks == 1:
        axes = [axes]

    colors = PHASE_COLORS_HEX
    for ax, (label, seq) in zip(axes, tracks):
        arr = np.asarray(seq, dtype=np.int64)
        if arr.size == 0:
            continue
        start = 0
        for t in range(1, arr.size + 1):
            if t == arr.size or arr[t] != arr[start]:
                phase_id = int(arr[start])
                color = colors[phase_id % len(colors)]
                ax.broken_barh(
                    [(start / fps, (t - start) / fps)],
                    (0, 1),
                    facecolors=color,
                    edgecolors="none",
                )
                start = t
        ax.set_yticks([0.5])
        ax.set_yticklabels([label], fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.set_xlim(0, arr.size / fps)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    axes[-1].set_xlabel(f"Elapsed Time (seconds, sampled at {fps} fps)")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    patches = [
        mpatches.Patch(color=colors[i % len(colors)], label=f"{i}: {name}")
        for i, name in enumerate(phase_names)
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=min(4, len(phase_names)),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0, 0.12 if len(phase_names) > 4 else 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def load_temporal_model(ckpt_path: str | Path, num_phases: int, device: torch.device) -> Tuple[TemporalBiLSTM, bool]:
    """Load a Stage 2 TemporalBiLSTM checkpoint and return ``(model, use_tool_probs)``."""
    try:
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(ckpt_path), map_location=device)
    model = TemporalBiLSTM(
        input_dim=int(ckpt["input_dim"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        num_phases=num_phases,
        dropout=0.0,
        bidirectional=bool(ckpt.get("bidirectional", True)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, bool(ckpt.get("use_tool_probs", True))


def _print_phase_report(title: str, summary: Dict[str, float], per_phase: List[Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"Accuracy: {summary['accuracy']:.4f} | "
        f"Macro P: {summary['macro_precision']:.4f} | "
        f"Macro R: {summary['macro_recall']:.4f} | "
        f"Macro F1: {summary['macro_f1']:.4f} | "
        f"Macro Jaccard: {summary['macro_jaccard']:.4f}"
    )
    print(f"{'Phase':<26} {'Prec':>7} {'Rec':>7} {'F1':>7} {'IoU':>7} {'Support':>8}")
    print("-" * 68)
    for row in per_phase:
        print(
            f"{row['phase']:<26} {row['precision']:7.4f} {row['recall']:7.4f} "
            f"{row['f1']:7.4f} {row['jaccard']:7.4f} {row['support']:8d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EndoNet (+ optional HMM/BiLSTM) on Cholec80.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Trained Stage 1 EndoNet checkpoint")
    parser.add_argument("--temporal_checkpoint", type=str, default=None, help="Optional Stage 2 BiLSTM checkpoint")
    parser.add_argument("--hmm_path", type=str, default=None, help="Optional saved PhaseHMM .npz")
    parser.add_argument("--fit_hmm", action="store_true", help="Fit PhaseHMM from train_videos annotations on the fly")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--timeline_video_id", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "mps", "cpu"])
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["dataset"]
    ecfg = cfg.get("evaluation", {})
    tcfg = cfg.get("temporal", {})
    phases = cfg.get("phases", DEFAULT_PHASES)
    tools = cfg.get("tools", DEFAULT_TOOLS)
    out_dir = Path(args.output_dir or ecfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    use_amp = bool(cfg["training"].get("use_amp", True) and device.type == "cuda")
    num_workers = get_num_workers(int(cfg["training"].get("num_workers", 4)), device)
    test_ids = resolve_video_ids(dcfg["test_videos"])

    test_ds = Cholec80Dataset(
        frames_dir=dcfg["frames_dir"],
        phase_dir=dcfg["phase_dir"],
        tool_dir=dcfg["tool_dir"],
        video_ids=test_ids,
        transform=get_transforms(int(dcfg.get("image_size", 224)), is_train=False),
        sample_rate_fps=int(dcfg.get("fps", 1)),
        orig_fps=int(dcfg.get("orig_fps", 25)),
        phase_names=phases,
        tool_names=tools,
        return_meta=True,
    )
    if len(test_ds) == 0:
        raise RuntimeError(f"No test samples found in {dcfg['frames_dir']} for videos {test_ids[:5]}...")

    batch_size = int(args.batch_size or cfg["training"].get("batch_size", 32))
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_endonet_from_config(cfg, pretrained=False).to(device)
    load_checkpoint(args.checkpoint, model, device)
    model.eval()

    hmm: Optional[PhaseHMM] = None
    if args.hmm_path:
        hmm = PhaseHMM.load(args.hmm_path)
    elif args.fit_hmm:
        train_ids = resolve_video_ids(dcfg["train_videos"])
        seqs = load_phase_sequences(
            phase_dir=dcfg["phase_dir"],
            video_ids=train_ids,
            sample_rate_fps=int(dcfg.get("fps", 1)),
            orig_fps=int(dcfg.get("orig_fps", 25)),
            phase_names=phases,
        )
        if seqs:
            hmm = PhaseHMM(
                num_phases=len(phases),
                alpha=float(tcfg.get("hmm_alpha", 1.0)),
                prior_weight=float(tcfg.get("hmm_prior_weight", 0.0)),
                enforce_forward=bool(tcfg.get("hmm_enforce_forward", False)),
                backward_penalty=float(tcfg.get("hmm_backward_penalty", 0.01)),
            ).fit(seqs)

    bilstm_model: Optional[TemporalBiLSTM] = None
    bilstm_use_tools = True
    if args.temporal_checkpoint:
        bilstm_model, bilstm_use_tools = load_temporal_model(args.temporal_checkpoint, len(phases), device)

    # Run inference and group per video so temporal smoothing respects video boundaries
    per_video: Dict[int, Dict[str, list]] = defaultdict(
        lambda: {"frame_idx": [], "p_true": [], "p_logits": [], "t_true": [], "t_logits": [], "feats": []}
    )
    need_feats = bilstm_model is not None

    with torch.no_grad():
        for images, p_labels, t_labels, vids, fidxs in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device, non_blocking=(device.type == "cuda"))
            with make_autocast_context(device, use_amp):
                if need_feats:
                    p_logits, t_logits, raw_feats = model.forward_with_features(images)
                else:
                    p_logits, t_logits = model(images)
                    raw_feats = None

            p_log_np = p_logits.float().cpu().numpy()
            t_log_np = t_logits.float().cpu().numpy()
            p_true_np = p_labels.numpy()
            t_true_np = t_labels.numpy()
            f_cpu = raw_feats.float().cpu() if raw_feats is not None else None
            vids_list = vids.tolist() if torch.is_tensor(vids) else list(vids)
            fidxs_list = fidxs.tolist() if torch.is_tensor(fidxs) else list(fidxs)

            for i, vid in enumerate(vids_list):
                bucket = per_video[int(vid)]
                bucket["frame_idx"].append(int(fidxs_list[i]))
                bucket["p_true"].append(int(p_true_np[i]))
                bucket["p_logits"].append(p_log_np[i])
                bucket["t_true"].append(t_true_np[i])
                bucket["t_logits"].append(t_log_np[i])
                if f_cpu is not None:
                    bucket["feats"].append(f_cpu[i])

    all_p_true, all_p_raw, all_p_hmm, all_p_bilstm = [], [], [], []
    all_t_true, all_t_prob = [], []
    pred_rows = []
    video_results: Dict[int, Dict[str, np.ndarray]] = {}

    for vid in sorted(per_video.keys()):
        b = per_video[vid]
        order = np.argsort(np.asarray(b["frame_idx"]))
        fidxs_arr = np.asarray(b["frame_idx"], dtype=np.int64)[order]
        p_true = np.asarray(b["p_true"], dtype=np.int64)[order]
        p_logits = np.asarray(b["p_logits"], dtype=np.float32)[order]
        t_true = np.asarray(b["t_true"], dtype=np.float32)[order]
        t_logits = np.asarray(b["t_logits"], dtype=np.float32)[order]
        t_prob = 1.0 / (1.0 + np.exp(-np.clip(t_logits, -30, 30)))

        p_raw = np.argmax(p_logits, axis=1)
        vr: Dict[str, np.ndarray] = {"gt": p_true, "raw": p_raw}

        p_hmm = hmm.decode_logits(p_logits) if hmm is not None else None
        if p_hmm is not None:
            vr["hmm"] = p_hmm
            all_p_hmm.append(p_hmm)

        p_bilstm = None
        if bilstm_model is not None:
            feats_seq = torch.stack([b["feats"][i] for i in order], dim=0)
            if bilstm_use_tools:
                seq_in = torch.cat([feats_seq, torch.from_numpy(t_prob).float()], dim=1)
            else:
                seq_in = feats_seq
            with torch.no_grad():
                b_logits = bilstm_model(seq_in.unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
            p_bilstm = np.argmax(b_logits, axis=1)
            vr["bilstm"] = p_bilstm
            all_p_bilstm.append(p_bilstm)

        video_results[vid] = vr
        all_p_true.append(p_true)
        all_p_raw.append(p_raw)
        all_t_true.append(t_true)
        all_t_prob.append(t_prob)

        for k in range(len(fidxs_arr)):
            row = {
                "video_id": vid,
                "frame_idx": int(fidxs_arr[k]),
                "phase_true": phases[int(p_true[k])],
                "phase_pred_raw": phases[int(p_raw[k])],
            }
            if p_hmm is not None:
                row["phase_pred_hmm"] = phases[int(p_hmm[k])]
            if p_bilstm is not None:
                row["phase_pred_bilstm"] = phases[int(p_bilstm[k])]
            for j, t_name in enumerate(tools):
                row[f"{t_name}_prob"] = round(float(t_prob[k, j]), 4)
            pred_rows.append(row)

    y_true = np.concatenate(all_p_true)
    y_raw = np.concatenate(all_p_raw)
    t_true_all = np.concatenate(all_t_true, axis=0)
    t_prob_all = np.concatenate(all_t_prob, axis=0)

    raw_summary, raw_per_phase = compute_phase_metrics(y_true, y_raw, phases)
    tool_map, per_tool_ap = compute_tool_metrics(t_true_all, t_prob_all, tools)
    _print_phase_report("EndoNet (Raw)", raw_summary, raw_per_phase)

    print(f"\n=== Tool Presence Detection (mAP: {tool_map:.4f}) ===")
    for t_name, ap in per_tool_ap.items():
        ap_str = f"{ap:.4f}" if ap is not None else "N/A (0 positives)"
        print(f"  {t_name:<15}: {ap_str}")

    report: Dict[str, object] = {
        "num_videos": len(video_results),
        "num_frames": int(len(y_true)),
        "endonet_raw": {"summary": raw_summary, "per_phase": raw_per_phase},
        "tool_detection": {"mAP": tool_map, "per_tool_ap": per_tool_ap},
    }

    best_pred_for_cm = y_raw
    cm_title = "EndoNet (Raw)"

    if all_p_hmm:
        y_hmm = np.concatenate(all_p_hmm)
        hmm_summary, hmm_per_phase = compute_phase_metrics(y_true, y_hmm, phases)
        _print_phase_report("EndoNet + HMM (Viterbi)", hmm_summary, hmm_per_phase)
        report["endonet_hmm"] = {"summary": hmm_summary, "per_phase": hmm_per_phase}
        best_pred_for_cm = y_hmm
        cm_title = "EndoNet + HMM"

    if all_p_bilstm:
        y_bilstm = np.concatenate(all_p_bilstm)
        bl_summary, bl_per_phase = compute_phase_metrics(y_true, y_bilstm, phases)
        _print_phase_report("EndoNet + BiLSTM", bl_summary, bl_per_phase)
        report["endonet_bilstm"] = {"summary": bl_summary, "per_phase": bl_per_phase}
        best_pred_for_cm = y_bilstm
        cm_title = "EndoNet + BiLSTM"

    cm_path = out_dir / "confusion_matrix.png"
    plot_confusion_matrix(y_true, best_pred_for_cm, phases, cm_path, title=cm_title)
    print(f"\nSaved confusion matrix to {cm_path}")

    # Timeline ribbon for requested video or first available test video
    req_vid = args.timeline_video_id if args.timeline_video_id is not None else ecfg.get("timeline_video_id")
    target_vid = int(req_vid) if (req_vid is not None and int(req_vid) in video_results) else sorted(video_results.keys())[0]
    vr = video_results[target_vid]
    tracks = [("Ground Truth", vr["gt"]), ("EndoNet Raw", vr["raw"])]
    if "hmm" in vr:
        tracks.append(("EndoNet + HMM", vr["hmm"]))
    if "bilstm" in vr:
        tracks.append(("EndoNet + BiLSTM", vr["bilstm"]))
    timeline_path = out_dir / f"timeline_video{target_vid:02d}.png"
    plot_phase_timeline_ribbon(
        tracks,
        phases,
        timeline_path,
        title=f"Surgical Phase Timeline — video{target_vid:02d}",
        fps=int(dcfg.get("fps", 1)),
    )
    print(f"Saved timeline ribbon to {timeline_path}")

    metrics_path = out_dir / "eval_metrics.json"
    preds_path = out_dir / "test_predictions.csv"
    save_json(report, metrics_path)
    pd.DataFrame(pred_rows).to_csv(preds_path, index=False)
    print(f"Saved metrics JSON to {metrics_path}")
    print(f"Saved predictions CSV to {preds_path}")


if __name__ == "__main__":
    main()
