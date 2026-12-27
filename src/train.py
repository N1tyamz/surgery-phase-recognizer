"""Stage 1 multi-task training loop for EndoNet on Cholec80 (arXiv:1602.03012).

Features:
- Official Cholec80 split (01-40 train, 41-80 test) with video-level train/val split
- Joint loss: lambda_phase * CrossEntropyLoss + lambda_tool * BCEWithLogitsLoss
- Optional class weights / tool pos_weights & label smoothing
- AdamW or SGD with Cosine / Step LR schedule, gradient clipping, and CUDA AMP
- Structured checkpointing (best + last) with --resume support
- CSV history log, training curve plot, and optional PhaseHMM fitting
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, jaccard_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .dataset import Cholec80Dataset, get_transforms, load_phase_sequences
    from .model import build_endonet_from_config
    from .temporal import PhaseHMM
    from .utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        get_device,
        get_num_workers,
        load_checkpoint,
        load_config,
        make_autocast_context,
        make_grad_scaler,
        save_checkpoint,
        seed_everything,
        split_train_val_videos,
    )
except ImportError:
    from dataset import Cholec80Dataset, get_transforms, load_phase_sequences
    from model import build_endonet_from_config
    from temporal import PhaseHMM
    from utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        get_device,
        get_num_workers,
        load_checkpoint,
        load_config,
        make_autocast_context,
        make_grad_scaler,
        save_checkpoint,
        seed_everything,
        split_train_val_videos,
    )


def safe_tool_map(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute macro Tool mAP skipping tools that have zero positive examples in a split."""
    aps: List[float] = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() > 0:
            aps.append(float(average_precision_score(y_true[:, j], y_prob[:, j])))
    return float(np.mean(aps)) if aps else 0.0


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion_phase: nn.Module,
    criterion_tool: nn.Module,
    device: torch.device,
    lambda_phase: float,
    lambda_tool: float,
    scaler,
    use_amp: bool,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_phase_loss = 0.0
    total_tool_loss = 0.0
    correct_phase = 0
    total_samples = 0

    for images, phases, tools in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=(device.type == "cuda"))
        phases = phases.to(device, non_blocking=(device.type == "cuda"))
        tools = tools.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        with make_autocast_context(device, use_amp):
            phase_logits, tool_logits = model(images)
            loss_phase = criterion_phase(phase_logits, phases)
            loss_tool = criterion_tool(tool_logits, tools)
            loss = lambda_phase * loss_phase + lambda_tool * loss_tool

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_phase_loss += float(loss_phase.item()) * bs
        total_tool_loss += float(loss_tool.item()) * bs
        correct_phase += int((phase_logits.argmax(dim=1) == phases).sum().item())
        total_samples += bs

    denom = max(total_samples, 1)
    return {
        "loss": total_loss / denom,
        "phase_loss": total_phase_loss / denom,
        "tool_loss": total_tool_loss / denom,
        "acc": correct_phase / denom,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion_phase: nn.Module,
    criterion_tool: nn.Module,
    device: torch.device,
    lambda_phase: float,
    lambda_tool: float,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_p_true, all_p_pred = [], []
    all_t_true, all_t_prob = [], []

    for images, phases, tools in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=(device.type == "cuda"))
        phases = phases.to(device, non_blocking=(device.type == "cuda"))
        tools = tools.to(device, non_blocking=(device.type == "cuda"))

        with make_autocast_context(device, use_amp):
            phase_logits, tool_logits = model(images)
            loss_phase = criterion_phase(phase_logits, phases)
            loss_tool = criterion_tool(tool_logits, tools)
            loss = lambda_phase * loss_phase + lambda_tool * loss_tool

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_p_true.append(phases.cpu().numpy())
        all_p_pred.append(phase_logits.argmax(dim=1).cpu().numpy())
        all_t_true.append(tools.cpu().numpy())
        all_t_prob.append(torch.sigmoid(tool_logits).cpu().numpy())

    if total_samples == 0:
        return {"loss": 0.0, "acc": 0.0, "f1": 0.0, "jaccard": 0.0, "tool_map": 0.0}

    p_true = np.concatenate(all_p_true, axis=0)
    p_pred = np.concatenate(all_p_pred, axis=0)
    t_true = np.concatenate(all_t_true, axis=0)
    t_prob = np.concatenate(all_t_prob, axis=0)

    return {
        "loss": total_loss / total_samples,
        "acc": float(accuracy_score(p_true, p_pred)),
        "f1": float(f1_score(p_true, p_pred, average="macro", zero_division=0)),
        "jaccard": float(jaccard_score(p_true, p_pred, average="macro", zero_division=0)),
        "tool_map": safe_tool_map(t_true, t_prob),
    }


def plot_training_curves(history: List[Dict[str, float]], out_path: Path) -> None:
    """Save loss and validation metric curves as a PNG figure."""
    if not history:
        return
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", linewidth=2)
    if "val_loss" in df.columns and df["val_loss"].notna().any():
        axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Joint Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_acc"], label="Train Phase Acc", linestyle="--")
    if "val_acc" in df.columns and df["val_acc"].notna().any():
        axes[1].plot(df["epoch"], df["val_acc"], label="Val Phase Acc", linewidth=2)
        axes[1].plot(df["epoch"], df["val_f1"], label="Val Macro F1", linewidth=2)
        axes[1].plot(df["epoch"], df["val_tool_map"], label="Val Tool mAP", linewidth=2)
    axes[1].set_title("Phase & Tool Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def build_optimizer(model: nn.Module, tcfg: dict) -> torch.optim.Optimizer:
    opt_name = str(tcfg.get("optimizer", "adamw")).lower()
    lr = float(tcfg.get("learning_rate", 1e-4))
    wd = float(tcfg.get("weight_decay", 1e-4))
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(tcfg.get("momentum", 0.9)),
            weight_decay=wd,
        )
    raise ValueError(f"Unsupported optimizer: '{opt_name}'. Choose 'adamw' or 'sgd'.")


def build_scheduler(optimizer: torch.optim.Optimizer, tcfg: dict, epochs: int):
    sched_name = str(tcfg.get("scheduler", "cosine")).lower()
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    if sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(tcfg.get("step_size", 7)),
            gamma=float(tcfg.get("gamma", 0.1)),
        )
    if sched_name in {"none", ""}:
        return None
    raise ValueError(f"Unsupported scheduler: '{sched_name}'. Choose 'cosine', 'step', or 'none'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EndoNet (Stage 1) on Cholec80.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--backbone", type=str, default=None, choices=["alexnet", "resnet50"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "mps", "cpu"])
    parser.add_argument("--val_split_ratio", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet pretrained weights")
    parser.add_argument("--fit_hmm", action="store_true", help="Also fit and save PhaseHMM from training annotations")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr
    if args.val_split_ratio is not None:
        cfg["dataset"]["val_split_ratio"] = args.val_split_ratio
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.checkpoint_dir is not None:
        cfg["training"]["checkpoint_dir"] = args.checkpoint_dir
    if args.output_dir is not None:
        cfg["training"]["output_dir"] = args.output_dir
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    dcfg = cfg["dataset"]
    tcfg = cfg["training"]
    phases = cfg.get("phases", DEFAULT_PHASES)
    tools = cfg.get("tools", DEFAULT_TOOLS)
    seed = int(tcfg.get("seed", 42))
    seed_everything(seed)

    device = get_device(args.device)
    use_amp = bool(tcfg.get("use_amp", True) and device.type == "cuda")
    num_workers = get_num_workers(int(tcfg.get("num_workers", 4)), device)
    print(f"Using device: {device} | AMP: {use_amp} | workers: {num_workers} | backbone: {cfg['model']['backbone']}")

    train_ids, val_ids = split_train_val_videos(
        train_spec=dcfg["train_videos"],
        val_spec=dcfg.get("val_videos"),
        val_split_ratio=float(dcfg.get("val_split_ratio", 0.2)),
        seed=seed,
    )
    print(f"Video split -> train ({len(train_ids)}): {train_ids[:5]}{'...' if len(train_ids) > 5 else ''} | "
          f"val ({len(val_ids)}): {val_ids[:5]}{'...' if len(val_ids) > 5 else ''}")

    image_size = int(dcfg.get("image_size", 224))
    train_ds = Cholec80Dataset(
        frames_dir=dcfg["frames_dir"],
        phase_dir=dcfg["phase_dir"],
        tool_dir=dcfg["tool_dir"],
        video_ids=train_ids,
        transform=get_transforms(image_size, is_train=True),
        sample_rate_fps=int(dcfg.get("fps", 1)),
        orig_fps=int(dcfg.get("orig_fps", 25)),
        phase_names=phases,
        tool_names=tools,
    )
    if len(train_ds) == 0:
        raise RuntimeError(
            f"No training samples found in {dcfg['frames_dir']}. "
            "Extract Cholec80 frames first using src/extract_frames.py."
        )

    val_ds = None
    if val_ids:
        val_ds = Cholec80Dataset(
            frames_dir=dcfg["frames_dir"],
            phase_dir=dcfg["phase_dir"],
            tool_dir=dcfg["tool_dir"],
            video_ids=val_ids,
            transform=get_transforms(image_size, is_train=False),
            sample_rate_fps=int(dcfg.get("fps", 1)),
            orig_fps=int(dcfg.get("orig_fps", 25)),
            phase_names=phases,
            tool_names=tools,
        )
        if len(val_ds) == 0:
            print("Warning: Validation video IDs had no extracted frames; falling back to train metrics for checkpointing.")
            val_ds = None

    batch_size = int(tcfg.get("batch_size", 32))
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=(num_workers > 0),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=(num_workers > 0),
        )
        if val_ds is not None
        else None
    )

    print(f"Loaded {len(train_ds)} train frames ({len(train_ds.loaded_videos)} videos)"
          + (f", {len(val_ds)} val frames ({len(val_ds.loaded_videos)} videos)" if val_ds else ""))

    model = build_endonet_from_config(cfg).to(device)

    phase_weights = train_ds.compute_phase_class_weights(len(phases)).to(device) if tcfg.get("use_class_weights", False) else None
    tool_pos_weight = train_ds.compute_tool_pos_weights(len(tools)).to(device) if tcfg.get("use_pos_weight", False) else None
    criterion_phase = nn.CrossEntropyLoss(
        weight=phase_weights,
        label_smoothing=float(tcfg.get("label_smoothing", 0.0)),
    )
    criterion_tool = nn.BCEWithLogitsLoss(pos_weight=tool_pos_weight)

    epochs = int(tcfg.get("epochs", 20))
    optimizer = build_optimizer(model, tcfg)
    scheduler = build_scheduler(optimizer, tcfg, epochs)
    scaler = make_grad_scaler(device, use_amp)

    ckpt_dir = Path(tcfg.get("checkpoint_dir", "checkpoints"))
    out_dir = Path(tcfg.get("output_dir", "outputs"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_name = str(tcfg.get("best_metric", "val_f1")).lower()
    lower_is_better = metric_name == "val_loss"
    best_metric = float("inf") if lower_is_better else float("-inf")
    start_epoch = 1

    if args.resume:
        meta = load_checkpoint(args.resume, model, device, optimizer=optimizer, scheduler=scheduler)
        start_epoch = int(meta.get("epoch", 0)) + 1
        best_metric = float(meta.get("best_metric", best_metric))
        print(f"Resumed from {args.resume} (epoch {start_epoch - 1}, best {metric_name}={best_metric:.4f})")

    lambda_phase = float(tcfg.get("lambda_phase", 1.0))
    lambda_tool = float(tcfg.get("lambda_tool", 1.0))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    history: List[Dict[str, float]] = []
    history_csv = out_dir / "train_history.csv"
    if args.resume and history_csv.is_file():
        prev_df = pd.read_csv(history_csv)
        if "epoch" in prev_df.columns:
            prev_df = prev_df[prev_df["epoch"] < start_epoch]
        history = prev_df.to_dict(orient="records")

    for epoch in range(start_epoch, epochs + 1):
        tr = train_one_epoch(
            model, train_loader, optimizer, criterion_phase, criterion_tool,
            device, lambda_phase, lambda_tool, scaler, use_amp, grad_clip,
        )
        lr_now = float(optimizer.param_groups[0]["lr"])
        row: Dict[str, float] = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": tr["loss"],
            "train_phase_loss": tr["phase_loss"],
            "train_tool_loss": tr["tool_loss"],
            "train_acc": tr["acc"],
        }

        if val_loader is not None:
            va = validate_one_epoch(
                model, val_loader, criterion_phase, criterion_tool,
                device, lambda_phase, lambda_tool, use_amp,
            )
            row.update({
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_f1": va["f1"],
                "val_jaccard": va["jaccard"],
                "val_tool_map": va["tool_map"],
            })
            current_score = {
                "val_f1": va["f1"],
                "val_acc": va["acc"],
                "val_jaccard": va["jaccard"],
                "val_loss": va["loss"],
            }.get(metric_name, va["f1"])
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] lr={lr_now:.2e} | "
                f"train_loss={tr['loss']:.4f} acc={tr['acc']:.4f} | "
                f"val_loss={va['loss']:.4f} acc={va['acc']:.4f} F1={va['f1']:.4f} "
                f"IoU={va['jaccard']:.4f} mAP={va['tool_map']:.4f}"
            )
        else:
            current_score = tr["loss"] if lower_is_better else tr["acc"]
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] lr={lr_now:.2e} | "
                f"train_loss={tr['loss']:.4f} phase={tr['phase_loss']:.4f} "
                f"tool={tr['tool_loss']:.4f} acc={tr['acc']:.4f}"
            )

        if scheduler is not None:
            scheduler.step()

        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)

        is_best = (current_score <= best_metric) if lower_is_better else (current_score >= best_metric)
        if is_best:
            best_metric = current_score
            best_path = ckpt_dir / "best_endonet.pt"
            save_checkpoint(
                best_path, model, optimizer, scheduler,
                epoch=epoch, best_metric=best_metric, metric_name=metric_name, config=cfg,
            )
            print(f"  -> Saved best checkpoint ({metric_name}={best_metric:.4f}) to {best_path}")

        save_checkpoint(
            ckpt_dir / "last_endonet.pt", model, optimizer, scheduler,
            epoch=epoch, best_metric=best_metric, metric_name=metric_name, config=cfg,
        )

    plot_training_curves(history, out_dir / "training_curves.png")

    if args.fit_hmm:
        temp_cfg = cfg.get("temporal", {})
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
                alpha=float(temp_cfg.get("hmm_alpha", 1.0)),
                prior_weight=float(temp_cfg.get("hmm_prior_weight", 0.0)),
                enforce_forward=bool(temp_cfg.get("hmm_enforce_forward", False)),
                backward_penalty=float(temp_cfg.get("hmm_backward_penalty", 0.01)),
            ).fit(seqs)
            hmm_path = ckpt_dir / "phase_hmm.npz"
            hmm.save(hmm_path)
            print(f"Saved fitted PhaseHMM ({len(seqs)} train sequences) to {hmm_path}")


if __name__ == "__main__":
    main()
