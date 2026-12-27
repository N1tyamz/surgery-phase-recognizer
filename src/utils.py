"""Shared utilities for Surgery Phase Recognizer (EndoNet / Cholec80)."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

# Default Cholec80 constants (used as fallbacks when not provided in config)
DEFAULT_PHASES: List[str] = [
    "Preparation",
    "CalotTriangleDissection",
    "ClippingCutting",
    "GallbladderDissection",
    "GallbladderPackaging",
    "CleaningCoagulation",
    "GallbladderRetraction",
]

DEFAULT_TOOLS: List[str] = [
    "Grasper",
    "Bipolar",
    "Hook",
    "Scissors",
    "Clipper",
    "Irrigator",
    "SpecimenBag",
]

PHASE_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(DEFAULT_PHASES)}

# Distinct, colorblind-friendly palette for the 7 surgical phases
PHASE_COLORS_HEX: List[str] = [
    "#4E79A7",  # Preparation - steel blue
    "#F28E2B",  # CalotTriangleDissection - amber orange
    "#E15759",  # ClippingCutting - coral red
    "#76B7B2",  # GallbladderDissection - teal
    "#59A14F",  # GallbladderPackaging - emerald green
    "#EDC948",  # CleaningCoagulation - golden yellow
    "#B07AA1",  # GallbladderRetraction - muted purple
]

PHASE_COLORS_BGR: List[Tuple[int, int, int]] = [
    (167, 121, 78),   # Preparation
    (43, 142, 242),   # CalotTriangleDissection
    (89, 87, 225),    # ClippingCutting
    (178, 183, 118),  # GallbladderDissection
    (79, 161, 89),    # GallbladderPackaging
    (72, 201, 237),   # CleaningCoagulation
    (161, 122, 176),  # GallbladderRetraction
]


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config format in {config_path}")
    return cfg


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Keep deterministic behavior on CPU/GPU when feasible without breaking unsupported ops
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = torch.cuda.is_available()


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Select the best available compute device (CUDA, MPS, or CPU)."""
    if preferred:
        pref = preferred.lower()
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Requested device '{preferred}' is not available.")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_num_workers(requested: int, device: torch.device) -> int:
    """Return a safe DataLoader worker count for the current platform/device."""
    if requested < 0:
        return 0
    if device.type == "cpu":
        return min(requested, os.cpu_count() or 1)
    return requested


def resolve_video_ids(spec: Optional[Sequence[int]]) -> List[int]:
    """Convert an inclusive [start, end] range or explicit list of video IDs into a sorted list."""
    if not spec:
        return []
    values = list(spec)
    if len(values) == 2 and values[0] <= values[1]:
        return list(range(int(values[0]), int(values[1]) + 1))
    return sorted(set(int(v) for v in values))


def split_train_val_videos(
    train_spec: Sequence[int],
    val_spec: Optional[Sequence[int]] = None,
    val_split_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Split video IDs cleanly at the video level to prevent frame leakage.

    If ``val_spec`` is provided, it is used directly and any overlapping IDs are removed
    from ``train_ids``. Otherwise, ``val_split_ratio`` of ``train_spec`` is held out
    deterministically using ``seed``.
    """
    all_train = resolve_video_ids(train_spec)
    explicit_val = resolve_video_ids(val_spec)

    if explicit_val:
        val_set = set(explicit_val)
        train_ids = [v for v in all_train if v not in val_set]
        return train_ids, explicit_val

    if val_split_ratio <= 0.0 or len(all_train) < 2:
        return all_train, []

    rng = random.Random(seed)
    shuffled = list(all_train)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(all_train) * val_split_ratio)))
    n_val = min(n_val, len(all_train) - 1)
    val_ids = sorted(shuffled[:n_val])
    train_ids = sorted(shuffled[n_val:])
    return train_ids, val_ids


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    best_metric: float = 0.0,
    metric_name: str = "val_f1",
    config: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a structured PyTorch checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "best_metric": float(best_metric),
        "metric_name": metric_name,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if config is not None:
        payload["config"] = config
    if extra is not None:
        payload.update(extra)
    torch.save(payload, str(path))


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load either a structured checkpoint dict or a raw state_dict."""
    # weights_only=False supports checkpoints containing metadata/config dicts in PyTorch 2.6+
    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        meta = {k: v for k, v in checkpoint.items() if k not in {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict"}}
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    else:
        state_dict = checkpoint
        meta = {}

    model.load_state_dict(state_dict, strict=strict)
    return meta


def format_timestamp(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def make_autocast_context(device: torch.device, use_amp: bool):
    """Return a PyTorch autocast context manager compatible with PyTorch 2.1+."""
    enabled = bool(use_amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type if device.type in {"cuda", "cpu"} else "cpu", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(device: torch.device, use_amp: bool):
    """Return a GradScaler compatible with PyTorch 2.1+ (enabled only on CUDA)."""
    enabled = bool(use_amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device="cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)
