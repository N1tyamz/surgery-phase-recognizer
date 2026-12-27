"""PyTorch Datasets and annotation utilities for Cholec80 (arXiv:1602.03012).

Cholec80 format:
- Extracted frames (1 fps): ``frames/videoXX/frame_000000.jpg``, ``frame_000001.jpg``, ...
- Phase annotations (25 fps): ``phase_annotations/videoXX-phase.txt`` (tab-separated: Frame, Phase)
- Tool annotations (1 fps): ``tool_annotations/videoXX-tool.txt`` (tab-separated: Frame, 7 binary tool columns)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

try:
    from .utils import DEFAULT_PHASES, DEFAULT_TOOLS, PHASE_TO_IDX
except ImportError:
    from utils import DEFAULT_PHASES, DEFAULT_TOOLS, PHASE_TO_IDX

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Return standard ImageNet-normalized transforms for training or evaluation."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            transforms.RandomRotation(degrees=5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _read_cholec_tsv(file_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep="\t")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_phase_annotations(
    phase_file: str | Path,
    phase_to_idx: Optional[Dict[str, int]] = None,
) -> Dict[int, int]:
    """Load Cholec80 phase annotations into a ``{frame_number: phase_idx}`` mapping."""
    mapping = phase_to_idx or PHASE_TO_IDX
    df = _read_cholec_tsv(phase_file)
    if "Frame" not in df.columns or "Phase" not in df.columns:
        raise ValueError(f"Expected 'Frame' and 'Phase' columns in {phase_file}, got {list(df.columns)}")

    phase_map: Dict[int, int] = {}
    for frame_val, phase_val in zip(df["Frame"].values, df["Phase"].values):
        phase_name = str(phase_val).strip()
        if phase_name not in mapping:
            raise ValueError(f"Unknown phase label '{phase_name}' in {phase_file}")
        phase_map[int(frame_val)] = mapping[phase_name]
    return phase_map


def read_tool_annotations(
    tool_file: str | Path,
    tool_names: Optional[Sequence[str]] = None,
) -> Dict[int, List[float]]:
    """Load Cholec80 tool annotations into a ``{frame_number: [7 binary floats]}`` mapping."""
    tools = list(tool_names or DEFAULT_TOOLS)
    df = _read_cholec_tsv(tool_file)
    if "Frame" not in df.columns:
        raise ValueError(f"Expected 'Frame' column in {tool_file}, got {list(df.columns)}")

    # Prefer named columns matching config order; fall back to columns 1..7 if unnamed
    if all(t in df.columns for t in tools):
        tool_cols = tools
    elif len(df.columns) >= 1 + len(tools):
        tool_cols = list(df.columns[1 : 1 + len(tools)])
    else:
        raise ValueError(f"Expected {len(tools)} tool columns in {tool_file}, got {list(df.columns)}")

    values = df[tool_cols].astype(np.float32).values
    frames = df["Frame"].astype(int).values
    return {int(f): values[i].tolist() for i, f in enumerate(frames)}


def load_phase_sequences(
    phase_dir: str | Path,
    video_ids: Sequence[int],
    sample_rate_fps: int = 1,
    orig_fps: int = 25,
    phase_names: Optional[Sequence[str]] = None,
) -> List[np.ndarray]:
    """Load subsampled phase index sequences for fitting temporal models (e.g., HMM)."""
    phase_to_idx = {name: i for i, name in enumerate(phase_names or DEFAULT_PHASES)}
    step = max(orig_fps // sample_rate_fps, 1)
    phase_dir = Path(phase_dir)
    sequences: List[np.ndarray] = []

    for vid in video_ids:
        phase_file = phase_dir / f"video{vid:02d}-phase.txt"
        if not phase_file.is_file():
            continue
        phase_map = read_phase_annotations(phase_file, phase_to_idx=phase_to_idx)
        max_frame = max(phase_map.keys()) if phase_map else -1
        seq = [phase_map[f] for f in range(0, max_frame + 1, step) if f in phase_map]
        if seq:
            sequences.append(np.asarray(seq, dtype=np.int64))
    return sequences


class Cholec80Dataset(Dataset):
    """PyTorch Dataset for Cholec80 extracted frames with exact phase & tool alignment.

    Each sample contains:
    - ``image``: Tensor of shape ``(3, H, W)``
    - ``phase``: Long scalar tensor in ``[0, num_phases - 1]``
    - ``tools``: Float32 tensor of shape ``(num_tools,)`` with binary {0, 1} labels
    When ``return_meta=True``, also returns ``video_id`` (int) and ``sample_idx`` (int).
    """

    def __init__(
        self,
        frames_dir: str | Path,
        phase_dir: str | Path,
        tool_dir: str | Path,
        video_ids: Sequence[int],
        transform=None,
        sample_rate_fps: int = 1,
        orig_fps: int = 25,
        phase_names: Optional[Sequence[str]] = None,
        tool_names: Optional[Sequence[str]] = None,
        return_meta: bool = False,
    ) -> None:
        self.frames_dir = Path(frames_dir)
        self.phase_dir = Path(phase_dir)
        self.tool_dir = Path(tool_dir)
        self.video_ids = list(video_ids)
        self.transform = transform
        self.sample_rate_fps = sample_rate_fps
        self.orig_fps = orig_fps
        self.phase_names = list(phase_names or DEFAULT_PHASES)
        self.tool_names = list(tool_names or DEFAULT_TOOLS)
        self.phase_to_idx = {name: i for i, name in enumerate(self.phase_names)}
        self.return_meta = return_meta

        # Tuple: (img_path, phase_idx, tool_vals, video_id, sample_idx)
        self.samples: List[Tuple[str, int, List[float], int, int]] = []
        self.loaded_videos: List[int] = []
        step = max(orig_fps // sample_rate_fps, 1)

        missing_videos: List[int] = []
        for vid in self.video_ids:
            video_name = f"video{vid:02d}"
            v_frames_dir = self.frames_dir / video_name
            phase_file = self.phase_dir / f"{video_name}-phase.txt"
            tool_file = self.tool_dir / f"{video_name}-tool.txt"

            if not (v_frames_dir.is_dir() and phase_file.is_file() and tool_file.is_file()):
                missing_videos.append(vid)
                continue

            phase_map = read_phase_annotations(phase_file, phase_to_idx=self.phase_to_idx)
            tool_map = read_tool_annotations(tool_file, tool_names=self.tool_names)
            if not phase_map or not tool_map:
                continue

            # Detect whether tool Frame numbers are in native FPS (0, 25, 50, ...) or 1 fps indices (0, 1, 2, ...)
            tool_keys = sorted(tool_map.keys())
            tool_uses_native_fps = (
                len(tool_keys) >= 2
                and (tool_keys[1] - tool_keys[0]) >= max(2, step // 2)
            )

            video_sample_count = 0
            # Match by frame number from tool annotations (official Cholec80 1 fps timestamps)
            for sample_idx, tool_frame_key in enumerate(tool_keys):
                native_frame = tool_frame_key if tool_uses_native_fps else tool_frame_key * step
                if native_frame not in phase_map:
                    continue

                # Extracted frame index at sample_rate_fps corresponds to native_frame // step
                extracted_idx = native_frame // step
                img_path = v_frames_dir / f"frame_{extracted_idx:06d}.jpg"
                if not img_path.is_file():
                    # Fallback to sequential index if frame numbers are offset
                    alt_path = v_frames_dir / f"frame_{sample_idx:06d}.jpg"
                    if not alt_path.is_file():
                        continue
                    img_path = alt_path

                self.samples.append((
                    str(img_path),
                    phase_map[native_frame],
                    tool_map[tool_frame_key],
                    int(vid),
                    int(extracted_idx),
                ))
                video_sample_count += 1

            if video_sample_count > 0:
                self.loaded_videos.append(int(vid))

        if missing_videos and len(self.loaded_videos) > 0:
            logger.debug("Skipped %d missing videos: %s", len(missing_videos), missing_videos[:10])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, phase_idx, tool_vals, video_id, sample_idx = self.samples[index]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        phase_tensor = torch.tensor(phase_idx, dtype=torch.long)
        tool_tensor = torch.tensor(tool_vals, dtype=torch.float32)
        if self.return_meta:
            return image, phase_tensor, tool_tensor, video_id, sample_idx
        return image, phase_tensor, tool_tensor

    def compute_phase_class_weights(self, num_phases: Optional[int] = None) -> torch.Tensor:
        """Compute balanced inverse-frequency class weights for CrossEntropyLoss."""
        k = num_phases or len(self.phase_names)
        counts = np.zeros(k, dtype=np.float64)
        for _, phase_idx, _, _, _ in self.samples:
            counts[phase_idx] += 1.0
        total = max(counts.sum(), 1.0)
        weights = np.where(counts > 0, total / (k * np.maximum(counts, 1.0)), 1.0)
        weights = weights / np.mean(weights)
        return torch.tensor(weights, dtype=torch.float32)

    def compute_tool_pos_weights(self, num_tools: Optional[int] = None) -> torch.Tensor:
        """Compute per-tool positive weights (neg / pos) for BCEWithLogitsLoss."""
        t = num_tools or len(self.tool_names)
        if not self.samples:
            return torch.ones(t, dtype=torch.float32)
        tool_mat = np.asarray([s[2] for s in self.samples], dtype=np.float64)
        pos = tool_mat.sum(axis=0)
        neg = len(tool_mat) - pos
        pos_weight = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
        # Clamp extreme ratios so rare tools don't destabilize gradients
        pos_weight = np.clip(pos_weight, 1.0, 20.0)
        return torch.tensor(pos_weight, dtype=torch.float32)


class Cholec80FeatureSequenceDataset(Dataset):
    """Per-video sequence Dataset over cached EndoNet features for Stage 2 BiLSTM training.

    Expects ``cache_dir/videoXX.pt`` files containing:
        - ``features``: FloatTensor ``(T, D)``
        - ``tool_logits``: FloatTensor ``(T, num_tools)``
        - ``phases``: LongTensor ``(T,)``
        - ``video_id``: int
    """

    def __init__(
        self,
        cache_dir: str | Path,
        video_ids: Sequence[int],
        use_tool_probs: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.use_tool_probs = use_tool_probs
        self.items: List[Path] = []
        for vid in video_ids:
            path = self.cache_dir / f"video{vid:02d}.pt"
            if path.is_file():
                self.items.append(path)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        try:
            data = torch.load(str(self.items[index]), map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(str(self.items[index]), map_location="cpu")

        feats = data["features"].float()
        if self.use_tool_probs and "tool_logits" in data:
            tool_probs = torch.sigmoid(data["tool_logits"].float())
            x = torch.cat([feats, tool_probs], dim=1)
        else:
            x = feats
        phases = data["phases"].long()
        video_id = int(data.get("video_id", -1))
        return x, phases, video_id


def collate_padded_sequences(batch):
    """Pad variable-length video feature sequences for RNN training."""
    xs, ys, video_ids = zip(*batch)
    lengths = torch.tensor([x.size(0) for x in xs], dtype=torch.long)
    max_len = int(lengths.max().item())
    feat_dim = xs[0].size(1)

    padded_x = torch.zeros(len(xs), max_len, feat_dim, dtype=xs[0].dtype)
    padded_y = torch.full((len(xs), max_len), fill_value=-100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        t = x.size(0)
        padded_x[i, :t] = x
        padded_y[i, :t] = y

    return padded_x, padded_y, lengths, list(video_ids)
