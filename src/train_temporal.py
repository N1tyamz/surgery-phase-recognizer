"""Stage 2 temporal smoothing trainer (BiLSTM / LSTM + optional PhaseHMM) on Cholec80.

Two-step workflow:
1. Extracts and caches per-video EndoNet visual features + tool logits to ``cache_dir/videoXX.pt``.
2. Trains ``TemporalBiLSTM`` on padded variable-length sequences with masked CrossEntropyLoss.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, jaccard_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .dataset import (
        Cholec80Dataset,
        Cholec80FeatureSequenceDataset,
        collate_padded_sequences,
        get_transforms,
        load_phase_sequences,
    )
    from .model import build_endonet_from_config, build_temporal_from_config
    from .temporal import PhaseHMM
    from .utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        get_device,
        get_num_workers,
        load_checkpoint,
        load_config,
        make_autocast_context,
        resolve_video_ids,
        save_checkpoint,
        seed_everything,
        split_train_val_videos,
    )
except ImportError:
    from dataset import (
        Cholec80Dataset,
        Cholec80FeatureSequenceDataset,
        collate_padded_sequences,
        get_transforms,
        load_phase_sequences,
    )
    from model import build_endonet_from_config, build_temporal_from_config
    from temporal import PhaseHMM
    from utils import (
        DEFAULT_PHASES,
        DEFAULT_TOOLS,
        get_device,
        get_num_workers,
        load_checkpoint,
        load_config,
        make_autocast_context,
        resolve_video_ids,
        save_checkpoint,
        seed_everything,
        split_train_val_videos,
    )


@torch.no_grad()
def extract_and_cache_features(
    model: nn.Module,
    cfg: dict,
    video_ids: Sequence[int],
    cache_dir: Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
    use_amp: bool = False,
    recompute: bool = False,
) -> List[int]:
    """Extract per-video EndoNet features/logits and save to ``cache_dir/videoXX.pt``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    to_extract = [
        vid for vid in video_ids
        if recompute or not (cache_dir / f"video{vid:02d}.pt").is_file()
    ]
    if not to_extract:
        print(f"All cached feature files already exist in {cache_dir}.")
        return [vid for vid in video_ids if (cache_dir / f"video{vid:02d}.pt").is_file()]

    dcfg = cfg["dataset"]
    ds = Cholec80Dataset(
        frames_dir=dcfg["frames_dir"],
        phase_dir=dcfg["phase_dir"],
        tool_dir=dcfg["tool_dir"],
        video_ids=to_extract,
        transform=get_transforms(int(dcfg.get("image_size", 224)), is_train=False),
        sample_rate_fps=int(dcfg.get("fps", 1)),
        orig_fps=int(dcfg.get("orig_fps", 25)),
        phase_names=cfg.get("phases", DEFAULT_PHASES),
        tool_names=cfg.get("tools", DEFAULT_TOOLS),
        return_meta=True,
    )
    if len(ds) == 0:
        return [vid for vid in video_ids if (cache_dir / f"video{vid:02d}.pt").is_file()]

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    buckets: Dict[int, Dict[str, list]] = defaultdict(
        lambda: {"features": [], "tool_logits": [], "phase_logits": [], "phases": [], "frame_indices": []}
    )

    for images, phases, _tools, vids, fidxs in tqdm(loader, desc="Caching features"):
        images = images.to(device, non_blocking=(device.type == "cuda"))
        with make_autocast_context(device, use_amp):
            phase_logits, tool_logits, raw_feats = model.forward_with_features(images)

        feats_cpu = raw_feats.float().cpu()
        tlog_cpu = tool_logits.float().cpu()
        plog_cpu = phase_logits.float().cpu()
        phases_cpu = phases.long().cpu()
        vids_list = vids.tolist() if torch.is_tensor(vids) else list(vids)
        fidxs_list = fidxs.tolist() if torch.is_tensor(fidxs) else list(fidxs)

        for i, vid in enumerate(vids_list):
            b = buckets[int(vid)]
            b["features"].append(feats_cpu[i])
            b["tool_logits"].append(tlog_cpu[i])
            b["phase_logits"].append(plog_cpu[i])
            b["phases"].append(int(phases_cpu[i].item()))
            b["frame_indices"].append(int(fidxs_list[i]))

    for vid, b in buckets.items():
        order = np.argsort(np.asarray(b["frame_indices"]))
        payload = {
            "video_id": int(vid),
            "frame_indices": torch.tensor([b["frame_indices"][i] for i in order], dtype=torch.long),
            "features": torch.stack([b["features"][i] for i in order], dim=0),
            "tool_logits": torch.stack([b["tool_logits"][i] for i in order], dim=0),
            "phase_logits": torch.stack([b["phase_logits"][i] for i in order], dim=0),
            "phases": torch.tensor([b["phases"][i] for i in order], dtype=torch.long),
        }
        torch.save(payload, str(cache_dir / f"video{vid:02d}.pt"))

    return [vid for vid in video_ids if (cache_dir / f"video{vid:02d}.pt").is_file()]


@torch.no_grad()
def eval_temporal(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    all_true, all_pred = [], []

    for x, y, lengths, _vids in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x, lengths=lengths)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        mask = y != -100
        n_tok = int(mask.sum().item())
        total_loss += float(loss.item()) * max(n_tok, 1)
        total_tokens += n_tok
        if n_tok > 0:
            all_true.append(y[mask].cpu().numpy())
            all_pred.append(logits.argmax(dim=-1)[mask].cpu().numpy())

    if not all_true:
        return {"loss": 0.0, "acc": 0.0, "f1": 0.0, "jaccard": 0.0}
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    return {
        "loss": total_loss / max(total_tokens, 1),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "jaccard": float(jaccard_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 TemporalBiLSTM over EndoNet features.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Trained Stage 1 EndoNet checkpoint")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None, help="Videos per batch")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "mps", "cpu"])
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--recompute_features", action="store_true")
    parser.add_argument("--fit_hmm", action="store_true", help="Also fit and save PhaseHMM .npz")
    parser.add_argument("--val_split_ratio", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["dataset"]
    tcfg = cfg.get("temporal", {})
    trcfg = cfg["training"]
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    if args.batch_size is not None:
        tcfg["batch_size"] = args.batch_size
    if args.val_split_ratio is not None:
        dcfg["val_split_ratio"] = args.val_split_ratio

    seed = int(trcfg.get("seed", 42))
    seed_everything(seed)
    device = get_device(args.device)
    use_amp = bool(trcfg.get("use_amp", True) and device.type == "cuda")
    num_workers = get_num_workers(int(trcfg.get("num_workers", 4)), device)

    train_ids, val_ids = split_train_val_videos(
        train_spec=dcfg["train_videos"],
        val_spec=dcfg.get("val_videos"),
        val_split_ratio=float(dcfg.get("val_split_ratio", 0.2)),
        seed=seed,
    )
    test_ids = resolve_video_ids(dcfg.get("test_videos"))

    cache_dir = Path(args.cache_dir or tcfg.get("feature_cache_dir", "outputs/features"))
    ckpt_dir = Path(args.checkpoint_dir or trcfg.get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 EndoNet and cache features
    endonet = build_endonet_from_config(cfg, pretrained=False).to(device)
    load_checkpoint(args.checkpoint, endonet, device)
    feat_dim = endonet.feat_dim

    all_ids = sorted(set(train_ids + val_ids + test_ids))
    extract_and_cache_features(
        endonet, cfg, all_ids, cache_dir, device,
        batch_size=int(trcfg.get("batch_size", 32)),
        num_workers=num_workers,
        use_amp=use_amp,
        recompute=args.recompute_features,
    )

    use_tool_probs = bool(tcfg.get("use_tool_probs", True))
    train_seq_ds = Cholec80FeatureSequenceDataset(cache_dir, train_ids, use_tool_probs=use_tool_probs)
    if len(train_seq_ds) == 0:
        raise RuntimeError(f"No cached training feature sequences found in {cache_dir}.")
    val_seq_ds = Cholec80FeatureSequenceDataset(cache_dir, val_ids, use_tool_probs=use_tool_probs) if val_ids else None

    v_bs = max(1, int(tcfg.get("batch_size", 4)))
    train_loader = DataLoader(train_seq_ds, batch_size=v_bs, shuffle=True, collate_fn=collate_padded_sequences)
    val_loader = (
        DataLoader(val_seq_ds, batch_size=v_bs, shuffle=False, collate_fn=collate_padded_sequences)
        if val_seq_ds is not None and len(val_seq_ds) > 0
        else None
    )

    temporal_model = build_temporal_from_config(cfg, feat_dim=feat_dim).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(
        temporal_model.parameters(),
        lr=float(tcfg.get("learning_rate", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )
    epochs = int(tcfg.get("epochs", 25))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    best_score = -1.0
    best_path = ckpt_dir / "best_bilstm.pt"
    print(f"Training {tcfg.get('type', 'bilstm').upper()} on {len(train_seq_ds)} train videos"
          + (f", {len(val_seq_ds)} val videos" if val_loader else ""))

    for epoch in range(1, epochs + 1):
        temporal_model.train()
        total_loss = 0.0
        total_tokens = 0
        correct = 0

        for x, y, lengths, _vids in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = temporal_model(x, lengths=lengths)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(temporal_model.parameters(), grad_clip)
            optimizer.step()

            mask = y != -100
            n_tok = int(mask.sum().item())
            total_loss += float(loss.item()) * max(n_tok, 1)
            total_tokens += n_tok
            if n_tok > 0:
                correct += int((logits.argmax(dim=-1)[mask] == y[mask]).sum().item())

        scheduler.step()
        tr_loss = total_loss / max(total_tokens, 1)
        tr_acc = correct / max(total_tokens, 1)

        if val_loader is not None:
            va = eval_temporal(temporal_model, val_loader, criterion, device)
            score = va["f1"]
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                f"val_loss={va['loss']:.4f} acc={va['acc']:.4f} F1={va['f1']:.4f} IoU={va['jaccard']:.4f}"
            )
        else:
            score = tr_acc
            print(f"Epoch [{epoch:02d}/{epochs:02d}] train_loss={tr_loss:.4f} acc={tr_acc:.4f}")

        if score >= best_score:
            best_score = score
            save_checkpoint(
                best_path,
                temporal_model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_metric=best_score,
                metric_name="val_f1" if val_loader else "train_acc",
                config=cfg,
                extra={
                    "feat_dim": feat_dim,
                    "input_dim": temporal_model.input_dim,
                    "hidden_size": temporal_model.hidden_size,
                    "num_layers": temporal_model.num_layers,
                    "bidirectional": temporal_model.bidirectional,
                    "use_tool_probs": use_tool_probs,
                },
            )
            print(f"  -> Saved best temporal checkpoint to {best_path}")

    if args.fit_hmm:
        phases = cfg.get("phases", DEFAULT_PHASES)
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
            hmm_path = ckpt_dir / "phase_hmm.npz"
            hmm.save(hmm_path)
            print(f"Saved fitted PhaseHMM ({len(seqs)} train sequences) to {hmm_path}")


if __name__ == "__main__":
    main()
