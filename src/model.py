"""EndoNet multi-task architecture and BiLSTM temporal smoothing models.

Reference:
    Twinanda, A. P., Shehata, S., Mutter, D., Marescaux, J., De Mathelin, M., & Padoy, N. (2016).
    "EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos."
    IEEE Transactions on Medical Imaging / arXiv:1602.03012.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchvision import models


class EndoNet(nn.Module):
    """EndoNet multi-task CNN for joint tool presence detection and surgical phase recognition.

    Architecture:
        1. Pretrained backbone (``alexnet`` as in original EndoNet, or ``resnet50``).
        2. Shared visual feature vector ``f`` (4096-dim for AlexNet, 2048-dim for ResNet50).
        3. Tool Head: ``Linear(feat_dim, num_tools)`` -> ``tool_logits`` (BCEWithLogitsLoss).
        4. Phase Head: Concatenate ``[f, sigmoid(tool_logits)]`` (or raw ``tool_logits``)
           -> ``Linear(feat_dim + num_tools, num_phases)`` -> ``phase_logits`` (CrossEntropyLoss).
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        num_phases: int = 7,
        num_tools: int = 7,
        dropout: float = 0.5,
        phase_concat: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.num_phases = num_phases
        self.num_tools = num_tools
        self.phase_concat = phase_concat.lower()
        if self.phase_concat not in {"sigmoid", "logits"}:
            raise ValueError(f"phase_concat must be 'sigmoid' or 'logits', got '{phase_concat}'")

        if self.backbone_name == "alexnet":
            weights = models.AlexNet_Weights.DEFAULT if pretrained else None
            base = models.alexnet(weights=weights)
            self.features = base.features
            self.avgpool = base.avgpool
            self.shared_fc = nn.Sequential(*list(base.classifier.children())[:-1])
            self.feat_dim = 4096
        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            self.features = nn.Sequential(*list(base.children())[:-1])
            self.avgpool = nn.Identity()
            self.shared_fc = nn.Identity()
            self.feat_dim = int(base.fc.in_features)
        else:
            raise ValueError(f"Unsupported backbone: '{backbone}'. Choose 'alexnet' or 'resnet50'.")

        self.dropout = nn.Dropout(p=dropout)
        self.tool_head = nn.Linear(self.feat_dim, num_tools)
        # EndoNet core: fuse visual representation with predicted tool presence for phase classification
        self.phase_head = nn.Linear(self.feat_dim + num_tools, num_phases)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the shared visual feature vector ``f`` of shape ``(B, feat_dim)``."""
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.shared_fc(x)
        return x

    def forward_with_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(phase_logits, tool_logits, raw_features)``."""
        raw_feat = self.extract_features(x)
        feat = self.dropout(raw_feat)
        tool_logits = self.tool_head(feat)
        tool_ctx = torch.sigmoid(tool_logits) if self.phase_concat == "sigmoid" else tool_logits
        combined = torch.cat([feat, tool_ctx], dim=1)
        phase_logits = self.phase_head(combined)
        return phase_logits, tool_logits, raw_feat

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(phase_logits, tool_logits)``."""
        phase_logits, tool_logits, _ = self.forward_with_features(x)
        return phase_logits, tool_logits


class TemporalBiLSTM(nn.Module):
    """Stage 2 LSTM / BiLSTM temporal smoothing module over per-frame EndoNet features.

    Takes a sequence of frame descriptors ``(B, T, input_dim)`` (typically
    ``[visual_features, sigmoid(tool_logits)]``) and predicts smoothed phase logits
    ``(B, T, num_phases)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_phases: int = 7,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_phases = num_phases
        self.bidirectional = bidirectional

        self.input_norm = nn.LayerNorm(input_dim)
        self.rnn = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(out_dim, num_phases)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict per-frame phase logits ``(B, T, num_phases)``."""
        x = self.input_norm(x)
        if lengths is not None:
            max_len = x.size(1)
            packed = pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.rnn(packed)
            out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=max_len
            )
        else:
            out, _ = self.rnn(x)
        return self.classifier(self.dropout(out))


class EndoNetWithTemporal(nn.Module):
    """Convenience wrapper combining Stage 1 EndoNet and Stage 2 TemporalBiLSTM."""

    def __init__(
        self,
        endonet: EndoNet,
        temporal_head: TemporalBiLSTM,
        use_tool_probs: bool = True,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.endonet = endonet
        self.temporal_head = temporal_head
        self.use_tool_probs = use_tool_probs
        self.chunk_size = chunk_size

    def forward(
        self,
        frames: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run on a batch of video frame sequences ``(B, T, C, H, W)``.

        Returns ``(smoothed_phase_logits, raw_phase_logits, tool_logits)``.
        """
        b, t, c, h, w = frames.shape
        flat = frames.reshape(b * t, c, h, w)

        raw_phase_chunks, tool_chunks, feat_chunks = [], [], []
        for start in range(0, flat.size(0), self.chunk_size):
            end = start + self.chunk_size
            p_logits, t_logits, feats = self.endonet.forward_with_features(flat[start:end])
            raw_phase_chunks.append(p_logits)
            tool_chunks.append(t_logits)
            feat_chunks.append(feats)

        raw_phase_logits = torch.cat(raw_phase_chunks, dim=0).reshape(b, t, -1)
        tool_logits = torch.cat(tool_chunks, dim=0).reshape(b, t, -1)
        feats = torch.cat(feat_chunks, dim=0).reshape(b, t, -1)

        if self.use_tool_probs:
            seq_in = torch.cat([feats, torch.sigmoid(tool_logits)], dim=2)
        else:
            seq_in = feats

        smoothed_phase_logits = self.temporal_head(seq_in, lengths=lengths)
        return smoothed_phase_logits, raw_phase_logits, tool_logits


def build_endonet_from_config(cfg: dict, pretrained: Optional[bool] = None) -> EndoNet:
    """Instantiate EndoNet from a loaded YAML config dict."""
    mcfg = cfg["model"]
    use_pretrained = mcfg.get("pretrained", True) if pretrained is None else pretrained
    return EndoNet(
        backbone=mcfg.get("backbone", "resnet50"),
        pretrained=bool(use_pretrained),
        num_phases=int(mcfg.get("num_phases", 7)),
        num_tools=int(mcfg.get("num_tools", 7)),
        dropout=float(mcfg.get("dropout", 0.5)),
        phase_concat=str(mcfg.get("phase_concat", "sigmoid")),
    )


def build_temporal_from_config(cfg: dict, feat_dim: int) -> TemporalBiLSTM:
    """Instantiate TemporalBiLSTM from a loaded YAML config dict."""
    tcfg = cfg.get("temporal", {})
    mcfg = cfg["model"]
    use_tool_probs = bool(tcfg.get("use_tool_probs", True))
    input_dim = feat_dim + (int(mcfg.get("num_tools", 7)) if use_tool_probs else 0)
    bidirectional = str(tcfg.get("type", "bilstm")).lower() == "bilstm"
    return TemporalBiLSTM(
        input_dim=input_dim,
        hidden_size=int(tcfg.get("hidden_size", 256)),
        num_layers=int(tcfg.get("num_layers", 2)),
        num_phases=int(mcfg.get("num_phases", 7)),
        dropout=float(tcfg.get("dropout", 0.3)),
        bidirectional=bidirectional,
    )
