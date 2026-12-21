"""
models.py

Lightweight Multimodal Decoupled 1D-CNN for Federated Physiological Monitoring.
Architecture: Deep Modality-Specific Stems (65%-75% of shared params) +
              Lightweight SE-Gated Late Fusion (25%-35% of shared params) +
              Local Personalized Head (~2.2K params).
Total parameter budget: ~100K parameters.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class DepthwiseSeparableConv1d(nn.Module):
    """Depthwise 1D Conv + Pointwise 1x1 Conv + BatchNorm1d + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class ModalityStem(nn.Module):
    """
    Deep 4-layer Depthwise-Separable 1D-CNN encoder for a single sensing modality.
    4 stems together account for ~65%-75% of all shared parameters so modality-adaptive
    sensitivity masking directly controls the bulk of shared capacity.
    """

    def __init__(self, in_channels: int, out_channels: int = 32) -> None:
        super().__init__()
        self.conv1 = DepthwiseSeparableConv1d(in_channels, 32, kernel_size=7)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = DepthwiseSeparableConv1d(32, 64, kernel_size=5)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = DepthwiseSeparableConv1d(64, 144, kernel_size=5)
        self.conv4 = DepthwiseSeparableConv1d(144, out_channels, kernel_size=3)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.conv3(x)
        x = self.pool3(self.conv4(x))
        return x


class GatedMultimodalFusion(nn.Module):
    """
    Lightweight SE-gated late fusion + compact temporal projection -> 64-dim GAP.
    Accounts for ~25%-35% of shared parameters.
    """

    def __init__(self, total_channels: int = 128, out_dim: int = 64, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, total_channels // reduction)
        self.se_fc1 = nn.Linear(total_channels, mid, bias=True)
        self.se_act = nn.ReLU(inplace=True)
        self.se_fc2 = nn.Linear(mid, total_channels, bias=True)
        self.se_gate = nn.Sigmoid()

        self.proj1 = DepthwiseSeparableConv1d(total_channels, 96, kernel_size=5)
        self.proj2 = DepthwiseSeparableConv1d(96, out_dim, kernel_size=3)

    def forward(self, mod_features: List[torch.Tensor]) -> torch.Tensor:
        cat = torch.cat(mod_features, dim=1)  # (B, 128, T')
        squeezed = cat.mean(dim=-1)  # (B, 128)
        attn = self.se_gate(self.se_fc2(self.se_act(self.se_fc1(squeezed)))).unsqueeze(-1)
        gated = cat * attn
        out = self.proj2(self.proj1(gated))
        return out.mean(dim=-1)  # Global Average Pooling -> (B, 64)


class LocalPersonalizedHead(nn.Module):
    """Non-shared client-specific classifier head."""

    def __init__(self, in_dim: int = 64, hidden_dim: int = 32, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class MultimodalDecoupledCNN(nn.Module):
    """
    Full decoupled multimodal 1D-CNN with deep modality stems + lightweight late fusion.
    Supports optional `active_modality` masking during inference to measure
    per-modality Membership Inference Attack (MIA) leakage.
    """

    def __init__(
        self,
        modality_dims: Dict[str, int],
        num_classes: int = 3,
        stem_out: int = 32,
    ) -> None:
        super().__init__()
        self.modality_names: List[str] = list(modality_dims.keys())
        self.modality_dims = dict(modality_dims)
        self.num_classes = num_classes

        self.stems = nn.ModuleDict(
            {
                mod: ModalityStem(in_ch, out_channels=stem_out)
                for mod, in_ch in modality_dims.items()
            }
        )
        fused_dim = stem_out * len(self.modality_names)
        self.fusion = GatedMultimodalFusion(total_channels=fused_dim, out_dim=64, reduction=4)
        self.head = LocalPersonalizedHead(in_dim=64, hidden_dim=32, num_classes=num_classes)

    def forward_features(
        self,
        x_dict: Dict[str, torch.Tensor],
        active_modality: Optional[str] = None,
    ) -> torch.Tensor:
        stem_feats: List[torch.Tensor] = []
        for mod in self.modality_names:
            x_m = x_dict[mod]
            if active_modality is not None and mod != active_modality:
                x_m = torch.zeros_like(x_m)
            feat_m = self.stems[mod](x_m)
            if active_modality is not None and mod != active_modality:
                feat_m = torch.zeros_like(feat_m)
            stem_feats.append(feat_m)
        return self.fusion(stem_feats)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        active_modality: Optional[str] = None,
    ) -> torch.Tensor:
        rep = self.forward_features(x_dict, active_modality=active_modality)
        return self.head(rep)

    def shared_module_groups(self, use_decouple: bool = True) -> "OrderedDict[str, List[str]]":
        """
        Return an ordered mapping from logical shared module name -> parameter names
        for modality-adaptive sensitivity computation in MA-PFU.
        """
        groups: OrderedDict[str, List[str]] = OrderedDict()
        for mod in self.modality_names:
            prefix = f"stems.{mod}."
            groups[f"stem_{mod}"] = [
                n for n, _ in self.named_parameters() if n.startswith(prefix)
            ]
        groups["fusion"] = [n for n, _ in self.named_parameters() if n.startswith("fusion.")]
        if not use_decouple:
            groups["head"] = [n for n, _ in self.named_parameters() if n.startswith("head.")]
        return groups

    def shared_param_names(self, use_decouple: bool = True) -> List[str]:
        names: List[str] = []
        for plist in self.shared_module_groups(use_decouple=use_decouple).values():
            names.extend(plist)
        return names

    def shared_buffer_names(self, use_decouple: bool = True) -> List[str]:
        """Buffers (e.g. BatchNorm running stats) belonging to shared modules."""
        shared_prefixes = tuple(
            [f"stems.{m}." for m in self.modality_names]
            + ["fusion."]
            + ([] if use_decouple else ["head."])
        )
        return [n for n, _ in self.named_buffers() if n.startswith(shared_prefixes)]

    def count_parameters(self, use_decouple: bool = True) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        shared_names = set(self.shared_param_names(use_decouple=use_decouple))
        shared = sum(p.numel() for n, p in self.named_parameters() if n in shared_names)
        local = total - shared
        return {"total": total, "shared": shared, "local": local}

    def module_param_breakdown(self, use_decouple: bool = True) -> Dict[str, int]:
        groups = self.shared_module_groups(use_decouple=use_decouple)
        pmap = dict(self.named_parameters())
        return {g: sum(int(pmap[n].numel()) for n in plist) for g, plist in groups.items()}


class SpectralBranchEncoder(nn.Module):
    """4-layer Depthwise-Separable 1D-CNN encoder for a single spectral band (LF or HF)."""

    def __init__(self, in_channels: int, out_channels: int = 64) -> None:
        super().__init__()
        self.conv1 = DepthwiseSeparableConv1d(in_channels, 48, kernel_size=7)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = DepthwiseSeparableConv1d(48, 96, kernel_size=5)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = DepthwiseSeparableConv1d(96, 196, kernel_size=5)
        self.conv4 = DepthwiseSeparableConv1d(196, out_channels, kernel_size=3)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.conv3(x)
        x = self.pool3(self.conv4(x))
        return x


class SpectralGatedFusion(nn.Module):
    """Lightweight SE-gated fusion over LF (64ch) + HF (64ch) -> 64-dim GAP."""

    def __init__(self, total_channels: int = 128, out_dim: int = 64, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, total_channels // reduction)
        self.se_fc1 = nn.Linear(total_channels, mid, bias=True)
        self.se_act = nn.ReLU(inplace=True)
        self.se_fc2 = nn.Linear(mid, total_channels, bias=True)
        self.se_gate = nn.Sigmoid()
        self.proj = DepthwiseSeparableConv1d(total_channels, out_dim, kernel_size=3)

    def forward(self, x_lf: torch.Tensor, x_hf: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([x_lf, x_hf], dim=1)  # (B, 128, T')
        squeezed = cat.mean(dim=-1)
        attn = self.se_gate(self.se_fc2(self.se_act(self.se_fc1(squeezed)))).unsqueeze(-1)
        out = self.proj(cat * attn)
        return out.mean(dim=-1)  # (B, 64)


class SpectralDecoupledCNN(nn.Module):
    """
    Time-Frequency Dual-Spectrum Decoupled 1D-CNN (~98K params) for Spec-DFU:
      - Decomposes multi-modal signals via rfft/irfft into:
          * Low-Frequency shared physiological envelope (0 - cutoff_hz, default 2.0 Hz)
          * High-Frequency dynamic/subject-specific details (> cutoff_hz)
      - Encodes each spectral band via an independent 4-layer DW-Sep 1D-CNN branch.
      - Fuses LF + HF via lightweight SE-gated fusion -> 64-dim -> Local Personalized Head.
    """

    def __init__(
        self,
        modality_dims: Dict[str, int],
        num_classes: int = 3,
        fs: float = 32.0,
        cutoff_hz: float = 2.0,
    ) -> None:
        super().__init__()
        self.modality_names: List[str] = list(modality_dims.keys())
        self.modality_dims = dict(modality_dims)
        self.num_classes = num_classes
        self.fs = float(fs)
        self.cutoff_hz = float(cutoff_hz)

        total_in_ch = sum(modality_dims.values())
        self.lf_soft_weight = nn.Parameter(torch.ones(1, total_in_ch, 1))
        self.hf_soft_weight = nn.Parameter(torch.ones(1, total_in_ch, 1))

        self.lf_branch = SpectralBranchEncoder(total_in_ch, out_channels=64)
        self.hf_branch = SpectralBranchEncoder(total_in_ch, out_channels=64)
        self.fusion = SpectralGatedFusion(total_channels=128, out_dim=64, reduction=4)
        self.head = LocalPersonalizedHead(in_dim=64, hidden_dim=32, num_classes=num_classes)

    def _decompose_spectrum(self, x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x_cat.shape[-1]
        x_f = torch.fft.rfft(x_cat, dim=-1)
        freqs = torch.fft.rfftfreq(seq_len, d=1.0 / self.fs, device=x_cat.device)
        lf_mask = (freqs <= self.cutoff_hz).to(x_f.dtype).view(1, 1, -1)
        hf_mask = (freqs > self.cutoff_hz).to(x_f.dtype).view(1, 1, -1)
        x_lf = torch.fft.irfft(x_f * lf_mask, n=seq_len, dim=-1) * self.lf_soft_weight
        x_hf = torch.fft.irfft(x_f * hf_mask, n=seq_len, dim=-1) * self.hf_soft_weight
        return x_lf, x_hf

    def forward_features(
        self,
        x_dict: Dict[str, torch.Tensor],
        active_modality: Optional[str] = None,
    ) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for mod in self.modality_names:
            x_m = x_dict[mod]
            if active_modality is not None and mod != active_modality:
                x_m = torch.zeros_like(x_m)
            parts.append(x_m)
        x_cat = torch.cat(parts, dim=1)  # (B, sum(C_m), L)
        x_lf, x_hf = self._decompose_spectrum(x_cat)
        f_lf = self.lf_branch(x_lf)
        f_hf = self.hf_branch(x_hf)
        return self.fusion(f_lf, f_hf)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        active_modality: Optional[str] = None,
    ) -> torch.Tensor:
        rep = self.forward_features(x_dict, active_modality=active_modality)
        return self.head(rep)

    def shared_module_groups(self, use_decouple: bool = True) -> "OrderedDict[str, List[str]]":
        groups: OrderedDict[str, List[str]] = OrderedDict()
        groups["lf_branch"] = [
            n for n, _ in self.named_parameters()
            if n.startswith("lf_branch.") or n == "lf_soft_weight"
        ]
        groups["hf_branch"] = [
            n for n, _ in self.named_parameters()
            if n.startswith("hf_branch.") or n == "hf_soft_weight"
        ]
        groups["fusion"] = [n for n, _ in self.named_parameters() if n.startswith("fusion.")]
        if not use_decouple:
            groups["head"] = [n for n, _ in self.named_parameters() if n.startswith("head.")]
        return groups

    def shared_param_names(self, use_decouple: bool = True) -> List[str]:
        names: List[str] = []
        for plist in self.shared_module_groups(use_decouple=use_decouple).values():
            names.extend(plist)
        return names

    def shared_buffer_names(self, use_decouple: bool = True) -> List[str]:
        shared_prefixes = ("lf_branch.", "hf_branch.", "fusion.") + (() if use_decouple else ("head.",))
        return [n for n, _ in self.named_buffers() if n.startswith(shared_prefixes)]

    def count_parameters(self, use_decouple: bool = True) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        shared_names = set(self.shared_param_names(use_decouple=use_decouple))
        shared = sum(p.numel() for n, p in self.named_parameters() if n in shared_names)
        return {"total": total, "shared": shared, "local": total - shared}

    def module_param_breakdown(self, use_decouple: bool = True) -> Dict[str, int]:
        groups = self.shared_module_groups(use_decouple=use_decouple)
        pmap = dict(self.named_parameters())
        return {g: sum(int(pmap[n].numel()) for n in plist) for g, plist in groups.items()}
