"""Independent RegNet/temporal-mixing/BiGRU spotter following Hong et al. (2022).

TSM follows Lin et al. (ICCV 2019); gated residual shift follows Sudhakaran
et al. (CVPR 2020). No timm, external code or implicit weight downloads.
"""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def autocast_context(device: torch.device, dtype: str):
    if dtype not in ('bf16', 'fp32'):
        raise ValueError('Only bf16 and fp32 are supported')
    return torch.autocast(device.type, dtype=torch.bfloat16) if dtype == 'bf16' else nullcontext()


class TemporalMix(nn.Module):
    """Mix within each video; zero-filled shifts never wrap between videos.

    Gate-Shift routes a learned tanh-gated quarter of the channels across time
    and keeps the complementary residual local. Two groups shift oppositely.
    Runtime sequence length is explicit, independent of the training length.
    """

    def __init__(self, channels: int, mode: str):
        super().__init__()
        if mode not in ('shift', 'gate', 'none'):
            raise ValueError(mode)
        self.mode = mode
        self.fold = max(1, channels // 8) if mode == 'shift' else max(2, (channels // 4 // 4) * 4)
        self.length = 0
        if mode == 'gate':
            self.norm = nn.BatchNorm3d(self.fold)
            self.gate = nn.Conv3d(self.fold, 2, 3, padding=1, groups=2)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        if self.mode == 'none':
            return flat
        t = self.length
        if t <= 0 or flat.shape[0] % t:
            raise ValueError('Temporal length was not set correctly')
        x = flat.reshape(-1, t, *flat.shape[1:])
        out = x.clone()
        if self.mode == 'shift':
            f = self.fold
            out[:, :, :2*f] = 0
            out[:, :-1, :f] = x[:, 1:, :f]
            out[:, 1:, f:2*f] = x[:, :-1, f:2*f]
        else:
            f = self.fold
            local = x[:, :, :f].permute(0, 2, 1, 3, 4)
            gate = self.gate(self.norm(local).relu()).tanh()
            routed = local * gate.repeat_interleave(f // 2, dim=1)
            shifted = torch.zeros_like(routed)
            shifted[:, :f//2, :-1] = routed[:, :f//2, 1:]
            shifted[:, f//2:, 1:] = routed[:, f//2:, :-1]
            mixed = local - routed + shifted
            # Shuffle channels inside each directional group, as in GSM.
            b, _, _, h, w = mixed.shape
            groups = [part.reshape(b, 2, f//4, t, h, w).transpose(1, 2).reshape(b, f//2, t, h, w)
                      for part in mixed.chunk(2, dim=1)]
            out[:, :, :f] = torch.cat(groups, 1).permute(0, 2, 1, 3, 4)
        return out.reshape_as(flat).contiguous(memory_format=torch.channels_last)


class Spotter(nn.Module):
    def __init__(self, backbone: str = 'regnet_y_400mf', temporal: str = 'gate',
                 hidden: int = 256, auxiliary: bool = False,
                 weights: str | Path | None = None, num_classes: int = 7):
        super().__init__()
        builders = {'regnet_y_400mf': models.regnet_y_400mf,
                    'regnet_y_800mf': models.regnet_y_800mf}
        if backbone not in builders:
            raise ValueError(backbone)
        self.config = dict(backbone=backbone, temporal=temporal, hidden=hidden,
                           auxiliary=auxiliary, num_classes=num_classes)
        self.backbone = builders[backbone](weights=None)
        if weights:
            state = torch.load(weights, map_location='cpu', weights_only=True)
            self.backbone.load_state_dict(state.get('state_dict', state), strict=True)
        width = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        # Convert 2D backbone before inserting 5D gate-convolution weights.
        self.backbone.to(memory_format=torch.channels_last)
        for stage in self.backbone.trunk_output.children():
            for block in stage.children():
                channels = block.f.a[0].in_channels
                block.f.a = nn.Sequential(TemporalMix(channels, temporal), block.f.a)
        self.gru = nn.GRU(width, hidden, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden * 2, num_classes)
        self.offset = nn.Linear(hidden * 2, 1) if auxiliary else None

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError('Expected [B,T,3,H,W]')
        b, t, c, h, w = frames.shape
        for module in self.backbone.modules():
            if isinstance(module, TemporalMix):
                module.length = t
        flat = frames.reshape(b * t, c, h, w).contiguous(memory_format=torch.channels_last)
        features = self.backbone(flat).reshape(b, t, -1)
        # cuDNN GRU support for bf16 varies: keep the recurrent head in fp32.
        with torch.autocast(frames.device.type, enabled=False):
            sequence, _ = self.gru(features.float())
            output = {'logits': self.classifier(sequence)}
            if self.offset is not None:
                output['offset'] = self.offset(sequence).squeeze(-1)
        return output
