"""MobileNetV4-Conv-S + stride-1 stem + BiFPN + FiLM perception network."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from kurva_core.fields.schema import CHANNEL_NAMES, FIELD_NUM_CHANNELS

from models.contracts import BackboneConfig


class _ConvBNReLU(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, ksize: int = 3, stride: int = 1, groups: int = 1
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, ksize, stride=stride, padding=ksize // 2, groups=groups, bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _BiFPNLayer(nn.Module):
    """Lightweight 4-scale top-down + bottom-up BiFPN fusion layer."""

    def __init__(self, channels: int, num_levels: int = 4) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.td_convs = nn.ModuleList(
            [_ConvBNReLU(channels, channels, 3) for _ in range(num_levels - 1)]
        )
        self.bu_convs = nn.ModuleList(
            [_ConvBNReLU(channels, channels, 3) for _ in range(num_levels - 1)]
        )
        self.w_td = nn.Parameter(torch.ones(num_levels - 1, 2))
        self.w_bu = nn.Parameter(torch.ones(num_levels - 1, 3))

    @staticmethod
    def _fuse(weights: torch.Tensor, feats: list[torch.Tensor]) -> torch.Tensor:
        w = F.relu(weights)
        w = w / (w.sum() + 1e-4)
        out = w[0] * feats[0]
        for idx in range(1, len(feats)):
            out = out + w[idx] * feats[idx]
        return out

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        # feats ordered high-res -> low-res: [P2, P3, P4, P5]
        td: list[torch.Tensor] = [feats[-1]]
        for idx in range(self.num_levels - 2, -1, -1):
            up = F.interpolate(
                td[-1], size=feats[idx].shape[-2:], mode="bilinear", align_corners=False
            )
            fused = self._fuse(self.w_td[idx], [feats[idx], up])
            td.append(self.td_convs[idx](fused))
        td.reverse()

        out: list[torch.Tensor] = [td[0]]
        for idx in range(1, self.num_levels):
            down = F.interpolate(
                out[-1], size=feats[idx].shape[-2:], mode="bilinear", align_corners=False
            )
            fused = self._fuse(self.w_bu[idx - 1], [feats[idx], td[idx], down])
            out.append(self.bu_convs[idx - 1](fused))
        return out


class _FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation conditioned on global context vector."""

    def __init__(self, feat_channels: int, context_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(context_dim, feat_channels * 2),
            nn.SiLU(inplace=True),
            nn.Linear(feat_channels * 2, feat_channels * 2),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, feat: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        if context is None:
            return feat
        gb = self.proj(context).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class KurvaPerceptionNet(nn.Module):
    """MobileNetV4-Conv-S + stride-1 stem + BiFPN + FiLM 11-channel field predictor."""

    def __init__(self, config: BackboneConfig | None = None) -> None:
        super().__init__()
        self.config = config or BackboneConfig()
        assert self.config.out_channels == FIELD_NUM_CHANNELS
        assert len(CHANNEL_NAMES) == FIELD_NUM_CHANNELS

        # Full-resolution stride-1 stem (2x Conv3x3 + BN + ReLU)
        stem_ch = self.config.stem_channels
        stem_layers: list[nn.Module] = [
            _ConvBNReLU(self.config.in_channels, stem_ch, self.config.stem_kernel_size, stride=1)
        ]
        for _ in range(self.config.stem_layers - 1):
            stem_layers.append(
                _ConvBNReLU(stem_ch, stem_ch, self.config.stem_kernel_size, stride=1)
            )
        self.stem = nn.Sequential(*stem_layers)

        self.encoder = timm.create_model(
            self.config.backbone_name,
            features_only=True,
            pretrained=self.config.pretrained,
            in_chans=self.config.in_channels,
        )
        enc_channels = list(self.encoder.feature_info.channels())[-4:]
        bp_ch = self.config.bifpn_channels
        self.lat_projs = nn.ModuleList([nn.Conv2d(c, bp_ch, 1, bias=False) for c in enc_channels])
        self.bifpn = nn.ModuleList(
            [
                _BiFPNLayer(bp_ch, num_levels=len(enc_channels))
                for _ in range(self.config.bifpn_repeats)
            ]
        )
        self.film = (
            _FiLMBlock(bp_ch, self.config.film_context_dim)
            if self.config.use_film_conditioning
            else None
        )
        self.fuse_head = nn.Sequential(
            _ConvBNReLU(bp_ch + stem_ch, bp_ch, ksize=3, stride=1),
            nn.Conv2d(bp_ch, self.config.out_channels, kernel_size=1),
        )
        # Final BiFPN layer only forwards pyramid[0]; its bottom-up branch is unused.
        if self.bifpn:
            last_bifpn = self.bifpn[-1]
            last_bifpn.w_bu.requires_grad_(False)
            last_bifpn.bu_convs.requires_grad_(False)

    def forward(
        self, x: torch.Tensor, global_context: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict (B, 11, H, W) perception field from (B, 6, H, W) dual-color input."""
        stem_feat = self.stem(x)
        enc_feats = list(self.encoder(x))[-4:]
        pyramid = [proj(f) for proj, f in zip(self.lat_projs, enc_feats)]
        for layer in self.bifpn:
            pyramid = layer(pyramid)

        top = pyramid[0]
        if self.film is not None:
            top = self.film(top, global_context)

        up = F.interpolate(top, size=x.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([up, stem_feat], dim=1)
        return self.fuse_head(fused)
