"""Per-channel INT8 Quantization-Aware Training (QAT) Residual MLP models."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QatLinear(nn.Module):
    """Linear layer with per-channel symmetric INT8 STE fake quantization."""

    def __init__(self, in_features: int, out_features: int, qat_enabled: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.qat_enabled = qat_enabled
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.weight, a=0.1, nonlinearity="leaky_relu")
        nn.init.zeros_(self.bias)

    def _fake_quantize_weight(self) -> torch.Tensor:
        scale = self.weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(self.weight / scale), -127.0, 127.0)
        w_dq = q * scale
        return self.weight + (w_dq - self.weight).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._fake_quantize_weight() if self.qat_enabled else self.weight
        return F.linear(x, w, self.bias)

    @torch.no_grad()
    def export_int8(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (weight_scales[out], biases[out], weights_i8[out, in])."""
        w = self.weight.detach().cpu().float()
        scales = w.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(w / scales.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
        biases = self.bias.detach().cpu().float()
        return (
            scales.numpy().astype(np.float32),
            biases.numpy().astype(np.float32),
            q.numpy().astype(np.int8),
        )


class ResidualQatMlp(nn.Module):
    """Residual MLP with LeakyReLU(0.1) hidden activations and INT8 QAT export."""

    def __init__(
        self,
        dims: Sequence[int],
        model_kind: int,
        dropout: float = 0.2,
        qat_enabled: bool = True,
        residual_layers: Sequence[bool] | None = None,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError("dims must contain at least input and output dimensions")
        self.dims = [int(d) for d in dims]
        self.model_kind = int(model_kind)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.act = nn.LeakyReLU(negative_slope=0.1)
        self.layers = nn.ModuleList(
            [
                QatLinear(self.dims[i], self.dims[i + 1], qat_enabled=qat_enabled)
                for i in range(len(self.dims) - 1)
            ]
        )
        if residual_layers is not None:
            if len(residual_layers) != len(self.layers):
                raise ValueError("residual_layers length must match number of layers")
            self.has_residuals = [bool(r) for r in residual_layers]
        else:
            self.has_residuals = [
                (self.dims[i] == self.dims[i + 1]) and (i < len(self.layers) - 1)
                for i in range(len(self.layers))
            ]
        self.register_buffer("input_mean", torch.zeros(self.dims[0], dtype=torch.float32))
        self.register_buffer("input_inv_std", torch.ones(self.dims[0], dtype=torch.float32))

    @torch.no_grad()
    def set_input_norm(self, mean: np.ndarray | torch.Tensor, inv_std: np.ndarray | torch.Tensor) -> None:
        """Store per-feature mean and inverse std buffers for forward normalization and export folding."""
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.input_mean.device).reshape(self.dims[0])
        s = torch.as_tensor(inv_std, dtype=torch.float32, device=self.input_inv_std.device).reshape(self.dims[0])
        self.input_mean.copy_(m)
        self.input_inv_std.copy_(s)

    def set_qat_enabled(self, enabled: bool) -> None:
        for layer in self.layers:
            if isinstance(layer, QatLinear):
                layer.qat_enabled = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = (x - self.input_mean) * self.input_inv_std
        last_idx = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            out = layer(h)
            if idx < last_idx:
                out = self.act(out)
                if self.has_residuals[idx]:
                    out = out + h
                out = self.dropout(out)
            h = out
        return h

    @torch.no_grad()
    def export_quantized_layers(
        self,
    ) -> list[tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Export layer descriptors and per-channel INT8 tensors for KMLP v1 (with folded Layer 0 norm)."""
        exported: list[tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        last_idx = len(self.layers) - 1
        mean = self.input_mean.detach().cpu().float()
        inv_std = self.input_inv_std.detach().cpu().float()
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, QatLinear)
            if idx == 0:
                w0 = layer.weight.detach().cpu().float()
                b0 = layer.bias.detach().cpu().float()
                w0_folded = w0 * inv_std.unsqueeze(0)
                b0_folded = b0 - (w0 * (mean * inv_std).unsqueeze(0)).sum(dim=1)
                scales_t = w0_folded.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                q0 = torch.clamp(torch.round(w0_folded / scales_t.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
                scales = scales_t.numpy().astype(np.float32)
                biases = b0_folded.numpy().astype(np.float32)
                weights_i8 = q0.numpy().astype(np.int8)
            else:
                scales, biases, weights_i8 = layer.export_int8()
            activation = 0 if idx == last_idx else 1
            has_residual = 1 if self.has_residuals[idx] else 0
            exported.append(
                (
                    layer.in_features,
                    layer.out_features,
                    activation,
                    has_residual,
                    scales,
                    biases,
                    weights_i8,
                )
            )
        return exported


def build_corner_mlp(dropout: float = 0.10, qat_enabled: bool = True) -> ResidualQatMlp:
    """Build Corner MLP [48, 320, 320, 320, 96, 4] (model_kind = 1) with Layer 2 residual."""
    return ResidualQatMlp(
        dims=[48, 320, 320, 320, 96, 4],
        model_kind=1,
        dropout=dropout,
        qat_enabled=qat_enabled,
        residual_layers=[False, False, True, False, False],
    )


def build_profile_mlp(dropout: float = 0.2, qat_enabled: bool = True) -> ResidualQatMlp:
    """Build Profile MLP [64, 512, 1024, 768, 512, 6] (model_kind = 2)."""
    return ResidualQatMlp(
        dims=[64, 512, 1024, 768, 512, 6],
        model_kind=2,
        dropout=dropout,
        qat_enabled=qat_enabled,
    )
