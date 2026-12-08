"""Vectorized GPU higher-order image degradation pipeline (BF16/FP16/CPU)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel_2d(
    sigma: float, ksize: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coords = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) * 0.5
    g = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
    g = g / g.sum()
    kernel = torch.outer(g, g)
    return kernel.to(dtype=dtype)


class HigherOrderDegrader(nn.Module):
    """Apply optical blur/ringing, vignetting + CA shift, sensor noise, and 8x8 JPEG sim."""

    def __init__(self, jpeg_quality_range: tuple[int, int] = (30, 95)) -> None:
        super().__init__()
        self.jpeg_min_q, self.jpeg_max_q = jpeg_quality_range
        dct_basis = self._build_dct_basis()
        self.register_buffer("dct_basis", dct_basis, persistent=False)

    @staticmethod
    def _build_dct_basis() -> torch.Tensor:
        n = 8
        k = torch.arange(n, dtype=torch.float32)[:, None]
        i = torch.arange(n, dtype=torch.float32)[None, :]
        basis = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
        basis[0, :] *= 1.0 / math.sqrt(n)
        basis[1:, :] *= math.sqrt(2.0 / n)
        return basis

    def _apply_blur_ringing(self, x: torch.Tensor) -> torch.Tensor:
        sigma = float(torch.empty(1).uniform_(0.35, 1.15).item())
        kernel = _gaussian_kernel_2d(sigma, 5, x.device, x.dtype)
        if torch.rand(1).item() < 0.35:
            # Subtle sinc-like ringing lobe
            kernel[2, 2] += 0.12
            kernel[0, 2] -= 0.03
            kernel[4, 2] -= 0.03
            kernel[2, 0] -= 0.03
            kernel[2, 4] -= 0.03
            kernel = kernel / kernel.sum()
        w = kernel.view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        return F.conv2d(x, w, padding=2, groups=3)

    def _apply_vignette_and_ca(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        r2 = gx * gx + gy * gy
        strength = torch.empty((b, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.03, 0.16)
        vignette = (1.0 - strength * r2.unsqueeze(0).unsqueeze(0)).clamp(0.75, 1.0)
        out = x * vignette

        shift = int(torch.randint(1, 3, (1,)).item())
        if torch.rand(1).item() < 0.5 and w > shift + 2:
            r_chan = F.pad(out[:, 0:1, :, :-shift], (shift, 0, 0, 0), mode="replicate")
            b_chan = F.pad(out[:, 2:3, :, shift:], (0, shift, 0, 0), mode="replicate")
            out = torch.cat([r_chan, out[:, 1:2], b_chan], dim=1)
        return out

    def _apply_sensor_noise(self, x: torch.Tensor) -> torch.Tensor:
        shot_std = float(torch.empty(1).uniform_(0.004, 0.018).item())
        read_std = float(torch.empty(1).uniform_(0.002, 0.012).item())
        sigma = torch.sqrt(torch.clamp(x, 0.0, 1.0) * (shot_std**2) + read_std**2)
        noise = torch.randn_like(x) * sigma
        return torch.clamp(x + noise, 0.0, 1.0)

    def _apply_jpeg_sim(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if h % 8 != 0 or w % 8 != 0:
            return x
        q = int(torch.randint(self.jpeg_min_q, self.jpeg_max_q + 1, (1,)).item())
        q_step = (100.0 - float(q)) / 350.0 + 1e-3

        # 4:2:0 chroma subsampling simulation via 2x down-up on Cb/Cr-like channels
        r, g, bl = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * bl
        cb = -0.1687 * r - 0.3313 * g + 0.5 * bl
        cr = 0.5 * r - 0.4187 * g - 0.0813 * bl

        cb_ds = F.interpolate(
            F.avg_pool2d(cb, 2), size=(h, w), mode="bilinear", align_corners=False
        )
        cr_ds = F.interpolate(
            F.avg_pool2d(cr, 2), size=(h, w), mode="bilinear", align_corners=False
        )

        # 8x8 block DCT quantization on luma
        basis = self.dct_basis.to(dtype=torch.float32)
        blocks = y.float().view(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
        coeff = torch.matmul(torch.matmul(basis, blocks), basis.t())
        quant = torch.round(coeff / q_step) * q_step
        y_rec = torch.matmul(torch.matmul(basis.t(), quant), basis)
        y_rec = y_rec.permute(0, 1, 3, 2, 4).contiguous().view(b, 1, h, w).to(x.dtype)

        r_out = y_rec + 1.402 * cr_ds
        g_out = y_rec - 0.344136 * cb_ds - 0.714136 * cr_ds
        b_out = y_rec + 1.772 * cb_ds
        return torch.clamp(torch.cat([r_out, g_out, b_out], dim=1), 0.0, 1.0)

    @torch.no_grad()
    def forward(self, clean_srgb_01: torch.Tensor) -> torch.Tensor:
        """Degrade (B, 3, H, W) tensor in [0, 1] and return degraded tensor in [0, 1]."""
        x = clean_srgb_01
        x = self._apply_blur_ringing(x)
        x = self._apply_vignette_and_ca(x)
        x = self._apply_sensor_noise(x)
        x = self._apply_jpeg_sim(x)
        return x
