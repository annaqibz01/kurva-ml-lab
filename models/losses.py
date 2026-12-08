"""Four-term parsimony-aware multi-task loss computed in float32."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from kurva_core.fields.schema import UDF_TRUNCATION_PX


class KurvaMultiTaskLoss(nn.Module):
    """L_UDF + L_FF + L_Junc + L_Parsimony computed in fp32 for BF16 stability."""

    def __init__(
        self,
        w_udf: float = 1.0,
        w_ff: float = 1.0,
        w_junc: float = 1.2,
        w_parsimony: float = 0.25,
    ) -> None:
        super().__init__()
        self.w_udf = w_udf
        self.w_ff = w_ff
        self.w_junc = w_junc
        self.w_parsimony = w_parsimony

    @staticmethod
    def _spatial_grad(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dx = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy = t[:, :, 1:, :] - t[:, :, :-1, :]
        return dx, dy

    @staticmethod
    def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum(dim=(2, 3))
        denom = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1e-5
        return (1.0 - (2.0 * inter + 1e-5) / denom).mean()

    def forward(
        self, pred: torch.Tensor, gt: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and scalar breakdown from (B, 11, H, W) tensors."""
        p = pred.float()
        g = gt.float()

        # 1. L_UDF: Masked L1 inside 4.5 px truncation band
        gt_udf = g[:, 0:1]
        pred_udf = F.relu(p[:, 0:1]).clamp(max=UDF_TRUNCATION_PX + 1.0)
        band_mask = (gt_udf < UDF_TRUNCATION_PX).float()
        l_udf = (torch.abs(pred_udf - gt_udf) * band_mask).sum() / (band_mask.sum() + 1e-5)

        # 2. L_FF: Frame-field alignment + align90 + Dirichlet smoothness + UDF coupling
        pred_poly = p[:, 1:5]
        gt_poly = g[:, 1:5]
        l_ff_align = (torch.abs(pred_poly - gt_poly) * band_mask).sum() / (band_mask.sum() + 1e-5)
        # Orthogonality regularizer (c2 = -(u^2 + v^2) should be ~0 for orthogonal frame)
        l_align90 = (pred_poly[:, 2:4].pow(2) * band_mask).mean()
        dx_p, dy_p = self._spatial_grad(pred_poly)
        l_dirichlet = dx_p.pow(2).mean() + dy_p.pow(2).mean()

        # Couple frame-field smoothness with UDF gradient magnitude
        dx_u, dy_u = self._spatial_grad(pred_udf)
        l_couple = (dx_u.abs().mean() + dy_u.abs().mean()) * 0.1
        l_ff = l_ff_align + 0.25 * l_align90 + 0.1 * l_dirichlet + l_couple

        # 3. L_Junc: Weighted BCE + Dice on prob_c0, prob_junc_deg3, prob_endpoint, usm
        pred_topo = p[:, 5:9]
        gt_topo = g[:, 5:9].clamp(0.0, 1.0)
        usm_weight = 1.0 + 2.0 * (g[:, 8:9] > 0.5).float()  # 3x on 1 px USM zones
        bce = F.binary_cross_entropy_with_logits(pred_topo, gt_topo, reduction="none")
        l_bce = (bce * usm_weight).mean()
        l_dice = self._dice_loss(pred_topo, gt_topo)
        l_junc = l_bce + 0.5 * l_dice

        # 4. L_Parsimony: TV on alpha_edge in flat interiors + excess corner count penalty
        alpha_pred = torch.sigmoid(p[:, 9:10])
        flat_mask = (gt_udf > 2.0).float()
        dx_a, dy_a = self._spatial_grad(alpha_pred)
        l_tv = (dx_a.abs() * flat_mask[:, :, :, 1:]).mean() + (
            dy_a.abs() * flat_mask[:, :, 1:, :]
        ).mean()
        pred_junc_mass = torch.sigmoid(p[:, 6:7]).sum(dim=(1, 2, 3))
        gt_junc_mass = g[:, 6:7].sum(dim=(1, 2, 3))
        l_excess = F.relu(pred_junc_mass - gt_junc_mass).mean() * 1e-3
        l_parsimony = l_tv + l_excess

        total = (
            self.w_udf * l_udf
            + self.w_ff * l_ff
            + self.w_junc * l_junc
            + self.w_parsimony * l_parsimony
        )
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_udf": float(l_udf.detach().item()),
            "loss_ff": float(l_ff.detach().item()),
            "loss_junc": float(l_junc.detach().item()),
            "loss_parsimony": float(l_parsimony.detach().item()),
        }
        return total, metrics
