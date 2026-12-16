"""Binary region losses for thin cracks on partially reviewed tiles.

Compute one loss per tile, then average tiles. Empty reviewed foreground
uses WBCE alone. SDM is normalized by the diagonal of each tile.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F


LOSSES = ("bce_dice", "wbce_tversky", "wbce_dice_sdm", "wbce_dice_cldice")
LOSS_ALIASES = {name.removeprefix("w"): name for name in LOSSES if name.startswith("wbce_")}
EPS = 1e-6


def _as_b1hw(value, name):
    if value.ndim == 3:
        value = value.unsqueeze(1)
    if value.ndim != 4 or value.shape[1] != 1 or min(value.shape) == 0:
        raise ValueError(f"{name} must have shape [B,1,H,W] or [B,H,W]")
    return value


def signed_distance_map(target, valid):
    """Return an HxW float32 target: positive outside, negative inside.

    Distances connect centers of opposite *reviewed* classes. Unreviewed
    pixels and the image exterior are never inserted as background seeds.
    With a single reviewed class the interface is unknown and the boundary
    term is zero. The data terms remain active on all reviewed pixels.
    """
    target = np.asarray(target) > 0.5
    valid = np.asarray(valid) > 0.5
    if valid.shape != target.shape or target.ndim != 2 or min(target.shape) == 0:
        raise ValueError("Expected equally shaped nonempty two-dimensional arrays")
    fg = target & valid
    bg = ~target & valid
    result = np.zeros(target.shape, dtype=np.float32)
    if fg.any() and bg.any():
        result[bg] = distance_transform_edt(~fg)[bg]
        result[fg] = -distance_transform_edt(~bg)[fg]
        result /= math.hypot(*target.shape)
        np.clip(result, -1.0, 1.0, out=result)
    return result


def _soft_erode(x, valid):
    # The value one is neutral to minimum over probabilities in [0,1].
    filled = torch.where(valid, x, 1.0)
    horizontal = -F.max_pool2d(-filled, (1, 3), stride=1, padding=(0, 1))
    vertical = -F.max_pool2d(-filled, (3, 1), stride=1, padding=(1, 0))
    return torch.where(valid, torch.minimum(horizontal, vertical), 0.0)


def _soft_open(x, valid):
    eroded = _soft_erode(x, valid)
    dilated = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
    return torch.where(valid, dilated, 0.0)


def soft_skeleton(x, valid, iterations):
    """Differentiable iterative soft opening with masked neighbors."""
    x = torch.where(valid, x, 0.0)
    skeleton = F.relu(x - _soft_open(x, valid))
    for _ in range(iterations):
        x = _soft_erode(x, valid)
        delta = F.relu(x - _soft_open(x, valid))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def _cldice(prob, y, valid, iterations):
    pred_skel = soft_skeleton(prob, valid, iterations)
    with torch.no_grad():
        target_skel = soft_skeleton(y, valid, iterations)
    spatial = (1, 2, 3)
    precision = ((pred_skel * y).sum(spatial) + EPS) / (pred_skel.sum(spatial) + EPS)
    sensitivity = ((target_skel * prob).sum(spatial) + EPS) / (target_skel.sum(spatial) + EPS)
    return 1.0 - (2.0 * precision * sensitivity) / (precision + sensitivity).clamp_min(EPS)


class RegionLoss(nn.Module):
    """Compute one selectable loss from raw logits, target mask and valid mask."""

    def __init__(self, loss="bce_dice", pos_weight=1.0, boundary_weight=0.15,
                 cldice_weight=0.20, skeleton_iterations=12):
        super().__init__()
        loss = LOSS_ALIASES.get(loss, loss)
        if loss not in LOSSES:
            raise ValueError(f"Unknown loss {loss!r}; choices are {LOSSES}")
        if not math.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("pos_weight must be finite and positive")
        if any(not math.isfinite(v) or v < 0 for v in (boundary_weight, cldice_weight)):
            raise ValueError("Auxiliary weights must be finite and nonnegative")
        if type(skeleton_iterations) is not int or skeleton_iterations < 0:
            raise ValueError("skeleton_iterations must be a nonnegative integer")
        self.loss = loss
        self.pos_weight = float(pos_weight)
        self.boundary_weight = float(boundary_weight)
        self.cldice_weight = float(cldice_weight)
        self.skeleton_iterations = skeleton_iterations

    def forward(self, logits, mask, valid):
        logits = _as_b1hw(logits, "logits")
        y = _as_b1hw(mask, "mask")
        valid = _as_b1hw(valid, "valid") > 0.5
        if logits.shape != y.shape or valid.shape != y.shape:
            raise ValueError("Logits, mask and valid mask geometry must match")
        if not logits.is_floating_point():
            raise TypeError("Logits must be floating point")
        # Float32 reductions protect large sparse tiles in mixed precision.
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        logits = torch.where(valid, logits.to(dtype), 0.0)
        y = ((y > 0.5) & valid).to(dtype)
        spatial = (1, 2, 3)
        n = valid.sum(spatial).to(dtype).clamp_min(1)
        wbce = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none", pos_weight=logits.new_tensor(self.pos_weight))
        wbce = torch.where(valid, wbce, 0.0).sum(spatial) / n
        foreground = y.sum(spatial) > 0
        if not foreground.any():
            return wbce.mean()
        # Restrict the overlap and auxiliary losses to tiles with reviewed cracks.
        y, valid = y[foreground], valid[foreground]
        p = torch.where(valid, logits[foreground].sigmoid(), 0.0)
        tp = (p * y).sum(spatial)
        if self.loss == "wbce_tversky":
            fp = (p * (1 - y)).sum(spatial)
            fn = ((1 - p) * y).sum(spatial)
            overlap_loss = 1 - (tp + EPS) / (tp + 0.3 * fp + 0.7 * fn + EPS)
        else:
            overlap_loss = 1 - (2.0 * tp + EPS) / (p.sum(spatial) + y.sum(spatial) + EPS)
        total = 0.5 * (wbce[foreground] + overlap_loss)
        if self.loss == "wbce_dice_sdm" and self.boundary_weight:
            y_np = y.detach().cpu().numpy()[:, 0]
            valid_np = valid.detach().cpu().numpy()[:, 0]
            distances = np.stack([signed_distance_map(t, v) for t, v in zip(y_np, valid_np)])
            phi = torch.from_numpy(distances).to(device=p.device, dtype=p.dtype).unsqueeze(1)
            # Subtract the ground-truth energy. This nonnegative form has the
            # same prediction gradient as the usual mean(p * signed_distance).
            total = total + self.boundary_weight * ((p - y) * phi).sum(spatial) / n[foreground]
        elif self.loss == "wbce_dice_cldice" and self.cldice_weight:
            total = total + self.cldice_weight * _cldice(p, y, valid, self.skeleton_iterations)
        return (total.sum() + wbce[~foreground].sum()) / wbce.numel()


def compute_loss(logits, mask, valid, *, loss="bce_dice", pos_weight=1.0,
                 boundary_weight=0.15, cldice_weight=0.20, skeleton_iterations=12):
    return RegionLoss(loss, pos_weight, boundary_weight, cldice_weight,
                      skeleton_iterations)(logits, mask, valid)
