from __future__ import annotations

import torch


def dice_score(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    preds_flat = preds.reshape(preds.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)
    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean()


def iou_score(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    preds_flat = preds.reshape(preds.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)
    intersection = (preds_flat * targets_flat).sum(dim=1)
    total = preds_flat.sum(dim=1) + targets_flat.sum(dim=1)
    union = total - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.mean()


def dice_loss(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    return 1 - dice_score(preds, targets, smooth)
