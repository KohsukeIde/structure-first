"""Pretraining objectives of "Structure over Appearance".

The decoder reconstructs the opacity (structure) and the color (appearance) of a masked NeRF grid. The loss in epoch e is

    L_e = L_alpha + w_e * L_rgb,

where L_alpha is the squared error of the opacity in the masked patches and L_rgb the squared error of the color at the
occupied voxels (opacity > 0.01), masked or visible. NeRF-MAE uses w_e = 1 in all epochs (equal weighting).
"""

import math

import torch
from torch import nn

from .swin_mae3d import SwinTransformer_MAE3D_New

OCCUPIED = 0.01  # threshold on the opacity of a voxel


def color_weight(epoch, num_epochs, schedule="cosine", start=0.0, end=1.0):
    """Color weight w_e in epoch 1, ..., num_epochs.

    The structure-first schedule is "cosine" from 0 to 1. "linear" and "step" (at half of the epochs) are the other
    schedules of the paper; "constant" keeps the weight `end`.
    """
    if schedule == "constant":
        return end
    if schedule == "step":
        return start if epoch <= num_epochs // 2 else end
    progress = (epoch - 1) / (num_epochs - 1) if num_epochs > 1 else 1.0
    if schedule == "cosine":
        progress = 0.5 * (1.0 - math.cos(math.pi * progress))
    elif schedule != "linear":
        raise ValueError(f"unknown schedule: {schedule}")
    return start + (end - start) * progress


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1.0)


class StructureFirstMAE3D(SwinTransformer_MAE3D_New):
    """NeRF-MAE with a separate weight for the color loss (`color_weight`, set by the training loop for each epoch).

    Args:
        balanced_occupancy_loss: give occupied and empty voxels the same total weight in L_alpha.
        uncertainty_weighting: learn the weights of both losses (Kendall et al., 2018) instead of using `color_weight`.
        shuffle_occupancy_target: shuffle the opacity target across the voxels of each scene.
        zero_input: set the input of the encoder to zero. The targets do not change.
    """

    def __init__(
        self,
        balanced_occupancy_loss=False,
        uncertainty_weighting=False,
        shuffle_occupancy_target=False,
        zero_input=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.balanced_occupancy_loss = balanced_occupancy_loss
        self.uncertainty_weighting = uncertainty_weighting
        self.shuffle_occupancy_target = shuffle_occupancy_target
        self.zero_input = zero_input
        self.color_weight = 1.0
        if uncertainty_weighting:
            self.log_vars = nn.Parameter(torch.zeros(2))  # color, occupancy

    def forward(self, grids):
        """Compute the losses for a list of grids (4, W, L, H) with the channels R, G, B and opacity."""
        x, valid = self.pad(grids)
        pred, mask = self.reconstruct(torch.zeros_like(x) if self.zero_input else x)
        return self.losses(x, pred, valid, mask)

    def losses(self, x, pred, valid, mask):
        """Returns a dict with the total loss, both reconstruction losses and the PSNR of the color.

        Args:
            x, pred: target and prediction (B, 4, H, W, D); the opacity in `pred` is a logit.
            valid: 1 inside the original grids and 0 in the padding, same shape as x.
            mask: 1 for the masked tokens (B, h, w, d, 1).
        """
        target, pred = self.patchify(x), self.patchify(pred)
        masked = (self.patchify(valid)[..., :1] * mask.unsqueeze(-1)).to(pred.dtype)  # masked voxels without padding

        target_rgb, target_alpha = target[..., :3], target[..., 3:]
        if self.shuffle_occupancy_target:
            target_alpha = self.shuffle(target_alpha)
        occupied = (target_alpha > OCCUPIED).to(pred.dtype)

        error_rgb = (pred[..., :3] - target_rgb) ** 2
        error_alpha = (torch.sigmoid(pred[..., 3:]) - target_alpha) ** 2

        loss_rgb = masked_mean(error_rgb, occupied)
        if self.balanced_occupancy_loss:
            loss_alpha = 0.5 * masked_mean(error_alpha, masked * occupied) + 0.5 * masked_mean(
                error_alpha, masked * (1.0 - occupied)
            )
        else:
            loss_alpha = masked_mean(error_alpha, masked)

        if self.uncertainty_weighting:
            s_rgb, s_alpha = self.log_vars
            loss = 0.5 * (torch.exp(-s_rgb) * loss_rgb + s_rgb) + 0.5 * (torch.exp(-s_alpha) * loss_alpha + s_alpha)
            self.color_weight = torch.exp(s_alpha - s_rgb).item()  # relative to the occupancy loss, for the log
        else:
            loss = self.color_weight * loss_rgb + loss_alpha
        psnr = -10 * torch.log10(loss_rgb.detach() / 3)
        return {"loss": loss, "loss_rgb": loss_rgb, "loss_alpha": loss_alpha, "psnr": psnr}

    @staticmethod
    def shuffle(target_alpha):
        flat = target_alpha.reshape(target_alpha.shape[0], -1)
        flat = torch.stack([scene[torch.randperm(scene.numel(), device=scene.device)] for scene in flat])
        return flat.reshape_as(target_alpha)
