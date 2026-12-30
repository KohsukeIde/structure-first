"""Networks for finetuning: the pretrained encoder with a feature pyramid or with a decoder for voxel labels.

Adapted from NeRF-MAE (https://github.com/zubair-irshad/NeRF-MAE).
"""

import torch
from torch import nn

from nerf_mae.model.mae.swin_mae3d import SwinTransformer_MAE3D_New
from nerf_mae.model.mae.unetr_block import UnetOutBlock, UnetrBasicBlock, UnetrUpBlock

from .fpn import FPN


def load_pretrained(model, checkpoint_path, required):
    """Load a pretraining checkpoint. Every weight whose name starts with one of `required` has to be in it."""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    missing, _ = model.load_state_dict(state_dict, strict=False)
    missing = [name for name in missing if name.startswith(required)]
    if missing:
        raise RuntimeError(f"{checkpoint_path} has no weights for {missing}")


class SwinTransformer_FPN_Pretrained_Skip(nn.Module):
    """Swin-S encoder with a feature pyramid for detection.

    Args:
        checkpoint_path: pretraining checkpoint, or None for a randomly initialized encoder.
    """

    def __init__(self, checkpoint_path=None, out_channels=256):
        super().__init__()
        self.out_channels = out_channels
        model = SwinTransformer_MAE3D_New()
        if checkpoint_path is not None:
            load_pretrained(model, checkpoint_path, ("patch_partition.", "stages.", "pos_embed"))
        del model.decoder4, model.decoder3, model.decoder2, model.decoder1, model.out, model.mask_token
        self.base = model
        in_channels = [model.embed_dim * 2**i for i in range(len(model.stages))]
        self.fpn_neck = FPN(in_channels, out_channels, len(in_channels))

    def forward(self, x):
        x = self.base.patch_partition(x)
        x = x + self.base.pos_embed.type_as(x)
        features = []
        for stage in self.base.stages:
            x = stage(x)
            features.append(torch.permute(x, [0, 4, 1, 2, 3]).contiguous())
        return self.fpn_neck(features)


class SwinTransformer_VoxelSemantics_Pretrained_Skip(nn.Module):
    """Swin-S encoder and decoder for voxel labels. The first three decoder blocks are pretrained as well.

    Args:
        checkpoint_path: pretraining checkpoint, or None for a randomly initialized network.
        out_channels: number of classes, including the class 0 for empty voxels.
    """

    def __init__(self, checkpoint_path=None, out_channels=21):
        super().__init__()
        model = SwinTransformer_MAE3D_New()
        if checkpoint_path is not None:
            required = ("patch_partition.", "stages.", "pos_embed", "decoder2.", "decoder3.", "decoder4.")
            load_pretrained(model, checkpoint_path, required)
        del model.decoder1, model.out, model.mask_token

        dim = model.embed_dim
        self.encoder1 = UnetrBasicBlock(in_channels=4, out_channels=dim // 2, kernel_size=3, stride=1)
        self.decoder1 = UnetrUpBlock(dim, dim // 2, kernel_size=3, upsample_kernel_size=4, use_skip=True)
        self.sem_out = UnetOutBlock(in_channels=dim // 2, out_channels=out_channels)
        self.base = model

    def forward(self, grids):
        """Class logits (B, C, H, W, D) for a list of grids (4, W, L, H), which are padded with zeros."""
        grids, _ = self.base.pad(grids)
        x = self.base.patch_partition(grids)
        x = x + self.base.pos_embed.type_as(x)
        features = []
        for stage in self.base.stages:
            x = stage(x)
            features.append(torch.permute(x, [0, 4, 1, 2, 3]).contiguous())
        x = self.base.decoder4(features[3], features[2])
        x = self.base.decoder3(x, features[1])
        x = self.base.decoder2(x, features[0])
        x = self.decoder1(x, self.encoder1(grids))
        return self.sem_out(x)
