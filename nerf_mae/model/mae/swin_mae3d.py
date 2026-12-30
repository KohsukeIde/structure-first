"""3D Swin Transformer with a convolutional decoder for masked NeRF grids.

Adapted from NeRF-MAE (https://github.com/zubair-irshad/NeRF-MAE), whose Swin Transformer is a 3D version of
https://github.com/pytorch/vision/blob/main/torchvision/models/swin_transformer.py. The reconstruction losses are in
structure_first.py.
"""

import math
import random
from functools import partial
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torchvision.ops.misc import MLP, Permute
from torchvision.ops.stochastic_depth import StochasticDepth

from .torch_utils import get_3d_sincos_pos_embed, pad_tensor
from .unetr_block import UnetOutBlock, UnetrUpBlock


def shifted_window_attention(
    input: Tensor,
    qkv_weight: Tensor,
    proj_weight: Tensor,
    relative_position_bias: Tensor,
    window_size: List[int] = [128, 128, 128],
    num_heads: int = 4,
    shift_size: List[int] = [64, 64, 64],
    attention_dropout: float = 0.0,
    dropout: float = 0.0,
    qkv_bias: Optional[Tensor] = None,
    proj_bias: Optional[Tensor] = None,
    logit_scale: Optional[torch.Tensor] = None,
):
    """
    Window based multi-head self attention (W-MSA) module with relative position bias for 3D.
    It supports both of shifted and non-shifted window.
    Args:
        input (Tensor[B, H, W, D, C]): The input tensor or 5-dimensions.
        qkv_weight (Tensor[in_dim, out_dim]): The weight tensor of query, key, value.
        proj_weight (Tensor[out_dim, out_dim]): The weight tensor of projection.
        relative_position_bias (Tensor): The learned relative position bias added to attention.
        window_size (List[int]): Window size.
        num_heads (int): Number of attention heads.
        shift_size (List[int]): Shift size for shifted window attention.
        attention_dropout (float): Dropout ratio of attention weight. Default: 0.0.
        dropout (float): Dropout ratio of output. Default: 0.0.
        qkv_bias (Tensor[out_dim], optional): The bias tensor of query, key, value. Default: None.
        proj_bias (Tensor[out_dim], optional): The bias tensor of projection. Default: None.
        logit_scale (Tensor[out_dim], optional): Logit scale of cosine attention for Swin Transformer V2. Default: None.
    Returns:
        Tensor[B, H, W, D, C]: The output tensor after shifted window attention.
    """
    B, H, W, D, C = input.shape
    # pad feature maps to multiples of window size
    pad_b = (window_size[0] - H % window_size[0]) % window_size[0]
    pad_r = (window_size[1] - W % window_size[1]) % window_size[1]
    pad_d = (window_size[2] - D % window_size[2]) % window_size[2]
    x = F.pad(input, (0, 0, 0, pad_d, 0, pad_r, 0, pad_b))
    _, pad_H, pad_W, pad_D, _ = x.shape

    shift_size = shift_size.copy()
    # If window size is larger than feature size, there is no need to shift window
    if window_size[0] >= pad_H:
        shift_size[0] = 0
    if window_size[1] >= pad_W:
        shift_size[1] = 0
    if window_size[2] >= pad_D:
        shift_size[2] = 0

    # cyclic shift
    if sum(shift_size) > 0:
        x = torch.roll(
            x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3)
        )

    # partition windows
    num_windows = (
        (pad_H // window_size[0])
        * (pad_W // window_size[1])
        * (pad_D // window_size[2])
    )
    x = x.view(
        B,
        pad_H // window_size[0],
        window_size[0],
        pad_W // window_size[1],
        window_size[1],
        pad_D // window_size[2],
        window_size[2],
        C,
    )
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(
        B * num_windows, window_size[0] * window_size[1] * window_size[2], C
    )  # B*nW, Ws*Ws*Ws, C

    # multi-head attention
    if logit_scale is not None and qkv_bias is not None:
        qkv_bias = qkv_bias.clone()
        length = qkv_bias.numel() // 3
        qkv_bias[length : 2 * length].zero_()
    qkv = F.linear(x, qkv_weight, qkv_bias)
    qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(
        2, 0, 3, 1, 4
    )
    q, k, v = qkv[0], qkv[1], qkv[2]
    if logit_scale is not None:
        # cosine attention
        attn = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
        logit_scale = torch.clamp(logit_scale, max=math.log(100.0)).exp()
        attn = attn * logit_scale
    else:
        q = q * (C // num_heads) ** -0.5
        attn = q.matmul(k.transpose(-2, -1))
    # add relative position bias
    attn = attn + relative_position_bias

    if sum(shift_size) > 0:
        # generate attention mask
        attn_mask = x.new_zeros((pad_H, pad_W, pad_D))
        h_slices = (
            (0, -window_size[0]),
            (-window_size[0], -shift_size[0]),
            (-shift_size[0], None),
        )
        w_slices = (
            (0, -window_size[1]),
            (-window_size[1], -shift_size[1]),
            (-shift_size[1], None),
        )
        d_slices = (
            (0, -window_size[2]),
            (-window_size[2], -shift_size[2]),
            (-shift_size[2], None),
        )
        count = 0
        for h in h_slices:
            for w in w_slices:
                for d in d_slices:
                    attn_mask[h[0] : h[1], w[0] : w[1], d[0] : d[1]] = count
                    count += 1
        attn_mask = attn_mask.view(
            pad_H // window_size[0],
            window_size[0],
            pad_W // window_size[1],
            window_size[1],
            pad_D // window_size[2],
            window_size[2],
        )
        attn_mask = attn_mask.permute(0, 2, 4, 1, 3, 5).reshape(
            num_windows, window_size[0] * window_size[1] * window_size[2]
        )
        attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
            attn_mask == 0, float(0.0)
        )
        attn = attn.view(
            x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1)
        )
        attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, num_heads, x.size(1), x.size(1))

    attn = F.softmax(attn, dim=-1)
    attn = F.dropout(attn, p=attention_dropout)

    x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
    x = F.linear(x, proj_weight, proj_bias)
    x = F.dropout(x, p=dropout)

    # reverse windows
    x = x.view(
        B,
        pad_H // window_size[0],
        pad_W // window_size[1],
        pad_D // window_size[2],
        window_size[0],
        window_size[1],
        window_size[2],
        C,
    )
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, pad_H, pad_W, pad_D, C)

    # reverse cyclic shift
    if sum(shift_size) > 0:
        x = torch.roll(
            x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3)
        )

    # unpad features
    x = x[:, :H, :W, :D, :].contiguous()
    return x


def _get_relative_position_bias(
    relative_position_bias_table: torch.Tensor,
    relative_position_index: torch.Tensor,
    window_size: List[int],
) -> torch.Tensor:
    N = window_size[0] * window_size[1] * window_size[2]
    relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
    relative_position_bias = relative_position_bias.view(N, N, -1)
    relative_position_bias = (
        relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
    )
    return relative_position_bias


class ShiftedWindowAttention(nn.Module):
    """
    See :func:`shifted_window_attention`.
    """

    def __init__(
        self,
        dim: int,
        window_size: List[int],
        shift_size: List[int],
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attention_dropout: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if len(window_size) != 3 or len(shift_size) != 3:
            raise ValueError("window_size and shift_size must be of length 3")
        self.window_size = window_size
        self.shift_size = shift_size
        self.num_heads = num_heads
        self.attention_dropout = attention_dropout
        self.dropout = dropout

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

        self.define_relative_position_bias_table()
        self.define_relative_position_index()

    def define_relative_position_bias_table(self):
        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * self.window_size[0] - 1)
                * (2 * self.window_size[1] - 1)
                * (2 * self.window_size[2] - 1),
                self.num_heads,
            )
        )  # 2*Wh-1 * 2*Ww-1 * 2*Wd-1, nH
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def define_relative_position_index(self):
        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords_d = torch.arange(self.window_size[2])
        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, coords_d, indexing="ij")
        )  # 3, Wh, Ww, Wd
        coords_flatten = torch.flatten(coords, 1)  # 3, Wh*Ww*Wd
        relative_coords = (
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        )  # 3, Wh*Ww*Wd, Wh*Ww*Wd
        relative_coords = relative_coords.permute(
            1, 2, 0
        ).contiguous()  # Wh*Ww*Wd, Wh*Ww*Wd, 3
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1
        relative_coords[:, :, 0] *= (2 * self.window_size[2] - 1) * (
            2 * self.window_size[1] - 1
        )
        relative_coords[:, :, 1] *= 2 * self.window_size[2] - 1
        relative_position_index = relative_coords.sum(-1).flatten()  # Wh*Ww*Wd*Wh*Ww*Wd
        self.register_buffer("relative_position_index", relative_position_index)

    def get_relative_position_bias(self) -> torch.Tensor:
        return _get_relative_position_bias(
            self.relative_position_bias_table, self.relative_position_index, self.window_size  # type: ignore[arg-type]
        )

    def forward(self, x: Tensor):
        """
        Args:
            x (Tensor): Tensor with layout of [B, H, W, D, C]
        Returns:
            Tensor with same layout as input, i.e. [B, H, W, D, C]
        """
        relative_position_bias = self.get_relative_position_bias()
        return shifted_window_attention(
            x,
            self.qkv.weight,
            self.proj.weight,
            relative_position_bias,
            self.window_size,
            self.num_heads,
            shift_size=self.shift_size,
            attention_dropout=self.attention_dropout,
            dropout=self.dropout,
            qkv_bias=self.qkv.bias,
            proj_bias=self.proj.bias,
        )


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer Block.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (List[int]): Window size.
        shift_size (List[int]): Shift size for shifted window attention.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.0.
        dropout (float): Dropout rate. Default: 0.0.
        attention_dropout (float): Attention dropout rate. Default: 0.0.
        stochastic_depth_prob: (float): Stochastic depth rate. Default: 0.0.
        norm_layer (nn.Module): Normalization layer.  Default: nn.LayerNorm.
        attn_layer (nn.Module): Attention layer. Default: ShiftedWindowAttention
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: List[int],
        shift_size: List[int],
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        stochastic_depth_prob: float = 0.0,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_layer: Callable[..., nn.Module] = ShiftedWindowAttention,
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = attn_layer(
            dim,
            window_size,
            shift_size,
            num_heads,
            attention_dropout=attention_dropout,
            dropout=dropout,
        )
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob, "row")
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            dim,
            [int(dim * mlp_ratio), dim],
            activation_layer=nn.GELU,
            inplace=None,
            dropout=dropout,
        )

        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.normal_(m.bias, std=1e-6)

    def forward(self, x: Tensor):
        x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    """Patch Merging Layer.
    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
    """

    def __init__(
        self,
        dim: int,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        expand_dim: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, dim * 2 if expand_dim else dim, bias=False)
        self.norm = norm_layer(8 * dim)

    def _patch_merging_pad(self, x: torch.Tensor) -> torch.Tensor:
        H, W, D, _ = x.shape[-4:]
        x = F.pad(x, (0, 0, 0, D % 2, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2, 0::2, :]  # ... H/2 W/2 D/2 C
        x1 = x[..., 1::2, 0::2, 0::2, :]  # ... H/2 W/2 D/2 C
        x2 = x[..., 0::2, 1::2, 0::2, :]  # ... H/2 W/2 D/2 C
        x3 = x[..., 1::2, 1::2, 0::2, :]  # ... H/2 W/2 D/2 C
        x4 = x[..., 0::2, 0::2, 1::2, :]  # ... H/2 W/2 D/2 C
        x5 = x[..., 1::2, 0::2, 1::2, :]  # ... H/2 W/2 D/2 C
        x6 = x[..., 0::2, 1::2, 1::2, :]  # ... H/2 W/2 D/2 C
        x7 = x[..., 1::2, 1::2, 1::2, :]  # ... H/2 W/2 D/2 C
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)  # ... H/2 W/2 D/2 8*C
        return x

    def forward(self, x: Tensor):
        """
        Args:
            x (Tensor): input tensor with expected layout of [..., H, W, D, C]
        Returns:
            Tensor with layout of [..., H/2, W/2, D/2, C]
        """
        x = self._patch_merging_pad(x)
        x = self.norm(x)
        x = self.reduction(x)  # ... H/2 W/2 D/2 2*C
        return x


SWIN_S = dict(embed_dim=96, depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24])


class SwinTransformer_MAE3D_New(nn.Module):
    """Swin-S encoder and decoder of NeRF-MAE for grids of `resolution`^3 voxels.

    Each token of the encoder covers a patch of 4^3 voxels. Blocks of 4^3 tokens (16^3 voxels) are replaced by a
    learned mask token, and the decoder predicts the color and the opacity of all voxels.

    Args:
        patch_size: size of a patch in voxels.
        window_size: size of the attention windows and of the masked blocks in tokens.
        stochastic_depth_prob: stochastic depth rate of the last block (increases linearly over the blocks).
        masking_prob: probability of masking a block of tokens.
        resolution: side length of the grid in voxels.
    """

    def __init__(
        self,
        patch_size: List[int] = [4, 4, 4],
        window_size: List[int] = [4, 4, 4],
        mlp_ratio: float = 4.0,
        stochastic_depth_prob: float = 0.1,
        masking_prob: float = 0.75,
        resolution: int = 160,
        in_channels: int = 4,
        out_channels: int = 4,
    ):
        super().__init__()
        embed_dim, depths, num_heads = SWIN_S["embed_dim"], SWIN_S["depths"], SWIN_S["num_heads"]
        norm_layer = partial(nn.LayerNorm, eps=1e-5)
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.window_size = window_size
        self.masking_prob = masking_prob
        self.resolution = resolution

        self.patch_partition = nn.Sequential(
            nn.Conv3d(in_channels, embed_dim, kernel_size=tuple(patch_size), stride=tuple(patch_size)),
            Permute([0, 2, 3, 4, 1]),
            norm_layer(embed_dim),
        )

        # Swin Transformer stages; each stage after the first one starts with patch merging
        self.stages = nn.ModuleList()
        block_id = 0
        for i_stage, depth in enumerate(depths):
            stage = []
            dim = embed_dim * 2**i_stage
            if i_stage > 0:
                stage.append(PatchMerging(dim // 2, norm_layer))
            for i_layer in range(depth):
                stage.append(
                    SwinTransformerBlock(
                        dim,
                        num_heads[i_stage],
                        window_size=window_size,
                        shift_size=[0 if i_layer % 2 == 0 else w // 2 for w in window_size],
                        mlp_ratio=mlp_ratio,
                        stochastic_depth_prob=stochastic_depth_prob * float(block_id) / (sum(depths) - 1),
                        norm_layer=norm_layer,
                    )
                )
                block_id += 1
            self.stages.append(nn.Sequential(*stage))

        # Decoder with skip connections to the first three stages
        self.decoder4 = UnetrUpBlock(embed_dim * 8, embed_dim * 4, kernel_size=3, upsample_kernel_size=2)
        self.decoder3 = UnetrUpBlock(embed_dim * 4, embed_dim * 2, kernel_size=3, upsample_kernel_size=2)
        self.decoder2 = UnetrUpBlock(embed_dim * 2, embed_dim, kernel_size=3, upsample_kernel_size=2)
        self.decoder1 = UnetrUpBlock(
            embed_dim, embed_dim // 2, kernel_size=3, upsample_kernel_size=4, use_skip=False
        )
        self.out = UnetOutBlock(in_channels=embed_dim // 2, out_channels=out_channels)

        n = resolution // patch_size[0]
        self.pos_embed = nn.Parameter(torch.zeros(1, n, n, n, embed_dim), requires_grad=False)
        self.mask_token = nn.Parameter(torch.zeros(embed_dim))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.pos_embed.data.copy_(torch.from_numpy(get_3d_sincos_pos_embed(embed_dim, n)).float())
        nn.init.normal_(self.mask_token, std=0.02)

    def mask_tokens(self, x):
        """Mask each block of 4^3 tokens with probability `masking_prob`; the grids of a batch share the mask.

        Returns the tokens (B, h, w, d, C) and the mask (B, h, w, d, 1), which is 1 for masked tokens.
        """
        batch_size, height, width, depth, channels = x.shape
        mask = torch.zeros((batch_size, height, width, depth, 1)).to(x.device)
        s = self.window_size[0]
        for h in range(0, height - s + 1, s):
            for w in range(0, width - s + 1, s):
                for d in range(0, depth - s + 1, s):
                    if random.random() < self.masking_prob:
                        mask[:, h : h + s, w : w + s, d : d + s, :] = 1
        token = self.mask_token.view(1, 1, 1, 1, channels).expand_as(x)
        return torch.where(mask.bool().expand_as(x), token, x), mask

    def patchify(self, x):
        """(B, 4, H, W, D) -> (B, h, w, d, 64, 4): the 64 voxels of each patch"""
        p = self.patch_size[0]
        return rearrange(x, "n c (h p) (w q) (l r) -> n h w l (p q r) c", p=p, q=p, r=p)

    def pad(self, grids):
        """Pad a list of grids (4, W, L, H) with zeros to the full resolution.

        Returns the batch and a mask of the same shape, which is 1 inside the original grids.
        """
        target_shape = [self.resolution] * 3
        padded, valid = zip(*[pad_tensor(grid, target_shape, pad_value=0) for grid in grids])
        padded = torch.cat(padded, dim=0)
        return padded, torch.cat(valid, dim=0).to(padded.device)

    def reconstruct(self, x):
        """Mask a part of x (B, 4, H, W, D) and predict all voxels. Returns the prediction and the mask of the tokens."""
        x = self.patch_partition(x)
        x = x + self.pos_embed.type_as(x)
        x, mask = self.mask_tokens(x)

        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(torch.permute(x, [0, 4, 1, 2, 3]).contiguous())

        x = self.decoder4(features[3], features[2])
        x = self.decoder3(x, features[1])
        x = self.decoder2(x, features[0])
        x = self.decoder1(x)
        return self.out(x), mask
