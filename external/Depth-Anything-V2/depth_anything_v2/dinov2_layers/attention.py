# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F


logger = logging.getLogger("dinov2")


try:
    from xformers.ops import memory_efficient_attention, unbind, fmha

    XFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("xFormers not available")
    XFORMERS_AVAILABLE = False


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        kv_pool_stride: int = 1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.kv_pool_stride = kv_pool_stride

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def _pool_kv(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if self.kv_pool_stride <= 1:
            return k, v

        B, H, N, D = k.shape
        patch_tokens = N - 1
        grid_size = int(math.sqrt(patch_tokens))
        if grid_size * grid_size != patch_tokens:
            raise ValueError(
                f"KV pooling expects square patch tokens after cls token, got {patch_tokens}"
            )

        def pool_tokens(x: Tensor) -> Tensor:
            cls_token = x[:, :, :1, :]
            patch_tokens_2d = (
                x[:, :, 1:, :]
                .permute(0, 1, 3, 2)
                .reshape(B * H, D, grid_size, grid_size)
            )
            pooled = F.avg_pool2d(
                patch_tokens_2d,
                kernel_size=self.kv_pool_stride,
                stride=self.kv_pool_stride,
            )
            pooled = pooled.reshape(B, H, D, -1).permute(0, 1, 3, 2)
            return torch.cat((cls_token, pooled), dim=2)

        return pool_tokens(k), pool_tokens(v)

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        head_dim = C // self.num_heads
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3)
        q = q * self.scale
        k, v = self._pool_kv(k, v)
        attn = q @ k.transpose(-2, -1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MemEffAttention(Attention):
    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        if not XFORMERS_AVAILABLE:
            assert attn_bias is None, "xFormers is required for nested tensors usage"
            return super().forward(x)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = unbind(qkv, 2)

        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x
