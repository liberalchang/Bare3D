"""iw3 MLBW 神经立体合成模型的最小独立推理实现。

移植自 nagadomi/nunif 的 iw3（MIT License）：
  Copyright (C) 2019-2023 nagadomi <https://github.com/nagadomi/>
  https://github.com/nagadomi/nunif/blob/master/LICENSE

state_dict 键名与官方 iw3_mlbw_l2_d{1,2,3}_*.pth 权重完全一致，
仅保留推理所需的 MLBW / WABlock / WindowMHA2d 结构。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OFFSET = 32


def _replication_pad2d_naive(x: torch.Tensor, padding) -> torch.Tensor:
    left, right, top, bottom = padding
    if left > 0:
        x = torch.cat((x[:, :, :, :1],) * left + (x,), dim=3)
    elif left < 0:
        x = x[:, :, :, -left:]
    if right > 0:
        x = torch.cat((x,) + (x[:, :, :, -1:],) * right, dim=3)
    elif right < 0:
        x = x[:, :, :, :right]
    if top > 0:
        x = torch.cat((x[:, :, :1, :],) * top + (x,), dim=2)
    elif top < 0:
        x = x[:, :, -top:, :]
    if bottom > 0:
        x = torch.cat((x,) + (x[:, :, -1:, :],) * bottom, dim=2)
    elif bottom < 0:
        x = x[:, :, :bottom, :]
    return x.contiguous()


class ReplicationPad2dNaive(nn.Module):
    def __init__(self, padding, detach: bool = False) -> None:
        super().__init__()
        self.padding = padding
        self.detach = detach

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _replication_pad2d_naive(x, self.padding)


def pixel_unshuffle(x: torch.Tensor, window_size) -> torch.Tensor:
    B, C, H, W = x.shape
    SH, SW = window_size
    oh, ow = H // SH, W // SW
    x = x.reshape(B, C, oh, SH, ow, SW)
    x = x.permute(0, 1, 3, 5, 2, 4)
    return x.reshape(B, C * SH * SW, oh, ow)


def pixel_shuffle(x: torch.Tensor, window_size) -> torch.Tensor:
    B, C, H, W = x.shape
    SH, SW = window_size
    SS = SH * SW
    oc = C // SS
    x = x.reshape(B, oc, SH, SW, H, W)
    x = x.permute(0, 1, 4, 2, 5, 3)
    return x.reshape(B, oc, H * SH, W * SW)


def bchw_to_bnc(x: torch.Tensor, window_size) -> torch.Tensor:
    B, C, H, W = x.shape
    SH, SW = window_size
    oh, ow = H // SH, W // SW
    x = x.reshape(B, C, oh, SH, ow, SW)
    x = x.permute(0, 2, 4, 3, 5, 1)
    return x.reshape(B * oh * ow, SH * SW, C)


def bnc_to_bchw(x: torch.Tensor, out_shape, window_size) -> torch.Tensor:
    _, _, C = x.shape
    OB, _, OH, OW = out_shape
    SH, SW = window_size
    H, W = OH // SH, OW // SW
    x = x.reshape(OB, H, W, SH, SW, C)
    x = x.permute(0, 5, 1, 3, 2, 4)
    return x.reshape(OB, C, OH, OW)


def _gen_window_score_bias_input(window_size1, window_size2, reduction):
    N1 = window_size1[0] * window_size1[1]
    N2 = window_size2[0] * window_size2[1]
    positions1 = torch.stack(
        torch.meshgrid(torch.arange(0, window_size1[0]), torch.arange(0, window_size1[1]), indexing="ij"),
        dim=2,
    ).reshape(N1, 2)
    positions2 = torch.stack(
        torch.meshgrid(torch.arange(0, window_size2[0]), torch.arange(0, window_size2[1]), indexing="ij"),
        dim=2,
    ).reshape(N2, 2)
    positions2 = positions2 * reduction
    delta = (positions1[:, None, :] - positions2[None, :, :]).reshape(N1 * N2, 2)
    delta_list = [tuple(p) for p in delta.tolist()]
    unique_delta = sorted(set(delta_list))
    index_map = {d: i for i, d in enumerate(unique_delta)}
    index = torch.tensor([index_map[d] for d in delta_list], dtype=torch.int64)
    unique_tensor = torch.tensor(unique_delta, dtype=torch.float32)
    unique_tensor = unique_tensor / unique_tensor.abs().max()
    return index, unique_tensor


class WindowScoreBias(nn.Module):
    def __init__(self, window_size, hidden_dim=None, reduction=1, num_heads=None) -> None:
        super().__init__()
        window_size1 = [window_size, window_size] if isinstance(window_size, int) else list(window_size)
        window_size2 = [window_size1[0] // reduction, window_size1[1] // reduction]
        self.window_size1 = window_size1
        self.window_size2 = window_size2
        self.num_heads = num_heads

        index, unique_delta = _gen_window_score_bias_input(window_size1, window_size2, reduction)
        self.register_buffer("index", index)
        self.register_buffer("delta", unique_delta)
        if hidden_dim is None:
            hidden_dim = int((window_size1[0] * window_size1[1]) ** 0.5) * 2
        output_dim = 1 if num_heads is None else num_heads
        self.to_bias = nn.Sequential(
            nn.Linear(2, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim, bias=True),
        )

    def forward(self) -> torch.Tensor:
        N1 = self.window_size1[0] * self.window_size1[1]
        N2 = self.window_size2[0] * self.window_size2[1]
        bias = self.to_bias(self.delta)[self.index]
        if self.num_heads is None:
            return bias.reshape(N1, N2)
        return bias.permute(1, 0).contiguous().reshape(self.num_heads, N1, N2)


class MHA(nn.Module):
    def __init__(self, embed_dim, num_heads, qkv_dim=None, qkv_bias=True, num_kv_heads=None, gate=False) -> None:
        super().__init__()
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if qkv_dim is None:
            qkv_dim = embed_dim // num_heads
        self.qkv_dim = qkv_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.qkv_proj = nn.Linear(embed_dim, qkv_dim * num_heads + qkv_dim * num_kv_heads * 2, bias=qkv_bias)
        self.gate = nn.Linear(embed_dim, qkv_dim * num_heads, bias=qkv_bias) if gate else None
        self.head_proj = nn.Linear(qkv_dim * num_heads, embed_dim)

    def forward(self, x: torch.Tensor, attn_mask=None, dropout_p: float = 0.0, is_causal: bool = False) -> torch.Tensor:
        B, QN, _ = x.shape
        q, k, v = self.qkv_proj(x).split(
            (self.qkv_dim * self.num_heads, self.qkv_dim * self.num_kv_heads, self.qkv_dim * self.num_kv_heads),
            dim=-1,
        )
        KN = k.shape[1]
        q_dim = q.shape[-1] // self.num_heads
        kv_dim = k.shape[-1] // self.num_kv_heads
        q = q.view(B, QN, self.num_heads, q_dim).permute(0, 2, 1, 3)
        k = k.view(B, KN, self.num_kv_heads, kv_dim).permute(0, 2, 1, 3)
        v = v.view(B, KN, self.num_kv_heads, kv_dim).permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)
        out = out.permute(0, 2, 1, 3).reshape(B, QN, q_dim * self.num_heads)
        if self.gate is not None:
            out = out * torch.sigmoid(self.gate(x))
        return self.head_proj(out)


class WindowMHA2d(nn.Module):
    def __init__(self, in_channels, num_heads, window_size=(4, 4), qkv_dim=None, shift=False) -> None:
        super().__init__()
        self.window_size = window_size if isinstance(window_size, (tuple, list)) else (window_size, window_size)
        self.shift = shift if isinstance(shift, (tuple, list)) else (shift, shift)
        self.pad_h = self.pad_w = 0
        if self.shift[0]:
            assert self.window_size[0] % 2 == 0
            self.pad_h = self.window_size[0] // 2
        if self.shift[1]:
            assert self.window_size[1] % 2 == 0
            self.pad_w = self.window_size[1] // 2
        self.shift_mask_bias = None
        self.num_heads = num_heads
        self.mha = MHA(in_channels, num_heads=num_heads, qkv_dim=qkv_dim, qkv_bias=True)

    def forward(self, x: torch.Tensor, attn_mask=None, layer_norm=None) -> torch.Tensor:
        if self.shift[0] or self.shift[1]:
            x = F.pad(x, (self.pad_w, self.pad_w, self.pad_h, self.pad_h), mode="constant", value=0)
        out_shape = x.shape
        x = bchw_to_bnc(x, self.window_size)
        if layer_norm is not None:
            x = layer_norm(x)
        x = self.mha(x, attn_mask=attn_mask)
        x = bnc_to_bchw(x, out_shape, self.window_size)
        if self.shift[0] or self.shift[1]:
            x = F.pad(x, (-self.pad_w, -self.pad_w, -self.pad_h, -self.pad_h))
        return x


class WABlock(nn.Module):
    def __init__(self, in_channels, window_size, shift, num_heads) -> None:
        super().__init__()
        self.mha = WindowMHA2d(in_channels, num_heads=num_heads, window_size=window_size, shift=shift)
        self.conv_mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0),
            nn.GELU(),
            ReplicationPad2dNaive((1, 1, 1, 1), detach=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=0),
        )
        self.bias = WindowScoreBias(window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mha(x, attn_mask=self.bias())
        x = x + self.conv_mlp(x)
        return x


class MLBW(nn.Module):
    name = "sbs.mlbw"

    def __init__(
        self,
        num_layers: int = 2,
        base_dim: int = 32,
        small: bool = False,
        cycle: bool = False,
        hole_mask: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.downscaling_factor = (1, 8)
        self.mod = 4
        pack = self.downscaling_factor[0] * self.downscaling_factor[1]
        self.num_layers = num_layers
        C = base_dim * num_layers
        self.lv1_in = nn.Sequential(
            ReplicationPad2dNaive((4, 4, 0, 0), detach=True),
            nn.Conv2d(3, C // pack, kernel_size=(1, 9), stride=1, padding=0),
            nn.LeakyReLU(0.2, inplace=False),
        )
        if small:
            self.lv2 = nn.Sequential(
                WABlock(C, (4, 4), shift=(False, True), num_heads=self.num_layers),
                WABlock(C, (4, 4), shift=(False, False), num_heads=self.num_layers),
            )
        else:
            self.lv2 = nn.Sequential(
                WABlock(C, (4, 4), shift=(True, True), num_heads=self.num_layers),
                WABlock(C, (4, 4), shift=(False, False), num_heads=self.num_layers),
                WABlock(C, (4, 4), shift=(True, True), num_heads=self.num_layers),
                WABlock(C, (4, 4), shift=(False, False), num_heads=self.num_layers),
            )
        self.cycle = cycle
        self.hole_mask = hole_mask
        additional_output = 1 if self.hole_mask else 0
        self.lv1_out = nn.Sequential(
            ReplicationPad2dNaive((4, 4, 0, 0), detach=True),
            nn.Conv2d(C // pack, self.num_layers * 2 + additional_output, kernel_size=(1, 9), stride=1, padding=0),
        )
        self.delta_output = False
        self.symmetric = False

    def _calc_pad(self, x: torch.Tensor):
        input_height, input_width = x.shape[2:]
        pad_w = (self.mod * self.downscaling_factor[1]) - input_width % (self.mod * self.downscaling_factor[1])
        pad_h = (self.mod * self.downscaling_factor[0]) - input_height % (self.mod * self.downscaling_factor[0])
        pad_w1 = pad_w // 2
        pad_w2 = pad_w - pad_w1
        pad_h1 = pad_h // 2
        pad_h2 = pad_h - pad_h1
        return pad_w1, pad_w2, pad_h1, pad_h2

    def _forward(self, x: torch.Tensor):
        input_height, input_width = x.shape[2:]
        pad_w1, pad_w2, pad_h1, pad_h2 = self._calc_pad(x)
        x = F.pad(x, (pad_w1, pad_w2, pad_h1, pad_h2), mode="replicate")
        x = x1 = self.lv1_in(x)
        x = pixel_unshuffle(x, self.downscaling_factor)
        x = self.lv2(x)
        x = pixel_shuffle(x, self.downscaling_factor)
        x = self.lv1_out(x + x1)
        x = F.pad(x, (-pad_w1, -pad_w2, -pad_h1, -pad_h2), mode="constant")
        if self.hole_mask:
            delta, layer_weight = x[:, : self.num_layers * 2].chunk(2, dim=1)
            hole_mask_logits = x[:, self.num_layers * 2 :]
        else:
            delta, layer_weight = x.chunk(2, dim=1)
            hole_mask_logits = None
        layer_weight = F.softmax(layer_weight.to(torch.float32), dim=1)
        return delta, layer_weight, hole_mask_logits

    def forward(self, x: torch.Tensor):
        if not self.delta_output:
            raise RuntimeError("MLBW 仅支持 delta_output=True 推理模式")
        delta, layer_weight, hole_mask_logits = self._forward(x)
        delta = delta.to(torch.float32)
        if self.hole_mask:
            return delta, layer_weight, hole_mask_logits.to(torch.float32)
        return delta, layer_weight


class MLBWNeuralAdapter(nn.Module):
    """将 iw3 MLBW 包装为 Bare3D 神经立体接口：(rgb, depth, divergence, convergence) -> (left, right)。"""

    def __init__(self, model: MLBW) -> None:
        super().__init__()
        self.model = model
        self._grid_cache: dict = {}

    def _make_grid(self, batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
        key = (height, width, str(device), str(dtype))
        grid = self._grid_cache.get(key)
        if grid is None:
            mesh_y, mesh_x = torch.meshgrid(
                torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype),
                torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype),
                indexing="ij",
            )
            grid = torch.stack((mesh_x, mesh_y), dim=0).unsqueeze(0)
            if len(self._grid_cache) >= 8:
                self._grid_cache.clear()
            self._grid_cache[key] = grid
        return grid.expand(batch, 2, height, width)

    def _synthesize_one(
        self, rgb: torch.Tensor, depth: torch.Tensor, divergence: float, convergence: float, flip: bool
    ) -> torch.Tensor:
        if flip:
            rgb = torch.flip(rgb, (3,))
            depth = torch.flip(depth, (3,))
        B, _, H, W = depth.shape
        base_size = max(H, W)
        divergence_pix = divergence * 0.5 * 0.01 * base_size
        div_feature = torch.full_like(depth, divergence_pix / 32.0)
        conv_feature = torch.full_like(depth, (-divergence_pix * convergence) / 32.0)
        x = torch.cat((depth, div_feature, conv_feature), dim=1)

        delta_x, layer_weight, *_ = self.model(x)
        if layer_weight.shape[-2:] != (H, W):
            layer_weight = F.interpolate(
                layer_weight, size=(H, W), mode="bilinear", align_corners=True, antialias=True
            )
        delta = torch.stack((delta_x, torch.zeros_like(delta_x)), dim=2).reshape(B, delta_x.shape[1] * 2, H, W)
        delta_scale = 1.0 / max(W // 2 - 1, 1)

        grid = self._make_grid(B, H, W, rgb.device, torch.float32)
        rgb_f = rgb.to(torch.float32)
        z = torch.zeros_like(rgb_f)
        for i in range(self.model.num_layers):
            d = delta[:, i * 2 : i * 2 + 2].to(torch.float32)
            w = layer_weight[:, i : i + 1].to(torch.float32)
            sample_grid = (grid + d * delta_scale).permute(0, 2, 3, 1)
            z = z + F.grid_sample(rgb_f, sample_grid, mode="bilinear", padding_mode="border", align_corners=True) * w
        z = z.clamp(0.0, 1.0)
        if flip:
            z = torch.flip(z, (3,))
        return z

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, divergence, convergence):
        if depth.ndim == 3:
            depth = depth.unsqueeze(0)
        if torch.is_tensor(divergence):
            divergence = float(divergence.reshape(-1)[0].item())
        if torch.is_tensor(convergence):
            convergence = float(convergence.reshape(-1)[0].item())
        div = float(divergence)
        conv = float(convergence)
        left = self._synthesize_one(rgb, depth, div, conv, flip=False)
        right = self._synthesize_one(rgb, depth, div, conv, flip=True)
        return left, right
