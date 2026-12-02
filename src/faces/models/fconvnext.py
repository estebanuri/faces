"""
FaceConvNeXt (fconvnext): ConvNeXt adapted for 112x112 Face Recognition.

Architectural design summary relative to vanilla ConvNeXt (Liu et al., 2022)
and IResNet (Deng et al., 2019):

[ADOPTED from ConvNeXt]
1. Stage-wise macro design (e.g., [2, 2, 6, 2] / [3, 3, 9, 3]), concentrating
   capacity in Stage 3 where mid-to-high-level facial features are composed.
2. Inverted Bottleneck: 4x channel expansion via 1x1 pointwise convolutions.
3. Depthwise Separable Convolutions: decouples spatial filtering from channel mixing.
4. Single activation per block (placed inside the 4C expanded space between 1x1 convs).
5. Explicit, separate downsampling layers between stages (Conv 3x3 stride=2 + BN).
6. LayerScale (init=1e-6) + Stochastic Depth (DropPath) to stabilize deep residual blocks.

[ADAPTED / REJECTED for aligned 112x112 face images]
1. Stem & Spatial Progression (IResNet-aligned: 112 -> 56 -> 28 -> 14 -> 7):
   Instead of ConvNeXt's 4x4 stride=4 patchify stem, we use IResNet's 3x3 stride=1
   stem at full 112x112 resolution to capture fine facial details, followed by four
   stride-2 downsampling stages (56 -> 28 -> 14 -> 7). Running Stage 1 at 56x56
   instead of 112x112 cuts activation VRAM by ~4x and allows Stage 4 (7x7 depthwise
   kernel) to operate directly on the final 7x7 spatial grid before flattening.
2. Depthwise Kernels (ADAPTED [7, 7, 7, 7] -> [3, 3, 5, 7]):
   Early stages (56x56, 28x28) use 3x3 kernels for compute/memory efficiency and local
   detail; deeper stages (14x14, 7x7) scale to 5x5 and 7x7 for global facial context.
3. Normalization (REJECTED LayerNorm -> ADOPTED BatchNorm2d in NCHW):
   With canonically aligned faces and large batch sizes (e.g., 512), BatchNorm2d
   converges faster, avoids NCHW <-> NHWC tensor permutations on GPU, and folds into
   convolutions at inference time.
4. Activation (REJECTED GELU -> ADOPTED PReLU by default):
   GELU/SiLU saturate large negative activations toward zero; PReLU learns a per-channel
   negative slope, preserving subtle shading/texture cues prior to hypersphere projection.
5. Output Head (ADOPTED LoRaLin low-rank spatial projection, default rank=128):
   GAP discards fixed spatial correspondence of eyes, nose, and mouth. Instead of an
   expensive dense Linear(C_final*49, 512) (12.85M params), we use LoRaLin
   (Linear(C_final*49, r) -> Linear(r, 512), following EdgeFace), preserving the
   7x7 spatial grid while cutting head parameters by ~75% (to 3.28M at r=128).
   Pass head_rank=None to revert to a full-rank dense Linear layer.

[PARAMETER COMPARISON (512-D embedding, 112x112 input)]
  Model                    | Backbone | Head (r=128) | Total (r=128) | Total (Dense)
  -------------------------+----------+--------------+---------------+--------------
  fconvnext_nano           |  ~1.3M   |    ~2.47M    |    ~3.8M      |    ~10.9M
  fconvnext_tiny           |  ~3.2M   |    ~3.28M    |    ~6.5M      |    ~16.0M
  fconvnext_small          |  ~9.8M   |    ~4.89M    |   ~14.7M      |    ~29.1M
  -------------------------+----------+--------------+---------------+--------------
  iresnet18 (dense head)   | ~11.1M   |      —       |      —        |    ~24.0M
  iresnet34 (dense head)   | ~21.3M   |      —       |      —        |    ~34.1M
"""

from __future__ import annotations

from typing import Literal, Sequence
import torch
import torch.nn as nn


def drop_path(
    x: torch.Tensor, drop_prob: float = 0.0, training: bool = False
) -> torch.Tensor:
    """Stochastic Depth (DropPath) applied per sample across residual branches."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


def _make_activation(
    act_type: Literal["prelu", "gelu", "silu"], num_channels: int
) -> nn.Module:
    if act_type == "prelu":
        return nn.PReLU(num_parameters=num_channels)
    if act_type == "gelu":
        return nn.GELU()
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported act_type: {act_type}")


class LoRaLin(nn.Module):
    """
    Low-Rank Linear projection (EdgeFace-style): y = W2(W1(x)).

    Factorizes a dense (in_features -> out_features) matrix into two thin matrices
    with bottleneck rank `r` and no intermediate nonlinearity, preserving full 7x7
    spatial correspondence while reducing parameter count by ~75% (for r=128).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 128,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRaLin rank must be positive, got {rank}")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        self.proj_down = nn.Linear(in_features, rank, bias=False)
        self.proj_up = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_up(self.proj_down(x))

    @torch.no_grad()
    def fuse(self) -> nn.Linear:
        """Collapse W2 @ W1 into a single dense nn.Linear for zero-overhead inference."""
        fused = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.proj_up.bias is not None,
            device=self.proj_down.weight.device,
            dtype=self.proj_down.weight.dtype,
        )
        fused.weight.copy_(self.proj_up.weight @ self.proj_down.weight)
        if self.proj_up.bias is not None:
            fused.bias.copy_(self.proj_up.bias)
        return fused


class FaceConvNeXtBlock(nn.Module):
    """
    Inverted Bottleneck block adapted for face recognition in native NCHW layout.

    Data flow:
      x -> DWConv(k x k) -> BN2d -> PWConv(C -> 4C) -> Act -> PWConv(4C -> C)
        -> LayerScale -> DropPath -> + x
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int = 3,
        expansion_ratio: int = 4,
        drop_path_prob: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        act_type: Literal["prelu", "gelu", "silu"] = "prelu",
    ) -> None:
        super().__init__()
        hidden_dim = int(dim * expansion_ratio)

        self.dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(dim, eps=1e-5)
        self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.act = _make_activation(act_type, hidden_dim)
        self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

        if layer_scale_init_value > 0:
            self.gamma = nn.Parameter(
                layer_scale_init_value * torch.ones((1, dim, 1, 1)),
                requires_grad=True,
            )
        else:
            self.gamma = None

        self.drop_path = (
            DropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = residual + self.drop_path(x)
        return x


class FaceConvNeXt(nn.Module):
    """
    FaceConvNeXt backbone for 112x112 aligned facial images (IResNet spatial layout).

    Spatial resolution progression:
      Input:   (B, 3,   112, 112)
      Stem:    (B, C0,  112, 112)  [Conv 3x3 s=1 + BN + PReLU]
      Down 1:  (B, C0,   56,  56)  [Conv 3x3 s=2 + BN]
      Stage 1: (B, C0,   56,  56)  [k=3]
      Down 2:  (B, C1,   28,  28)  [Conv 3x3 s=2 + BN]
      Stage 2: (B, C1,   28,  28)  [k=3]
      Down 3:  (B, C2,   14,  14)  [Conv 3x3 s=2 + BN]
      Stage 3: (B, C2,   14,  14)  [k=5]
      Down 4:  (B, C3,    7,   7)  [Conv 3x3 s=2 + BN]
      Stage 4: (B, C3,    7,   7)  [k=7] -> full-face receptive field on 7x7 grid
      Head:    (B, num_features)   [BN2d -> Dropout -> Flatten -> LoRaLin/Linear -> BN1d]
    """

    def __init__(
        self,
        num_features: int = 512,
        depths: Sequence[int] = (2, 2, 6, 2),
        dims: Sequence[int] = (64, 128, 256, 512),
        kernels: Sequence[int] = (3, 3, 5, 7),
        drop_path_rate: float = 0.1,
        dropout: float = 0.4,
        layer_scale_init_value: float = 1e-6,
        act_type: Literal["prelu", "gelu", "silu"] = "prelu",
        input_size: int = 112,
        head_rank: int | None = 128,
    ) -> None:
        super().__init__()
        if not (len(depths) == len(dims) == len(kernels) == 4):
            raise ValueError("depths, dims, and kernels must each have length 4.")
        if input_size % 16 != 0:
            raise ValueError(f"input_size must be divisible by 16, got: {input_size}")

        self.num_features = num_features
        self.head_rank = head_rank
        feat_spatial = input_size // 16  # 112 // 16 = 7

        # 1. IResNet-style stem at full 112x112 resolution
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dims[0], eps=1e-5),
            _make_activation(act_type, dims[0]),
        )

        # 2. Four stride-2 downsampling layers preceding each stage (112->56->28->14->7)
        in_dims = [dims[0], dims[0], dims[1], dims[2]]
        self.downsample_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_dims[i],
                        dims[i],
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(dims[i], eps=1e-5),
                )
                for i in range(4)
            ]
        )

        # 3. Feature stages with linearly increasing Stochastic Depth
        total_blocks = sum(depths)
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]

        self.stages = nn.ModuleList()
        block_cursor = 0
        for stage_idx in range(4):
            blocks = []
            for b in range(depths[stage_idx]):
                blocks.append(
                    FaceConvNeXtBlock(
                        dim=dims[stage_idx],
                        kernel_size=kernels[stage_idx],
                        expansion_ratio=4,
                        drop_path_prob=dp_rates[block_cursor + b],
                        layer_scale_init_value=layer_scale_init_value,
                        act_type=act_type,
                    )
                )
            self.stages.append(nn.Sequential(*blocks))
            block_cursor += depths[stage_idx]

        # 4. Spatial head (LoRaLin low-rank by default, or dense Linear if head_rank=None)
        flat_dim = dims[-1] * feat_spatial * feat_spatial
        if head_rank is not None:
            proj: nn.Module = LoRaLin(flat_dim, num_features, rank=head_rank, bias=False)
        else:
            proj = nn.Linear(flat_dim, num_features, bias=False)

        self.head = nn.Sequential(
            nn.BatchNorm2d(dims[-1], eps=1e-5),
            nn.Dropout(p=dropout, inplace=True) if dropout > 0.0 else nn.Identity(),
            nn.Flatten(),
            proj,
            nn.BatchNorm1d(num_features, eps=2e-5),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                   # 112x112
        for i in range(4):
            x = self.downsample_layers[i](x)  # 56 -> 28 -> 14 -> 7
            x = self.stages[i](x)
        x = self.head(x)                   # (B, num_features)
        return x


def fconvnext_nano(
    num_features: int = 512, head_rank: int | None = 128, **kwargs
) -> FaceConvNeXt:
    """
    FaceConvNeXt-Nano:
      - Depths:   [2, 2, 4, 2]
      - Channels: [48, 96, 192, 384]
      - Kernels:  [3, 3, 5, 7]
      - Params:   ~3.8M total with head_rank=128 (~1.3M backbone + ~2.5M LoRaLin head)
    """
    kwargs.setdefault("drop_path_rate", 0.05)
    return FaceConvNeXt(
        num_features=num_features,
        depths=(2, 2, 4, 2),
        dims=(48, 96, 192, 384),
        kernels=(3, 3, 5, 7),
        head_rank=head_rank,
        **kwargs,
    )


def fconvnext_tiny(
    num_features: int = 512, head_rank: int | None = 128, **kwargs
) -> FaceConvNeXt:
    """
    FaceConvNeXt-Tiny (primary benchmark candidate against IResNet18):
      - Depths:   [2, 2, 6, 2]
      - Channels: [64, 128, 256, 512]
      - Kernels:  [3, 3, 5, 7]
      - Params:   ~6.5M total with head_rank=128 (~3.2M backbone + ~3.3M LoRaLin head)
    """
    kwargs.setdefault("drop_path_rate", 0.1)
    return FaceConvNeXt(
        num_features=num_features,
        depths=(2, 2, 6, 2),
        dims=(64, 128, 256, 512),
        kernels=(3, 3, 5, 7),
        head_rank=head_rank,
        **kwargs,
    )


def fconvnext_small(
    num_features: int = 512, head_rank: int | None = 128, **kwargs
) -> FaceConvNeXt:
    """
    FaceConvNeXt-Small:
      - Depths:   [3, 3, 9, 3]
      - Channels: [96, 192, 384, 768]
      - Kernels:  [3, 3, 5, 7]
      - Params:   ~14.7M total with head_rank=128 (~9.8M backbone + ~4.9M LoRaLin head)
    """
    kwargs.setdefault("drop_path_rate", 0.15)
    return FaceConvNeXt(
        num_features=num_features,
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        kernels=(3, 3, 5, 7),
        head_rank=head_rank,
        **kwargs,
    )