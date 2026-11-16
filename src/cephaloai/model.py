from __future__ import annotations

from typing import Any

import timm
import torch.nn.functional as F
from torch import Tensor, nn

# ImageNet statistics for a grayscale image replicated to three channels.
_MEAN, _STD = 0.449, 0.226


def _conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class HeatmapNet(nn.Module):
    """Input (B, 1, H, W) in [0, 1] -> heatmaps (B, num_landmarks, H/stride, W/stride)."""

    def __init__(
        self,
        backbone: str = "hrnet_w32",
        num_landmarks: int = 29,
        pretrained: bool = True,
        decoder_channels: int = 128,
    ) -> None:
        super().__init__()
        net: Any = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        self.backbone = net
        channels: list[int] = list(net.feature_info.channels())
        reductions: list[int] = list(net.feature_info.reduction())
        # Use feature maps at stride >= 4, ordered shallow -> deep.
        self._keep = [i for i, r in enumerate(reductions) if r >= 4]
        self.stride = min(reductions[i] for i in self._keep)
        self.lateral = nn.ModuleList(
            [nn.Conv2d(channels[i], decoder_channels, kernel_size=1) for i in self._keep]
        )
        self.smooth = nn.Sequential(
            _conv_bn_relu(decoder_channels, decoder_channels),
            _conv_bn_relu(decoder_channels, decoder_channels),
        )
        self.head = nn.Conv2d(decoder_channels, num_landmarks, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x = (x.expand(-1, 3, -1, -1) - _MEAN) / _STD
        features = self.backbone(x)
        features = [features[i] for i in self._keep]
        y: Tensor = self.lateral[-1](features[-1])
        for i in range(len(features) - 2, -1, -1):  # top-down: upsample, add the lateral branch
            lateral = self.lateral[i](features[i])
            y = F.interpolate(y, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            y = y + lateral
        out: Tensor = self.head(self.smooth(y))
        return out


def heatmap_loss(
    pred: Tensor, target: Tensor, weights: Tensor, foreground_boost: float = 10.0
) -> Tensor:
    """Weighted MSE over heatmaps.

    weights (B, L) is 0 for contested landmarks, which then contribute nothing. Pixels near a
    landmark count (1 + foreground_boost) times more, because a plain MSE on mostly-empty maps
    is minimised early by predicting zeros everywhere.
    """
    pixel_weight = 1.0 + foreground_boost * target
    per_landmark = (pixel_weight * (pred - target) ** 2).mean(dim=(2, 3))
    return (per_landmark * weights).sum() / weights.sum().clamp(min=1.0)
