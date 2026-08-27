"""MobileNetV2 implementation for CIFAR/MNIST-sized federated experiments.

The model uses standard PyTorch modules only, so it runs on CUDA automatically
when callers move it with ``model.to(torch.device('cuda'))``.  The stem keeps
stride 1 by default to preserve spatial detail on 28x28/32x32 images.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_divisible(value: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round channel counts to be hardware-friendly, following MobileNetV2."""

    if min_value is None:
        min_value = divisor
    new_value = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return int(new_value)


class ConvBNReLU(nn.Sequential):
    """Convolution + batch norm + ReLU6 block used by MobileNetV2."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual block with optional linear bottleneck."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int):
        super().__init__()
        if stride not in {1, 2}:
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                ]
            )
        layers.extend(
            [
                ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 adapted for small image datasets.

    Args:
        num_classes: Number of output classes.
        in_channels: Input image channels (1 for MNIST/Fashion-MNIST, 3 for CIFAR).
        width_mult: Channel width multiplier.
        dropout: Dropout probability before the classifier.
    """

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        width_mult: float = 1.0,
        dropout: float = 0.2,
    ):
        super().__init__()
        block = InvertedResidual
        input_channel = _make_divisible(32 * width_mult)
        last_channel = _make_divisible(1280 * max(1.0, width_mult))

        # t, c, n, s.  The final stride is reduced from ImageNet MobileNetV2
        # so the default CIFAR/MNIST inputs do not collapse too aggressively.
        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 1],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        features: list[nn.Module] = [ConvBNReLU(in_channels, input_channel, stride=1)]
        for expand_ratio, channels, repeats, stride in inverted_residual_setting:
            output_channel = _make_divisible(channels * width_mult)
            for i in range(repeats):
                block_stride = stride if i == 0 else 1
                features.append(block(input_channel, output_channel, block_stride, expand_ratio))
                input_channel = output_channel
        features.extend(
            [
                nn.Conv2d(input_channel, last_channel, kernel_size=1, bias=False),
                nn.BatchNorm2d(last_channel),
                nn.ReLU6(inplace=True),
            ]
        )

        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(last_channel, num_classes))
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)


def mobilenetv2(num_classes: int = 10, in_channels: int = 3, width_mult: float = 1.0) -> MobileNetV2:
    """Construct a MobileNetV2 model for the project training pipeline."""

    return MobileNetV2(num_classes=num_classes, in_channels=in_channels, width_mult=width_mult)
