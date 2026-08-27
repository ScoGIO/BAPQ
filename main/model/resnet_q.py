import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantization import Conv2d_Q, Linear_Q, activation_quantize_fn


class BasicBlock_Q(nn.Module):
    """Quantization-aware basic residual block used in ResNet-18."""

    expansion = 1

    def __init__(self, in_planes, planes, stride=1, n_bit=16):
        super().__init__()
        self.conv1 = Conv2d_Q(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = activation_quantize_fn(n_bit)

        self.conv2 = Conv2d_Q(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = activation_quantize_fn(n_bit)

        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                Conv2d_Q(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        shortcut = self.shortcut(x)
        out = out + shortcut
        out = self.act2(out)
        return out


class ResNet_Q(nn.Module):
    """Quantization-aware ResNet model composed of :class:`BasicBlock_Q`."""

    def __init__(self, block, num_blocks, n_bit=16, num_classes=10, in_channels=1):
        super().__init__()
        self.in_planes = 64
        self.n_bit = n_bit

        self.conv1 = Conv2d_Q(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = activation_quantize_fn(n_bit)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.fc = Linear_Q(512 * block.expansion, num_classes)

        self._initialize_quantization_levels()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride=stride, n_bit=self.n_bit))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_quantization_levels(self):
        for module in self.modules():
            if isinstance(module, (Conv2d_Q, Linear_Q)):
                module.set_quantization_level(self.n_bit)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


def resnet18_q(n_bit=16, num_classes=10, in_channels=1):
    """Construct a quantization-aware ResNet-18 model."""

    return ResNet_Q(BasicBlock_Q, [2, 2, 2, 2], n_bit=n_bit, num_classes=num_classes, in_channels=in_channels)
