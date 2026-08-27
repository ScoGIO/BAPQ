import torch.nn as nn
from torchvision.models import vgg16


def build_vgg16(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    """Create a VGG16 model with a configurable classifier head and input channels."""
    model = vgg16(weights=None)

    if in_channels != model.features[0].in_channels:
        first_conv = model.features[0]
        model.features[0] = nn.Conv2d(
            in_channels,
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None,
        )

    classifier = list(model.classifier)
    last_linear = classifier[-1]
    classifier[-1] = nn.Linear(last_linear.in_features, num_classes)
    model.classifier = nn.Sequential(*classifier)

    return model
