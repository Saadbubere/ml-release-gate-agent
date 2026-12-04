"""Model definition: ResNet-18 with a new classification head."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    """ResNet-18, optionally ImageNet-pretrained, with a `num_classes` output head.

    Pretrained weights are downloaded once and cached by torchvision.
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    # torchvision is untyped, so pin the types we rely on at this boundary.
    model: nn.Module = resnet18(weights=weights)
    head = model.fc
    if not isinstance(head, nn.Linear):
        raise TypeError(f"expected a Linear head, got {type(head).__name__}")
    model.fc = nn.Linear(head.in_features, num_classes)
    return model
