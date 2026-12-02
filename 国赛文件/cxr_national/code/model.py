import torch
import torch.nn as nn
import torchvision.models as models


class CXRNet(nn.Module):
    """Lightweight multi-label CNN based on MobileNetV3-Small for 10-class CXR classification."""

    def __init__(self, num_classes: int = 10, pretrained: bool = False, dropout: float = 0.2):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def load_trained_model(weights_path, device: torch.device, num_classes: int = 10) -> nn.Module:
    """Load trained weights completely offline in eval mode."""
    model = CXRNet(num_classes=num_classes, pretrained=False)
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
