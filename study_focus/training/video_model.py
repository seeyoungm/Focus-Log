from __future__ import annotations

from torch import nn
from torchvision.models.video import mc3_18, r2plus1d_18, r3d_18

try:
    from torchvision.models.video import MC3_18_Weights, R2Plus1D_18_Weights, R3D_18_Weights
except ImportError:  # pragma: no cover
    MC3_18_Weights = None
    R2Plus1D_18_Weights = None
    R3D_18_Weights = None


VIDEO_BUILDERS = {
    "r3d_18": r3d_18,
    "mc3_18": mc3_18,
    "r2plus1d_18": r2plus1d_18,
}
VIDEO_WEIGHTS = {
    "r3d_18": R3D_18_Weights,
    "mc3_18": MC3_18_Weights,
    "r2plus1d_18": R2Plus1D_18_Weights,
}


def supported_video_architectures() -> tuple[str, ...]:
    return tuple(VIDEO_BUILDERS.keys())


def build_video_model(
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
    architecture: str = "r3d_18",
) -> nn.Module:
    architecture = normalize_video_architecture(architecture)
    builder = VIDEO_BUILDERS[architecture]
    weights_enum = VIDEO_WEIGHTS[architecture]
    weights = None
    if pretrained and weights_enum is not None:
        weights = weights_enum.DEFAULT

    try:
        model = builder(weights=weights)
    except TypeError:  # pragma: no cover
        model = builder(pretrained=pretrained)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def normalize_video_architecture(architecture: str) -> str:
    normalized = architecture.strip().lower()
    if normalized not in VIDEO_BUILDERS:
        raise ValueError(f"Unsupported video architecture: {architecture}")
    return normalized
