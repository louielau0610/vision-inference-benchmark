"""Unified vision model loader with explicit weight versioning and preprocessing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models as tv_models
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from vision_bench.logging_utils import get_logger

logger = get_logger("models.registry")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification of a supported vision architecture."""

    name: str
    family: str  # "cnn", "vit", "lightweight_cnn", "clip_vit"
    weights_name: str
    input_size: int
    resize_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    num_classes: int
    interpolation: InterpolationMode = InterpolationMode.BILINEAR
    description: str = ""


SUPPORTED_MODELS: dict[str, ModelSpec] = {
    "resnet50": ModelSpec(
        name="resnet50",
        family="cnn",
        weights_name="ResNet50_Weights.IMAGENET1K_V2",
        input_size=224,
        resize_size=232,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        num_classes=1000,
        interpolation=InterpolationMode.BILINEAR,
        description="Torchvision ResNet-50 (CNN baseline, IMAGENET1K_V2)",
    ),
    "vit_b_16": ModelSpec(
        name="vit_b_16",
        family="vit",
        weights_name="ViT_B_16_Weights.IMAGENET1K_V1",
        input_size=224,
        resize_size=256,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        num_classes=1000,
        interpolation=InterpolationMode.BILINEAR,
        description="Torchvision ViT-B/16 (Vision Transformer, IMAGENET1K_V1)",
    ),
    "mobilenet_v3_large": ModelSpec(
        name="mobilenet_v3_large",
        family="lightweight_cnn",
        weights_name="MobileNet_V3_Large_Weights.IMAGENET1K_V2",
        input_size=224,
        resize_size=232,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        num_classes=1000,
        interpolation=InterpolationMode.BILINEAR,
        description="Torchvision MobileNetV3-Large (depthwise-separable lightweight CNN)",
    ),
    "clip_vit_b_32": ModelSpec(
        name="clip_vit_b_32",
        family="clip_vit",
        weights_name="open_clip:ViT-B-32/openai",
        input_size=224,
        resize_size=224,
        mean=CLIP_MEAN,
        std=CLIP_STD,
        num_classes=512,
        interpolation=InterpolationMode.BICUBIC,
        description="CLIP ViT-B/32 visual encoder (512-d embedding; requires open_clip_torch)",
    ),
}


class _CLIPVisualWrapper(nn.Module):
    """Wrap an open_clip visual tower so forward(x) returns a single Tensor."""

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.visual = visual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.visual(x)
        if isinstance(out, tuple):
            return out[0]
        return out


@dataclass
class LoadedModel:
    """Container pairing an eval-mode nn.Module with its metadata and preprocessing."""

    spec: ModelSpec
    model: nn.Module
    pretrained: bool
    weights_version: str
    num_parameters: int
    categories: list[str] | None
    preprocess_pil: Callable[[Image.Image], torch.Tensor]

    def preprocess_crop_pil(self, image: Image.Image) -> torch.Tensor:
        """Direct resize + normalize transform for already-cropped regions."""
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        resized = TF.resize(
            rgb,
            [self.spec.input_size, self.spec.input_size],
            interpolation=self.spec.interpolation,
            antialias=True,
        )
        tensor = TF.to_tensor(resized)
        return TF.normalize(tensor, list(self.spec.mean), list(self.spec.std))


def list_models() -> list[str]:
    """Return canonical list of supported model names."""
    return list(SUPPORTED_MODELS.keys())


def _build_pil_preprocess(spec: ModelSpec) -> Callable[[Image.Image], torch.Tensor]:
    def _transform(image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        resized = TF.resize(
            rgb,
            spec.resize_size,
            interpolation=spec.interpolation,
            antialias=True,
        )
        cropped = TF.center_crop(resized, [spec.input_size, spec.input_size])
        tensor = TF.to_tensor(cropped)
        return TF.normalize(tensor, list(spec.mean), list(spec.std))

    return _transform


def load_model(
    name: str,
    pretrained: bool = True,
    device: str | torch.device = "cpu",
) -> LoadedModel:
    """Load a registered vision model with reproducible weights and preprocessing."""
    key = name.lower().strip()
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Supported models: {', '.join(SUPPORTED_MODELS.keys())}"
        )

    spec = SUPPORTED_MODELS[key]
    categories: list[str] | None = None
    weights_version = "random_init"

    if key == "resnet50":
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tv_models.resnet50(weights=weights)
        if weights is not None:
            weights_version = str(weights)
            categories = list(weights.meta.get("categories", []))
    elif key == "vit_b_16":
        weights = tv_models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.vit_b_16(weights=weights)
        if weights is not None:
            weights_version = str(weights)
            categories = list(weights.meta.get("categories", []))
    elif key == "mobilenet_v3_large":
        weights = tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = tv_models.mobilenet_v3_large(weights=weights)
        if weights is not None:
            weights_version = str(weights)
            categories = list(weights.meta.get("categories", []))
    elif key == "clip_vit_b_32":
        try:
            import open_clip  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Model 'clip_vit_b_32' requires optional dependency 'open_clip_torch'. "
                "Install via `pip install -e '.[clip]'`."
            ) from exc
        pretrained_tag = "openai" if pretrained else None
        clip_model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained=pretrained_tag,
        )
        model = _CLIPVisualWrapper(clip_model.visual)
        weights_version = "open_clip:ViT-B-32/openai" if pretrained else "random_init"
    else:
        raise ValueError(f"Unhandled model key: {key}")

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model = model.to(torch.device(device))

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Loaded model=%s family=%s weights=%s params=%.2fM device=%s",
        spec.name,
        spec.family,
        weights_version,
        num_params / 1e6,
        device,
    )

    return LoadedModel(
        spec=spec,
        model=model,
        pretrained=pretrained,
        weights_version=weights_version,
        num_parameters=num_params,
        categories=categories,
        preprocess_pil=_build_pil_preprocess(spec),
    )


def describe_model_metadata(loaded: LoadedModel) -> dict[str, Any]:
    """Return JSON-serializable metadata dictionary for benchmark records."""
    return {
        "name": loaded.spec.name,
        "family": loaded.spec.family,
        "pretrained": loaded.pretrained,
        "weights_version": loaded.weights_version,
        "num_parameters": loaded.num_parameters,
        "input_size": loaded.spec.input_size,
        "num_classes": loaded.spec.num_classes,
    }
