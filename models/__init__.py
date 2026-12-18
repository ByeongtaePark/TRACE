from typing import Any, cast
import functools
import os
import warnings

import torch
from torch import nn, Tensor
from torchvision.models import get_model, get_model_weights, WeightsEnum
import timm
import clip

__all__ = [
    "CLIPViTClassifier",
    "ViTFeatureClassifier",
    "get_pretrained_model",
]


def _freeze(m: nn.Module) -> None:
    for p in m.parameters():
        p.requires_grad = False
    m.eval()


def _require_timm(tag: str) -> None:
    if timm is None:
        raise ImportError(f"timm required for {tag}. `pip install timm`")


@functools.lru_cache(maxsize=None)
def _tv_weights(name: str) -> WeightsEnum:
    """Return torchvision DEFAULT weights when available (cached)."""
    try:
        enum = get_model_weights(name)
        return cast(WeightsEnum, getattr(enum, "DEFAULT", None) or list(enum)[-1])
    except Exception:
        warnings.warn(f"No official weights for {name}; using random init.")
        return None


def _timm_create(model_name: str, **kwargs):
    """Create timm model, silently dropping unsupported kwargs for older timm."""
    try:
        return timm.create_model(model_name, pretrained=True, num_classes=0, **kwargs)
    except TypeError as e:
        bad = [k for k in kwargs if k in str(e)]
        if bad:
            for k in bad:
                kwargs.pop(k)
            warnings.warn(f"timm version too old for {bad}; retrying without.")
            return timm.create_model(model_name, pretrained=True, num_classes=0, **kwargs)
        raise


class CLIPViTClassifier(nn.Module):
    """Frozen CLIP ViT visual encoder + linear head."""

    def __init__(self, clip_model: nn.Module, classes: int, freeze: bool = True):
        super().__init__()
        self.backbone = clip_model.visual
        dim = cast(int, getattr(self.backbone, "output_dim", None)) or cast(
            int, getattr(self.backbone, "width", None)
        )
        if dim is None:
            raise ValueError("Cannot infer CLIP embed dim.")
        if freeze:
            _freeze(self.backbone)
        self.head = nn.Linear(dim, classes)

    def forward(self, x: Tensor):
        return self.head(self.backbone(x))



class ViTFeatureClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, classes: int, freeze: bool = True):
        super().__init__()
        self.backbone = backbone
        dim = cast(
            int,
            getattr(backbone, "embed_dim", None)
            or getattr(backbone, "hidden_dim", None)
            or getattr(backbone, "num_features", None),
        )
        if dim is None:
            raise ValueError("Unrecognised ViT dim.")
        if freeze:
            _freeze(self.backbone)
        self.head = nn.Linear(dim, classes)

    @staticmethod
    def _cls(f: Tensor) -> Tensor:
        return f[:, 0] if f.dim() == 3 else f

    def _extract(self, x: Tensor) -> Tensor:
        feats: Any = (
            self.backbone.forward_features(x)
            if hasattr(self.backbone, "forward_features")
            else self.backbone(x)
        )
        if isinstance(feats, dict):
            for k in ("x_norm_cls", "x_cls", "pre_logits", "features", "x"):
                if k in feats:
                    feats = feats[k]
                    break
        elif isinstance(feats, (tuple, list)):
            feats = feats[0]
        return self._cls(feats)

    def forward(self, x: Tensor):
        return self.head(self._extract(x))

# The TRACE experiments use DINOv2 ViT-L/14 (`dinov2_vitl14`, 1024-d CLS feature).
_DINOV2 = {
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
    "dinov2_vitg14": "vit_giant_patch14_dinov2.lvd142m",
}

def get_pretrained_model(
    name: str,
    num_classes: int,
    device: str = "cuda",
    pt_path: str = None,
) -> nn.Module:
    """Return a classifier for *name* with a `num_classes`-way head.

    torchvision CNNs (ResNet, ShuffleNet, MobileNet, EfficientNet) are fully trainable and start
    from ImageNet weights. CLIP ViT and DINOv2 models get a frozen backbone and a trainable linear
    head. `pt_path` loads a checkpoint saved by `train_teacher`.
    """

    n = name.lower()
    device = torch.device(device)

    if n.startswith("dinov2"):
        _require_timm("DINOv2")
        bb = _timm_create(_DINOV2.get(n, n), img_size=224, dynamic_img_size=True)
        model = ViTFeatureClassifier(bb, num_classes)

    elif any(k in n for k in ("mobilenet", "efficientnet")):
        m = get_model(n, weights=_tv_weights(n))
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
        model = m

    elif any(k in n for k in ("resnet", "shufflenet")):
        m = get_model(n, weights=_tv_weights(n))
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, num_classes)
        model = m

    elif n.startswith("clip_vit_"):
        arch_map = {
            "clip_vit_b32": "ViT-B/32",
            "clip_vit_b16": "ViT-B/16",
            "clip_vit_l14": "ViT-L/14",
        }
        arch = arch_map.get(n)
        if arch is None:
            raise NotImplementedError(f"Unknown CLIP model '{name}'.")
        #
        with torch.no_grad():
            clip_model, _ = clip.load(arch, device=device, jit=False)
        clip_model.float()
        model = CLIPViTClassifier(clip_model, num_classes)
    else:
        raise NotImplementedError(f"Model '{name}' not supported.")

    if pt_path:
        if not os.path.isfile(pt_path):
            raise FileNotFoundError(pt_path)
        ckpt = torch.load(pt_path, map_location=device)
        ckpt = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        print(
            f"Loaded '{name}' checkpoint ({len(missing)} missing, {len(unexpected)} unexpected keys)."
        )

    return model.to(device)
