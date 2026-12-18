from __future__ import annotations
from typing import Callable, Iterable, Dict, Optional, Any

import math
import torch
import torch.nn.functional as F


_DEFAULT_TAP = {
    "resnet"       : "avgpool",
    "mobilenet_v3" : "features.12",
    "clip_vit"     : "backbone",
    "vit"          : "norm",
    "internimage"  : "pool",
}

def guess_arch(model) -> Optional[str]:
    name = model.__class__.__name__.lower()
    if "internimage" in name:
        return "internimage"
    if "clip" in name or (hasattr(model, "backbone")
                          and model.backbone.__class__.__name__.lower().endswith("transformer")):
        return "clip_vit"
    if "resnet" in name:
        return "resnet"
    if "mobilenet" in name:
        return "mobilenet_v3"
    if "visiontransformer" in name or "vit" in name:
        return "vit"
    return None

def arch_from_string(name: str) -> Optional[str]:
    n = name.lower()
    if n.startswith(("clip", "lip", "clip_vit")): return "clip_vit"
    if n.startswith("resnet"):                    return "resnet"
    if n.startswith("mobilenet"):                 return "mobilenet_v3"
    if n.startswith("internimage"):               return "internimage"
    if n.startswith(("dinov2", "vit", "deit", "swin")): return "vit"
    return None

def resolve_arch(model, model_name: str | None = None) -> Optional[str]:
    tag = arch_from_string(model_name) if model_name else None
    return tag if tag is not None else guess_arch(model)

def get_module(model, dotted_path: str):
    """Traverse attributes/indices by a dotted path like 'features.12'."""
    mod = model
    for token in dotted_path.split('.'):
        mod = mod[int(token)] if token.isdigit() else getattr(mod, token)
    return mod

class FeatureTap:
    def __init__(self, model, model_name: str, layer_name: Optional[str] = None):
        self._root = getattr(model, "module", model)

        self._feat: list[torch.Tensor] = []
        self._handle = None
        self.layer_path: Optional[str] = None

        def _hook(module, _in, out):
            self._feat.append(out.detach())
        self._hook = _hook

        arch = resolve_arch(self._root, model_name=model_name)

        candidates: list[str] = []
        if layer_name:
            candidates = [layer_name]
        else:
            default = _DEFAULT_TAP.get(arch)
            if default:
                candidates.append(default)

            if arch == "vit":
                candidates.extend([
                    "norm", "fc_norm",
                    "backbone.norm", "backbone.fc_norm",
                ])
                try:
                    bb = getattr(self._root, "backbone", None)
                    blocks = getattr(bb, "blocks", None)
                    if blocks is not None and hasattr(blocks, "__len__") and len(blocks) > 0:
                        last = len(blocks) - 1
                        candidates.extend([
                            f"backbone.blocks.{last}.norm1",
                            f"backbone.blocks.{last}.norm2",
                            f"backbone.blocks.{last}.ln1",
                            f"backbone.blocks.{last}.ln2",
                        ])
                except Exception:
                    pass

            if arch == "clip_vit":
                candidates.extend([
                    "backbone",
                    "backbone.ln_post",
                    "visual.ln_post",
                ])

        seen = set()
        candidates = [c for c in candidates if not (c in seen or seen.add(c))]

        last_err = None
        for path in candidates:
            try:
                mod = get_module(self._root, path)
                if isinstance(mod, torch.nn.Module):
                    self._handle = mod.register_forward_hook(self._hook)
                    self.layer_path = path
                    break
            except Exception as e:
                last_err = e
                continue

        if self._handle is None:
            raise ValueError(
                f"FeatureTap: no valid hook target found. Tried: {candidates}. "
                f"Last error: {last_err}"
            )

    def pop(self) -> torch.Tensor:
        if not self._feat:
            raise RuntimeError("No features captured. Did you run a forward pass?")
        out = self._feat.pop(0)

        if out.dim() == 3:
            out = out[:, 0, :]

        elif out.dim() > 2:
            out = out.flatten(1)

        return out

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        self.close()


class _OnlineSmootherBase:
    def update(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _ensure_state(self, x: torch.Tensor):
        raise NotImplementedError
    
    def value(self) -> Optional[torch.Tensor]:
        return None

    def reset(self) -> None:
        pass

class KalmanSmoother(_OnlineSmootherBase):
    def __init__(self, q: float = 1e-4, r: float = 1e-2, p0: float = 1.0):
        self.q = float(q)
        self.r = float(r)
        self.p0 = float(p0)
        self.x: Optional[torch.Tensor] = None
        self.P: Optional[torch.Tensor] = None

    def _ensure_state(self, x: torch.Tensor):
        if self.P is None:
            self.P = torch.full_like(x, self.p0)

    def update(self, z: torch.Tensor) -> torch.Tensor:
        if self.P is None:
            self._ensure_state(z)
        if self.x is None:
            self.x = z.detach().clone()
            return self.x
            
        x_prior = self.x
        P_prior = self.P + self.q

        K = P_prior / (P_prior + self.r + 1e-8)
        self.x = x_prior + K * (z - x_prior)
        self.P = (1.0 - K) * P_prior
        return self.x
    
    def value(self) -> Optional[torch.Tensor]:
        return self.x

    def reset(self) -> None:
        self.x = None
        self.P = None

def get_online_smoother(shape: torch.Size,
                        device: Optional[torch.device] = None,
                        dtype: Optional[torch.dtype] = None,
                        **kwargs: Any) -> _OnlineSmootherBase:

    smoother = KalmanSmoother(**kwargs)

    tmp = torch.zeros(shape, device=device, dtype=dtype if dtype is not None else torch.float32)
    if hasattr(smoother, "_ensure_state"):
        smoother._ensure_state(tmp)

    return smoother

def _cov(t: torch.Tensor):
    m = t.mean(dim=0, keepdim=True)
    c = t - m
    return (c.t() @ c) / max(t.shape[0] - 1, 1)

def coral_distance(x: torch.Tensor, y: torch.Tensor):
    """CORAL loss: covariance alignment + mean alignment."""
    cx = _cov(x)
    cy = _cov(y)
    cov_term = (cx - cy).pow(2).sum()
    mean_term = (x.mean(dim=0) - y.mean(dim=0)).pow(2).sum()
    return cov_term + mean_term


@torch.no_grad()
def infer_feature_dim(model, model_name: str, img_size: int, device: str = "cuda") -> int:
    """Dimension of the feature that FeatureTap extracts for this model and input size.

    Measured with one dummy forward pass on a zero input in eval mode, so it does not
    consume random numbers or update BatchNorm statistics. Training/eval flags of every
    submodule are restored afterwards.
    """
    modes = {m: m.training for m in model.modules()}
    model.eval()
    try:
        with FeatureTap(model, model_name) as tap:
            model(torch.zeros(2, 3, img_size, img_size, device=device))
            dim = tap.pop().shape[1]
    finally:
        for m, mode in modes.items():
            m.training = mode
    return int(dim)
