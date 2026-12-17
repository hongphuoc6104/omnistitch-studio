"""Projected / foundation-feature discriminator for HE-CUT.

Implements Sauer et al. (NeurIPS 2021, *Projected GANs Converge Faster*) and
Kumari et al. (CVPR 2022, *Ensembling Off-the-shelf Models for GAN Training* /
Vision-aided GAN) tailored for brightfield unstained (THÔ) -> lab-realistic H&E:

- Frozen pathology foundation encoder:
  * Default in ``ProjectedDiscriminator``: ``owkin/phikon-v2`` (DINOv2 ViT-L/16 via
    HuggingFace ``transformers``; ImageNet norm).
  * Orthogonal pathology encoders for Anti-Goodhart separation from ``KID_PhikonV2``
    tournament evaluation (see ``TOURNAMENT.md`` / ``SUSPECTS_AND_ISSUES.md``):
    - ``kaiko_vitb8`` (``1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms``
      via ``timm`` or ``torch.hub`` ``kaiko-ai/towards_large_pathology_fms``; ``[-1, 1]`` norm),
    - ``lunit_dino`` (``1aurent/vit_small_patch16_224.lunit_dino`` via ``timm``; ImageNet norm),
    - ``ctranspath`` (Swin-Tiny CTransPath via ``timm``; ImageNet norm),
    - ``bt_rn50`` (Barlow Twins ResNet-50 local pathology weights ``bt_rn50_ep200.torch``).
  * Offline fallback chain: requested backend -> ``timm`` ViT/ResNet -> ``torchvision``
    ResNet -> lightweight ``TinyConvPyramidEncoder`` (or directly injected mock/custom
    encoder for deterministic CPU tests).
- RAW RGB input in ``[-1, 1]`` mapped directly to ``[0, 1]`` and normalized with
  backbone channel mean/std — **zero white balance**, **zero color normalization**,
  so authentic gray vignetted glass and CTUMP H&E stain fidelity are preserved.
- Multi-scale feature taps -> optional fixed semi-orthogonal 1x1 Cross-Channel
  Mixing (CCM) -> compact trainable spectral-norm convolutional heads (no BatchNorm).
- Optional progressive unfreezing of the last ``N`` encoder blocks after ``K``
  iterations with discriminative LR (``encoder_lr_mult``), while strictly keeping
  all frozen encoder blocks in ``eval()`` with ``requires_grad=False`` even when
  ``train.py`` toggles ``D.train()`` / ``D.requires_grad_(True)``.
- ``bf16``-safe under both ``torch.autocast`` and explicit bfloat16 inputs.
- Returns ``List[torch.Tensor]`` of 2D logit maps directly compatible with
  ``lsgan_d_loss``, ``lsgan_g_loss``, and ``LeCamEMA`` in ``losses.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import MultiScalePatchDiscriminator, init_weights

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
HALF_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
HALF_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)

DEFAULT_PHIKON_V2_ID = "owkin/phikon-v2"
DEFAULT_ORTHOGONAL_BACKBONE = "kaiko_vitb8"


@dataclass(frozen=True)
class BackboneSpec:
    """Canonical specification for a supported pathology foundation encoder."""

    key: str
    kind: str  # "hf", "kaiko_hub_or_timm", "timm", "torchvision_resnet"
    model_id: str
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD
    input_size: int = 224
    orthogonal_to_phikon: bool = True
    hub_repo: Optional[str] = None
    hub_entry: Optional[str] = None


BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "phikon_v2": BackboneSpec(
        key="phikon_v2",
        kind="hf",
        model_id=DEFAULT_PHIKON_V2_ID,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
        orthogonal_to_phikon=False,
    ),
    "kaiko_vitb8": BackboneSpec(
        key="kaiko_vitb8",
        kind="kaiko_hub_or_timm",
        model_id="hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms",
        mean=HALF_MEAN,
        std=HALF_STD,
        input_size=224,
        orthogonal_to_phikon=True,
        hub_repo="kaiko-ai/towards_large_pathology_fms",
        hub_entry="vitb8",
    ),
    "lunit_dino": BackboneSpec(
        key="lunit_dino",
        kind="timm",
        model_id="hf-hub:1aurent/vit_small_patch16_224.lunit_dino",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
        orthogonal_to_phikon=True,
    ),
    "ctranspath": BackboneSpec(
        key="ctranspath",
        kind="timm",
        model_id="hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
        orthogonal_to_phikon=True,
    ),
    "bt_rn50": BackboneSpec(
        key="bt_rn50",
        kind="torchvision_resnet",
        model_id="resnet50",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        input_size=224,
        orthogonal_to_phikon=True,
    ),
}

_BACKBONE_ALIASES: Dict[str, str] = {
    "owkin/phikon-v2": "phikon_v2",
    "phikon-v2": "phikon_v2",
    "phikon": "phikon_v2",
    "kaiko": "kaiko_vitb8",
    "kaiko-vitb8": "kaiko_vitb8",
    "lunit": "lunit_dino",
    "lunit_dino_vits16": "lunit_dino",
    "ctrans": "ctranspath",
    "barlow_rn50": "bt_rn50",
}

SUPPORTED_D_TYPES: Tuple[str, ...] = ("patch", "projected_kaiko", "projected_phikon", "both")


def resolve_backbone_spec(encoder_name: str) -> Optional[BackboneSpec]:
    key = str(encoder_name or DEFAULT_PHIKON_V2_ID).strip().lower()
    canon = _BACKBONE_ALIASES.get(key, key)
    return BACKBONE_SPECS.get(canon)


def _select_tap_indices(num_layers: int, n_taps: int = 4) -> Tuple[int, ...]:
    """Pick evenly spaced 1-based layer indices (including final layer) for multi-depth taps."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    k = min(max(1, int(n_taps)), num_layers)
    raw = [max(1, int(round((i + 1) * num_layers / k))) for i in range(k)]
    out: List[int] = []
    for idx in raw:
        if idx not in out:
            out.append(idx)
    return tuple(out)


def _tokens_to_2d(tokens: torch.Tensor, num_prefix_tokens: int = 1) -> torch.Tensor:
    """Convert ViT token sequence ``(B, N_prefix + H*W, C)`` -> ``(B, C, H, W)``."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D token tensor (B, N, C), got shape {tuple(tokens.shape)}")
    b, n, c = tokens.shape
    patch_tokens = tokens[:, num_prefix_tokens:, :]
    n_patch = patch_tokens.shape[1]
    side = int(round(math.sqrt(n_patch)))
    if side * side != n_patch:
        raise ValueError(
            f"Patch token count {n_patch} (from total {n}, prefix {num_prefix_tokens}) "
            "is not a perfect square"
        )
    return patch_tokens.transpose(1, 2).contiguous().view(b, c, side, side)


def _ensure_nchw(feat: torch.Tensor, expected_ch: Optional[int] = None) -> torch.Tensor:
    """Ensure 4D spatial features are NCHW (handles NHWC outputs from Swin/timm models)."""
    if feat.ndim != 4:
        raise ValueError(f"Expected 4D feature map, got shape {tuple(feat.shape)}")
    if expected_ch is not None and feat.shape[1] != expected_ch and feat.shape[-1] == expected_ch:
        return feat.permute(0, 3, 1, 2).contiguous()
    return feat


def _default_local_bt_rn50_path() -> Optional[Path]:
    cand = Path(__file__).resolve().parents[3] / "data" / "external_weights" / "bt_rn50_ep200.torch"
    return cand if cand.is_file() else None


# ----------------------------------------------------------------------------- encoder adapters
class EncoderAdapter(nn.Module):
    """Uniform multi-tap interface over HF, timm, torch.hub, torchvision, or custom encoders."""

    backend_name: str = "custom"
    using_pretrained_weights: bool = False
    feature_channels: Tuple[int, ...] = ()

    def get_blocks(self) -> List[nn.Module]:
        """Ordered list of unfreezable encoder blocks (earliest -> deepest)."""
        return []

    def get_tail_norm_modules(self) -> List[nn.Module]:
        """Optional final norm layers unfrozen alongside the deepest block."""
        return []

    def forward_features(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        raise NotImplementedError

    def forward(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        return self.forward_features(x_norm)


class HFViTAdapter(EncoderAdapter):
    """HuggingFace ``transformers`` ViT / DINOv2 adapter (default ``owkin/phikon-v2``)."""

    def __init__(
        self,
        model_id: str = DEFAULT_PHIKON_V2_ID,
        tap_layers: Optional[Sequence[int]] = None,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.net = AutoModel.from_pretrained(model_id, local_files_only=local_files_only)
        self.backend_name = f"hf:{model_id}"
        self.using_pretrained_weights = True

        cfg = getattr(self.net, "config", None)
        num_layers = int(getattr(cfg, "num_hidden_layers", len(self.get_blocks()) or 12))
        hidden_size = int(getattr(cfg, "hidden_size", 1024))
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0))
        self.num_prefix_tokens = 1 + self.num_register_tokens

        if tap_layers is None:
            self.tap_layers = _select_tap_indices(num_layers, n_taps=4)
        else:
            self.tap_layers = tuple(int(i) for i in tap_layers)
            for idx in self.tap_layers:
                if idx < 1 or idx > num_layers:
                    raise ValueError(f"tap layer {idx} out of range [1, {num_layers}]")

        self.feature_channels = tuple(hidden_size for _ in self.tap_layers)

    def get_blocks(self) -> List[nn.Module]:
        enc = getattr(self.net, "encoder", None)
        if enc is not None and hasattr(enc, "layer"):
            return list(enc.layer)
        if hasattr(self.net, "blocks"):
            return list(self.net.blocks)
        return []

    def get_tail_norm_modules(self) -> List[nn.Module]:
        out: List[nn.Module] = []
        for attr in ("layernorm", "norm"):
            m = getattr(self.net, attr, None)
            if isinstance(m, nn.Module):
                out.append(m)
        return out

    def forward_features(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        outputs = self.net(pixel_values=x_norm, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError(f"{self.backend_name} did not return hidden_states")
        return [
            _tokens_to_2d(hidden_states[idx], num_prefix_tokens=self.num_prefix_tokens)
            for idx in self.tap_layers
        ]


class ViTBlockHookAdapter(EncoderAdapter):
    """Adapter for any ViT exposing ``blocks`` + ``forward_features`` (e.g. ``timm`` / ``torch.hub`` Kaiko)."""

    def __init__(
        self,
        net: nn.Module,
        backend_name: str,
        using_pretrained_weights: bool,
        tap_layers: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.net = net
        self.backend_name = backend_name
        self.using_pretrained_weights = using_pretrained_weights
        blocks = self.get_blocks()
        if not blocks:
            raise ValueError(f"{backend_name} does not expose transformer blocks")
        self.tap_layers = (
            _select_tap_indices(len(blocks), n_taps=4)
            if tap_layers is None
            else tuple(int(i) for i in tap_layers)
        )
        for idx in self.tap_layers:
            if idx < 1 or idx > len(blocks):
                raise ValueError(f"tap layer {idx} out of range [1, {len(blocks)}]")
        self.num_prefix_tokens = int(getattr(net, "num_prefix_tokens", 1))
        embed_dim = int(getattr(net, "embed_dim", getattr(net, "num_features", 768)))
        self.feature_channels = tuple(embed_dim for _ in self.tap_layers)

    def get_blocks(self) -> List[nn.Module]:
        if hasattr(self.net, "blocks"):
            return list(self.net.blocks)
        return []

    def get_tail_norm_modules(self) -> List[nn.Module]:
        m = getattr(self.net, "norm", None)
        return [m] if isinstance(m, nn.Module) else []

    def forward_features(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        blocks = self.get_blocks()
        captured: Dict[int, torch.Tensor] = {}
        hooks = []
        for idx in set(self.tap_layers):

            def _make_hook(k: int):
                def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    captured[k] = out

                return _hook

            hooks.append(blocks[idx - 1].register_forward_hook(_make_hook(idx)))
        try:
            if hasattr(self.net, "forward_features"):
                _ = self.net.forward_features(x_norm)
            else:
                _ = self.net(x_norm)
        finally:
            for h in hooks:
                h.remove()
        return [
            _tokens_to_2d(captured[idx], num_prefix_tokens=self.num_prefix_tokens)
            for idx in self.tap_layers
        ]


class TimmFeatureAdapter(EncoderAdapter):
    """``timm`` ViT, Swin (CTransPath), or ResNet/CNN feature-tap adapter."""

    def __init__(
        self,
        model_name: str = "resnet34",
        tap_layers: Optional[Sequence[int]] = None,
        pretrained: bool = True,
        input_size: int = 224,
    ) -> None:
        super().__init__()
        import timm

        lower = model_name.lower()
        self.is_vit = any(tok in lower for tok in ("vit_", "vitb", "vits", "vitl", "eva", "dinov2"))
        used_pretrained = False

        if self.is_vit:
            try:
                net = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
                used_pretrained = bool(pretrained)
            except Exception:
                net = timm.create_model(model_name, pretrained=False, num_classes=0)
                used_pretrained = False
            self._vit_helper: Optional[ViTBlockHookAdapter] = ViTBlockHookAdapter(
                net,
                backend_name=f"timm:{model_name}",
                using_pretrained_weights=used_pretrained,
                tap_layers=tap_layers,
            )
            self.net = net
            self.tap_layers = self._vit_helper.tap_layers
            self.feature_channels = self._vit_helper.feature_channels
        else:
            self._vit_helper = None
            out_indices = tuple(int(i) for i in tap_layers) if tap_layers is not None else (0, 1, 2, 3)
            # For ResNet-family models in timm, stage 0 is stem; use stages (1, 2, 3, 4) by default
            if tap_layers is None and "resnet" in lower:
                out_indices = (1, 2, 3, 4)
            try:
                net = timm.create_model(
                    model_name, pretrained=pretrained, features_only=True, out_indices=out_indices
                )
                used_pretrained = bool(pretrained)
            except Exception:
                net = timm.create_model(
                    model_name, pretrained=False, features_only=True, out_indices=out_indices
                )
                used_pretrained = False
            self.net = net
            self.tap_layers = out_indices
            self.feature_channels = tuple(int(c) for c in net.feature_info.channels())

        self.backend_name = f"timm:{model_name}"
        self.using_pretrained_weights = used_pretrained
        self._input_size = int(input_size)

    def get_blocks(self) -> List[nn.Module]:
        if self._vit_helper is not None:
            return self._vit_helper.get_blocks()
        stages = [
            getattr(self.net, attr)
            for attr in ("layer1", "layer2", "layer3", "layer4", "layers_0", "layers_1", "layers_2", "layers_3")
            if hasattr(self.net, attr)
        ]
        if stages:
            return stages
        return list(self.net.children())

    def get_tail_norm_modules(self) -> List[nn.Module]:
        if self._vit_helper is not None:
            return self._vit_helper.get_tail_norm_modules()
        m = getattr(self.net, "norm", None)
        return [m] if isinstance(m, nn.Module) else []

    def forward_features(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        if self._vit_helper is not None:
            return self._vit_helper.forward_features(x_norm)
        outs = list(self.net(x_norm))
        return [_ensure_nchw(f, expected_ch=c) for f, c in zip(outs, self.feature_channels)]


class TorchvisionResNetAdapter(EncoderAdapter):
    """Offline ResNet adapter (supports loading local ``bt_rn50_ep200.torch`` pathology weights)."""

    def __init__(
        self,
        arch: str = "resnet18",
        encoder_ckpt: Optional[Union[str, Path]] = None,
        tap_layers: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        from torchvision import models

        arch_l = arch.lower()
        if arch_l == "resnet50":
            net = models.resnet50(weights=None)
            all_ch = (256, 512, 1024, 2048)
        elif arch_l == "resnet34":
            net = models.resnet34(weights=None)
            all_ch = (64, 128, 256, 512)
        else:
            net = models.resnet18(weights=None)
            all_ch = (64, 128, 256, 512)

        self.using_pretrained_weights = False
        if encoder_ckpt is not None:
            ckpt_path = Path(encoder_ckpt)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"encoder_ckpt not found: {ckpt_path}")
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
                sd = sd["state_dict"]
            if isinstance(sd, dict):
                cleaned: Dict[str, torch.Tensor] = {}
                target_sd = net.state_dict()
                for k, v in sd.items():
                    if not isinstance(v, torch.Tensor):
                        continue
                    nk = k
                    for pref in ("module.", "backbone.", "encoder."):
                        if nk.startswith(pref):
                            nk = nk[len(pref) :]
                    if nk in target_sd and tuple(v.shape) == tuple(target_sd[nk].shape):
                        cleaned[nk] = v
                net.load_state_dict(cleaned, strict=False)
                self.using_pretrained_weights = len(cleaned) > 0

        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.tap_layers = tuple(int(i) for i in tap_layers) if tap_layers is not None else (1, 2, 3, 4)
        for idx in self.tap_layers:
            if idx < 1 or idx > 4:
                raise ValueError(f"ResNet tap layer {idx} must be in 1..4")
        self.feature_channels = tuple(all_ch[idx - 1] for idx in self.tap_layers)
        self.backend_name = f"torchvision:{arch_l}" + ("+ckpt" if self.using_pretrained_weights else "")

    def get_blocks(self) -> List[nn.Module]:
        return list(self.stages)

    def forward_features(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        h = self.maxpool(self.relu(self.bn1(self.conv1(x_norm))))
        want = set(self.tap_layers)
        captured: Dict[int, torch.Tensor] = {}
        for i, stage in enumerate(self.stages, start=1):
            h = stage(h)
            if i in want:
                captured[i] = h
        return [captured[idx] for idx in self.tap_layers]


class TinyConvPyramidEncoder(nn.Module):
    """Lightweight 4-stage CNN pyramid (for CPU tests or ultimate offline fallback)."""

    def __init__(self, base_ch: int = 16, num_stages: int = 4) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        channels: List[int] = []
        cin = 3
        for i in range(num_stages):
            cout = int(base_ch) * (2 ** min(i, 3))
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(cin, cout, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(cout, cout, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                )
            )
            channels.append(cout)
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.feature_channels: Tuple[int, ...] = tuple(channels)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        h = x
        for blk in self.blocks:
            h = blk(h)
            feats.append(h)
        return feats


class CustomEncoderAdapter(EncoderAdapter):
    """Wraps an injected ``nn.Module`` encoder returning ``Sequence[Tensor]`` (e.g. mock/test encoder)."""

    def __init__(
        self,
        encoder: nn.Module,
        input_size: int = 224,
        backend_name: str = "custom",
    ) -> None:
        super().__init__()
        self.net = encoder
        self.backend_name = backend_name
        self.using_pretrained_weights = bool(getattr(encoder, "using_pretrained_weights", False))

        ch = getattr(encoder, "feature_channels", None)
        if ch is not None:
            self.feature_channels = tuple(int(c) for c in ch)
        else:
            was_training = encoder.training
            encoder.eval()
            with torch.no_grad():
                p = next(encoder.parameters(), None)
                dev = p.device if p is not None else torch.device("cpu")
                dtype = p.dtype if p is not None else torch.float32
                dummy = torch.zeros(1, 3, input_size, input_size, device=dev, dtype=dtype)
                outs = self.forward_features(dummy)
            encoder.train(was_training)
            self.feature_channels = tuple(int(f.shape[1]) for f in outs)

    def get_blocks(self) -> List[nn.Module]:
        for attr in ("blocks", "stages", "layers"):
            sub = getattr(self.net, attr, None)
            if isinstance(sub, (nn.ModuleList, nn.Sequential)):
                return list(sub)
        return list(self.net.children())

    def forward_features(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        out = self.net(x_norm)
        if isinstance(out, torch.Tensor):
            return [out]
        return list(out)


def _load_encoder_adapter(
    encoder_name: str,
    *,
    encoder: Optional[nn.Module] = None,
    encoder_ckpt: Optional[Union[str, Path]] = None,
    tap_layers: Optional[Sequence[int]] = None,
    input_size: int = 224,
    allow_fallback: bool = True,
    fallback_timm: str = "resnet34",
) -> EncoderAdapter:
    if encoder is not None:
        if isinstance(encoder, EncoderAdapter):
            return encoder
        return CustomEncoderAdapter(
            encoder,
            input_size=input_size,
            backend_name=f"custom:{type(encoder).__name__}",
        )

    name = str(encoder_name or DEFAULT_PHIKON_V2_ID).strip()
    name_l = name.lower()

    if name_l == "tiny":
        return CustomEncoderAdapter(
            TinyConvPyramidEncoder(base_ch=16, num_stages=4),
            input_size=input_size,
            backend_name="tiny_pyramid",
        )

    if name_l in ("resnet18", "resnet34", "resnet50") or name_l.startswith("torchvision:"):
        arch = name_l.split(":", 1)[1] if ":" in name_l else name_l
        return TorchvisionResNetAdapter(arch=arch, encoder_ckpt=encoder_ckpt, tap_layers=tap_layers)

    if name_l.startswith("timm:"):
        timm_id = name.split(":", 1)[1]
        try:
            return TimmFeatureAdapter(
                timm_id, tap_layers=tap_layers, pretrained=True, input_size=input_size
            )
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"Failed to load timm encoder {timm_id!r}: {exc}") from exc
            return TorchvisionResNetAdapter(arch="resnet18", encoder_ckpt=encoder_ckpt)

    spec = resolve_backbone_spec(name)
    errors: List[str] = []

    if spec is not None:
        if spec.kind == "torchvision_resnet":
            ckpt = encoder_ckpt if encoder_ckpt is not None else _default_local_bt_rn50_path()
            eff_taps = tap_layers if tap_layers is not None else ((1, 2, 3) if spec.key == "bt_rn50" else (1, 2, 3, 4))
            return TorchvisionResNetAdapter(arch=spec.model_id, encoder_ckpt=ckpt, tap_layers=eff_taps)

        if spec.kind == "kaiko_hub_or_timm":
            # Try timm HF-hub first (no git clone needed), then torch.hub kaiko-ai
            try:
                return TimmFeatureAdapter(
                    spec.model_id, tap_layers=tap_layers, pretrained=True, input_size=input_size
                )
            except Exception as exc:
                errors.append(f"timm({spec.model_id}): {exc}")
            if spec.hub_repo and spec.hub_entry:
                try:
                    hub_net = torch.hub.load(spec.hub_repo, spec.hub_entry, trust_repo=True)
                    return ViTBlockHookAdapter(
                        hub_net,
                        backend_name=f"hub:{spec.key}",
                        using_pretrained_weights=True,
                        tap_layers=tap_layers,
                    )
                except Exception as exc:
                    errors.append(f"torch.hub({spec.hub_repo}): {exc}")
            if not allow_fallback:
                raise RuntimeError(f"Failed to load {spec.key}: {'; '.join(errors)}")

        elif spec.kind == "timm":
            try:
                return TimmFeatureAdapter(
                    spec.model_id, tap_layers=tap_layers, pretrained=True, input_size=input_size
                )
            except Exception as exc:
                errors.append(f"timm({spec.model_id}): {exc}")
                if not allow_fallback:
                    raise RuntimeError(f"Failed to load {spec.key}: {exc}") from exc

        elif spec.kind == "hf":
            try:
                return HFViTAdapter(model_id=spec.model_id, tap_layers=tap_layers)
            except Exception as exc:
                errors.append(f"hf({spec.model_id}): {exc}")
                if not allow_fallback:
                    raise RuntimeError(f"Failed to load HF encoder {spec.model_id!r}: {exc}") from exc
    else:
        # Arbitrary HF repo id (e.g. "facebook/dinov2-base")
        try:
            return HFViTAdapter(model_id=name, tap_layers=tap_layers)
        except Exception as exc:
            errors.append(f"hf({name}): {exc}")
            if not allow_fallback:
                raise RuntimeError(f"Failed to load HF encoder {name!r}: {exc}") from exc

    # Offline fallback 1: timm ViT / ResNet
    try:
        return TimmFeatureAdapter(
            model_name=fallback_timm, tap_layers=None, pretrained=True, input_size=input_size
        )
    except Exception as exc:
        errors.append(f"timm({fallback_timm}): {exc}")

    # Offline fallback 2: torchvision ResNet (optionally with encoder_ckpt)
    try:
        arch = "resnet50" if encoder_ckpt is not None else "resnet18"
        return TorchvisionResNetAdapter(arch=arch, encoder_ckpt=encoder_ckpt)
    except Exception as exc:
        errors.append(f"torchvision: {exc}")

    # Offline fallback 3: tiny self-contained conv pyramid
    return CustomEncoderAdapter(
        TinyConvPyramidEncoder(base_ch=16, num_stages=4),
        input_size=input_size,
        backend_name=f"fallback_tiny({'; '.join(errors)[:80]})",
    )


# ----------------------------------------------------------------------------- spectral-norm heads
class FixedChannelProjection(nn.Module):
    """Fixed semi-orthogonal 1x1 Cross-Channel Mixing (Sauer et al. 2021 Projected GAN)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        w = torch.empty(self.out_ch, self.in_ch, 1, 1)
        nn.init.orthogonal_(w.view(self.out_ch, self.in_ch))
        scale = math.sqrt(max(1.0, float(self.in_ch) / float(self.out_ch)))
        self.register_buffer("weight", w * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight.to(device=x.device, dtype=x.dtype))


class SpectralNormHead(nn.Module):
    """Small trainable spectral-norm convolutional discriminator head (no BatchNorm)."""

    def __init__(
        self,
        in_ch: int,
        hidden_ch: int = 128,
        downsample: bool = False,
        use_ccm: bool = True,
    ) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        proj_ch = min(int(in_ch), max(int(hidden_ch) * 2, 128)) if use_ccm else int(in_ch)
        self.ccm: Optional[FixedChannelProjection] = (
            FixedChannelProjection(in_ch, proj_ch) if use_ccm else None
        )
        stride1 = 2 if downsample else 1
        self.net = nn.Sequential(
            sn(nn.Conv2d(proj_ch, hidden_ch, kernel_size=1, stride=1, padding=0)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=stride1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(hidden_ch, 1, kernel_size=3, stride=1, padding=1)),
        )
        init_weights(self.net, gain=0.02)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = self.ccm(feat) if self.ccm is not None else feat
        if not (torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()):
            w_dtype = next(self.net.parameters()).dtype
            if h.dtype != w_dtype:
                h = h.to(dtype=w_dtype)
        return self.net(h).float()


# ----------------------------------------------------------------------------- ProjectedDiscriminator
class ProjectedDiscriminator(nn.Module):
    """Foundation-feature projected discriminator (Projected GAN / Vision-aided GAN).

    Takes RAW RGB ``[-1, 1]`` images (no white balance), extracts multi-scale features
    from a frozen pathology encoder (default ``owkin/phikon-v2``; orthogonal presets
    ``kaiko_vitb8``, ``lunit_dino``, ``ctranspath``, ``bt_rn50`` also supported), and
    passes each tap through a small spectral-normed head returning ``List[torch.Tensor]``
    logits directly compatible with ``lsgan_d_loss``, ``lsgan_g_loss``, and ``LeCamEMA``.
    """

    def __init__(
        self,
        encoder_name: str = DEFAULT_PHIKON_V2_ID,
        *,
        encoder: Optional[nn.Module] = None,
        encoder_ckpt: Optional[Union[str, Path]] = None,
        tap_layers: Optional[Sequence[int]] = None,
        head_ch: int = 128,
        input_size: int = 224,
        mean: Optional[Tuple[float, float, float]] = None,
        std: Optional[Tuple[float, float, float]] = None,
        unfreeze_last_n: int = 0,
        unfreeze_after: int = 0,
        encoder_lr_mult: float = 0.1,
        allow_fallback: bool = True,
        fallback_timm: str = "resnet34",
        use_ccm: bool = True,
        shift_jitter: int = 0,
        dual_scale: bool = False,
    ) -> None:
        super().__init__()
        if unfreeze_last_n < 0:
            raise ValueError(f"unfreeze_last_n must be >= 0, got {unfreeze_last_n}")
        if unfreeze_after < 0:
            raise ValueError(f"unfreeze_after must be >= 0, got {unfreeze_after}")
        if encoder_lr_mult < 0.0:
            raise ValueError(f"encoder_lr_mult must be >= 0, got {encoder_lr_mult}")
        if shift_jitter < 0:
            raise ValueError(f"shift_jitter must be >= 0, got {shift_jitter}")

        spec = resolve_backbone_spec(encoder_name)
        eff_mean = mean if mean is not None else (spec.mean if spec is not None else IMAGENET_MEAN)
        eff_std = std if std is not None else (spec.std if spec is not None else IMAGENET_STD)

        self.encoder_name = str(encoder_name)
        self.input_size = int(input_size)
        self.unfreeze_last_n = int(unfreeze_last_n)
        self.unfreeze_after = int(unfreeze_after)
        self.encoder_lr_mult = float(encoder_lr_mult)
        self.shift_jitter = int(shift_jitter)
        self.dual_scale = bool(dual_scale)

        self.register_buffer("mean", torch.tensor(eff_mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(eff_std, dtype=torch.float32).view(1, 3, 1, 1))

        self.encoder: EncoderAdapter = _load_encoder_adapter(
            encoder_name,
            encoder=encoder,
            encoder_ckpt=encoder_ckpt,
            tap_layers=tap_layers,
            input_size=self.input_size,
            allow_fallback=allow_fallback,
            fallback_timm=fallback_timm,
        )
        self.backend_name: str = self.encoder.backend_name
        self.using_pretrained_weights: bool = self.encoder.using_pretrained_weights

        # Freeze entire encoder initially & pin to eval()
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        self._unfrozen_blocks: int = 0
        self._unfrozen_modules: List[nn.Module] = []
        self._d_grad_enabled: bool = True

        ch_list = self.encoder.feature_channels
        if not ch_list:
            raise RuntimeError(f"Encoder {self.backend_name} exposed 0 feature taps")
        n_taps = len(ch_list)
        self.heads = nn.ModuleList(
            SpectralNormHead(
                in_ch=c,
                hidden_ch=head_ch,
                downsample=(i >= n_taps // 2 and n_taps >= 2),
                use_ccm=use_ccm,
            )
            for i, c in enumerate(ch_list)
        )

        if self.unfreeze_last_n > 0 and self.unfreeze_after == 0:
            self.unfreeze_last_blocks(self.unfreeze_last_n)

    @property
    def num_scales(self) -> int:
        return len(self.heads) * (2 if self.dual_scale else 1)

    @property
    def unfrozen_blocks(self) -> int:
        return self._unfrozen_blocks

    def _candidate_unfreeze_modules(self, n: int) -> List[nn.Module]:
        if n <= 0:
            return []
        blocks = self.encoder.get_blocks()
        if not blocks:
            return []
        k = min(int(n), len(blocks))
        mods = list(blocks[-k:])
        mods.extend(self.encoder.get_tail_norm_modules())
        return mods

    def unfreeze_last_blocks(self, n: int) -> int:
        """Freeze encoder, then unfreeze the last ``n`` encoder blocks (and tail norm).

        Returns the number of trainable encoder parameter tensors unlocked.
        """
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
            p.grad = None

        mods = self._candidate_unfreeze_modules(n)
        self._unfrozen_modules = mods
        self._unfrozen_blocks = min(max(0, int(n)), len(self.encoder.get_blocks()))

        count = 0
        if mods:
            seen: set[int] = set()
            for mod in mods:
                if self.training:
                    mod.train()
                for p in mod.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        p.requires_grad_(self._d_grad_enabled)
                        count += 1
        return count

    def maybe_unfreeze(
        self,
        it: int,
        opt_d: Optional[torch.optim.Optimizer] = None,
        base_lr: Optional[float] = None,
    ) -> bool:
        """Progressive unfreezing hook called once per step before D forward/backward."""
        if self.unfreeze_last_n <= 0:
            return False
        should_unfreeze = int(it) >= self.unfreeze_after
        changed = False
        if should_unfreeze and self._unfrozen_blocks < self.unfreeze_last_n:
            self.unfreeze_last_blocks(self.unfreeze_last_n)
            changed = True
        elif not should_unfreeze and self._unfrozen_blocks > 0:
            self.unfreeze_last_blocks(0)
            changed = True

        if opt_d is not None and base_lr is not None:
            for pg in opt_d.param_groups:
                if pg.get("group_name") == "d_enc":
                    pg["lr"] = (
                        float(base_lr) * self.encoder_lr_mult
                        if self._unfrozen_blocks > 0
                        else 0.0
                    )
        return changed

    def train(self, mode: bool = True) -> "ProjectedDiscriminator":
        """Put trainable heads (and any unfrozen blocks) in ``mode``; keep frozen encoder in ``eval()``."""
        super().train(mode)
        self.heads.train(mode)
        self.encoder.eval()
        if mode:
            for mod in self._unfrozen_modules:
                mod.train(True)
            for blk in self.encoder.get_blocks():
                if any(p.requires_grad for p in blk.parameters()):
                    blk.train(True)
        return self

    def requires_grad_(self, requires_grad: bool = True) -> "ProjectedDiscriminator":
        """Safely toggle D grads without ever leaking grad into frozen foundation blocks."""
        self._d_grad_enabled = bool(requires_grad)
        for p in self.heads.parameters():
            p.requires_grad_(requires_grad)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if requires_grad and self._unfrozen_modules:
            for mod in self._unfrozen_modules:
                for p in mod.parameters():
                    p.requires_grad_(True)
        return self

    def get_named_subgroups(self) -> Dict[str, List[nn.Module]]:
        """Subgroups exposed to ``FreezeSchedule`` (frozen backbone isolated in ``d_enc``)."""
        sub: Dict[str, List[nn.Module]] = {"d_head": [self.heads]}
        cand = self._candidate_unfreeze_modules(self.unfreeze_last_n) if self.unfreeze_last_n > 0 else []
        if cand:
            sub["d_enc"] = cand
        return sub

    def param_groups(self, base_lr: float) -> List[Dict[str, Any]]:
        """Return tagged optimizer param groups (pre-registering candidate ``d_enc`` params for resume safety)."""
        groups: List[Dict[str, Any]] = [
            {
                "params": list(self.heads.parameters()),
                "lr": float(base_lr),
                "group_name": "d_head",
                "lr_mult": 1.0,
            }
        ]
        if self.unfreeze_last_n > 0:
            seen: set[int] = set()
            enc_params: List[nn.Parameter] = []
            for mod in self._candidate_unfreeze_modules(self.unfreeze_last_n):
                for p in mod.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        enc_params.append(p)
            if enc_params:
                groups.append(
                    {
                        "params": enc_params,
                        "lr": float(base_lr) * self.encoder_lr_mult if self._unfrozen_blocks > 0 else 0.0,
                        "group_name": "d_enc",
                        "lr_mult": self.encoder_lr_mult,
                        "base_lr_mult": self.encoder_lr_mult,
                    }
                )
        return groups

    def _use_stochastic_aug(
        self, x_m11: torch.Tensor, stochastic: Optional[bool] = None
    ) -> bool:
        if stochastic is not None:
            return bool(stochastic)
        # Keep shift jitter & random native crops active during G-step (D.eval() freezes SN only),
        # while staying strictly deterministic under torch.no_grad() or leaf eval inputs.
        return bool(self.training or (torch.is_grad_enabled() and x_m11.requires_grad))

    def preprocess(
        self, x_m11: torch.Tensor, *, resize: bool = True, stochastic: Optional[bool] = None
    ) -> torch.Tensor:
        """RAW RGB ``[-1, 1]`` -> optional reflection shift -> optional resize + channel norm.

        Zero white balance and zero stain/color normalization are applied.
        """
        x01 = (x_m11.clamp(-1.0, 1.0) + 1.0) * 0.5
        if self.shift_jitter > 0 and self._use_stochastic_aug(x_m11, stochastic):
            j = min(self.shift_jitter, x01.shape[-2] - 1, x01.shape[-1] - 1)
            if j > 0:
                dy = int(torch.randint(-j, j + 1, (1,)).item())
                dx = int(torch.randint(-j, j + 1, (1,)).item())
                if dy != 0 or dx != 0:
                    h, w = x01.shape[-2], x01.shape[-1]
                    padded = F.pad(x01, (j, j, j, j), mode="reflect")
                    x01 = padded[..., j + dy : j + dy + h, j + dx : j + dx + w]
        if resize and (x01.shape[-2] != self.input_size or x01.shape[-1] != self.input_size):
            x01 = F.interpolate(
                x01,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        mean = self.mean.to(device=x01.device, dtype=x01.dtype)
        std = self.std.to(device=x01.device, dtype=x01.dtype)
        return (x01 - mean) / std

    def _run_view(self, x_norm: torch.Tensor) -> List[torch.Tensor]:
        need_enc_grad = bool(
            x_norm.requires_grad
            or self._unfrozen_blocks > 0
            or any(p.requires_grad for p in self.encoder.parameters())
        )
        enc_in = x_norm
        if not (torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()):
            p_enc = next(self.encoder.parameters(), None)
            if p_enc is not None and enc_in.dtype != p_enc.dtype:
                enc_in = enc_in.to(dtype=p_enc.dtype)

        with torch.set_grad_enabled(need_enc_grad):
            feats = self.encoder.forward_features(enc_in)

        if len(feats) != len(self.heads):
            raise RuntimeError(
                f"Encoder {self.backend_name} returned {len(feats)} taps, expected {len(self.heads)}"
            )
        return [head(f) for head, f in zip(self.heads, feats)]

    def _extract_native_view(
        self, x_m11: torch.Tensor, *, stochastic: Optional[bool] = None
    ) -> torch.Tensor:
        """Extract a synchronized 1:1 native ``(input_size, input_size)`` crop (zero downsampling)."""
        h, w = int(x_m11.shape[-2]), int(x_m11.shape[-1])
        s = self.input_size
        use_aug = self._use_stochastic_aug(x_m11, stochastic)
        if h > s and w > s:
            if use_aug:
                y0 = int(torch.randint(0, h - s + 1, (1,)).item())
                x0 = int(torch.randint(0, w - s + 1, (1,)).item())
            else:
                y0 = (h - s) // 2
                x0 = (w - s) // 2
            crop = x_m11[..., y0 : y0 + s, x0 : x0 + s]
            return self.preprocess(crop, resize=False, stochastic=use_aug)
        return self.preprocess(x_m11, resize=True, stochastic=use_aug)

    def forward(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        outs_global = self._run_view(self.preprocess(x_m11, resize=True))
        if not self.dual_scale:
            return outs_global
        outs_native = self._run_view(self._extract_native_view(x_m11))
        return outs_global + outs_native


# ----------------------------------------------------------------------------- CombinedDiscriminator & factory
class CombinedDiscriminator(nn.Module):
    """Joint PatchGAN + Projected foundation-feature discriminator (``--d-type both``)."""

    def __init__(
        self,
        patch_disc: nn.Module,
        proj_disc: ProjectedDiscriminator,
    ) -> None:
        super().__init__()
        self.patch_disc = patch_disc
        self.proj_disc = proj_disc

    @property
    def num_scales(self) -> int:
        n_patch = int(getattr(self.patch_disc, "num_scales", 1))
        return n_patch + self.proj_disc.num_scales

    def maybe_unfreeze(
        self,
        it: int,
        opt_d: Optional[torch.optim.Optimizer] = None,
        base_lr: Optional[float] = None,
    ) -> bool:
        return self.proj_disc.maybe_unfreeze(it, opt_d=opt_d, base_lr=base_lr)

    def train(self, mode: bool = True) -> "CombinedDiscriminator":
        super().train(mode)
        self.patch_disc.train(mode)
        self.proj_disc.train(mode)
        return self

    def requires_grad_(self, requires_grad: bool = True) -> "CombinedDiscriminator":
        self.patch_disc.requires_grad_(requires_grad)
        self.proj_disc.requires_grad_(requires_grad)
        return self

    def get_named_subgroups(self) -> Dict[str, List[nn.Module]]:
        sub: Dict[str, List[nn.Module]] = {
            "d_patch": [self.patch_disc],
            "d_proj": [self.proj_disc.heads],
        }
        proj_sub = self.proj_disc.get_named_subgroups()
        if "d_enc" in proj_sub:
            sub["d_enc"] = proj_sub["d_enc"]
        return sub

    def param_groups(self, base_lr: float) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = [
            {
                "params": list(self.patch_disc.parameters()),
                "lr": float(base_lr),
                "group_name": "d_patch",
                "lr_mult": 1.0,
            }
        ]
        for pg in self.proj_disc.param_groups(base_lr):
            if pg.get("group_name") == "d_head":
                pg = dict(pg)
                pg["group_name"] = "d_proj"
            groups.append(pg)
        return groups

    def forward(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        p_out = self.patch_disc(x_m11)
        p_list = [p_out] if isinstance(p_out, torch.Tensor) else list(p_out)
        proj_list = self.proj_disc(x_m11)
        return p_list + proj_list


def build_discriminator(
    d_type: str = "patch",
    *,
    ndf: int = 64,
    d_scales: int = 2,
    proj_backbone: Optional[str] = None,
    proj_encoder: Optional[nn.Module] = None,
    proj_encoder_ckpt: Optional[Union[str, Path]] = None,
    proj_head_ch: int = 128,
    proj_input_size: int = 224,
    proj_unfreeze_last_n: int = 0,
    proj_unfreeze_after: int = 0,
    proj_encoder_lr_mult: float = 0.1,
    proj_allow_fallback: bool = True,
    proj_use_ccm: bool = True,
    proj_shift_jitter: int = 0,
    dual_scale: bool = False,
) -> nn.Module:
    """Factory supporting ``--d-type {patch,projected_kaiko,projected_phikon,both}``.

    Anti-Goodhart default: ``projected_kaiko`` and ``both`` default to the orthogonal
    ``kaiko_vitb8`` encoder (unless ``proj_backbone`` overrides it) so tournament
    candidates do not train against the holdout ``KID_PhikonV2`` judge.
    """
    mode = str(d_type or "patch").strip().lower()
    if mode == "patch":
        return MultiScalePatchDiscriminator(ndf=ndf, num_scales=d_scales)

    if mode == "projected_phikon":
        backbone = proj_backbone or DEFAULT_PHIKON_V2_ID
        return ProjectedDiscriminator(
            encoder_name=backbone,
            encoder=proj_encoder,
            encoder_ckpt=proj_encoder_ckpt,
            head_ch=proj_head_ch,
            input_size=proj_input_size,
            unfreeze_last_n=proj_unfreeze_last_n,
            unfreeze_after=proj_unfreeze_after,
            encoder_lr_mult=proj_encoder_lr_mult,
            allow_fallback=proj_allow_fallback,
            use_ccm=proj_use_ccm,
            shift_jitter=proj_shift_jitter,
            dual_scale=dual_scale,
        )

    if mode == "projected_kaiko":
        backbone = proj_backbone or DEFAULT_ORTHOGONAL_BACKBONE
        return ProjectedDiscriminator(
            encoder_name=backbone,
            encoder=proj_encoder,
            encoder_ckpt=proj_encoder_ckpt,
            head_ch=proj_head_ch,
            input_size=proj_input_size,
            unfreeze_last_n=proj_unfreeze_last_n,
            unfreeze_after=proj_unfreeze_after,
            encoder_lr_mult=proj_encoder_lr_mult,
            allow_fallback=proj_allow_fallback,
            use_ccm=proj_use_ccm,
            shift_jitter=proj_shift_jitter,
            dual_scale=dual_scale,
        )

    if mode == "both":
        backbone = proj_backbone or DEFAULT_ORTHOGONAL_BACKBONE
        patch_d = MultiScalePatchDiscriminator(ndf=ndf, num_scales=d_scales)
        proj_d = ProjectedDiscriminator(
            encoder_name=backbone,
            encoder=proj_encoder,
            encoder_ckpt=proj_encoder_ckpt,
            head_ch=proj_head_ch,
            input_size=proj_input_size,
            unfreeze_last_n=proj_unfreeze_last_n,
            unfreeze_after=proj_unfreeze_after,
            encoder_lr_mult=proj_encoder_lr_mult,
            allow_fallback=proj_allow_fallback,
            use_ccm=proj_use_ccm,
            shift_jitter=proj_shift_jitter,
            dual_scale=dual_scale,
        )
        return CombinedDiscriminator(patch_d, proj_d)

    raise ValueError(
        f"Unsupported --d-type={d_type!r}; expected one of {SUPPORTED_D_TYPES}"
    )
