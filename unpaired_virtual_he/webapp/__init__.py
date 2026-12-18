"""Minimalist big-font single-frame Virtual H&E Preview Web App (4x & 10x)."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ALLOWED_IMAGE_EXTS": (".app", "ALLOWED_IMAGE_EXTS"),
    "MAX_JSON_REQUEST_BYTES": (".app", "MAX_JSON_REQUEST_BYTES"),
    "MAX_UPLOAD_REQUEST_BYTES": (".app", "MAX_UPLOAD_REQUEST_BYTES"),
    "MAX_DECODED_IMAGE_BYTES": (".app", "MAX_DECODED_IMAGE_BYTES"),
    "SafeModelRegistry": (".app", "SafeModelRegistry"),
    "VirtualHeWebAppConfig": (".app", "VirtualHeWebAppConfig"),
    "_contained_path": (".app", "_contained_path"),
    "_decode_rgb_u8_bounded": (".app", "_decode_rgb_u8_bounded"),
    "_same_origin_cors_value": (".app", "_same_origin_cors_value"),
    "create_server": (".app", "create_server"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_rel, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_rel, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))

