#!/usr/bin/env python3
"""Minimalist big-font single-frame Virtual H&E Preview Web App (4x & 10x).

Pure Stage-Selective Weight Blending implementation (zero post-inference filtering):
- Accepts unstained brightfield frames at 4x (2.125 um/px) or 10x (0.85 um/px)
  (.tif, .tiff, .png, .jpg, .jpeg, .bmp).
- Loads blended ResNet-9 checkpoints via Zero-RCE ``torch.load(..., weights_only=True)``.
- Runs pure raw cosine-windowed tiled inference (``infer_tiled_raw``).
- Computes native 1:1 sensor-crop Laplacian variance ``Var(∇²I)`` and open-glass chroma error.
- Enforces path containment (``_contained_path`` with pre-resolve symlink rejection),
  ``O_NOFOLLOW`` file reading, ``/api/image`` image-extension allowlist (blocking source code),
  strict same-origin CORS (``_same_origin_cors_value``), and payload/RAM bounds
  (64 MiB JSON, 256 MiB upload, 128 MiB decoded image).
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse

import numpy as np
from PIL import Image
import tifffile
import torch

from ..blending.weight_blending import build_generator_from_state_dict, load_safe_state_dict
from ..inference.tiled_infer import compute_native_frame_metrics, infer_tiled_raw
from ..models.resnet_generator import ResnetGenerator

ALLOWED_IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
MAX_JSON_REQUEST_BYTES = 64 * 1024 * 1024       # 64 MiB
MAX_UPLOAD_REQUEST_BYTES = 256 * 1024 * 1024    # 256 MiB
MAX_DECODED_IMAGE_BYTES = 128 * 1024 * 1024     # 128 MiB

WEBAPP_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEBAPP_DIR / "static"
DEFAULT_WEIGHTS_ARCHIVE = Path.home() / "Desktop" / "CTU_P" / "weights_archive" / "paper_nckh_unpaired_he"


@dataclass
class VirtualHeWebAppConfig:
    """Runtime paths and sample catalog for the single-frame preview web application."""

    workspace_root: Path = field(default_factory=lambda: WEBAPP_DIR.parents[1])
    weights_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("VIRTUAL_HE_WEIGHTS_DIR", str(DEFAULT_WEIGHTS_ARCHIVE)))
    )
    runtime_out_dir: Path = field(default_factory=lambda: WEBAPP_DIR / "runtime_outputs")
    static_dir: Path = field(default_factory=lambda: STATIC_DIR)
    samples: List[Dict[str, Any]] = field(default_factory=list)

    def checkpoint_by_mag(self) -> Dict[str, Path]:
        return {
            "10X": self.weights_dir / "10x" / "10x_blended_u18_deployed.safe.pth",
            "4X": self.weights_dir / "4x" / "4x_blended_tail_v56_deployed.safe.pth",
        }

    def allowed_image_roots(self) -> Tuple[Path, ...]:
        return (self.workspace_root, self.runtime_out_dir)


def _contained_path(raw_path: str, allowed_roots: Tuple[Path, ...]) -> Path:
    """Resolve ``raw_path`` inside ``allowed_roots`` with pre-resolve symlink & traversal checks."""
    if not raw_path or "\x00" in raw_path:
        raise PermissionError("Empty path or invalid null byte.")
    decoded_once = urllib.parse.unquote(raw_path)
    if "\x00" in decoded_once:
        raise PermissionError("Path contains null byte after URL decoding.")
    for variant in (raw_path, decoded_once):
        norm_v = variant.replace("\\", "/")
        if ".." in Path(norm_v).parts:
            raise PermissionError("Access denied: directory traversal ('..') detected.")

    norm_str = raw_path.replace("\\", "/")
    candidate = Path(norm_str)
    if not candidate.is_absolute():
        candidate = allowed_roots[0] / candidate
    lex_candidate = Path(os.path.abspath(str(candidate)))

    matched_root_lex: Optional[Path] = None
    for root in allowed_roots:
        root_lex = Path(os.path.abspath(str(root)))
        if lex_candidate == root_lex or root_lex in lex_candidate.parents:
            matched_root_lex = root_lex
            break
    if matched_root_lex is None:
        if lex_candidate.is_symlink():
            raise PermissionError("Access denied: symlink outside allowed root.")
        raise PermissionError("Access denied: path outside allowed workspace.")

    cur = lex_candidate
    while True:
        if cur.is_symlink():
            raise PermissionError(f"Access denied: symlink component rejected ({cur.name}).")
        if cur == matched_root_lex or cur == cur.parent:
            break
        cur = cur.parent

    resolved = lex_candidate.resolve(strict=False)
    for root in allowed_roots:
        root_res = root.resolve(strict=False)
        if resolved == root_res or root_res in resolved.parents:
            return resolved
    raise PermissionError("Access denied: resolved path escapes allowed workspace.")


def _read_regular_file_nofollow(path: Path, max_bytes: int) -> bytes:
    """Read a regular file with O_NOFOLLOW to prevent TOCTOU symlink swaps."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not os.path.isfile(path) or st.st_size > max_bytes:
            raise OverflowError("File size exceeds safety limit.")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OverflowError("File read exceeds safety limit.")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _same_origin_cors_value(headers: Any) -> Optional[str]:
    """Return Origin only when it strictly matches the request Host header."""
    origin = headers.get("Origin")
    host = headers.get("Host")
    if not origin or not host:
        return None
    parsed = urllib.parse.urlparse(origin)
    if parsed.scheme not in ("http", "https"):
        return None
    if parsed.netloc.lower() == host.strip().lower():
        return origin
    return None


def _decode_rgb_u8_bounded(raw_bytes: bytes, ext: str) -> np.ndarray:
    """Decode image bytes into uint8 RGB (H, W, 3) while enforcing <= 128 MiB decoded RAM."""
    ext_l = ext.lower()
    if ext_l not in ALLOWED_IMAGE_EXTS:
        raise ValueError(f"Unsupported image extension {ext!r}.")
    if len(raw_bytes) > MAX_UPLOAD_REQUEST_BYTES:
        raise ValueError("Uploaded file exceeds 256 MiB safety cap.")

    if ext_l in (".tif", ".tiff"):
        with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tf:
            page = tf.pages[0]
            shape = page.shape
            if len(shape) < 2:
                raise ValueError(f"Invalid TIFF shape: {shape}")
            est_bytes = math.prod(int(d) for d in shape) * int(page.dtype.itemsize)
            if est_bytes <= 0 or est_bytes > MAX_DECODED_IMAGE_BYTES:
                raise ValueError("Decoded TIFF exceeds 128 MiB safety cap.")
            arr = page.asarray()
    else:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                w, h = im.size
                if w <= 0 or h <= 0 or (w * h * 4) > MAX_DECODED_IMAGE_BYTES:
                    raise ValueError("Decoded image exceeds 128 MiB safety cap.")
                arr = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
        except Image.DecompressionBombError as exc:
            raise ValueError("Image exceeds safe decompression bounds.") from exc

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported image channel layout: {arr.shape}")

    if arr.dtype == np.uint16:
        arr = (arr.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        if arr_f.size > 0 and float(arr_f.max()) <= 1.05:
            arr_f = arr_f * 255.0
        arr = arr_f.clip(0, 255).astype(np.uint8)

    if arr.nbytes > MAX_DECODED_IMAGE_BYTES:
        raise ValueError("Decoded RGB array exceeds 128 MiB safety cap.")
    return np.ascontiguousarray(np.array(arr, dtype=np.uint8, copy=True))


class SafeModelRegistry:
    """Thread-safe lazy Zero-RCE generator cache using ``torch.load(..., weights_only=True)``."""

    def __init__(self, config: VirtualHeWebAppConfig, device: str = "cpu") -> None:
        self._config = config
        self._device = torch.device(device)
        self._lock = threading.Lock()
        self._models: Dict[str, ResnetGenerator] = {}

    def get(self, mag: str) -> ResnetGenerator:
        mag_u = str(mag).strip().upper()
        ckpts = self._config.checkpoint_by_mag()
        if mag_u not in ckpts:
            raise ValueError(f"Invalid magnification {mag!r}; expected '4X' or '10X'.")
        with self._lock:
            if mag_u in self._models:
                return self._models[mag_u]
            ckpt_path = ckpts[mag_u]
            contained = _contained_path(str(ckpt_path), (self._config.weights_dir,))
            if not contained.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {contained}")
            sd = load_safe_state_dict(contained, allow_legacy_pickle=False)
            gen = build_generator_from_state_dict(sd, device=self._device)
            self._models[mag_u] = gen
            return gen


def _blend_mode_label(mag: str) -> str:
    return "Trộn tầng cuối 4×" if str(mag).upper() == "4X" else "Trộn toàn mạng 10×"


def _make_handler_class(config: VirtualHeWebAppConfig, registry: SafeModelRegistry) -> type[BaseHTTPRequestHandler]:
    class VirtualHeRequestHandler(BaseHTTPRequestHandler):
        server_version = "CTU-VirtualHE/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("VIRTUAL_HE_WEB_QUIET") == "1":
                return
            super().log_message(fmt, *args)

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
                "script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'self'",
            )
            cors = _same_origin_cors_value(self.headers)
            if cors:
                self.send_header("Access-Control-Allow-Origin", cors)
                self.send_header("Vary", "Origin")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, data: bytes, ctype: str, download_name: Optional[str] = None) -> None:
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if download_name:
                safe = Path(download_name).name.replace('"', "").replace("\r", "").replace("\n", "")
                self.send_header("Content-Disposition", f'inline; filename="{safe}"')
            self.end_headers()
            self.wfile.write(data)

        def _save_runtime_png(self, rgb_u8: np.ndarray, prefix: str) -> str:
            config.runtime_out_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(rgb_u8.tobytes()).hexdigest()[:12]
            out_path = _contained_path(str(config.runtime_out_dir / f"{prefix}_{digest}.png"), (config.runtime_out_dir,))
            Image.fromarray(rgb_u8, mode="RGB").save(str(out_path), format="PNG", optimize=False)
            return str(out_path)

        def do_OPTIONS(self) -> None:
            if self.headers.get("Origin") and not _same_origin_cors_value(self.headers):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected."})
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_security_headers()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                ckpts = config.checkpoint_by_mag()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "CTU_Virtual_HE_Unpaired_2026",
                        "scope": "single_frame_brightfield_4x_10x",
                        "weights_ready": {mag: p.is_file() for mag, p in ckpts.items()},
                    },
                )
                return

            if path == "/api/samples":
                available: List[Dict[str, Any]] = []
                for item in config.samples:
                    try:
                        p_in = _contained_path(str(item["input_path"]), config.allowed_image_roots())
                        if p_in.is_file():
                            available.append(item)
                    except PermissionError:
                        continue
                self._send_json(HTTPStatus.OK, {"ok": True, "samples": available})
                return

            if path == "/api/image":
                qs = urllib.parse.parse_qs(parsed.query)
                raw_p = (qs.get("path") or [""])[0]
                try:
                    target = _contained_path(raw_p, config.allowed_image_roots())
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
                    return

                if Path(raw_p).suffix.lower() not in ALLOWED_IMAGE_EXTS or target.suffix.lower() not in ALLOWED_IMAGE_EXTS:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Only image formats are served."})
                    return
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Requested image not found."})
                    return
                try:
                    data = _read_regular_file_nofollow(target, MAX_UPLOAD_REQUEST_BYTES)
                except OSError:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Unsafe file read rejected."})
                    return
                except OverflowError:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "File exceeds 256 MiB."})
                    return

                ext = target.suffix.lower()
                if ext in (".tif", ".tiff"):
                    rgb = _decode_rgb_u8_bounded(data, ext)
                    buf = io.BytesIO()
                    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
                    self._send_bytes(HTTPStatus.OK, buf.getvalue(), "image/png", target.stem + ".png")
                    return
                mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".bmp": "image/bmp"}[ext]
                self._send_bytes(HTTPStatus.OK, data, mime, target.name)
                return

            static_map = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "application/javascript; charset=utf-8"),
            }
            if path in static_map:
                fname, ctype = static_map[path]
                fpath = _contained_path(str(config.static_dir / fname), (config.static_dir,))
                if not fpath.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Static asset missing."})
                    return
                self._send_bytes(HTTPStatus.OK, fpath.read_bytes(), ctype)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Route not found."})

        def do_POST(self) -> None:
            if self.headers.get("Origin") and not _same_origin_cors_value(self.headers):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin POST rejected."})
                return

            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                content_len = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length."})
                return
            if content_len <= 0 or content_len > MAX_JSON_REQUEST_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "JSON exceeds 64 MiB."})
                return

            try:
                body = json.loads(self.rfile.read(content_len).decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Malformed JSON payload."})
                return

            if path == "/api/stain_sample":
                sample_id = str(body.get("sample_id") or "").strip()
                sample = next((s for s in config.samples if s["id"] == sample_id), None)
                if sample is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown sample_id."})
                    return
                try:
                    p_in = _contained_path(str(sample["input_path"]), config.allowed_image_roots())
                    in_u8 = _decode_rgb_u8_bounded(_read_regular_file_nofollow(p_in, MAX_UPLOAD_REQUEST_BYTES), p_in.suffix)
                    mag = str(sample["mag"]).upper()
                    gen = registry.get(mag)
                    t0 = time.perf_counter()
                    he_u8 = infer_tiled_raw(gen, in_u8, tile=512, overlap=64, device="cpu", blend="cosine")
                    elapsed_s = time.perf_counter() - t0
                    he_path = self._save_runtime_png(he_u8, f"he_{mag.lower()}")
                    metrics = compute_native_frame_metrics(in_u8, he_u8)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "sample_id": sample["id"],
                            "mag": mag,
                            "blend_mode": _blend_mode_label(mag),
                            "execution_mode": "live_pytorch_cpu_raw_blend",
                            "elapsed_sec": round(elapsed_s, 3),
                            "input_url": "/api/image?path=" + urllib.parse.quote(str(p_in)),
                            "he_url": "/api/image?path=" + urllib.parse.quote(he_path),
                            "metrics": metrics,
                        },
                    )
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if path == "/api/upload_stain":
                filename = Path(str(body.get("filename") or "uploaded.png")).name
                mag = str(body.get("mag") or "10X").strip().upper()
                b64_data = str(body.get("image_base64") or "")
                if mag not in ("4X", "10X"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Magnification must be 4X or 10X."})
                    return
                ext = Path(filename).suffix.lower()
                if ext not in ALLOWED_IMAGE_EXTS:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Unsupported image format."})
                    return
                if "," in b64_data and b64_data.startswith("data:"):
                    b64_data = b64_data.split(",", 1)[1]
                try:
                    raw_bytes = base64.b64decode(b64_data, validate=True)
                    in_u8 = _decode_rgb_u8_bounded(raw_bytes, ext)
                    if in_u8.shape[0] * in_u8.shape[1] > 4096 * 2304:
                        raise ValueError("Uploaded image exceeds single 4K frame bound (4096x2304).")
                    gen = registry.get(mag)
                    t0 = time.perf_counter()
                    he_u8 = infer_tiled_raw(gen, in_u8, tile=512, overlap=64, device="cpu", blend="cosine")
                    elapsed_s = time.perf_counter() - t0
                    in_path = self._save_runtime_png(in_u8, f"in_upload_{mag.lower()}")
                    he_path = self._save_runtime_png(he_u8, f"he_upload_{mag.lower()}")
                    metrics = compute_native_frame_metrics(in_u8, he_u8)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "filename": filename,
                            "mag": mag,
                            "blend_mode": _blend_mode_label(mag),
                            "execution_mode": "live_pytorch_cpu_raw_blend",
                            "elapsed_sec": round(elapsed_s, 3),
                            "input_url": "/api/image?path=" + urllib.parse.quote(in_path),
                            "he_url": "/api/image?path=" + urllib.parse.quote(he_path),
                            "metrics": metrics,
                        },
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Endpoint not found."})

    return VirtualHeRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8096,
    config: Optional[VirtualHeWebAppConfig] = None,
) -> ThreadingHTTPServer:
    """Create a configured single-frame Virtual H&E HTTP server."""
    cfg = config or VirtualHeWebAppConfig()
    reg = SafeModelRegistry(cfg, device="cpu")
    handler_cls = _make_handler_class(cfg, reg)
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run single-frame Virtual H&E Preview Web App.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--weights-dir", default=str(DEFAULT_WEIGHTS_ARCHIVE))
    args = ap.parse_args(argv)

    cfg = VirtualHeWebAppConfig(weights_dir=Path(args.weights_dir))
    srv = create_server(args.host, args.port, config=cfg)
    print(f"[Virtual-HE] Listening at http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
