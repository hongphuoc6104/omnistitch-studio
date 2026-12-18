"""End-to-end HTTP and security verification for the minimalist single-frame Virtual H&E Web App."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import tifffile
import torch

from unpaired_virtual_he.blending import save_safe_state_dict
from unpaired_virtual_he.models import ResnetGenerator
from unpaired_virtual_he.webapp import VirtualHeWebAppConfig, create_server

torch.set_num_threads(4)
os.environ["VIRTUAL_HE_WEB_QUIET"] = "1"


class TestVirtualHeWebAppE2E(unittest.TestCase):
    tmp_dir = None
    server = None
    thread = None
    base_url = ""
    cfg = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory(prefix="vhe_webapp_e2e_")
        root = Path(cls.tmp_dir.name)
        weights_dir = root / "weights"
        runtime_dir = root / "runtime_outputs"
        samples_dir = root / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        # Save lightweight Zero-RCE ResNet checkpoints for fast deterministic E2E testing
        torch.manual_seed(2026)
        gen_small = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        save_safe_state_dict(gen_small.state_dict(), weights_dir / "10x" / "10x_blended_u18_deployed.safe.pth")
        save_safe_state_dict(gen_small.state_dict(), weights_dir / "4x" / "4x_blended_tail_v56_deployed.safe.pth")

        rng = np.random.default_rng(2026)
        s10 = np.full((96, 96, 3), 218, dtype=np.uint8)
        s10[20:76, 20:76] = rng.integers(100, 165, size=(56, 56, 3), dtype=np.uint8)
        s10_p = samples_dir / "sample_10x.png"
        Image.fromarray(s10, mode="RGB").save(str(s10_p))

        s4 = np.full((96, 96, 3), 210, dtype=np.uint8)
        s4[16:80, 16:80] = rng.integers(95, 160, size=(64, 64, 3), dtype=np.uint8)
        s4_p = samples_dir / "sample_4x.png"
        Image.fromarray(s4, mode="RGB").save(str(s4_p))

        cls.cfg = VirtualHeWebAppConfig(
            workspace_root=root,
            weights_dir=weights_dir,
            runtime_out_dir=runtime_dir,
            samples=[
                {"id": "demo_10x", "title": "10× Demo", "mag": "10X", "input_path": str(s10_p)},
                {"id": "demo_4x", "title": "4× Demo", "mag": "4X", "input_path": str(s4_p)},
            ],
        )
        cls.server = create_server("127.0.0.1", 0, config=cls.cfg)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.server is not None:
            cls.server.shutdown()
            cls.server.server_close()
        if cls.thread is not None:
            cls.thread.join(timeout=3.0)
        if cls.tmp_dir is not None:
            cls.tmp_dir.cleanup()

    def _get_json(self, path: str, headers: dict | None = None) -> tuple[int, dict, dict]:
        req = urllib.request.Request(self.base_url + path, method="GET", headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8")), dict(exc.headers)

    def _post_json(self, path: str, payload: dict, headers: dict | None = None) -> tuple[int, dict, dict]:
        raw = json.dumps(payload).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(self.base_url + path, data=raw, method="POST", headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8")), dict(exc.headers)

    def test_01_health_samples_and_pure_ui_assets(self) -> None:
        st, data, hdrs = self._get_json("/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(data["ok"])
        self.assertTrue(data["weights_ready"]["10X"])
        self.assertTrue(data["weights_ready"]["4X"])
        self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(hdrs.get("X-Frame-Options"), "SAMEORIGIN")

        st_s, s_data, _ = self._get_json("/api/samples")
        self.assertEqual(st_s, 200)
        self.assertEqual(len(s_data["samples"]), 2)

        forbidden_re = re.compile(r"guard-box|guardCheck|Beer|Lambert|NNLS|Lọc bụi|vòng bụi|nón màu", re.IGNORECASE)
        for route in ("/", "/styles.css", "/app.js"):
            with urllib.request.urlopen(self.base_url + route, timeout=10) as resp:
                body = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIsNone(forbidden_re.search(body))

    def test_02_live_sample_and_tiff_upload_inference(self) -> None:
        st, data, _ = self._post_json("/api/stain_sample", {"sample_id": "demo_10x"})
        self.assertEqual(st, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["blend_mode"], "Trộn toàn mạng 10×")
        self.assertEqual(data["metrics"]["width_px"], 96)

        with urllib.request.urlopen(self.base_url + data["he_url"], timeout=10) as im_resp:
            raw = im_resp.read()
            self.assertEqual(im_resp.status, 200)
            self.assertTrue(raw.startswith(b"\x89PNG"))

        synth = np.full((64, 64, 3), 215, dtype=np.uint8)
        synth[12:52, 12:52] = 128
        buf = io.BytesIO()
        tifffile.imwrite(buf, synth)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        st_u, u_data, _ = self._post_json(
            "/api/upload_stain",
            {"filename": "frame_4x.tif", "mag": "4X", "image_base64": b64},
        )
        self.assertEqual(st_u, 200)
        self.assertEqual(u_data["blend_mode"], "Trộn tầng cuối 4×")

    def test_03_security_traversal_source_block_symlink_cors_and_ram_cap(self) -> None:
        # Path traversal
        st, data, _ = self._get_json("/api/image?path=../../etc/passwd")
        self.assertEqual(st, 403)
        self.assertFalse(data["ok"])

        # Source code file inside workspace blocked
        py_file = self.cfg.workspace_root / "secret_script.py"
        py_file.write_text("print('hidden')", encoding="utf-8")
        st_py, _, _ = self._get_json(f"/api/image?path={py_file}")
        self.assertEqual(st_py, 403)

        # Symlink escape blocked
        sym = self.cfg.workspace_root / "escape.png"
        sym.symlink_to("/etc/hosts")
        try:
            st_sym, _, _ = self._get_json(f"/api/image?path={sym}")
            self.assertEqual(st_sym, 403)
        finally:
            sym.unlink(missing_ok=True)

        # Cross-origin rejected, same-origin accepted
        st_co, _, _ = self._post_json(
            "/api/stain_sample",
            {"sample_id": "demo_10x"},
            headers={"Origin": "https://evil.example.org"},
        )
        self.assertEqual(st_co, 403)

        st_so, _, hdrs_so = self._post_json(
            "/api/stain_sample",
            {"sample_id": "demo_10x"},
            headers={"Origin": self.base_url},
        )
        self.assertEqual(st_so, 200)
        self.assertEqual(hdrs_so.get("Access-Control-Allow-Origin"), self.base_url)

        # 128 MiB decoded TIFF bomb rejected cleanly without allocating 300 MB
        header = struct.pack("<2sHI", b"II", 42, 8)
        entries = [
            (256, 4, 1, 10000),
            (257, 4, 1, 10000),
            (258, 3, 1, 8),
            (262, 3, 1, 2),
            (273, 4, 1, 128),
            (277, 3, 1, 3),
            (278, 4, 1, 10000),
            (279, 4, 1, 300_000_000),
        ]
        ifd = struct.pack("<H", len(entries))
        for tag, typ, cnt, val in entries:
            ifd += struct.pack("<HHII", tag, typ, cnt, val)
        ifd += struct.pack("<I", 0)
        fake_tif = header + ifd + b"\x00" * 64
        st_bomb, bomb_data, _ = self._post_json(
            "/api/upload_stain",
            {
                "filename": "huge.tif",
                "mag": "10X",
                "image_base64": base64.b64encode(fake_tif).decode("ascii"),
            },
        )
        self.assertEqual(st_bomb, 400)
        self.assertFalse(bomb_data["ok"])


if __name__ == "__main__":
    unittest.main()
