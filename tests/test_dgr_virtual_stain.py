"""
test_dgr_virtual_stain.py — Unit Tests cho module DGR Virtual Staining trong OmniStitch Studio.
Kiểm thử trạm 2 (Empirical Testing) và trạm 4 (AST assertion integrity).
"""

import http.client
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

import cv2
import numpy as np

import server
from backend.dgr_virtual_stain import (
    DGRVirtualStainer,
    _fast_histology_stain_fallback,
    export_stained_wsi,
    get_default_stainer,
    stain_region_on_demand,
)
from backend.project_schemas import (
    CropRegion,
    CropSettings,
    ProjectLayer,
    ProjectState,
    matrix_translate,
)


class TestDGRVirtualStainModule(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = self.temp_dir.name

        # Tạo ảnh giả lập autofluorescence / brightfield thô
        self.raw_img = np.zeros((200, 200, 3), dtype=np.uint8)
        # Nền sáng
        self.raw_img[:, :] = [245, 245, 245]
        # Vùng mô (đậm màu)
        self.raw_img[40:160, 40:160] = [80, 100, 90]
        # Nhân tế bào (rất đậm)
        cv2.circle(self.raw_img, (100, 100), 20, (30, 40, 35), -1)

        self.img_path = os.path.join(self.root, "sample_raw.png")
        cv2.imwrite(self.img_path, cv2.cvtColor(self.raw_img, cv2.COLOR_RGB2BGR))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_stainer_initialization_and_fallback(self):
        """Kiểm tra khởi tạo stainer và cơ chế fallback khi không có GPU/torch."""
        stainer = DGRVirtualStainer(use_fallback=True)
        self.assertTrue(stainer.use_fallback)
        self.assertEqual(stainer.device, "cpu")
        self.assertEqual(stainer.model_name, "DGR-AF2HE")

        singleton_stainer = get_default_stainer()
        self.assertIsNotNone(singleton_stainer)
        self.assertEqual(singleton_stainer.model_name, "DGR-AF2HE")

    def test_stain_patch_dimensions_and_padding(self):
        """Kiểm tra stain_patch với kích thước chuẩn và kích thước lẻ (cần reflection pad)."""
        stainer = DGRVirtualStainer(use_fallback=True)

        # 1. Kích thước chuẩn chia hết cho 4
        patch_standard = np.full((128, 128, 3), 100, dtype=np.uint8)
        out_standard = stainer.stain_patch(patch_standard)
        self.assertEqual(out_standard.shape, (128, 128, 3))
        self.assertEqual(out_standard.dtype, np.uint8)

        # 2. Kích thước lẻ (127 x 99)
        patch_odd = np.full((127, 99, 3), 100, dtype=np.uint8)
        out_odd = stainer.stain_patch(patch_odd)
        self.assertEqual(out_odd.shape, (127, 99, 3))
        self.assertEqual(out_odd.dtype, np.uint8)

        # 3. Patch rỗng
        empty_patch = np.zeros((0, 0, 3), dtype=np.uint8)
        out_empty = stainer.stain_patch(empty_patch)
        self.assertEqual(out_empty.size, 0)

    def test_stain_fidelity_and_he_colors(self):
        """Kiểm tra tính bảo toàn sắc độ H&E (nhân xanh tím, bào tương hồng)."""
        stainer = DGRVirtualStainer(use_fallback=True)
        stained = stainer.stain_patch(self.raw_img)

        self.assertEqual(stained.shape, self.raw_img.shape)
        # Kiểm tra điểm nhân tế bào (100, 100) có đặc trưng tím đậm (Hematoxylin: B > G)
        nuclei_pixel = stained[100, 100]  # RGB
        self.assertGreater(nuclei_pixel[2], nuclei_pixel[1], "Nhân phải có sắc tím Hematoxylin (B > G)")

        # Kiểm tra nền kính rỗng (10, 10) sáng tự nhiên
        bg_pixel = stained[10, 10]
        self.assertGreater(int(bg_pixel[0]), 230, "Nền kính phải giữ sắc sáng quang học")

    def test_stain_region_on_demand(self):
        """Kiểm tra trích xuất và nhuộm vùng on-demand với layer và tọa độ world."""
        layer = ProjectLayer(
            id="layer_01",
            sourceId="sample_raw.png",
            sourceWidth=200,
            sourceHeight=200,
            sourceToWorld=matrix_translate(50, 50),
            sourcePath=self.img_path
        )

        stainer = DGRVirtualStainer(use_fallback=True)
        # World coordinates bao quanh vùng (70, 70) đến (150, 150)
        points_world = [[70.0, 70.0], [150.0, 70.0], [150.0, 150.0], [70.0, 150.0]]

        res = stain_region_on_demand(
            layer=layer,
            points_world=points_world,
            shape_type="rectangle",
            max_pixels=1000000,
            workspace_root=self.root,
            stainer=stainer
        )

        self.assertIn("png_bytes", res)
        self.assertGreater(len(res["png_bytes"]), 0)
        self.assertGreater(res["width"], 0)
        self.assertGreater(res["height"], 0)
        self.assertGreaterEqual(res["inference_time_ms"], 0.0)

        # Kiểm tra decode lại ảnh kết quả
        decoded = cv2.imdecode(np.frombuffer(res["png_bytes"], np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[2], 4, "Output phải có 4 kênh RGBA để giữ độ trong suốt viền")

    def test_export_stained_wsi_streaming(self):
        """Kiểm tra pipeline xuất WSI nhuộm ảo qua cơ chế memmap tiled streaming (chống OOM)."""
        layer = ProjectLayer(
            id="layer_export",
            sourceId="sample_raw.png",
            sourceWidth=200,
            sourceHeight=200,
            sourceToWorld=matrix_translate(0, 0),
            sourcePath=self.img_path
        )
        crop = CropRegion(pointsWorld=[[0, 0], [200, 0], [200, 200], [0, 200]])
        proj = ProjectState(
            id="proj_stained_export",
            folderName="proj_stained_export",
            layers=[layer],
            cropRegion=crop,
            cropSettings=CropSettings(trimOutputBounds=True)
        )

        out_dir = os.path.join(self.root, "wsi_out")
        stainer = DGRVirtualStainer(use_fallback=True)

        progress_records = []
        def on_progress(percent, msg):
            progress_records.append((percent, msg))

        res = export_stained_wsi(
            project=proj,
            output_dir=out_dir,
            workspace_root=self.root,
            output_name="test_stained_slide",
            background_mode="white",
            progress_callback=on_progress,
            tile_size=64,
            stainer=stainer,
            target_ext="tif"
        )

        self.assertIn("outputFile", res)
        self.assertTrue(os.path.isfile(res["outputFile"]), "File BigTIFF kết xuất phải tồn tại trên đĩa")
        self.assertGreater(len(progress_records), 0, "Tiến trình streaming phải cập nhật callback")

        # Kiểm tra metadata companion file
        if res.get("metadataFile"):
            meta_path = os.path.join(out_dir, res["metadataFile"])
            self.assertTrue(os.path.isfile(meta_path))
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertIn("virtualStain", meta)
            self.assertTrue(meta["virtualStain"]["applied"])
            self.assertEqual(meta["virtualStain"]["model"], "DGR-AF2HE")


class TestDGRServerEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(server.DATA_DIR, exist_ok=True)
        cls.temp_dir = tempfile.TemporaryDirectory(dir=server.DATA_DIR)
        cls.root = cls.temp_dir.name

        # Tạo ảnh mẫu
        raw_img = np.full((150, 150, 3), 120, dtype=np.uint8)
        cv2.circle(raw_img, (75, 75), 30, (40, 50, 45), -1)
        cls.img_path = os.path.join(cls.root, "endpoint_raw.png")
        cv2.imwrite(cls.img_path, cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR))

        # Dọn dẹp project file cũ nếu có để tránh conflict revision
        from backend.project_store import get_project_file_path, save_project
        p_path = get_project_file_path("proj_ai_test")
        if os.path.exists(p_path):
            os.remove(p_path)

        layer = ProjectLayer(
            id="layer_ep",
            sourceId="endpoint_raw.png",
            sourceWidth=150,
            sourceHeight=150,
            sourceToWorld=matrix_translate(0, 0),
            sourcePath=cls.img_path
        )
        crop = CropRegion(pointsWorld=[[0, 0], [150, 0], [150, 150], [0, 150]])
        cls.project = ProjectState(
            id="proj_ai_test",
            folderName="proj_ai_test",
            layers=[layer],
            cropRegion=crop
        )
        save_project(cls.project)

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.AlignmentToolRequestHandler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(5)
        cls.temp_dir.cleanup()
        from backend.project_store import get_project_file_path
        p_path = get_project_file_path("proj_ai_test")
        if os.path.exists(p_path):
            os.remove(p_path)

    def _connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=15)

    def test_post_ai_stain_preview_endpoint(self):
        """Kiểm tra POST /api/projects/{id}/ai/stain_preview trả về ảnh PNG và headers chuẩn."""
        payload = {
            "layerId": "layer_ep",
            "pointsWorld": [[10.0, 10.0], [100.0, 10.0], [100.0, 100.0], [10.0, 100.0]],
            "shapeType": "rectangle",
            "maxPixels": 500000
        }
        body = json.dumps(payload).encode("utf-8")

        conn = self._connection()
        conn.request(
            "POST",
            "/api/projects/proj_ai_test/ai/stain_preview",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))}
        )
        resp = conn.getresponse()
        resp_data = resp.read()

        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "image/png")
        self.assertEqual(resp.getheader("X-Stain-Model"), "DGR-AF2HE")
        self.assertIsNotNone(resp.getheader("X-Inference-Time-Ms"))
        self.assertIsNotNone(resp.getheader("X-Patch-Width"))
        self.assertGreater(len(resp_data), 0)
        conn.close()

    def test_post_ai_export_stained_wsi_endpoint(self):
        """Kiểm tra POST /api/projects/{id}/ai/export_stained_wsi khởi tạo tác vụ background."""
        payload = {
            "exportFormat": "tif",
            "backgroundMode": "white",
            "tileSize": 64
        }
        body = json.dumps(payload).encode("utf-8")

        conn = self._connection()
        conn.request(
            "POST",
            "/api/projects/proj_ai_test/ai/export_stained_wsi",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))}
        )
        resp = conn.getresponse()
        resp_data = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(resp.status, 200)
        self.assertEqual(resp_data.get("status"), "started")
        self.assertEqual(resp_data.get("projectId"), "proj_ai_test")
        self.assertEqual(resp_data.get("mode"), "ai_virtual_stain")
        conn.close()


if __name__ == "__main__":
    unittest.main()
