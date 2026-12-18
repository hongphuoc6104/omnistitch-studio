"""Tests for reproducible 600 DPI pure-black (#000000) figure builder and QA gate."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from unpaired_virtual_he.figures import (
    TABLE2_13STAGE_DRIFT,
    TABLE3_RAW_PARETO,
    build_mechanism_figure,
    build_multiscale_comparison_plate,
)


class TestFigureBuilder(unittest.TestCase):
    def test_01_mechanism_figure_en_and_vi_readability_gate(self) -> None:
        self.assertEqual(len(TABLE2_13STAGE_DRIFT["10x"]["rel_drift_pct"]), 13)
        self.assertEqual(len(TABLE2_13STAGE_DRIFT["4x"]["rel_drift_pct"]), 13)
        self.assertGreaterEqual(len(TABLE3_RAW_PARETO["10x"]), 5)

        with tempfile.TemporaryDirectory() as td:
            qa_en = build_mechanism_figure(Path(td) / "fig2_en", lang="en")
            self.assertAlmostEqual(qa_en["width_in"], 4.80, places=2)
            self.assertGreaterEqual(qa_en["min_fontsize_pt"], 9.5)
            self.assertTrue(Path(qa_en["png_path"]).is_file())
            self.assertTrue(Path(qa_en["pdf_path"]).is_file())
            with Image.open(qa_en["png_path"]) as im:
                self.assertEqual(im.size[0], 2880)

            qa_vi = build_mechanism_figure(Path(td) / "fig2_vi", lang="vi")
            self.assertAlmostEqual(qa_vi["width_in"], 6.30, places=2)
            self.assertTrue(Path(qa_vi["png_path"]).is_file())

    def test_02_multiscale_comparison_plate(self) -> None:
        rng = np.random.default_rng(9)
        panels = [
            ("Unstained", rng.integers(140, 220, size=(96, 96, 3), dtype=np.uint8)),
            ("Blended H&E", rng.integers(90, 210, size=(96, 96, 3), dtype=np.uint8)),
        ]
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "plate.png"
            qa = build_multiscale_comparison_plate(panels, out_png, width_in=4.80)
            self.assertTrue(out_png.is_file())
            self.assertGreaterEqual(qa["min_fontsize_pt"], 10.0)


if __name__ == "__main__":
    unittest.main()
