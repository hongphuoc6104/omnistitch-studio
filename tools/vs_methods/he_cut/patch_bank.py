"""Native 1:1 patch bank for HE-CUT (built once per VM, then read via memmap).

Reading 3840x2160 TIFFs on every training step starves the GPU; instead we cut a fixed
bank of native-resolution crops per (magnification, domain, split) into uint8 ``.npy``
memmaps. NO color normalization / white balance is applied to stored pixels: the target
is the lab's real H&E appearance, including gray vignetted glass. ~20% of crops are
deliberately taken at tissue borders so the generator learns to render glass like real
slides.

Data-driven cohort normalization (see ``docs_nckh/research/data-miner/DATA_REPORT.md``):
- Mixed pixel pitch: ``2688x1512`` (exact 0.70x of ``3840x2160``) frames are rescaled
  with ``cv2.INTER_CUBIC`` (factor ``1/0.7``) onto the ``3840x2160`` grid before cropping
  so all crops share a single um/px scale.
- Bank QC: drops the blurriest ~10% of H&E crops by 1:1 luminance Laplacian variance
  (``AGENTS.md`` Invariant #2) so target patches are in-focus; THÔ is kept untouched.
- Train-time THÔ-only photometric augmentation (global exposure gain + tiny channel
  offset) handles microscope exposure drift without altering target H&E color.
- Patient split comes from the frozen zero-leakage manifest (``ctup_cohort_manifest.json``),
  or ``build_patient_split_from_roots`` when ``manifest_path=None`` (synthetic/tests).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tools.vs_bench.data import (
    DEFAULT_MANIFEST_PATH,
    SlideRecord,
    build_patient_split_from_roots,
    compute_adaptive_tissue_glass_masks,
    discover_deduplicated_slides,
    load_native_rgb_01,
    load_patient_split_manifest,
    white_balance_he_and_chromatic_mask,
)

DOMAINS = ("tho", "he")
PITCH_2688_HW = (1512, 2688)
PITCH_3840_HW = (2160, 3840)


def _npy_shape(path: Path) -> Tuple[int, ...]:
    """Read `.npy` array shape from header without keeping a memmap open."""
    with path.open("rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
        else:
            shape, _, _ = np.lib.format._read_array_header(f, version)
    return tuple(int(s) for s in shape)


def normalize_pixel_pitch(rgb_01: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Rescale 0.70x camera frames (``2688x1512``) onto the ``3840x2160`` um/px grid."""
    h, w = rgb_01.shape[:2]
    if (h, w) == PITCH_2688_HW:
        target_wh = (PITCH_3840_HW[1], PITCH_3840_HW[0])
    elif (h, w) == (PITCH_2688_HW[1], PITCH_2688_HW[0]):
        target_wh = (PITCH_3840_HW[0], PITCH_3840_HW[1])
    else:
        return rgb_01, False
    out = cv2.resize(rgb_01, target_wh, interpolation=cv2.INTER_CUBIC)
    return np.clip(np.ascontiguousarray(out, dtype=np.float32), 0.0, 1.0), True


def downsample_10x_to_4x(rgb_01: np.ndarray, scale: float = 0.4) -> np.ndarray:
    """Downsample a 10X frame to 4X optical pitch (factor 0.4) via ``cv2.INTER_AREA``."""
    h, w = rgb_01.shape[:2]
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    out = cv2.resize(rgb_01, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.clip(np.ascontiguousarray(out, dtype=np.float32), 0.0, 1.0)


def crop_laplacian_var(crop_u8: np.ndarray) -> float:
    """Compute 1:1 native-resolution Laplacian variance on luminance (float64)."""
    gray = (
        0.299 * crop_u8[..., 0].astype(np.float64)
        + 0.587 * crop_u8[..., 1].astype(np.float64)
        + 0.114 * crop_u8[..., 2].astype(np.float64)
    )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def tissue_fraction_map(
    rgb_01: np.ndarray,
    crop: int,
    ds: int = 4,
    is_he: bool = False,
) -> Tuple[np.ndarray, int]:
    """Return per-top-left tissue fraction for ``crop x crop`` windows on a ``ds`` grid.

    For H&E, uses ``white_balance_he_and_chromatic_mask`` strictly to derive the binary
    tissue mask (the image pixels themselves are NEVER color-modified).
    """
    h, w = rgb_01.shape[:2]
    if h < crop or w < crop:
        return np.zeros((0, 0), np.float32), ds
    eff_ds = 1 if (min(h, w) < max(256, ds * 4) or crop < ds * 4) else ds
    t = torch.from_numpy(np.ascontiguousarray(rgb_01.transpose(2, 0, 1))).unsqueeze(0)
    t_small = F.avg_pool2d(t, eff_ds) if eff_ds > 1 else t
    if is_he:
        _, m_tissue, _ = white_balance_he_and_chromatic_mask(t_small)
        if float(m_tissue.max().item()) < 0.05:
            _, m_tissue = compute_adaptive_tissue_glass_masks(t_small)
    else:
        _, m_tissue = compute_adaptive_tissue_glass_masks(t_small)
    m = (m_tissue[0, 0] > 0.35).float()
    k = max(1, crop // eff_ds)
    if m.shape[0] < k or m.shape[1] < k:
        return np.zeros((0, 0), np.float32), eff_ds
    frac = F.avg_pool2d(m[None, None], k, stride=1)[0, 0].numpy()
    return frac, eff_ds


def sample_crops_from_slide(
    rgb_01: np.ndarray,
    crop: int,
    n: int,
    border_ratio: float,
    rng: random.Random,
    min_tissue: float = 0.5,
    is_he: bool = False,
) -> List[np.ndarray]:
    frac, ds = tissue_fraction_map(rgb_01, crop, is_he=is_he)
    if frac.size == 0:
        return []
    dense = np.argwhere(frac >= min_tissue)
    border = np.argwhere((frac >= 0.08) & (frac < min_tissue))
    n_border = int(round(n * border_ratio)) if len(border) else 0
    n_dense = n - n_border if len(dense) else 0
    if n_dense == 0 and len(border):
        n_border = n
    out: List[np.ndarray] = []
    h, w = rgb_01.shape[:2]
    for pool, cnt in ((dense, n_dense), (border, n_border)):
        for _ in range(cnt):
            y, x = pool[rng.randrange(len(pool))]
            y0 = min(max(0, int(y) * ds + rng.randrange(ds)), h - crop)
            x0 = min(max(0, int(x) * ds + rng.randrange(ds)), w - crop)
            patch = np.clip(rgb_01[y0:y0 + crop, x0:x0 + crop] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            out.append(patch)
    return out


def _compact_memmap(src_npy: Path, keep_indices: np.ndarray, crop: int) -> None:
    """Rewrite ``src_npy`` keeping only ``keep_indices`` in RAM-safe 512-crop chunks."""
    n_keep = int(len(keep_indices))
    if n_keep == 0:
        np.save(str(src_npy), np.empty((0, crop, crop, 3), dtype=np.uint8))
        return
    full = np.load(str(src_npy), mmap_mode="r")
    tmp = src_npy.with_name(src_npy.stem + ".tmp.npy")
    sub = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.uint8, shape=(n_keep, crop, crop, 3))
    chunk = 512
    for s in range(0, n_keep, chunk):
        e = min(n_keep, s + chunk)
        sub[s:e] = full[keep_indices[s:e]]
    sub.flush()
    del sub, full
    tmp.replace(src_npy)


def build_bank(
    data_roots: Sequence[str],
    out_dir: str,
    mag: str,
    split: str,
    crop: int,
    target_per_domain: int,
    border_ratio: float = 0.2,
    seed: int = 2026,
    manifest_path: Optional[str] = None,
    max_slides: int = 0,
    he_blur_drop_pct: float = 10.0,
    aux_10x_to_4x: bool = False,
    he_native_only: bool = False,
    he_upscaled_weight: float = 1.0,
) -> Dict[str, dict]:
    """Build ``{split}_{domain}.npy`` banks for one magnification; returns metadata.

    When ``he_native_only=True`` (or ``he_upscaled_weight < 1.0``), 0.70x camera frames
    (``2688x1512`` upscaled to ``3840x2160``) in the **H&E** domain are dropped (or
    down-weighted) per frame while keeping all native ``3840x2160`` H&E frames and
    leaving the THÔ domain untouched. Also persists ``{split}_he_is_native.npy``
    (uint8 1=native, 0=upscaled-2688) for runtime sampling control in ``BankDataset``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mag_u = mag.upper()

    if manifest_path:
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Patient split manifest not found: {mp}")
        manifest = load_patient_split_manifest(mp, allowed_root=None)
        manifest_label: Optional[str] = mp.name
        allowed = manifest.allowed_hashes(split)
    else:
        manifest = build_patient_split_from_roots(data_roots, seed=seed)
        manifest_label = "auto_patient_split_v1"
        allowed = manifest.allowed_hashes(split) if len(manifest.all_known_hashes) >= 2 else None

    records, n_dup = discover_deduplicated_slides(
        data_roots,
        known_hashes=(manifest.all_known_hashes if manifest else None),
        default_magnification=mag_u,
    )

    meta: Dict[str, dict] = {}
    for dom in DOMAINS:
        recs: List[SlideRecord] = [
            r for r in records
            if r.domain == dom and r.magnification == mag_u and (allowed is None or r.patient_hash in allowed)
        ]
        aux_recs: List[SlideRecord] = []
        if aux_10x_to_4x and mag_u == "4X":
            aux_recs = [
                r for r in records
                if r.domain == dom and r.magnification == "10X" and (allowed is None or r.patient_hash in allowed)
            ]

        rng = random.Random(f"{seed}-{mag_u}-{split}-{dom}")
        rng.shuffle(recs)
        rng.shuffle(aux_recs)
        if max_slides:
            recs = recs[:max_slides]
            aux_recs = aux_recs[:max_slides]

        eff_upscaled_w = 0.0 if (dom == "he" and he_native_only) else max(0.0, min(1.0, float(he_upscaled_weight)))
        if not recs and not aux_recs:
            npy = out / f"{split}_{dom}.npy"
            np.save(str(npy), np.empty((0, crop, crop, 3), dtype=np.uint8))
            if dom == "he":
                np.save(str(out / f"{split}_he_is_native.npy"), np.empty((0,), dtype=np.uint8))
            meta[dom] = {"n": 0, "slides": 0, "patients": 0, "rescaled_2688_slides": 0, "skipped_2688_slides": 0}
            continue

        # Oversample slightly on H&E so post-QC count stays close to target_per_domain
        drop_frac = (he_blur_drop_pct / 100.0) if (dom == "he" and he_blur_drop_pct > 0) else 0.0
        eff_target = int(math.ceil(target_per_domain / max(0.2, 1.0 - drop_frac)))

        # When filtering upscaled 2688 H&E slides, boost per-slide budget so native slides still hit target
        native_boost = 2.0 if (dom == "he" and eff_upscaled_w < 0.5) else 1.0
        if aux_recs and recs:
            per_native = int(min(128, max(2, math.ceil(eff_target * 0.5 * native_boost / len(recs)))))
            per_aux = int(min(16, max(1, math.ceil(eff_target * 0.5 / len(aux_recs)))))
        elif recs:
            per_native = int(min(128, max(1, math.ceil(eff_target * native_boost / len(recs)))))
            per_aux = 0
        else:
            per_native = 0
            per_aux = int(min(64, max(1, math.ceil(eff_target / len(aux_recs)))))

        work: List[Tuple[SlideRecord, int, bool]] = (
            [(r, per_native, False) for r in recs] + [(r, per_aux, True) for r in aux_recs]
        )
        cap = sum(p for _, p, _ in work)
        npy = out / f"{split}_{dom}.npy"
        bank = np.lib.format.open_memmap(str(npy), mode="w+", dtype=np.uint8, shape=(cap, crop, crop, 3))

        n = 0
        rescaled_2688 = 0
        skipped_2688 = 0
        aux_crops = 0
        aux_slides_used = 0
        patients = set()
        lap_vars: List[float] = []
        is_native_flags: List[int] = []
        t0 = time.time()

        for i, (r, per_slide, is_aux) in enumerate(work):
            try:
                rgb = load_native_rgb_01(r.path)
            except Exception as exc:  # unreadable file: skip, keep going
                print(f"[bank] skip {r.path.name}: {exc}")
                continue
            rgb, was_2688 = normalize_pixel_pitch(rgb)
            if dom == "he" and (not is_aux) and was_2688:
                if eff_upscaled_w <= 0.0:
                    skipped_2688 += 1
                    continue
                per_slide = max(1, int(round(per_slide * eff_upscaled_w)))
            if was_2688:
                rescaled_2688 += 1
            if is_aux:
                rgb = downsample_10x_to_4x(rgb, scale=0.4)
            if rgb.shape[0] < crop or rgb.shape[1] < crop:
                continue
            crops = sample_crops_from_slide(rgb, crop, per_slide, border_ratio, rng, is_he=(dom == "he"))
            if crops and is_aux:
                aux_slides_used += 1
            for c in crops:
                if n >= cap:
                    break
                bank[n] = c
                if dom == "he":
                    lap_vars.append(crop_laplacian_var(c))
                    is_native_flags.append(0 if (was_2688 and not is_aux) else 1)
                n += 1
                if is_aux:
                    aux_crops += 1
            if crops:
                patients.add(r.patient_hash)
            if (i + 1) % 50 == 0:
                print(
                    f"[bank] {mag_u} {split} {dom}: {i + 1}/{len(work)} slides, {n} crops, {time.time() - t0:.0f}s",
                    flush=True,
                )
        bank.flush()
        del bank

        keep_idx = np.arange(n, dtype=np.int64)
        qc_info: Dict[str, object] = {}
        if dom == "he" and he_blur_drop_pct > 0 and n >= 2:
            lv = np.asarray(lap_vars, dtype=np.float64)
            n_drop = min(n - 1, max(0, int(round(n * he_blur_drop_pct / 100.0))))
            if n_drop > 0 and float(lv.max()) > float(lv.min()):
                order = np.argsort(lv, kind="mergesort")
                keep_idx = np.sort(order[n_drop:])
                thr = float(lv[order[n_drop]])
                qc_info = {
                    "qc_blur_drop_pct": float(he_blur_drop_pct),
                    "qc_lap_var_threshold": round(thr, 4),
                    "qc_dropped_blur": int(n_drop),
                    "qc_lap_var_median_kept": round(float(np.median(lv[keep_idx])), 4),
                }
            else:
                qc_info = {
                    "qc_blur_drop_pct": float(he_blur_drop_pct),
                    "qc_lap_var_threshold": round(float(lv.min()), 4) if n else 0.0,
                    "qc_dropped_blur": 0,
                    "qc_lap_var_median_kept": round(float(np.median(lv)), 4) if n else 0.0,
                }

        n_final = int(len(keep_idx))
        if n_final != cap or n_final != n:
            _compact_memmap(npy, keep_idx, crop)

        native_crops_kept = 0
        if dom == "he":
            flags_arr = np.asarray(is_native_flags, dtype=np.uint8)
            flags_kept = flags_arr[keep_idx] if n_final > 0 else np.empty((0,), dtype=np.uint8)
            np.save(str(out / f"{split}_he_is_native.npy"), flags_kept)
            native_crops_kept = int(flags_kept.sum())

        dom_meta: Dict[str, object] = {
            "n": n_final,
            "n_before_qc": n,
            "slides": len(recs),
            "patients": len(patients),
            "per_slide": per_native,
            "rescaled_2688_slides": rescaled_2688,
            "skipped_2688_slides": skipped_2688,
            "he_native_only": bool(dom == "he" and he_native_only),
            "he_upscaled_weight": float(eff_upscaled_w) if dom == "he" else 1.0,
            "native_crops_kept": native_crops_kept if dom == "he" else n_final,
            "aux_10x_to_4x": bool(aux_10x_to_4x and mag_u == "4X"),
            "aux_10x_slides": aux_slides_used,
            "aux_10x_crops": aux_crops,
        }
        dom_meta.update(qc_info)
        meta[dom] = dom_meta

    info = {
        "mag": mag_u,
        "split": split,
        "crop": crop,
        "duplicates_removed": n_dup,
        "manifest": manifest_label,
        "aux_10x_to_4x": bool(aux_10x_to_4x and mag_u == "4X"),
        "he_blur_drop_pct": float(he_blur_drop_pct),
        "he_native_only": bool(he_native_only),
        "he_upscaled_weight": float(0.0 if he_native_only else max(0.0, min(1.0, float(he_upscaled_weight)))),
        "domains": meta,
    }
    (out / f"{split}_meta.json").write_text(json.dumps(info, indent=2))
    print(f"[bank] done {json.dumps(info)}", flush=True)
    return meta


class BankDataset(torch.utils.data.Dataset):
    """Unpaired random crops from two memmapped banks with D4 + THÔ-only exposure aug.

    Output tensors are in ``[-1, 1]``. H&E crops NEVER receive color/gain augmentation
    so the generator learns the exact target lab appearance.
    """

    def __init__(
        self,
        bank_dir: str,
        split: str,
        crop: int,
        length: Optional[int] = None,
        augment: bool = True,
        seed: int = 2026,
        offset: int = 0,
        tho_photometric_aug: bool = True,
        tho_gain_range: Tuple[float, float] = (0.85, 1.20),
        tho_offset_range: float = 0.025,
        he_native_only: bool = False,
        he_upscaled_weight: float = 1.0,
    ) -> None:
        self.dir = Path(bank_dir)
        self.split = split
        self.crop = int(crop)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.offset = int(offset)
        self.tho_photometric_aug = bool(tho_photometric_aug)
        self.tho_gain_range = (float(tho_gain_range[0]), float(tho_gain_range[1]))
        self.tho_offset_range = float(tho_offset_range)

        self._a: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self._pid: Optional[int] = None

        shape_a = _npy_shape(self.dir / f"{split}_tho.npy")
        shape_b = _npy_shape(self.dir / f"{split}_he.npy")
        self.n_a = int(shape_a[0])
        self.n_b = int(shape_b[0])
        if self.n_a == 0 or self.n_b == 0:
            raise ValueError(f"empty bank in {bank_dir} ({split}): tho={self.n_a} he={self.n_b}")
        if min(shape_a[1], shape_a[2], shape_b[1], shape_b[2]) < self.crop:
            raise ValueError(
                f"crop={self.crop} exceeds bank patch size tho={shape_a[1:3]} he={shape_b[1:3]}"
            )

        # Optional per-crop native-3840 H&E filtering / re-weighting when sidecar flag file exists
        self._b_indices: Optional[np.ndarray] = None
        self._b_cdf: Optional[np.ndarray] = None
        eff_up_w = 0.0 if he_native_only else max(0.0, min(1.0, float(he_upscaled_weight)))
        flag_path = self.dir / f"{split}_he_is_native.npy"
        if (he_native_only or eff_up_w < 0.999) and flag_path.is_file():
            flags = np.load(str(flag_path)).reshape(-1)
            if flags.shape[0] == self.n_b:
                if eff_up_w <= 0.0:
                    nat = np.flatnonzero(flags > 0)
                    if nat.size > 0:
                        self._b_indices = nat.astype(np.int64)
                else:
                    weights = np.where(flags > 0, 1.0, eff_up_w).astype(np.float64)
                    wsum = float(weights.sum())
                    if wsum > 0.0:
                        self._b_cdf = np.cumsum(weights) / wsum

        self.length = int(length) if length is not None else max(self.n_a, self.n_b)

    def _open(self) -> None:
        pid = os.getpid()
        if self._a is None or self._pid != pid:
            self._a = np.load(str(self.dir / f"{self.split}_tho.npy"), mmap_mode="r")
            self._b = np.load(str(self.dir / f"{self.split}_he.npy"), mmap_mode="r")
            self._pid = pid

    def __len__(self) -> int:
        return self.length

    def _crop(self, img: np.ndarray, rng: np.random.Generator, is_tho: bool) -> torch.Tensor:
        h, w = img.shape[:2]
        y = int(rng.integers(0, h - self.crop + 1)) if h > self.crop else 0
        x = int(rng.integers(0, w - self.crop + 1)) if w > self.crop else 0
        patch = np.array(img[y:y + self.crop, x:x + self.crop], dtype=np.uint8, copy=True)
        t_01 = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
        if self.augment:
            k = int(rng.integers(0, 4))
            if k:
                t_01 = torch.rot90(t_01, k, (1, 2))
            if rng.random() < 0.5:
                t_01 = torch.flip(t_01, (2,))
            if is_tho and self.tho_photometric_aug:
                gain = float(rng.uniform(self.tho_gain_range[0], self.tho_gain_range[1]))
                offs = rng.uniform(-self.tho_offset_range, self.tho_offset_range, size=(3, 1, 1)).astype(np.float32)
                t_01 = (t_01 * gain + torch.from_numpy(offs)).clamp(0.0, 1.0)
        return t_01 * 2.0 - 1.0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._open()
        eff_idx = int(idx) + self.offset
        mix = ((self.seed * 1000003) ^ (eff_idx * 2654435761)) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(mix)
        a = self._a[int(rng.integers(0, self.n_a))]
        if self._b_indices is not None:
            b_idx = int(self._b_indices[int(rng.integers(0, len(self._b_indices)))])
        elif self._b_cdf is not None:
            b_idx = int(np.searchsorted(self._b_cdf, float(rng.random()), side="right"))
            b_idx = min(b_idx, self.n_b - 1)
        else:
            b_idx = int(rng.integers(0, self.n_b))
        b = self._b[b_idx]
        return {"A": self._crop(a, rng, is_tho=True), "B": self._crop(b, rng, is_tho=False)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build HE-CUT native patch bank")
    ap.add_argument("--data-root", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mag", required=True, choices=["4X", "10X"])
    ap.add_argument("--crop", type=int, default=None, help="Bank crop px (default: 512 for 4X, 384 for 10X)")
    ap.add_argument("--train-target", type=int, default=20000)
    ap.add_argument("--val-target", type=int, default=600)
    ap.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to patient split manifest JSON (pass '' to use auto patient split)",
    )
    ap.add_argument(
        "--he-blur-drop-pct",
        type=float,
        default=10.0,
        help="Drop blurriest N%% of H&E crops by 1:1 Laplacian variance (0 disables)",
    )
    ap.add_argument(
        "--aux-10x-to-4x",
        action="store_true",
        default=False,
        help="For 4X train bank only: add 10X frames downsampled x0.4 (INTER_AREA)",
    )
    ap.add_argument(
        "--he-native-only",
        action="store_true",
        default=False,
        help="For train H&E bank only: exclude 2688x1512 upscaled frames (keep strictly native 3840x2160 H&E; THÔ untouched)",
    )
    ap.add_argument(
        "--he-upscaled-weight",
        type=float,
        default=1.0,
        help="Relative crop weight [0..1] for 2688x1512 upscaled H&E frames in train bank (0.0 == --he-native-only)",
    )
    a = ap.parse_args()
    crop = int(a.crop) if a.crop is not None else (512 if a.mag == "4X" else 384)
    manifest = a.manifest if a.manifest else None
    build_bank(
        a.data_root,
        a.out_dir,
        a.mag,
        "train",
        crop,
        a.train_target,
        manifest_path=manifest,
        he_blur_drop_pct=a.he_blur_drop_pct,
        aux_10x_to_4x=a.aux_10x_to_4x,
        he_native_only=a.he_native_only,
        he_upscaled_weight=a.he_upscaled_weight,
    )
    build_bank(
        a.data_root,
        a.out_dir,
        a.mag,
        "val",
        crop,
        a.val_target,
        manifest_path=manifest,
        he_blur_drop_pct=a.he_blur_drop_pct,
        aux_10x_to_4x=False,
        he_native_only=False,
        he_upscaled_weight=1.0,
    )


if __name__ == "__main__":
    main()
