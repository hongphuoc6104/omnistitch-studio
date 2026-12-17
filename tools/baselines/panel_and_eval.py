"""Unified vs_bench evaluation & 1:1 native-pixel visual panel generator for baselines.

Strictly evaluates on `split="val"` of `ctup_cohort_manifest.json` (0% `test` access):
1. Unpaired cohort distribution & physics/anti-hallucination gates across `val` `THÔ`
   and `val` `H&E` (`4X` and `10X`):
   - `fid_pathology`, `kid_pathology_mean`, `kid_pathology_std`, `cmmd_pathology`,
     `histofid_floor_ratio_pathology`, optional Inception `fid`/`kid_mean`.
   - `edge_corr_with_input`, `sobel_corr_with_input`, `he_biphasic_sep`,
     `stroma_warm_eosin_frac`, `gray_mud_frac`, `lumen_white_pct`,
     `beer_lambert_residual`, `w1_c_h`, `w1_c_e`, `w1_od_total`,
     `stain_angle_h_deg`, `stain_angle_e_deg`, `glass_cleanliness`,
     `tissue_mask_dice`, `laplacian_var_255` (1:1 native sensor pixels!),
     `spectral_anisotropy_ratio` (2D-FFT high-frequency angular ratio catching zebra stripes).
2. Quasi-paired 3x3-registered evaluation (`misaligned_paired`, `prealign_3x3=True` on
   the 5 bilateral `val` patients, stratified by `pair_iou >= min_pair_iou`):
   - `ssim`, `ssim_tissue`, `scm` (HistDiT glass-unbiased Structural Correlation Metric),
     `ms_ssim`, `psnr`, `psnr_tissue`, `lpips`, `dists`.
3. Compact 1:1 native-pixel visual comparison panels (`320x320` or `384x384` crops +
   Full-FOV tile-seam overview) for `docs_nckh/research/baseline-lab/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw
import torch

from tools.vs_bench.data import (
    DEFAULT_MANIFEST_PATH,
    WORKSPACE_ROOT,
    VirtualStainingDataset,
    contained_path,
    load_native_rgb_01,
    sample_native_tissue_patch,
)
from tools.vs_bench.metrics import (
    DEFAULT_BT_RN50_WEIGHTS,
    PathologyFeatureExtractor,
    VirtualStainEvaluator,
    compute_cmmd_rbf,
    compute_edge_corr_with_input,
    compute_frechet_distance,
    compute_he_stain_and_glass_diagnostics,
    compute_histofid_floor_ratio,
    compute_kid_polynomial_mmd,
    to_rgb_01_bchw,
)
from tools.vs_bench.tiled_infer import infer


_PHIKON_CACHE: Dict[str, Any] = {}
_VAL_DATASET_CACHE: Dict[Tuple[Any, ...], Tuple[VirtualStainingDataset, VirtualStainingDataset]] = {}


def _tensor_01_to_uint8_hwc(t_01: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    bchw = to_rgb_01_bchw(t_01)[0].detach().cpu().numpy()
    hwc = np.transpose(bchw, (1, 2, 0))
    return np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)


def evaluate_model_on_val(
    model_or_fn: Any,
    data_roots: Sequence[Union[str, Path]],
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    pathology_weights_path: Optional[Union[str, Path]] = DEFAULT_BT_RN50_WEIGHTS,
    patch_size: int = 512,
    max_val_unpaired_per_mag: int = 24,
    max_val_paired_per_mag: int = 12,
    min_pair_iou: float = 0.30,
    fullfov_seam_check: bool = True,
    tile_size: int = 512,
    overlap: int = 96,
    stabilize_instance_norm: bool = False,
    enable_inception_fid: bool = False,
    enable_phikon_v2: bool = False,
    allow_download: bool = False,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate a virtual staining model/callable strictly on `split="val"`.

    Returns `(metrics_report_dict, visual_examples_list)` where `visual_examples_list`
    stores deterministic 1:1 native crops (`unstained_u8`, `pred_u8`, `ref_u8`, `mag`,
    `patient_hash`) for rendering side-by-side multi-method comparison panels.
    """
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    pw = Path(pathology_weights_path) if pathology_weights_path and Path(pathology_weights_path).is_file() else None

    ds_cache_key = (tuple(str(Path(r).resolve()) for r in data_roots), str(Path(manifest_path).resolve()), int(patch_size))
    if ds_cache_key in _VAL_DATASET_CACHE:
        val_unpaired, val_misaligned = _VAL_DATASET_CACHE[ds_cache_key]
    else:
        val_unpaired = VirtualStainingDataset(
            data_roots=data_roots,
            manifest=manifest_path,
            split="val",
            mode="unpaired",
            patch_size=patch_size,
            augment=False,
            seed=2026,
        )
        val_misaligned = VirtualStainingDataset(
            data_roots=data_roots,
            manifest=manifest_path,
            split="val",
            mode="misaligned_paired",
            patch_size=patch_size,
            prealign_3x3=True,
            augment=False,
            seed=2026,
        )
        _VAL_DATASET_CACHE[ds_cache_key] = (val_unpaired, val_misaligned)
    assert val_unpaired.split == "val" and val_misaligned.split == "val", "Must evaluate strictly on val split!"

    evaluator = VirtualStainEvaluator(
        pathology_weights_path=pw,
        enable_inception_fid=enable_inception_fid,
        allow_download=allow_download,
        device=dev,
    )
    phikon_ext: Optional[PathologyFeatureExtractor] = None
    if enable_phikon_v2 and allow_download:
        cache_key = str(dev)
        if cache_key in _PHIKON_CACHE:
            phikon_ext = _PHIKON_CACHE[cache_key]
        else:
            try:
                phikon_ext = PathologyFeatureExtractor(
                    backend="phikon_v2",
                    allow_download=True,
                    device=dev,
                )
                _PHIKON_CACHE[cache_key] = phikon_ext
            except Exception as exc:
                print(f"[WARN] phikon_v2 extractor fallback skipped: {exc}", flush=True)
                phikon_ext = None
    phikon_pred_feats: List[np.ndarray] = []
    phikon_ref_feats: List[np.ndarray] = []

    # Select balanced deterministic subset across 4X and 10X
    indices_by_mag: Dict[str, List[int]] = {}
    for idx, (t_rec, _) in enumerate(val_unpaired.active_items):
        indices_by_mag.setdefault(t_rec.magnification, []).append(idx)

    visual_examples: List[Dict[str, Any]] = []
    infer_times_sec: List[float] = []
    total_megapixels = 0.0

    for mag in sorted(indices_by_mag.keys()):
        mag_indices = indices_by_mag[mag][:max_val_unpaired_per_mag]
        for local_i, ds_idx in enumerate(mag_indices):
            sample = val_unpaired[ds_idx]
            x_m11 = sample["unstained"].unsqueeze(0).to(dev)
            r_m11 = sample["he"].unsqueeze(0).to(dev)

            t0 = time.perf_counter()
            pred_m11 = infer(
                model_or_fn,
                x_m11,
                tile_size=max(tile_size, patch_size),
                overlap=min(overlap, patch_size // 4),
                stabilize_instance_norm=stabilize_instance_norm,
                device=dev,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            infer_times_sec.append(dt)
            total_megapixels += float(x_m11.shape[-2] * x_m11.shape[-1]) / 1e6

            evaluator.update(
                pred_he=pred_m11,
                unstained=x_m11,
                ref_he=r_m11,
                is_paired=False,
                magnification=mag,
            )
            if phikon_ext is not None:
                phikon_pred_feats.append(phikon_ext(to_rgb_01_bchw(pred_m11)).numpy())
                phikon_ref_feats.append(phikon_ext(to_rgb_01_bchw(r_m11)).numpy())

            # Keep first 2 deterministic 1:1 visual crops per magnification
            if local_i < 2:
                visual_examples.append(
                    {
                        "mag": mag,
                        "patient_hash": sample["patient_hash_unstained"],
                        "unstained_u8": _tensor_01_to_uint8_hwc(x_m11),
                        "pred_u8": _tensor_01_to_uint8_hwc(pred_m11),
                        "ref_u8": _tensor_01_to_uint8_hwc(r_m11),
                    }
                )

        # Also ingest extra real H&E patches in val for a richer unpaired target distribution
        he_pool = val_unpaired.he_by_mag.get(mag, [])
        extra_he = he_pool[len(mag_indices) : max_val_unpaired_per_mag * 2]
        for h_idx, h_rec in enumerate(extra_he):
            he_01 = load_native_rgb_01(h_rec.path)
            he_m11 = torch.from_numpy(np.ascontiguousarray(he_01.transpose(2, 0, 1))) * 2.0 - 1.0
            he_patch, _, _ = sample_native_tissue_patch(
                he_m11,
                patch_size=patch_size,
                is_he=True,
                min_tissue_frac=0.20,
                num_candidates=8,
            )
            r_01 = to_rgb_01_bchw(he_patch.unsqueeze(0).to(dev))
            r_feat = evaluator.path_extractor(r_01).numpy()
            if phikon_ext is not None:
                phikon_ref_feats.append(phikon_ext(r_01).numpy())
            for bucket in (evaluator._global, evaluator._by_mag.setdefault(mag, evaluator._global)):
                if bucket is not evaluator._global or mag not in evaluator._by_mag:
                    pass
            # Push directly into global & mag ref feature pools
            b_mag = evaluator._by_mag.get(mag)
            for b in ([evaluator._global] + ([b_mag] if b_mag is not None else [])):
                b.n_ref += 1
                b.ref_path_feats.append(r_feat)
                if evaluator.inc_extractor is not None:
                    b.ref_inc_feats.append(evaluator.inc_extractor(r_01).numpy())

    # 2. Coarse 3x3-Registered Quasi-Paired Evaluation on bilateral val patients
    paired_eval = VirtualStainEvaluator(
        pathology_weights_path=pw,
        enable_inception_fid=False,
        allow_download=allow_download,
        device=dev,
    )
    assert val_misaligned.split == "val"
    p_indices_by_mag: Dict[str, List[int]] = {}
    for idx, (t_rec, _) in enumerate(val_misaligned.active_items):
        p_indices_by_mag.setdefault(t_rec.magnification, []).append(idx)

    accepted_pairs = 0
    pair_ious: List[float] = []
    for mag in sorted(p_indices_by_mag.keys()):
        for ds_idx in p_indices_by_mag[mag][:max_val_paired_per_mag]:
            sample = val_misaligned[ds_idx]
            iou = float(sample["pair_iou"])
            pair_ious.append(iou)
            if iou < min_pair_iou:
                continue
            x_m11 = sample["unstained"].unsqueeze(0).to(dev)
            r_m11 = sample["he"].unsqueeze(0).to(dev)
            pred_m11 = infer(
                model_or_fn,
                x_m11,
                tile_size=max(tile_size, patch_size),
                overlap=min(overlap, patch_size // 4),
                stabilize_instance_norm=stabilize_instance_norm,
                device=dev,
            )
            paired_eval.update(
                pred_he=pred_m11,
                unstained=x_m11,
                ref_he=r_m11,
                is_paired=True,
                magnification=mag,
            )
            accepted_pairs += 1

    # 3. Optional Full-FOV Tiled Seam Consistency Check (1 slide @ 1024x1024 crop or full FOV)
    seam_diagnostics: Dict[str, Any] = {}
    if fullfov_seam_check and len(val_unpaired.active_items) > 0:
        t_rec0 = val_unpaired.active_items[0][0]
        full_01 = load_native_rgb_01(t_rec0.path)
        # Use a 1024x1024 multi-tile region (spanning 2x2 or 3x3 tiles of 512px) to test seam jump
        h0, w0, _ = full_01.shape
        ch, cw = min(1024, h0), min(1024, w0)
        y0, x0 = (h0 - ch) // 2, (w0 - cw) // 2
        roi_01 = full_01[y0 : y0 + ch, x0 : x0 + cw]
        t0_ff = time.perf_counter()
        pred_roi_01 = infer(
            model_or_fn,
            roi_01,
            tile_size=tile_size,
            overlap=overlap,
            stabilize_instance_norm=stabilize_instance_norm,
            blend_space="od",
            device=dev,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_ff = time.perf_counter() - t0_ff
        p_t = to_rgb_01_bchw(pred_roi_01)
        x_t = to_rgb_01_bchw(roi_01)
        ff_phys = compute_he_stain_and_glass_diagnostics(p_t, unstained_01=x_t)
        ff_edge = compute_edge_corr_with_input(p_t, x_t)
        seam_diagnostics = {
            "roi_hw": [ch, cw],
            "tile_size": tile_size,
            "overlap": overlap,
            "elapsed_sec": round(dt_ff, 3),
            "sec_per_megapixel": round(dt_ff / max(1e-6, (ch * cw) / 1e6), 3),
            "spectral_anisotropy_ratio": ff_phys.get("spectral_anisotropy_ratio"),
            "edge_corr_with_input": ff_edge.get("edge_corr_with_input"),
            "glass_cleanliness": ff_phys.get("glass_cleanliness"),
        }

    report = evaluator.summarize()
    if phikon_pred_feats and phikon_ref_feats:
        fp_ph = np.concatenate(phikon_pred_feats, axis=0)
        fr_ph = np.concatenate(phikon_ref_feats, axis=0)
        if fp_ph.shape[0] >= 2 and fr_ph.shape[0] >= 2:
            kid_ph_m, kid_ph_s = compute_kid_polynomial_mmd(fp_ph, fr_ph)
            report["overall"]["fid_phikon_v2"] = compute_frechet_distance(fp_ph, fr_ph)
            report["overall"]["kid_phikon_v2_mean"] = kid_ph_m
            report["overall"]["kid_phikon_v2_std"] = kid_ph_s
            report["overall"]["cmmd_phikon_v2"] = compute_cmmd_rbf(fp_ph, fr_ph)
            fl_ph = compute_histofid_floor_ratio(fp_ph, fr_ph)
            if fl_ph is not None:
                report["overall"]["histofid_floor_ratio_phikon_v2"] = fl_ph
    paired_summary = paired_eval.summarize()
    report["quasi_paired_3x3"] = {
        "min_pair_iou_gate": min_pair_iou,
        "accepted_pairs": accepted_pairs,
        "mean_candidate_pair_iou": round(float(np.mean(pair_ious)), 4) if pair_ious else 0.0,
        "overall": paired_summary["overall"],
        "by_magnification": paired_summary["by_magnification"],
    }
    report["runtime"] = {
        "total_patches": len(infer_times_sec),
        "mean_patch_sec": round(float(np.mean(infer_times_sec)), 4) if infer_times_sec else 0.0,
        "sec_per_megapixel": round(float(np.sum(infer_times_sec)) / max(1e-6, total_megapixels), 4),
    }
    if seam_diagnostics:
        report["tiled_multi_tile_check"] = seam_diagnostics

    return report, visual_examples


def render_baseline_comparison_grid(
    method_examples: Dict[str, List[Dict[str, Any]]],
    out_path: Union[str, Path],
    crop_display_size: int = 256,
) -> Path:
    """Render a compact 1:1 native-pixel visual comparison panel across all baselines.

    Columns: `[1. Unstained THÔ (1:1)]`, `[Method 1]`, `[Method 2]`, ..., `[Real H&E Ref (1:1)]`.
    Crops are center-sliced at 1:1 native sensor resolution (`crop_display_size x crop_display_size`)
    with zero resizing/interpolation to preserve true cellular focus & stripe diagnostics!
    """
    dst = contained_path(WORKSPACE_ROOT, out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not method_examples:
        raise ValueError("method_examples must not be empty")

    method_names = list(method_examples.keys())
    first_examples = method_examples[method_names[0]]
    n_rows = len(first_examples)
    if n_rows == 0:
        raise ValueError("No visual examples captured for first method")

    n_cols = 1 + len(method_names) + 1  # THÔ + methods + Real H&E
    pad = 8
    header_h = 34
    row_label_h = 20
    cell = int(crop_display_size)

    canvas_w = pad + n_cols * (cell + pad)
    canvas_h = header_h + n_rows * (cell + row_label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(248, 249, 250))
    draw = ImageDraw.Draw(canvas)

    col_titles = ["THO (1:1 Native)"] + method_names + ["Real H&E (Val Ref)"]
    for ci, title in enumerate(col_titles):
        cx = pad + ci * (cell + pad)
        draw.text((cx + 4, 10), title[:26], fill=(20, 24, 30))

    def _slice_1to1(arr_u8: np.ndarray) -> Image.Image:
        h, w, _ = arr_u8.shape
        if h >= cell and w >= cell:
            y0, x0 = (h - cell) // 2, (w - cell) // 2
            sub = arr_u8[y0 : y0 + cell, x0 : x0 + cell]
        else:
            sub = np.full((cell, cell, 3), 246, dtype=np.uint8)
            ch, cw = min(h, cell), min(w, cell)
            sub[:ch, :cw] = arr_u8[:ch, :cw]
        return Image.fromarray(sub, mode="RGB")

    for ri in range(n_rows):
        base_ex = first_examples[ri]
        ry = header_h + ri * (cell + row_label_h + pad)
        row_tag = f"Row {ri + 1}: {base_ex['mag']} | val_pat={base_ex['patient_hash'][:8]}"
        draw.text((pad + 2, ry), row_tag, fill=(60, 65, 75))
        iy = ry + row_label_h

        # Column 0: Unstained THÔ
        canvas.paste(_slice_1to1(base_ex["unstained_u8"]), (pad, iy))

        # Middle columns: Each baseline method's 1:1 prediction on the exact same crop
        for mi, m_name in enumerate(method_names):
            m_list = method_examples[m_name]
            ex = m_list[ri] if ri < len(m_list) else base_ex
            cx = pad + (1 + mi) * (cell + pad)
            canvas.paste(_slice_1to1(ex["pred_u8"]), (cx, iy))

        # Last column: Real H&E val reference
        cx_ref = pad + (1 + len(method_names)) * (cell + pad)
        canvas.paste(_slice_1to1(base_ex["ref_u8"]), (cx_ref, iy))

    canvas.save(str(dst), format="PNG", optimize=True)
    return dst


def evaluate_saved_histosynth_panels(
    panels_dir: Union[str, Path],
    device: str = "cpu",
) -> Dict[str, Any]:
    """Extract quantitative physics & 2D-FFT zebra-stripe metrics from saved HistoSynth v9 panels.

    Slices the 5-column validation panels (`1. THO Input`, ..., `4. HistoSynth v9 Generated H&E`,
    `5. Real GT H&E`) saved during the Nov 17 A100 run (`omnistitch-studio/data/histosynth_v90_*`)
    to establish exact forensic baseline numbers on the existing v9 outputs (#39, #75).
    """
    p_dir = contained_path(WORKSPACE_ROOT, panels_dir)
    pngs = sorted(p_dir.glob("histosynth_panel_epoch_*.png"))
    if not pngs:
        return {"found": False, "dir": str(p_dir)}

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    results: Dict[str, Any] = {"found": True, "dir": str(p_dir), "epochs": {}}

    for png in pngs:
        img = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = img.shape
        # Standard 5-column layout with top title banner (~48px) and small padding
        top = min(56, h // 10)
        body = img[top : h - 8, :, :]
        bh, bw, _ = body.shape
        col_w = bw // 5
        if col_w < 64 or bh < 64:
            continue
        # Crop central region of Col 1 (THÔ), Col 4 (v9 Pred), Col 5 (Real GT H&E) avoiding borders
        margin = 16
        tho_col = body[margin : bh - margin, margin : col_w - margin]
        pred_col = body[margin : bh - margin, 3 * col_w + margin : 4 * col_w - margin]
        gt_col = body[margin : bh - margin, 4 * col_w + margin : 5 * col_w - margin]

        mh = min(tho_col.shape[0], pred_col.shape[0], gt_col.shape[0])
        mw = min(tho_col.shape[1], pred_col.shape[1], gt_col.shape[1])
        tho_t = to_rgb_01_bchw(tho_col[:mh, :mw]).to(dev)
        pred_t = to_rgb_01_bchw(pred_col[:mh, :mw]).to(dev)
        gt_t = to_rgb_01_bchw(gt_col[:mh, :mw]).to(dev)

        edge_d = compute_edge_corr_with_input(pred_t, tho_t)
        phys_pred = compute_he_stain_and_glass_diagnostics(pred_t, unstained_01=tho_t)
        phys_gt = compute_he_stain_and_glass_diagnostics(gt_t)

        results["epochs"][png.stem] = {
            "edge_corr_with_input": edge_d["edge_corr_with_input"],
            "sobel_corr_with_input": edge_d["sobel_corr_with_input"],
            "he_biphasic_sep": phys_pred["he_biphasic_sep"],
            "lumen_white_pct": phys_pred["lumen_white_pct"],
            "gray_mud_frac": phys_pred["gray_mud_frac"],
            "laplacian_var_255": phys_pred["laplacian_var_255"],
            "spectral_anisotropy_ratio_pred": phys_pred["spectral_anisotropy_ratio"],
            "spectral_anisotropy_ratio_real_gt": phys_gt["spectral_anisotropy_ratio"],
        }

    return results
