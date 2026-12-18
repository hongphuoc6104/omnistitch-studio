"""Colab GPU Execution Orchestrator for CTU_P Baseline Laboratory (#75).

Runs ZERO-SHOT and FAST-FINETUNE / SHORT-TRAIN baselines on CTU_P data staged on
Colab VM SSD (`/content/local_clinical_data/{4X,10X}`), strictly respecting:
- Manifest patient-level split (`ctup_cohort_manifest.json`): train ONLY on `train`,
  evaluate ONLY on `val` (`0%` `test` access).
- Incremental atomic persistence (`metrics_all.json` + per-method JSON + 1:1 PNG panels)
  after EVERY baseline so zero progress is lost if preempted (CASE-020, CASE-032).
- Wall-clock budget separation (`CASE-023`) and T4/A100 precision guards (`CASE-024/034`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

# Ensure omnistitch-studio root is importable when invoked as a child script (CASE-016)
_THIS_FILE = Path(__file__).resolve()
_STUDIO_ROOT = _THIS_FILE.parents[2]
if str(_STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(_STUDIO_ROOT))

from tools.vs_bench.data import (  # noqa: E402
    VirtualStainingDataset,
    load_native_rgb_01,
    sample_native_tissue_patch,
    white_balance_he_and_chromatic_mask,
)
from tools.baselines.panel_and_eval import (  # noqa: E402
    evaluate_model_on_val,
    render_baseline_comparison_grid,
)
from tools.baselines.public_adapters import (  # noqa: E402
    DSDKDAdapter,
    DTRAttentionGANAdapter,
    DVSTAdapter,
    HistoSynthV9Adapter,
    finetune_dvst_adapter_fast,
)
from tools.baselines.short_trainers import (  # noqa: E402
    ShortTrainConfig,
    train_short_unpaired_baseline,
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _pick_train_he_tone_reference(
    data_roots: Sequence[Path],
    manifest_path: Path,
    patch_size: int = 512,
) -> np.ndarray:
    """Pick a deterministic tissue-rich white-balanced real H&E patch strictly from `train` split."""
    train_ds = VirtualStainingDataset(
        data_roots=data_roots,
        manifest=manifest_path,
        split="train",
        mode="unpaired",
        patch_size=patch_size,
        augment=False,
        seed=2026,
    )
    assert train_ds.split == "train"
    # Prefer 10X H&E if available, else 4X
    he_list = train_ds.he_by_mag.get("10X") or train_ds.he_by_mag.get("4X") or []
    if not he_list:
        raise RuntimeError("No H&E reference images found in train split")
    rec = he_list[0]
    he_01 = load_native_rgb_01(rec.path)
    he_m11 = torch.from_numpy(np.ascontiguousarray(he_01.transpose(2, 0, 1))) * 2.0 - 1.0
    he_patch, _, _ = sample_native_tissue_patch(
        he_m11,
        patch_size=patch_size,
        is_he=True,
        min_tissue_frac=0.35,
        num_candidates=16,
    )
    wb_01, _, _ = white_balance_he_and_chromatic_mask(((he_patch * 0.5 + 0.5).clamp(0.0, 1.0)).unsqueeze(0))
    arr = wb_01[0].permute(1, 2, 0).detach().cpu().numpy()
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _train_histosynth_v9_clean_short(
    train_loader: DataLoader,
    max_steps: int = 220,
    max_wall_seconds: float = 300.0,
    device: str = "cuda",
) -> tuple[HistoSynthV9Adapter, Dict[str, Any]]:
    """Train a clean-split HistoSynth v9 short baseline strictly on leak-free `train` patients."""
    from tools.histosynth_v9.losses import ShiftInvariantPathologyTeacher
    from tools.histosynth_v9.models import MultiScaleSpectralPatchDiscriminator
    from tools.histosynth_v9.trainer import parse_args as v9_parse_args, train_step as v9_train_step

    ds = getattr(train_loader, "dataset", None)
    if ds is not None and getattr(ds, "split", "train") != "train":
        raise ValueError("Refusing to train HistoSynth v9 on non-train split!")

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    adapter = HistoSynthV9Adapter(ckpt_path=None, tile_size=1024, overlap=128, device=dev)
    netG = adapter.netG
    netD = MultiScaleSpectralPatchDiscriminator(base_ch=48).to(dev)

    bt_cand = Path("/content/local_weights/bt_rn50_ep200.torch")
    bt_local = _STUDIO_ROOT / "data" / "external_weights" / "bt_rn50_ep200.torch"
    tw_path = str(bt_cand) if bt_cand.is_file() else (str(bt_local) if bt_local.is_file() else None)
    teacher = ShiftInvariantPathologyTeacher(weights_path=tw_path).to(dev)
    teacher.eval()

    v9_args = v9_parse_args(["--data_root", ".", "--output_dir", "."])
    v9_args.amp = bool(dev.type == "cuda" and torch.cuda.is_bf16_supported())
    v9_args.amp_dtype = "bf16"

    opt_G = torch.optim.AdamW(netG.parameters(), lr=2e-4, betas=(0.5, 0.99))
    opt_D = torch.optim.AdamW(netD.parameters(), lr=2e-4, betas=(0.5, 0.99))

    netG.train()
    netD.train()
    t0 = time.monotonic()
    step = 0
    epoch = 0
    last_log: Dict[str, float] = {}

    while step < max_steps and (time.monotonic() - t0) < max_wall_seconds:
        if ds is not None and hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)
        epoch += 1
        for batch in train_loader:
            if step >= max_steps or (time.monotonic() - t0) >= max_wall_seconds:
                break
            v9_batch = {
                "input": batch["unstained"],
                "gt": batch["he"],
                "struct": torch.empty(0),
                "m_glass": batch["m_glass"],
                "m_tissue": batch["m_tissue"],
            }
            step_metrics = v9_train_step(
                batch=v9_batch,
                netG=netG,
                netD=netD,
                teacher=teacher,
                opt_G=opt_G,
                opt_D=opt_D,
                scaler_G=None,
                scaler_D=None,
                global_step=step,
                args=v9_args,
                device=dev,
            )
            step += 1
            last_log = {k: round(float(v), 4) for k, v in step_metrics.items() if isinstance(v, (int, float))}
            if step == 1 or step % 50 == 0:
                print(
                    f"[histosynth_v9_clean_short] step={step}/{max_steps} ({time.monotonic()-t0:.1f}s) {last_log}",
                    flush=True,
                )

    netG.eval()
    return adapter, {
        "completed_steps": step,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "final_losses": last_log,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run CTU_P zero-shot & fast-finetune baselines on Colab GPU.")
    parser.add_argument("--data-roots", nargs="+", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--weights-root", default=Path("/content/local_weights"), type=Path)
    parser.add_argument("--repos-root", default=Path("/content/baseline_repos"), type=Path)
    parser.add_argument("--bt-weights", default=None, type=Path)
    parser.add_argument("--methods", nargs="*", default=None, help="Optional subset of methods to run")
    parser.add_argument("--patch-size", default=512, type=int)
    parser.add_argument("--short-steps", default=260, type=int)
    parser.add_argument("--short-wall-sec", default=300.0, type=float)
    parser.add_argument("--dvst-steps", default=20, type=int, help="Diffusion sampling steps for D-VST")
    parser.add_argument("--dvst-ft-steps", default=75, type=int, help="Fine-tune steps for D-VST attn_adapter")
    parser.add_argument("--val-unpaired-per-mag", default=16, type=int)
    parser.add_argument("--val-paired-per-mag", default=10, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    if Path("/content").is_dir():
        os.environ.setdefault("HF_HOME", str(args.weights_root / "hf_cache"))
        os.environ.setdefault("TORCH_HOME", str(args.weights_root / "torch_cache"))

    existing_roots = [r.resolve() for r in args.data_roots if r.exists()]
    if not existing_roots:
        raise FileNotFoundError(f"None of --data-roots exist: {args.data_roots}")

    all_methods_default = [
        "dvst_ffpe2he_zeroshot",
        "dvst_ffpe2he_adapter_ft",
        "dsd_u_darkfield_matched_zeroshot",
        "dsd_u_raw_zeroshot",
        "dtr_af2he_inv_zeroshot",
        "dtr_af2he_raw_zeroshot",
        "cyclegan_short",
        "cut_short",
        "stegogan_bl_short",
        "ot_cfm_bl_short",
        "destain_synthpair_bl_short",
        "histosynth_v9_clean_short",
    ]
    selected = args.methods if args.methods else all_methods_default

    agg_path = out_dir / "metrics_all.json"
    agg_payload: Dict[str, Any] = (
        json.loads(agg_path.read_text(encoding="utf-8"))
        if agg_path.is_file()
        else {
            "schema": "ctup_baseline_lab_v1",
            "manifest_path": str(args.manifest),
            "data_roots": [str(r) for r in existing_roots],
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "methods": {},
        }
    )

    visual_bank: Dict[str, List[Dict[str, Any]]] = {}
    tone_ref_01 = _pick_train_he_tone_reference(existing_roots, args.manifest, patch_size=args.patch_size)

    # Shared train loaders (created lazily only if short-train / FT methods are requested)
    unpaired_train_loader: Optional[DataLoader] = None
    aligned_train_loader: Optional[DataLoader] = None

    def get_unpaired_train_loader() -> DataLoader:
        nonlocal unpaired_train_loader
        if unpaired_train_loader is None:
            ds = VirtualStainingDataset(
                data_roots=existing_roots,
                manifest=args.manifest,
                split="train",
                mode="unpaired",
                patch_size=256,
                augment=True,
                seed=2026,
            )
            assert ds.split == "train"
            unpaired_train_loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, drop_last=True)
        return unpaired_train_loader

    def get_aligned_train_loader() -> DataLoader:
        nonlocal aligned_train_loader
        if aligned_train_loader is None:
            ds = VirtualStainingDataset(
                data_roots=existing_roots,
                manifest=args.manifest,
                split="train",
                mode="misaligned_paired",
                patch_size=512,
                prealign_3x3=True,
                augment=True,
                seed=2026,
            )
            assert ds.split == "train"
            aligned_train_loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=2)
        return aligned_train_loader

    dvst_cached: Optional[DVSTAdapter] = None

    for m_name in selected:
        print(f"\n==================== RUNNING BASELINE: {m_name} ====================", flush=True)
        t_start = time.monotonic()
        train_meta: Dict[str, Any] = {"mode": "zero_shot"}
        stabilize_in = False
        model_obj: Optional[Any] = None

        try:
            if m_name == "dvst_ffpe2he_zeroshot":
                dvst_cached = DVSTAdapter(
                    dvst_repo_dir=args.repos_root / "D-VST",
                    pretrained_dir=args.weights_root / "dvst_pretrained",
                    tone_ref_rgb_01=tone_ref_01,
                    checkpoint_filename="FFPE2HE.ckpt",
                    num_inference_steps=args.dvst_steps,
                    device=args.device,
                )
                model_obj = dvst_cached
                train_meta = {"mode": "zero_shot", "source": "yangshurong/D-VST (FFPE2HE.ckpt)", "nfe": args.dvst_steps}

            elif m_name == "dvst_ffpe2he_adapter_ft":
                if dvst_cached is None:
                    dvst_cached = DVSTAdapter(
                        dvst_repo_dir=args.repos_root / "D-VST",
                        pretrained_dir=args.weights_root / "dvst_pretrained",
                        tone_ref_rgb_01=tone_ref_01,
                        checkpoint_filename="FFPE2HE.ckpt",
                        num_inference_steps=args.dvst_steps,
                        device=args.device,
                    )
                ft_stats = finetune_dvst_adapter_fast(
                    dvst_cached,
                    get_aligned_train_loader(),
                    max_steps=args.dvst_ft_steps,
                    max_wall_seconds=args.short_wall_sec,
                    min_pair_iou=0.35,
                    lr=2e-5,
                    log_fn=lambda msg: print(msg, flush=True),
                )
                model_obj = dvst_cached
                train_meta = {"mode": "fast_finetune", "source": "yangshurong/D-VST (FFPE2HE + CTU_P attn_adapter FT)", **ft_stats}

            elif m_name in ("dsd_u_darkfield_matched_zeroshot", "dsd_u_raw_zeroshot"):
                ckpt = args.repos_root / "DSD" / "Model" / "trained" / "DSD_U.pth"
                pol = "darkfield_matched" if "darkfield" in m_name else "raw_brightfield"
                model_obj = DSDKDAdapter(ckpt_path=ckpt, polarity=pol, device=args.device)
                stabilize_in = True
                train_meta = {"mode": "zero_shot", "source": f"DigitalStainingKD DSD_U.pth ({pol})"}

            elif m_name in ("dtr_af2he_inv_zeroshot", "dtr_af2he_raw_zeroshot"):
                ckpt = args.weights_root / "dtr" / "af2he_weight.pth"
                pol = "tissue_inverted" if "_inv_" in m_name else "raw_brightfield"
                model_obj = DTRAttentionGANAdapter(
                    dtr_repo_dir=args.repos_root / "DTR",
                    ckpt_path=ckpt,
                    polarity=pol,
                    device=args.device,
                )
                train_meta = {"mode": "zero_shot", "source": f"birkhoffkiki/DTR af2he_weight.pth ({pol})"}

            elif m_name == "histosynth_v9_legacy_zeroshot":
                v9_dir = args.weights_root / "histosynth_v9_legacy"
                cands = list(v9_dir.rglob("*.pth")) if v9_dir.exists() else []
                best_cands = [c for c in cands if "best" in c.name.lower()] or cands
                if not best_cands:
                    print(f"[SKIP] Legacy HistoSynth v9 checkpoint not staged at {v9_dir} yet.", flush=True)
                    agg_payload["methods"][m_name] = {"status": "skipped_no_legacy_ckpt_staged"}
                    _atomic_write_json(agg_path, agg_payload)
                    continue
                chosen_ckpt = sorted(best_cands)[0]
                model_obj = HistoSynthV9Adapter(ckpt_path=chosen_ckpt, tile_size=1024, overlap=128, device=args.device)
                train_meta = {
                    "mode": "legacy_project_ckpt",
                    "leakage_warning": "Legacy file-split checkpoint had 90% 4X / 100% 10X val patient overlap (ctup_cohort_manifest.json).",
                    **model_obj.ckpt_meta,
                }

            elif m_name in ("cyclegan_short", "cut_short", "stegogan_bl_short", "ot_cfm_bl_short", "destain_synthpair_bl_short"):
                # Release D-VST VRAM before training short baselines
                if dvst_cached is not None:
                    del dvst_cached
                    dvst_cached = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                cfg = ShortTrainConfig(
                    family=m_name,
                    max_steps=args.short_steps,
                    max_wall_seconds=args.short_wall_sec,
                    lr=2e-4,
                    ngf=48,
                    n_blocks=6,
                    device=args.device,
                )
                model_obj, tr_stats = train_short_unpaired_baseline(
                    get_unpaired_train_loader(),
                    cfg,
                    log_fn=lambda msg: print(msg, flush=True),
                )
                stabilize_in = m_name in ("cyclegan_short", "cut_short")
                train_meta = {"mode": "short_unpaired_train", **tr_stats}

            elif m_name == "histosynth_v9_clean_short":
                if dvst_cached is not None:
                    del dvst_cached
                    dvst_cached = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                model_obj, tr_stats = _train_histosynth_v9_clean_short(
                    get_unpaired_train_loader(),
                    max_steps=min(args.short_steps, 220),
                    max_wall_seconds=args.short_wall_sec,
                    device=args.device,
                )
                train_meta = {"mode": "short_unpaired_train_clean_split", **tr_stats}

            else:
                raise ValueError(f"Unknown method: {m_name}")

            # Evaluate strictly on val split
            is_colab_vm = Path("/content").is_dir()
            eval_report, vis_examples = evaluate_model_on_val(
                model_obj,
                data_roots=existing_roots,
                manifest_path=args.manifest,
                pathology_weights_path=args.bt_weights,
                patch_size=args.patch_size,
                max_val_unpaired_per_mag=args.val_unpaired_per_mag,
                max_val_paired_per_mag=args.val_paired_per_mag,
                min_pair_iou=0.30,
                fullfov_seam_check=True,
                tile_size=512,
                overlap=96,
                stabilize_instance_norm=stabilize_in,
                enable_inception_fid=is_colab_vm,
                enable_phikon_v2=is_colab_vm,
                allow_download=is_colab_vm,
                device=args.device,
            )

            visual_bank[m_name] = vis_examples
            single_grid = render_baseline_comparison_grid(
                {m_name: vis_examples},
                panels_dir / f"panel_{m_name}.png",
                crop_display_size=256,
            )

            entry = {
                "status": "ok",
                "total_wall_sec": round(time.monotonic() - t_start, 2),
                "train_or_ckpt_meta": train_meta,
                "panel_png": str(single_grid.name),
                "eval": eval_report,
            }
            agg_payload["methods"][m_name] = entry
            _atomic_write_json(out_dir / f"metrics_{m_name}.json", entry)
            _atomic_write_json(agg_path, agg_payload)

            ov = eval_report["overall"]
            qp = eval_report["quasi_paired_3x3"]["overall"]
            print(
                f"[DONE {m_name}] FD_path={ov.get('fid_pathology')} | KID_path={ov.get('kid_pathology_mean')} | "
                f"edge_corr={ov.get('edge_corr_with_input')} | biphasic={ov.get('he_biphasic_sep')} | "
                f"aniso_fft={ov.get('spectral_anisotropy_ratio')} | SCM={qp.get('scm')} | DISTS={qp.get('dists')}",
                flush=True,
            )

            # Free GPU memory if not D-VST cache needed immediately by next step
            if m_name != "dvst_ffpe2he_zeroshot":
                del model_obj
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[ERROR {m_name}] {exc}\n{tb}", flush=True)
            agg_payload["methods"][m_name] = {
                "status": "error",
                "error": str(exc),
                "traceback": tb[-1500:],
            }
            _atomic_write_json(agg_path, agg_payload)

    if visual_bank:
        render_baseline_comparison_grid(
            visual_bank,
            panels_dir / "panel_all_baselines_1to1.png",
            crop_display_size=224,
        )

    _atomic_write_json(
        out_dir / "RUN_FINISHED.json",
        {"status": "completed", "methods_ran": list(agg_payload["methods"].keys()), "timestamp": time.time()},
    )
    print("ALL_REQUESTED_BASELINES_COMPLETED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
