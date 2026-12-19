"""Offline Track C checkpoint evaluator, post-12k frozen probe calibrator & Cross-Conformal CLI.

Lets any mirrored mid-run or completed Track C checkpoint (e.g. `checkpoint_latest.pt` at step
`12,000`) emit:
  1. Split `CALIFUSE-CRC` patient-cluster conformal summaries (`val_conformal_summary.json`),
  2. Patient-disjoint **Leave-One-Patient-Out (`LOPO`) / `K`-Fold Cross-Conformal Risk Control**
     (`--cross-conformal`) resolving the `C=5` split-CRC wall (`min_alpha=1/6=0.1667`) so
     `alpha=0.05` and `alpha=0.10` achieve valid, non-vacuous coverage across `N >= 20` non-test
     patient clusters while keeping `test` patients strictly sealed (`LAW-01`), AND
  3. Fast, lightweight post-pretraining head calibration (`fit_frozen_mrl_probes` /
     `--fit-frozen-probes`) that fits `califuse_classifiers` and `WholeStripGatedABMIL` on frozen
     embeddings WITHOUT modifying a single backbone weight (`backbone_max_abs_diff == 0.0`),
     leaving the source `.pt` checkpoint strictly read-only.

Usage::

    python3 -m trust_histology.track_c_foundation.eval_checkpoint \
        --checkpoint /path/to/checkpoint_latest.pt \
        --data-root /path/to/cohort --patient-manifest /path/to/manifest.json \
        --out-dir /path/to/eval_out --cross-conformal --fit-frozen-probes [--eval-test]
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conformal_gate import CalifuseConformalGate, compute_califuse_jsd
from .models import DryBridgeMRLStudent, WholeStripGatedABMIL
from .trainer import (
    TrackCConfig,
    TrackCTrainer,
    _DirectoryOrSyntheticBatchSource,
    set_deterministic_seed,
)


def config_from_checkpoint(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Parse the primitive `config_json` stored by `TrackCTrainer.save_checkpoint` (unknown keys dropped)."""
    raw = ckpt.get("config_json", "{}")
    try:
        cfg_dict = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        cfg_dict = {}
    allowed = {f.name for f in fields(TrackCConfig)}
    out = {k: v for k, v in cfg_dict.items() if k in allowed}
    if "teachers" in out and isinstance(out["teachers"], list):
        out["teachers"] = tuple(str(t) for t in out["teachers"])
    return out


def derive_deterministic_probe_labels(
    z_fit: torch.Tensor,
    z_eval_list: Sequence[torch.Tensor] = (),
    *,
    num_classes: int = 4,
    num_iters: int = 15,
    seed: int = 2026,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Derive deterministic cosine-prototype labels strictly from `z_fit` (zero val/test leakage).

    Used strictly when calibrating probes on unlabeled / synthetic cohorts without ground-truth
    clinical labels; always tagged `label_source='frozen_kmeans_morph_prototypes'`.
    """
    zf = F.normalize(z_fit.detach().float().cpu(), p=2, dim=-1, eps=1e-6)
    n_fit, dim = zf.shape
    k = max(2, min(int(num_classes), max(2, n_fit)))
    rng = np.random.default_rng(int(seed))

    # Deterministic furthest-point seeding on the unit sphere for balanced prototypes
    chosen = [int(rng.integers(0, n_fit))]
    for _ in range(1, k):
        c_mat = zf[chosen]  # (m, D)
        max_sim = (zf @ c_mat.T).max(dim=1).values
        next_idx = int(torch.argmin(max_sim).item())
        chosen.append(next_idx)
    centroids = zf[chosen].clone()  # (k, D)

    for _ in range(max(1, int(num_iters))):
        assign = torch.argmax(zf @ centroids.T, dim=1)
        new_centroids = centroids.clone()
        for cid in range(k):
            mask = assign == cid
            if bool(mask.any().item()):
                new_centroids[cid] = F.normalize(zf[mask].mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6)[0]
        centroids = new_centroids

    fit_labels = torch.argmax(zf @ centroids.T, dim=1).long()
    eval_labels: List[torch.Tensor] = []
    for ze in z_eval_list:
        zeu = F.normalize(ze.detach().float().cpu(), p=2, dim=-1, eps=1e-6)
        eval_labels.append(torch.argmax(zeu @ centroids.T, dim=1).long())
    return fit_labels, eval_labels


def build_hungarian_teacher_soft_prototypes(
    teacher_embeddings_fit: Mapping[str, torch.Tensor],
    *,
    num_classes: int = 4,
    temperature: float = 0.10,
    num_iters: int = 15,
    seed: int = 2026,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Label-free multi-teacher spherical k-means + Hungarian class alignment (§3.2).

    Fits `num_classes` spherical centroids independently in each teacher's representation space,
    aligns every secondary teacher's cluster indices via `K x K` Hungarian maximum-overlap
    matching against the first teacher, and returns temperature-sharpened soft prototype
    posteriors `q_i^(m) = softmax(<e_hat, mu_hat> / tau)` alongside the aligned centroids.
    """
    keys = sorted(teacher_embeddings_fit.keys())
    if not keys:
        raise ValueError("teacher_embeddings_fit cannot be empty")
    k = max(2, int(num_classes))
    tau = max(1e-3, float(temperature))

    raw_assign: Dict[str, np.ndarray] = {}
    raw_centroids: Dict[str, torch.Tensor] = {}
    for idx_t, t_key in enumerate(keys):
        zf = F.normalize(teacher_embeddings_fit[t_key].detach().float().cpu(), p=2, dim=-1, eps=1e-6)
        n_fit = int(zf.shape[0])
        k_eff = min(k, max(2, n_fit))
        rng = np.random.default_rng(int(seed) + 37 * idx_t)
        chosen = [int(rng.integers(0, n_fit))]
        for _ in range(1, k_eff):
            c_mat = zf[chosen]
            max_sim = (zf @ c_mat.T).max(dim=1).values
            chosen.append(int(torch.argmin(max_sim).item()))
        centroids = zf[chosen].clone()
        for _ in range(max(1, int(num_iters))):
            assign = torch.argmax(zf @ centroids.T, dim=1)
            new_c = centroids.clone()
            for cid in range(k_eff):
                mask = assign == cid
                if bool(mask.any().item()):
                    new_c[cid] = F.normalize(zf[mask].mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6)[0]
            centroids = new_c
        raw_assign[t_key] = torch.argmax(zf @ centroids.T, dim=1).numpy()
        raw_centroids[t_key] = centroids

    ref_key = keys[0]
    ref_assign = raw_assign[ref_key]
    aligned_centroids: Dict[str, torch.Tensor] = {ref_key: raw_centroids[ref_key]}
    for t_key in keys[1:]:
        cur_c = raw_centroids[t_key]
        kc = int(cur_c.shape[0])
        kr = int(raw_centroids[ref_key].shape[0])
        overlap = np.zeros((kr, kc), dtype=np.float64)
        cur_a = raw_assign[t_key]
        for r in range(kr):
            for c in range(kc):
                overlap[r, c] = float(np.sum((ref_assign == r) & (cur_a == c)))
        row_ind, col_ind = linear_sum_assignment(-overlap)
        perm = np.arange(kc)
        for r, c in zip(row_ind, col_ind):
            if r < kc:
                perm[r] = c
        aligned_centroids[t_key] = cur_c[torch.tensor(perm, dtype=torch.long)]

    soft_targets: Dict[str, torch.Tensor] = {}
    for t_key in keys:
        zf = F.normalize(teacher_embeddings_fit[t_key].detach().float().cpu(), p=2, dim=-1, eps=1e-6)
        c_mat = aligned_centroids[t_key]
        logits = (zf @ c_mat.T) / tau
        soft_targets[t_key] = F.softmax(logits, dim=-1)
    return soft_targets, aligned_centroids


def fit_frozen_mrl_probes(
    student: DryBridgeMRLStudent,
    mil_head: WholeStripGatedABMIL,
    *,
    z_shared_train: torch.Tensor,
    teacher_embeddings_train: Mapping[str, torch.Tensor],
    tile_labels_train: Optional[torch.Tensor] = None,
    teacher_soft_targets_train: Optional[Mapping[str, torch.Tensor]] = None,
    patient_ids_train: Sequence[str],
    slide_labels_train: Optional[Mapping[str, int]] = None,
    tile_uncertainties_train: Optional[torch.Tensor] = None,
    z_shared_val: Optional[torch.Tensor] = None,
    teacher_embeddings_val: Optional[Mapping[str, torch.Tensor]] = None,
    tile_labels_val: Optional[torch.Tensor] = None,
    patient_ids_val: Optional[Sequence[str]] = None,
    tile_uncertainties_val: Optional[torch.Tensor] = None,
    epochs: int = 50,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.05,
    lambda_mil_unc: float = 0.25,
    lambda_mil_ent: float = 0.05,
    seed: int = 2026,
    label_source: str = "supervised",
) -> Dict[str, Any]:
    """Fit `califuse_classifiers` and `WholeStripGatedABMIL` cleanly on frozen MRL embeddings.

    Supports both supervised hard labels (`tile_labels_train`) and label-free Hungarian-aligned
    multi-teacher soft prototype distillation (`teacher_soft_targets_train`, Wave-4 §3.2).
    Strictly freezes the entire `DryBridgeMRLStudent` backbone in `.eval()` mode with
    `requires_grad=False`, verifies bit-exact `0.0` drift across all backbone parameters, and
    optimizes ONLY `student.califuse_classifiers` and `mil_head` (with ACMIL uncertainty +
    attention-entropy regularization) on detached frozen embeddings.
    """
    t0 = time.perf_counter()
    set_deterministic_seed(int(seed))
    device = next(student.parameters()).device

    n_train = int(z_shared_train.shape[0])
    if n_train < 2 or len(patient_ids_train) != n_train:
        raise ValueError("z_shared_train and patient_ids_train must have matching N >= 2")
    if tile_labels_train is None and not teacher_soft_targets_train:
        raise ValueError("Provide either tile_labels_train or teacher_soft_targets_train")
    if tile_labels_train is not None and int(tile_labels_train.shape[0]) != n_train:
        raise ValueError("tile_labels_train length must match z_shared_train")

    # Save original requires_grad state and take bit-exact snapshot of backbone parameters
    orig_student_req = {k: p.requires_grad for k, p in student.named_parameters()}
    orig_mil_req = {k: p.requires_grad for k, p in mil_head.named_parameters()}
    was_student_train = student.training
    was_mil_train = mil_head.training

    backbone_snap: Dict[str, torch.Tensor] = {}
    for name, p in student.named_parameters():
        if name.startswith("califuse_classifiers."):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
            backbone_snap[name] = p.detach().cpu().clone()
    for p in mil_head.parameters():
        p.requires_grad_(True)

    student.eval()
    student.califuse_classifiers.train()
    mil_head.train()

    if tile_labels_train is not None:
        y_tr = tile_labels_train.detach().long().to(device)
    else:
        mean_q = torch.stack(
            [q.detach().float() for q in teacher_soft_targets_train.values()], dim=0  # type: ignore[union-attr]
        ).mean(dim=0)
        y_tr = mean_q.argmax(dim=-1).long().to(device)
    z_tr = z_shared_train.detach().float().to(device)
    u_tr = (
        tile_uncertainties_train.detach().float().to(device)
        if tile_uncertainties_train is not None
        else None
    )

    n_epochs = max(1, int(epochs))
    ce_fn = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    # 1. Fit per-teacher CALIFUSE linear/LayerNorm classifiers on frozen teacher_embeddings
    teacher_stats: Dict[str, Dict[str, float]] = {}
    for t_key, clf in student.califuse_classifiers.items():
        if t_key not in teacher_embeddings_train:
            continue
        x_t = teacher_embeddings_train[t_key].detach().float().to(device)
        soft_q = (
            teacher_soft_targets_train[t_key].detach().float().to(device)
            if (teacher_soft_targets_train is not None and t_key in teacher_soft_targets_train)
            else None
        )
        opt_t = torch.optim.AdamW(clf.parameters(), lr=float(lr), weight_decay=float(weight_decay))

        def _probe_loss(lg: torch.Tensor) -> torch.Tensor:
            if soft_q is not None:
                return -(soft_q * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
            return ce_fn(lg, y_tr)

        with torch.no_grad():
            init_logits = clf(x_t)
            init_loss = float(_probe_loss(init_logits).item())
            init_acc = float((init_logits.argmax(dim=-1) == y_tr).float().mean().item())
        final_loss = init_loss
        for _ in range(n_epochs):
            opt_t.zero_grad(set_to_none=True)
            logits = clf(x_t)
            loss = _probe_loss(logits)
            loss.backward()
            opt_t.step()
            final_loss = float(loss.detach().item())
        with torch.no_grad():
            clf.eval()
            fin_logits = clf(x_t)
            fin_acc = float((fin_logits.argmax(dim=-1) == y_tr).float().mean().item())
        teacher_stats[t_key] = {
            "train_loss_initial": round(init_loss, 5),
            "train_loss_final": round(final_loss, 5),
            "train_acc_initial": round(init_acc, 5),
            "train_acc_final": round(fin_acc, 5),
        }

    # 2. Fit WholeStripGatedABMIL on patient-grouped frozen z_shared bags with ACMIL unc + entropy reg
    pat_to_idx: Dict[str, List[int]] = {}
    for i, pid in enumerate(patient_ids_train):
        pat_to_idx.setdefault(str(pid), []).append(i)
    bags: List[Tuple[str, torch.Tensor, Optional[torch.Tensor], int]] = []
    for pid, idxs in sorted(pat_to_idx.items()):
        idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
        bag_z = z_tr[idx_t]
        bag_u = u_tr[idx_t] if u_tr is not None else None
        if slide_labels_train is not None and pid in slide_labels_train:
            s_lbl = int(slide_labels_train[pid])
        else:
            vals, counts = torch.unique(y_tr[idx_t], return_counts=True)
            s_lbl = int(vals[int(torch.argmax(counts).item())].item())
        bags.append((pid, bag_z, bag_u, s_lbl))

    opt_mil = torch.optim.AdamW(mil_head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    bag_targets = torch.tensor([lbl for _, _, _, lbl in bags], dtype=torch.long, device=device)

    def _mil_objective() -> Tuple[torch.Tensor, torch.Tensor]:
        b_logits: List[torch.Tensor] = []
        reg_pen = z_tr.new_tensor(0.0)
        for _, bz, bu, _ in bags:
            out_b = mil_head(bz, tile_uncertainties=bu)
            b_logits.append(out_b["slide_logits"])
            attn = out_b["attention_weights"].clamp_min(1e-8)
            m_tiles = int(attn.numel())
            if m_tiles > 1 and float(lambda_mil_ent) > 0.0:
                ent = -(attn * torch.log(attn)).sum()
                reg_pen = reg_pen + float(lambda_mil_ent) * F.relu(
                    0.5 * math.log(float(m_tiles)) - ent
                )
            if bu is not None and m_tiles > 1 and float(lambda_mil_unc) > 0.0:
                u_med = torch.median(bu)
                reg_pen = reg_pen + float(lambda_mil_unc) * (attn * F.relu(bu - u_med)).sum()
        logits_t = torch.stack(b_logits, dim=0)
        return ce_fn(logits_t, bag_targets) + reg_pen / float(max(1, len(bags))), logits_t

    with torch.no_grad():
        init_loss_t, init_bag_logits = _mil_objective()
        mil_init_loss = float(init_loss_t.item())
        mil_init_acc = float((init_bag_logits.argmax(dim=-1) == bag_targets).float().mean().item())

    mil_final_loss = mil_init_loss
    for _ in range(n_epochs):
        opt_mil.zero_grad(set_to_none=True)
        loss_mil, _ = _mil_objective()
        loss_mil.backward()
        opt_mil.step()
        mil_final_loss = float(loss_mil.detach().item())

    mil_head.eval()
    student.eval()
    with torch.no_grad():
        _, fin_bag_logits = _mil_objective()
        mil_final_acc = float((fin_bag_logits.argmax(dim=-1) == bag_targets).float().mean().item())
        tr_logits_map = {
            k: student.califuse_classifiers[k](teacher_embeddings_train[k].detach().float().to(device))
            for k in teacher_stats
        }
        tr_jsd = (
            compute_califuse_jsd(tr_logits_map).cpu().numpy()
            if tr_logits_map
            else np.zeros(1, dtype=np.float32)
        )

        # Optional validation metrics on held-out patient embeddings
        val_summary: Optional[Dict[str, Any]] = None
        if (
            teacher_embeddings_val is not None
            and tile_labels_val is not None
            and int(tile_labels_val.shape[0]) > 0
        ):
            y_va = tile_labels_val.detach().long().to(device)
            va_logits_map = {
                k: student.califuse_classifiers[k](teacher_embeddings_val[k].detach().float().to(device))
                for k in teacher_stats
                if k in teacher_embeddings_val
            }
            va_teacher_acc = {
                k: round(float((lg.argmax(dim=-1) == y_va).float().mean().item()), 5)
                for k, lg in va_logits_map.items()
            }
            va_jsd = (
                compute_califuse_jsd(va_logits_map).cpu().numpy()
                if va_logits_map
                else np.zeros(1, dtype=np.float32)
            )
            val_summary = {
                "per_teacher_val_acc": va_teacher_acc,
                "califuse_jsd_val_mean": round(float(np.mean(va_jsd)), 5),
                "califuse_jsd_val_std": round(float(np.std(va_jsd)), 5),
            }
            if z_shared_val is not None and patient_ids_val is not None:
                z_va = z_shared_val.detach().float().to(device)
                u_va = (
                    tile_uncertainties_val.detach().float().to(device)
                    if tile_uncertainties_val is not None
                    else None
                )
                v_pat_map: Dict[str, List[int]] = {}
                for i, pid in enumerate(patient_ids_val):
                    v_pat_map.setdefault(str(pid), []).append(i)
                v_logits, v_targets = [], []
                for pid, idxs in sorted(v_pat_map.items()):
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                    v_logits.append(
                        mil_head(
                            z_va[idx_t],
                            tile_uncertainties=u_va[idx_t] if u_va is not None else None,
                        )["slide_logits"]
                    )
                    vals, counts = torch.unique(y_va[idx_t], return_counts=True)
                    v_targets.append(int(vals[int(torch.argmax(counts).item())].item()))
                if v_logits:
                    vl_t = torch.stack(v_logits, dim=0)
                    vt_t = torch.tensor(v_targets, dtype=torch.long, device=device)
                    val_summary["abmil_val_slide_acc"] = round(
                        float((vl_t.argmax(dim=-1) == vt_t).float().mean().item()), 5
                    )

    # Verify zero perturbation to frozen backbone weights
    backbone_max_diff = 0.0
    for name, snap in backbone_snap.items():
        cur = dict(student.named_parameters())[name].detach().cpu()
        diff = float((cur - snap).abs().max().item())
        if diff > backbone_max_diff:
            backbone_max_diff = diff

    # Restore original grad flags and training modes cleanly
    for name, p in student.named_parameters():
        p.requires_grad_(orig_student_req[name])
    for name, p in mil_head.named_parameters():
        p.requires_grad_(orig_mil_req[name])
    student.train(was_student_train)
    mil_head.train(was_mil_train)

    return {
        "backbone_frozen_verified": bool(backbone_max_diff == 0.0),
        "backbone_max_abs_diff": float(backbone_max_diff),
        "label_source": str(label_source),
        "epochs": n_epochs,
        "lr": float(lr),
        "n_train_tiles": n_train,
        "n_train_bags": len(bags),
        "per_teacher_probes": teacher_stats,
        "califuse_jsd_train_mean": round(float(np.mean(tr_jsd)), 5),
        "califuse_jsd_train_std": round(float(np.std(tr_jsd)), 5),
        "abmil_train_loss_initial": round(mil_init_loss, 5),
        "abmil_train_loss_final": round(mil_final_loss, 5),
        "abmil_train_slide_acc_initial": round(mil_init_acc, 5),
        "abmil_train_slide_acc_final": round(mil_final_acc, 5),
        "abmil_unc_penalty": round(float(torch.exp(mil_head.log_unc_penalty).detach().item()), 5),
        "val_probe_metrics": val_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def _collect_synthetic_cohort_features(
    trainer: TrackCTrainer,
    *,
    n_patients: int,
    samples_per_patient: int,
    split_prefix: str = "PAT_CAL",
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a deterministic multi-patient synthetic cohort through the real Track C student."""
    set_deterministic_seed(int(seed))
    csz = int(trainer.cfg.crop_size)
    bsz = max(2, int(trainer.cfg.batch_size))
    dev = trainer.device

    yy = torch.linspace(0.0, 6.28, csz, device=dev)
    xx = torch.linspace(0.0, 6.28, csz, device=dev)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    rings = 0.5 + 0.5 * torch.sin(2.0 * gx) * torch.cos(2.0 * gy)

    he_list: List[torch.Tensor] = []
    pat_list: List[str] = []
    for p_idx in range(int(n_patients)):
        pid = f"{split_prefix}_{p_idx + 1:02d}"
        for k in range(max(1, int(samples_per_patient))):
            phase = 0.25 * float(p_idx) + 0.17 * float(k)
            freq = 2.0 + 0.35 * float((p_idx + k) % 4)
            crypt = torch.sigmoid(4.0 * (torch.sin(freq * gx + phase) * torch.cos(freq * gy) - 0.15))
            img = torch.zeros((3, csz, csz), device=dev, dtype=torch.float32)
            img[0] = (0.86 - 0.45 * crypt - 0.10 * rings).clamp(0.05, 0.98)
            img[1] = (0.83 - 0.62 * crypt - 0.22 * rings).clamp(0.05, 0.98)
            img[2] = (0.88 - 0.25 * crypt - 0.08 * rings).clamp(0.05, 0.98)
            noise_scale = 0.015 + 0.015 * float(k % 3)
            img = (img + noise_scale * torch.randn_like(img)).clamp(0.0, 1.0)
            he_list.append(img)
            pat_list.append(pid)

    from .losses import warp_tensor_homography_3x3
    from .trainer import sample_projective_homography_3x3, stainblind_he_to_dry_bridge

    z_raw_a_all: List[torch.Tensor] = []
    z_raw_b_all: List[torch.Tensor] = []
    z_shared_a_all: List[torch.Tensor] = []
    z_shared_b_all: List[torch.Tensor] = []
    emb_a_all: Dict[str, List[torch.Tensor]] = {k: [] for k in trainer.teachers.teacher_dims}
    emb_b_all: Dict[str, List[torch.Tensor]] = {k: [] for k in trainer.teachers.teacher_dims}
    logits_all: Dict[str, List[torch.Tensor]] = {k: [] for k in trainer.teachers.teacher_dims}
    errors_all: List[float] = []

    trainer.student.eval()
    trainer.teachers.eval()
    with torch.no_grad():
        for start in range(0, len(he_list), bsz):
            he_b = torch.stack(he_list[start : start + bsz], dim=0)
            cur_b = int(he_b.shape[0])
            dry_a = stainblind_he_to_dry_bridge(he_b, training=False)
            h_3x3 = sample_projective_homography_3x3(cur_b, csz, csz, device=dev)
            warped_a, valid_b = warp_tensor_homography_3x3(dry_a, h_3x3)
            gain_j = 0.90 + 0.16 * torch.rand((cur_b, 1, 1, 1), device=dev)
            border_g = (0.70 * gain_j).clamp(0.0, 1.0).expand_as(dry_a)
            dry_b = torch.where(valid_b > 0.5, (warped_a * gain_j).clamp(0.0, 1.0), border_g)

            t_targets = trainer.teachers(he_b)
            out_a = trainer.student(dry_a)
            out_b = trainer.student(dry_b)

            z_raw_a_all.append(out_a["z_raw"].float().cpu())  # type: ignore[union-attr]
            z_raw_b_all.append(out_b["z_raw"].float().cpu())  # type: ignore[union-attr]
            z_shared_a_all.append(out_a["z_shared"].float().cpu())  # type: ignore[union-attr]
            z_shared_b_all.append(out_b["z_shared"].float().cpu())  # type: ignore[union-attr]
            for k in logits_all:
                logits_all[k].append(out_a["teacher_logits"][k].float().cpu())  # type: ignore[index]
                emb_a_all[k].append(out_a["teacher_embeddings"][k].float().cpu())  # type: ignore[index]
                emb_b_all[k].append(out_b["teacher_embeddings"][k].float().cpu())  # type: ignore[index]

            per_t_errs: List[torch.Tensor] = []
            for t_key, t_vec in t_targets.items():
                su = F.normalize(out_a["teacher_embeddings"][t_key].float(), p=2, dim=-1)  # type: ignore[index]
                tu = F.normalize(t_vec.float(), p=2, dim=-1)
                per_t_errs.append((0.5 * (1.0 - (su * tu).sum(dim=-1))).clamp(0.0, 1.0))
            cos_err = torch.stack(per_t_errs, dim=0).mean(dim=0)
            errors_all.extend(cos_err.cpu().tolist())

    return {
        "z_raw_a": torch.cat(z_raw_a_all, dim=0),
        "z_raw_b": torch.cat(z_raw_b_all, dim=0),
        "z_shared_a": torch.cat(z_shared_a_all, dim=0),
        "z_shared_b": torch.cat(z_shared_b_all, dim=0),
        "emb_a": {k: torch.cat(v, dim=0) for k, v in emb_a_all.items()},
        "emb_b": {k: torch.cat(v, dim=0) for k, v in emb_b_all.items()},
        "logits": {k: torch.cat(v, dim=0) for k, v in logits_all.items()},
        "errors": errors_all,
        "patient_ids": pat_list,
    }


def _merge_feature_dicts(dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Concatenate feature dicts collected from multiple patient-disjoint non-test splits."""
    valid = [d for d in dicts if d and len(d.get("patient_ids", ())) > 0]
    if not valid:
        raise ValueError("Cannot merge empty feature collection")
    t_keys = sorted(valid[0]["emb_a"].keys())
    return {
        "z_raw_a": torch.cat([d["z_raw_a"] for d in valid], dim=0),
        "z_raw_b": torch.cat([d["z_raw_b"] for d in valid], dim=0),
        "z_shared_a": torch.cat([d["z_shared_a"] for d in valid], dim=0),
        "z_shared_b": torch.cat([d["z_shared_b"] for d in valid], dim=0),
        "emb_a": {k: torch.cat([d["emb_a"][k] for d in valid], dim=0) for k in t_keys},
        "emb_b": {k: torch.cat([d["emb_b"][k] for d in valid], dim=0) for k in t_keys},
        "logits": {k: torch.cat([d["logits"][k] for d in valid], dim=0) for k in t_keys},
        "errors": [e for d in valid for e in d["errors"]],
        "patient_ids": [p for d in valid for p in d["patient_ids"]],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a (mirrored) Track C checkpoint -> split or LOPO/K-Fold Cross-Conformal summary & frozen probes"
    )
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--patient-manifest", type=str, default="")
    p.add_argument("--device", type=str, default="", help="cpu / cuda (default: auto)")
    p.add_argument("--batch-size", type=int, default=0, help="Override val batch size (0 = keep ckpt)")
    p.add_argument("--crop-size", type=int, default=0, help="Override crop size (0 = keep ckpt)")
    p.add_argument("--num-val-batches", type=int, default=8)
    p.add_argument("--eval-test", action="store_true", help="Also evaluate fixed tau_hat on `test` split")
    p.add_argument("--num-test-batches", type=int, default=0)
    p.add_argument("--conformal-alpha", type=float, default=-1.0, help="Override alpha (<0 = keep ckpt)")
    p.add_argument(
        "--cross-conformal",
        action="store_true",
        help="Use patient-disjoint LOPO / K-Fold Cross-Conformal Risk Control pooling non-test cohorts (resolves C=5 wall)",
    )
    p.add_argument(
        "--cross-conformal-folds",
        type=int,
        default=0,
        help="Number of patient folds for cross-conformal (0 = exact LOPO, >=2 = K-fold CV+)",
    )
    p.add_argument(
        "--eval-alphas",
        type=str,
        default="0.05,0.10",
        help="Comma-separated alpha grid reported in cross-conformal summary (default: 0.05,0.10)",
    )
    p.add_argument(
        "--synthetic-n-patients",
        type=int,
        default=0,
        help="Synthetic patient clusters when --cross-conformal --allow-synthetic (default: 24)",
    )
    p.add_argument(
        "--fit-frozen-probes",
        action="store_true",
        help="Calibrate califuse_classifiers & WholeStripGatedABMIL on frozen backbone embeddings",
    )
    p.add_argument("--probe-epochs", type=int, default=40)
    p.add_argument("--probe-lr", type=float, default=1e-2)
    p.add_argument(
        "--save-calibrated-probes",
        type=str,
        default="",
        help="Optional NEW path to write checkpoint with calibrated probe heads (source ckpt stays read-only)",
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-pretrained-teachers", action="store_true")
    p.add_argument("--allow-mock-teachers", action="store_true")
    p.add_argument("--allow-synthetic", action="store_true")
    return p


def evaluate_track_c_checkpoint(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    args = build_arg_parser().parse_args(argv)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Track C checkpoint not found: {ckpt_path}")
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_kwargs = config_from_checkpoint(ckpt)
    out_dir = Path(args.out_dir)

    cfg_kwargs.update(
        {
            "data_root": args.data_root,
            "patient_manifest": args.patient_manifest,
            "overlap_manifest": "",
            "out_dir": str(out_dir),
            "resume": "",
            "smoke_test": False,
            "seed": int(args.seed),
            "pretrained_teachers": not bool(args.no_pretrained_teachers),
            "allow_mock_fallback": bool(args.allow_mock_teachers),
        }
    )
    if int(args.batch_size) > 0:
        cfg_kwargs["batch_size"] = int(args.batch_size)
    if int(args.crop_size) > 0:
        cfg_kwargs["crop_size"] = int(args.crop_size)
    if float(args.conformal_alpha) > 0.0:
        cfg_kwargs["conformal_alpha"] = float(args.conformal_alpha)
    cfg = TrackCConfig(**cfg_kwargs)

    trainer = TrackCTrainer(cfg, device=device)
    # Load only inference weights (student + MIL head); the training-only loss queue is skipped so
    # smoke-sized (queue=128) and full-sized (queue=1024) checkpoints both evaluate cleanly.
    trainer.student.load_state_dict(ckpt["student_state_dict"], strict=True)
    trainer.mil_head.load_state_dict(ckpt["mil_state_dict"], strict=True)
    trainer.step_count = int(ckpt.get("step", 0))
    orig_ckpt_config_json = ckpt.get("config_json", "{}")
    del ckpt
    set_deterministic_seed(int(args.seed))

    val_source = _DirectoryOrSyntheticBatchSource(cfg, split="val")
    if not val_source.he_files and not args.allow_synthetic:
        raise RuntimeError(
            "No real `val` H&E files discovered (check --data-root / --patient-manifest); "
            "refusing to calibrate on the synthetic phantom (pass --allow-synthetic to override)."
        )
    fit_source: Optional[_DirectoryOrSyntheticBatchSource] = _DirectoryOrSyntheticBatchSource(cfg, split="train")
    if not fit_source.he_files and not args.allow_synthetic:
        fit_source = None

    test_source: Optional[_DirectoryOrSyntheticBatchSource] = None
    if args.eval_test:
        test_source = _DirectoryOrSyntheticBatchSource(cfg, split="test")
        if not test_source.he_files and not args.allow_synthetic:
            raise RuntimeError("No real `test` H&E files discovered; refusing synthetic test evaluation.")

    # Legacy default path: exact patient-disjoint split CRC on `val` (100% backwards-compatible)
    if not args.cross_conformal and not args.fit_frozen_probes:
        summary = trainer.calibrate_validation_conformal(
            val_source,
            out_dir,
            fit_source=fit_source,
            save_checkpoint=False,
            num_val_batches=int(args.num_val_batches),
            test_source=test_source,
            num_test_batches=int(args.num_test_batches) if int(args.num_test_batches) > 0 else None,
        )
        summary_out: Dict[str, object] = dict(summary)
        summary_out["source_checkpoint_name"] = ckpt_path.name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "val_conformal_summary.json").write_text(
            json.dumps(summary_out, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary_out, indent=2))
        return summary_out

    # Cross-conformal / Frozen-probe calibration path
    eval_alphas = tuple(
        float(tok.strip()) for tok in str(args.eval_alphas).split(",") if tok.strip()
    )
    if not eval_alphas:
        eval_alphas = (0.05, 0.10)

    n_val_b = max(1, int(args.num_val_batches))
    using_real_data = bool(val_source.he_files)
    if using_real_data:
        parts: List[Dict[str, Any]] = []
        if fit_source is not None and fit_source.he_files:
            parts.append(trainer._collect_conformal_features(fit_source, max(n_val_b, 8)))
        parts.append(trainer._collect_conformal_features(val_source, n_val_b))
        pool_feats = _merge_feature_dicts(parts)
        data_source_tag = "real_pooled_non_test"
    else:
        n_syn_pats = int(args.synthetic_n_patients) if int(args.synthetic_n_patients) > 0 else 24
        pool_feats = _collect_synthetic_cohort_features(
            trainer,
            n_patients=n_syn_pats,
            samples_per_patient=4,
            split_prefix="PAT_NONTEST",
            seed=int(args.seed),
        )
        data_source_tag = "synthetic_phantom_non_test"

    probe_summary: Optional[Dict[str, Any]] = None
    use_jsd = False
    probe_errors_override: Optional[List[float]] = None

    if args.fit_frozen_probes:
        # Strict patient-disjoint split inside non-test pool for probe fitting vs probe evaluation
        all_pats = sorted(set(pool_feats["patient_ids"]))
        split_k = max(1, (2 * len(all_pats)) // 3)
        fit_pat_set = set(all_pats[:split_k])
        p_arr_all = np.asarray(pool_feats["patient_ids"])
        tr_idx = torch.tensor([i for i, p in enumerate(p_arr_all) if p in fit_pat_set], dtype=torch.long)
        va_idx = torch.tensor([i for i, p in enumerate(p_arr_all) if p not in fit_pat_set], dtype=torch.long)
        if int(va_idx.numel()) == 0:
            va_idx = tr_idx

        tr_lbls, [va_lbls, all_lbls] = derive_deterministic_probe_labels(
            pool_feats["z_shared_a"][tr_idx],
            [pool_feats["z_shared_a"][va_idx], pool_feats["z_shared_a"]],
            num_classes=int(trainer.student.num_classes),
            seed=int(args.seed),
        )
        soft_targets_tr, _ = build_hungarian_teacher_soft_prototypes(
            {k: v[tr_idx] for k, v in pool_feats["emb_a"].items()},
            num_classes=int(trainer.student.num_classes),
            temperature=0.10,
            seed=int(args.seed),
        )
        # Estimate detached counterfactual dispersion as tile uncertainties for ACMIL calibration
        u_a_tr = F.normalize(pool_feats["z_shared_a"][tr_idx].float(), p=2, dim=-1, eps=1e-6)
        u_b_tr = F.normalize(pool_feats["z_shared_b"][tr_idx].float(), p=2, dim=-1, eps=1e-6)
        tile_unc_tr = (1.0 - (u_a_tr * u_b_tr).sum(dim=-1)).clamp(0.0, 2.0)

        probe_summary = fit_frozen_mrl_probes(
            trainer.student,
            trainer.mil_head,
            z_shared_train=pool_feats["z_shared_a"][tr_idx],
            teacher_embeddings_train={k: v[tr_idx] for k, v in pool_feats["emb_a"].items()},
            tile_labels_train=tr_lbls,
            teacher_soft_targets_train=soft_targets_tr,
            patient_ids_train=[pool_feats["patient_ids"][int(i)] for i in tr_idx.tolist()],
            tile_uncertainties_train=tile_unc_tr,
            z_shared_val=pool_feats["z_shared_a"][va_idx],
            teacher_embeddings_val={k: v[va_idx] for k, v in pool_feats["emb_a"].items()},
            tile_labels_val=va_lbls,
            patient_ids_val=[pool_feats["patient_ids"][int(i)] for i in va_idx.tolist()],
            epochs=int(args.probe_epochs),
            lr=float(args.probe_lr),
            seed=int(args.seed),
            label_source="hungarian_multi_teacher_prototypes",
        )
        # Recompute teacher_logits from the freshly calibrated frozen probes
        with torch.no_grad():
            trainer.student.eval()
            new_logits: Dict[str, torch.Tensor] = {}
            for k, emb in pool_feats["emb_a"].items():
                if k in trainer.student.califuse_classifiers:
                    new_logits[k] = (
                        trainer.student.califuse_classifiers[k](emb.float().to(device)).cpu()
                    )
            pool_feats["logits"] = new_logits
            mean_probs = torch.stack(
                [F.softmax(lg, dim=-1) for lg in new_logits.values()], dim=0
            ).mean(dim=0)
            pred_cls = mean_probs.argmax(dim=-1)
            probe_errors_override = (pred_cls != all_lbls).float().tolist()
        use_jsd = True

        if args.save_calibrated_probes:
            save_p = Path(args.save_calibrated_probes)
            if save_p.resolve() == ckpt_path.resolve():
                raise ValueError("--save-calibrated-probes must not overwrite source --checkpoint")
            save_p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "step": int(trainer.step_count),
                "student_state_dict": {
                    k: v.detach().cpu() for k, v in trainer.student.state_dict().items()
                },
                "mil_state_dict": {
                    k: v.detach().cpu() for k, v in trainer.mil_head.state_dict().items()
                },
                "config_json": orig_ckpt_config_json,
                "probe_calibration_json": json.dumps(probe_summary),
            }
            tmp_p = save_p.with_suffix(".tmp.pt")
            torch.save(payload, tmp_p)
            tmp_p.replace(save_p)

    gate = CalifuseConformalGate(
        w_jsd=0.45 if use_jsd else 0.0,
        w_orth=0.35 if use_jsd else 0.60,
        w_disp=0.20 if use_jsd else 0.40,
        subspace_dim=min(16, max(2, int(pool_feats["z_raw_a"].shape[0]) // 4)),
    )
    n_folds_arg = int(args.cross_conformal_folds) if int(args.cross_conformal_folds) >= 2 else None

    if args.cross_conformal:
        cc_summary, deploy_delta = gate.calibrate_cross_conformal_embeddings(
            z_raw_a=pool_feats["z_raw_a"],
            z_raw_b=pool_feats["z_raw_b"],
            errors=pool_feats["errors"],
            patient_ids=pool_feats["patient_ids"],
            teacher_embeddings_a=pool_feats["emb_a"],
            teacher_embeddings_b=pool_feats["emb_b"],
            teacher_logits=pool_feats["logits"] if use_jsd else None,
            delta_rank=int(trainer.student.delta_rank),
            alpha=float(cfg.conformal_alpha),
            n_folds=n_folds_arg,
            eval_alphas=eval_alphas,
            seed=int(args.seed),
        )
        summary_out = dict(cc_summary)
        if probe_errors_override is not None:
            # Also report cross-conformal triage risk control on the calibrated binary probe error
            probe_gate = CalifuseConformalGate(
                w_jsd=0.45,
                w_orth=0.35,
                w_disp=0.20,
                subspace_dim=min(16, max(2, int(pool_feats["z_raw_a"].shape[0]) // 4)),
            )
            probe_cc, _ = probe_gate.calibrate_cross_conformal_embeddings(
                z_raw_a=pool_feats["z_raw_a"],
                z_raw_b=pool_feats["z_raw_b"],
                errors=probe_errors_override,
                patient_ids=pool_feats["patient_ids"],
                teacher_embeddings_a=pool_feats["emb_a"],
                teacher_embeddings_b=pool_feats["emb_b"],
                teacher_logits=pool_feats["logits"],
                delta_rank=int(trainer.student.delta_rank),
                alpha=float(cfg.conformal_alpha),
                n_folds=n_folds_arg,
                eval_alphas=eval_alphas,
                seed=int(args.seed),
            )
            summary_out["probe_triage_cross_conformal"] = {
                k: v for k, v in probe_cc.items() if k != "folds"
            }
    else:
        summary = trainer.calibrate_validation_conformal(
            val_source,
            out_dir,
            fit_source=fit_source,
            save_checkpoint=False,
            num_val_batches=n_val_b,
            test_source=test_source,
            num_test_batches=int(args.num_test_batches) if int(args.num_test_batches) > 0 else None,
            use_classifier_jsd=use_jsd,
        )
        summary_out = dict(summary)
        deploy_delta = None

    summary_out.update(
        {
            "step": int(trainer.step_count),
            "source_checkpoint_name": ckpt_path.name,
            "val_data_source": data_source_tag,
            "jsd_mode": "calibrated_frozen_mrl_probes" if use_jsd else "disabled_untrained_classifiers",
            "loss_teachers": sorted(trainer.teachers.teacher_dims.keys()),
            "using_pretrained_teachers": dict(trainer.teachers.using_pretrained),
            "all_teachers_pretrained": bool(all(trainer.teachers.using_pretrained.values())),
        }
    )
    if probe_summary is not None:
        summary_out["probe_calibration"] = probe_summary

    if args.cross_conformal and args.eval_test and test_source is not None:
        orig_delta_b = trainer.student.delta_nuisance_basis.detach().clone()
        orig_delta_a = trainer.student.delta_basis_active.detach().clone()
        try:
            if deploy_delta is not None:
                trainer.student.set_delta_nuisance_basis(deploy_delta.to(device))
            if test_source.he_files:
                n_tb = int(args.num_test_batches) if int(args.num_test_batches) > 0 else n_val_b
                t_feats = trainer._collect_conformal_features(test_source, n_tb)
                test_src_tag = "real"
            else:
                t_feats = _collect_synthetic_cohort_features(
                    trainer,
                    n_patients=6,
                    samples_per_patient=4,
                    split_prefix="PAT_TEST",
                    seed=int(args.seed) + 999,
                )
                test_src_tag = "synthetic_phantom"
            test_eval = dict(
                gate.evaluate_heldout_patients_cv(
                    z_raw_a=t_feats["z_raw_a"],
                    z_raw_b=t_feats["z_raw_b"],
                    errors=t_feats["errors"],
                    patient_ids=t_feats["patient_ids"],
                    teacher_embeddings_a=t_feats["emb_a"],
                    teacher_embeddings_b=t_feats["emb_b"],
                    teacher_logits=t_feats["logits"] if use_jsd else None,
                    aggregation="cv_minmax",
                )
            )
            test_eval_mean = dict(
                gate.evaluate_heldout_patients_cv(
                    z_raw_a=t_feats["z_raw_a"],
                    z_raw_b=t_feats["z_raw_b"],
                    errors=t_feats["errors"],
                    patient_ids=t_feats["patient_ids"],
                    teacher_embeddings_a=t_feats["emb_a"],
                    teacher_embeddings_b=t_feats["emb_b"],
                    teacher_logits=t_feats["logits"] if use_jsd else None,
                    aggregation="cv_mean",
                )
            )
            test_eval["cv_mean_cluster_coverage"] = test_eval_mean["cluster_coverage"]
            test_eval["cv_mean_cluster_crc_risk"] = test_eval_mean["empirical_cluster_crc_risk"]
            test_eval["test_data_source"] = test_src_tag
            test_eval["num_test_samples"] = int(len(t_feats["errors"]))
            summary_out["heldout_test"] = test_eval
        finally:
            trainer.student.delta_nuisance_basis.copy_(orig_delta_b)
            trainer.student.delta_basis_active.copy_(orig_delta_a)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "val_conformal_summary.json").write_text(
        json.dumps(summary_out, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary_out, indent=2))
    return summary_out


if __name__ == "__main__":
    evaluate_track_c_checkpoint()
