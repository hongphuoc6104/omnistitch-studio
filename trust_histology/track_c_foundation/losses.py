"""Loss Suite for Track C (`DryBridge-MRL`): Matryoshka Multi-Teacher KD, `MuCoDi` Queue Contrast,
`3x3` Multi-View Overlap Equivariance, Intra-Patient Hard-Negative NCE, & Debiased UOT Sinkhorn.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_tensor_homography_3x3(
    feat: torch.Tensor,
    homography_a_to_b_3x3: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Projective 2-D warp of `feat` (frame A -> frame B) using full `3x3` homographies.

    Strictly enforces `AGENTS.md` Engineering Invariant #1: rejects `2x3` affine truncations
    and performs exact homogeneous projective division `(x'/w', y'/w')`.

    Args:
        feat: `(B, C, H, W)` feature or image tensor in frame A.
        homography_a_to_b_3x3: `(B, 3, 3)` or `(3, 3)` homogeneous pixel-coordinate matrix
            mapping pixel centers `(x_a, y_a, 1)^T` in frame A to `(x_b, y_b, w_b)^T` in frame B.
        valid_mask: Optional `(B, 1, H, W)` validity/tissue mask in frame A.

    Returns:
        warped_feat: `(B, C, H, W)` tensor sampled into frame B coordinates.
        warped_valid: `(B, 1, H, W)` intersection mask of in-bounds pixels in `[0, 1]`.
    """
    if feat.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got {tuple(feat.shape)}")
    bsz, _, height, width = feat.shape

    h_mat = homography_a_to_b_3x3
    if h_mat.ndim == 2:
        h_mat = h_mat.unsqueeze(0).expand(bsz, -1, -1)
    if h_mat.ndim != 3 or h_mat.shape[-2:] != (3, 3):
        raise ValueError(
            f"Invariant #1 violation: homography must have exact 3x3 shape, got {tuple(h_mat.shape)}"
        )
    if h_mat.shape[0] != bsz:
        raise ValueError(f"Batch size mismatch: feat={bsz} vs homography={h_mat.shape[0]}")

    # To sample frame A at each target pixel (x_b, y_b) of frame B, invert H_{A->B} in FP32
    h_b_to_a = torch.linalg.inv(h_mat.float())  # (B, 3, 3)

    ys = torch.arange(height, device=feat.device, dtype=torch.float32) + 0.5
    xs = torch.arange(width, device=feat.device, dtype=torch.float32) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    homog_b = torch.stack([grid_x, grid_y, ones], dim=-1).view(1, height * width, 3)  # (1, HW, 3)

    pts_a = torch.matmul(homog_b, h_b_to_a.transpose(1, 2))  # (B, HW, 3)
    denom = pts_a[..., 2:3]
    safe_denom = torch.where(
        denom.abs() < 1e-6,
        torch.full_like(denom, 1e-6),
        denom,
    )
    xa = pts_a[..., 0:1] / safe_denom
    ya = pts_a[..., 1:2] / safe_denom

    # Convert pixel-center coordinates [0, W] x [0, H] -> normalized [-1, 1] (`align_corners=False`)
    norm_x = (2.0 * xa / float(width)) - 1.0
    norm_y = (2.0 * ya / float(height)) - 1.0
    sample_grid = torch.cat([norm_x, norm_y], dim=-1).view(bsz, height, width, 2)

    warped_feat = F.grid_sample(
        feat.float(),
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).to(feat.dtype)

    base_valid = (
        valid_mask.float()
        if valid_mask is not None
        else torch.ones((bsz, 1, height, width), device=feat.device, dtype=torch.float32)
    )
    warped_valid = F.grid_sample(
        base_valid,
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    in_bounds = (
        (sample_grid[..., 0] >= -1.0)
        & (sample_grid[..., 0] <= 1.0)
        & (sample_grid[..., 1] >= -1.0)
        & (sample_grid[..., 1] <= 1.0)
    ).float().unsqueeze(1)
    return warped_feat, (warped_valid * in_bounds).clamp(0.0, 1.0)


class MatryoshkaMultiTeacherLoss(nn.Module):
    """Nested Matryoshka Multi-Teacher Cosine+L2 KD + `MuCoDi` Cached-Queue Contrastive Loss."""

    def __init__(
        self,
        teacher_dims: Mapping[str, int],
        nested_dims: Sequence[int] = (64, 128, 256, 512, 768),
        queue_size: int = 2048,
        temperature: float = 0.07,
        l2_weight: float = 0.25,
        contrast_weight: float = 0.50,
    ) -> None:
        super().__init__()
        self.teacher_dims = {str(k): int(v) for k, v in teacher_dims.items()}
        self.nested_dims = tuple(sorted({int(d) for d in nested_dims if int(d) > 0}))
        self.queue_size = int(queue_size)
        self.temperature = float(temperature)
        self.l2_weight = float(l2_weight)
        self.contrast_weight = float(contrast_weight)

        for t_key, dim in self.teacher_dims.items():
            gen = torch.Generator()
            gen.manual_seed(3030 + sum(ord(c) for c in t_key))
            init_q = F.normalize(torch.randn(self.queue_size, dim, generator=gen), p=2, dim=-1)
            self.register_buffer(f"queue_{t_key}", init_q)
            self.register_buffer(f"ptr_{t_key}", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _enqueue_teacher_keys(self, t_key: str, unit_teacher: torch.Tensor) -> None:
        queue: torch.Tensor = getattr(self, f"queue_{t_key}")
        ptr_buf: torch.Tensor = getattr(self, f"ptr_{t_key}")
        bsz = unit_teacher.shape[0]
        if bsz >= self.queue_size:
            queue.copy_(unit_teacher[-self.queue_size :].detach())
            ptr_buf[0] = 0
            return
        ptr = int(ptr_buf[0].item())
        end = ptr + bsz
        if end <= self.queue_size:
            queue[ptr:end].copy_(unit_teacher.detach())
        else:
            first = self.queue_size - ptr
            queue[ptr:].copy_(unit_teacher[:first].detach())
            queue[: bsz - first].copy_(unit_teacher[first:].detach())
        ptr_buf[0] = end % self.queue_size

    def forward(
        self,
        student_embeddings: Mapping[str, torch.Tensor],
        teacher_embeddings: Mapping[str, torch.Tensor],
        update_queue: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_mrl = torch.tensor(0.0, dtype=torch.float32)
        total_mucodi = torch.tensor(0.0, dtype=torch.float32)
        active_teachers = 0
        device: Optional[torch.device] = None

        for t_key, dim in self.teacher_dims.items():
            if t_key not in student_embeddings or t_key not in teacher_embeddings:
                continue
            s_vec = student_embeddings[t_key].float()
            t_vec = teacher_embeddings[t_key].float().detach()
            if device is None:
                device = s_vec.device
                total_mrl = total_mrl.to(device)
                total_mucodi = total_mucodi.to(device)

            valid_ds = [d for d in self.nested_dims if d <= dim]
            if not valid_ds or valid_ds[-1] != dim:
                valid_ds.append(dim)

            t_mrl = s_vec.new_tensor(0.0)
            for d in valid_ds:
                s_u = F.normalize(s_vec[:, :d], p=2, dim=-1, eps=1e-6)
                t_u = F.normalize(t_vec[:, :d], p=2, dim=-1, eps=1e-6)
                cos_loss = (1.0 - (s_u * t_u).sum(dim=-1)).mean()
                l2_loss = F.mse_loss(s_u, t_u)
                t_mrl = t_mrl + (cos_loss + self.l2_weight * l2_loss) / float(len(valid_ds))
            total_mrl = total_mrl + t_mrl

            # MuCoDi cached teacher queue InfoNCE
            s_full = F.normalize(s_vec, p=2, dim=-1, eps=1e-6)
            t_full = F.normalize(t_vec, p=2, dim=-1, eps=1e-6)
            queue: torch.Tensor = getattr(self, f"queue_{t_key}")
            q_snap = queue.detach().clone()
            pos_logits = (s_full * t_full).sum(dim=-1, keepdim=True) / self.temperature
            neg_logits = torch.matmul(s_full, q_snap.T) / self.temperature
            all_logits = torch.cat([pos_logits, neg_logits], dim=1)
            labels = torch.zeros(s_full.shape[0], dtype=torch.long, device=s_full.device)
            total_mucodi = total_mucodi + F.cross_entropy(all_logits, labels)

            if update_queue:
                self._enqueue_teacher_keys(t_key, t_full)
            active_teachers += 1

        if active_teachers == 0:
            raise ValueError("No matching teacher keys found between student and teacher dicts")

        mean_mrl = total_mrl / float(active_teachers)
        mean_mucodi = total_mucodi / float(active_teachers)
        loss = mean_mrl + self.contrast_weight * mean_mucodi
        return loss, {
            "loss_mrl": float(mean_mrl.detach().item()),
            "loss_mucodi": float(mean_mucodi.detach().item()),
        }


class MultiViewOverlapEquivarianceLoss(nn.Module):
    """Physical same-cell multi-view overlap equivariance + variance-covariance anti-collapse."""

    def __init__(self, var_target: float = 1.0, cov_weight: float = 0.04) -> None:
        super().__init__()
        self.var_target = float(var_target)
        self.cov_weight = float(cov_weight)

    def _var_cov_reg(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        bsz, dim = zf.shape
        if bsz < 2:
            return zf.new_tensor(0.0)
        z_centered = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.var_target - std).mean()

        cov = (z_centered.T @ z_centered) / float(max(1, bsz - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag.pow(2).sum()) / float(dim)
        return var_loss + self.cov_weight * cov_loss

    def forward(
        self,
        stride8_a: torch.Tensor,
        stride8_b: torch.Tensor,
        homography_img_a_to_b_3x3: torch.Tensor,
        tissue_mask_a: torch.Tensor,
        tissue_mask_b: torch.Tensor,
        z_shared_a: torch.Tensor,
        z_shared_b: torch.Tensor,
        img_to_feat_scale: float = 1.0 / 8.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if homography_img_a_to_b_3x3.shape[-2:] != (3, 3):
            raise ValueError(
                f"Invariant #1 violation: expected 3x3 homography, got {tuple(homography_img_a_to_b_3x3.shape)}"
            )
        bsz = stride8_a.shape[0]
        h_img = (
            homography_img_a_to_b_3x3.unsqueeze(0).expand(bsz, -1, -1).float()
            if homography_img_a_to_b_3x3.ndim == 2
            else homography_img_a_to_b_3x3.float()
        )

        # Conjugation S * H_img * S^{-1} maps stride-8 feature grid coordinates exactly in 3x3
        s_mat = h_img.new_tensor(
            [[img_to_feat_scale, 0.0, 0.0], [0.0, img_to_feat_scale, 0.0], [0.0, 0.0, 1.0]]
        )
        s_inv = h_img.new_tensor(
            [[1.0 / img_to_feat_scale, 0.0, 0.0], [0.0, 1.0 / img_to_feat_scale, 0.0], [0.0, 0.0, 1.0]]
        )
        h_feat = s_mat.unsqueeze(0) @ h_img @ s_inv.unsqueeze(0)

        m8_a = F.adaptive_avg_pool2d(tissue_mask_a.float(), stride8_a.shape[-2:])
        m8_b = F.adaptive_avg_pool2d(tissue_mask_b.float(), stride8_b.shape[-2:])

        warped_a, warped_valid = warp_tensor_homography_3x3(stride8_a.float(), h_feat, m8_a)
        joint_mask = (warped_valid * m8_b).clamp(0.0, 1.0)

        ua = F.normalize(warped_a.detach(), p=2, dim=1, eps=1e-6)
        ub = F.normalize(stride8_b.float(), p=2, dim=1, eps=1e-6)
        cos_diff = 1.0 - (ua * ub).sum(dim=1, keepdim=True)
        spatial_equiv = (cos_diff * joint_mask).sum() / joint_mask.sum().clamp_min(1.0)

        reg = 0.5 * (self._var_cov_reg(z_shared_a) + self._var_cov_reg(z_shared_b))
        total = spatial_equiv + 0.15 * reg
        return total, {
            "loss_overlap_spatial": float(spatial_equiv.detach().item()),
            "loss_var_cov": float(reg.detach().item()),
        }


class DebiasedUnbalancedSinkhornLoss(nn.Module):
    """Log-stabilized Debiased Unbalanced Sinkhorn Divergence `S_{eps, rho}^{UOT}(mu, nu) >= 0`.

    Matches adjacent serial-section feature bags (`Delta z = 3-5 um`) without requiring
    1-to-1 pixel alignment while relaxing strict mass conservation under tissue/fold shifts.
    """

    def __init__(self, eps: float = 0.08, rho: float = 0.50, num_iters: int = 20) -> None:
        super().__init__()
        self.eps = float(eps)
        self.rho = float(rho)
        self.num_iters = int(num_iters)

    def _uot_potential_cost(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xu = F.normalize(x.float(), p=2, dim=-1, eps=1e-6)
        yu = F.normalize(y.float(), p=2, dim=-1, eps=1e-6)
        n, m = xu.shape[0], yu.shape[0]
        # Squared Euclidean distance on unit sphere: 2 - 2 cos(x, y) in [0, 4]
        cost = (2.0 - 2.0 * torch.clamp(xu @ yu.T, -1.0, 1.0)).clamp_min(0.0)

        log_a = xu.new_full((n,), -float(torch.log(torch.tensor(float(n)))))
        log_b = yu.new_full((m,), -float(torch.log(torch.tensor(float(m)))))
        tau = self.rho / (self.rho + self.eps)

        f_pot = torch.zeros(n, device=xu.device, dtype=torch.float32)
        g_pot = torch.zeros(m, device=xu.device, dtype=torch.float32)

        for _ in range(self.num_iters):
            # f_i <- -tau * eps * logsumexp_j( log_b_j + (g_j - C_ij)/eps )
            f_pot = -tau * self.eps * torch.logsumexp(
                log_b.unsqueeze(0) + (g_pot.unsqueeze(0) - cost) / self.eps,
                dim=1,
            )
            g_pot = -tau * self.eps * torch.logsumexp(
                log_a.unsqueeze(1) + (f_pot.unsqueeze(1) - cost) / self.eps,
                dim=0,
            )

        # Dual objective evaluation (Sejourne et al., 2019)
        a_w = torch.exp(log_a)
        b_w = torch.exp(log_b)
        term_f = -self.rho * (a_w * (torch.exp(-f_pot / self.rho) - 1.0)).sum()
        term_g = -self.rho * (b_w * (torch.exp(-g_pot / self.rho) - 1.0)).sum()
        log_pi = (
            log_a.unsqueeze(1)
            + log_b.unsqueeze(0)
            + (f_pot.unsqueeze(1) + g_pot.unsqueeze(0) - cost) / self.eps
        )
        term_kl = -self.eps * (torch.exp(log_pi) - a_w.unsqueeze(1) * b_w.unsqueeze(0)).sum()
        return term_f + term_g + term_kl

    def forward(self, bag_x: torch.Tensor, bag_y: torch.Tensor) -> torch.Tensor:
        if bag_x.ndim != 2 or bag_y.ndim != 2:
            raise ValueError("DebiasedUnbalancedSinkhornLoss expects 2D feature bags (N, D)")
        c_xy = self._uot_potential_cost(bag_x, bag_y)
        c_xx = self._uot_potential_cost(bag_x, bag_x)
        c_yy = self._uot_potential_cost(bag_y, bag_y)
        return F.relu(c_xy - 0.5 * (c_xx + c_yy))


class IntraPatientHardNegativeNCELoss(nn.Module):
    """Kills `Patient-ID` shortcut memorization by weighting intra-patient distinct patches harder."""

    def __init__(self, temperature: float = 0.10, intra_patient_boost: float = 2.0) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.intra_patient_boost = float(intra_patient_boost)

    def forward(
        self,
        z_anchor: torch.Tensor,
        z_pos: torch.Tensor,
        patient_ids: Sequence[str],
    ) -> torch.Tensor:
        za = F.normalize(z_anchor.float(), p=2, dim=-1, eps=1e-6)
        zp = F.normalize(z_pos.float(), p=2, dim=-1, eps=1e-6)
        bsz = za.shape[0]
        if len(patient_ids) != bsz:
            raise ValueError(f"Expected {bsz} patient_ids, got {len(patient_ids)}")

        logits = (za @ zp.T) / self.temperature  # (B, B)
        same_pat = torch.zeros((bsz, bsz), device=za.device, dtype=torch.bool)
        for i in range(bsz):
            for j in range(bsz):
                if i != j and str(patient_ids[i]) == str(patient_ids[j]):
                    same_pat[i, j] = True

        # Upweight off-diagonal intra-patient negatives so learning patient exposure signature fails
        if bool(same_pat.any().item()):
            logits = logits + same_pat.float() * float(
                torch.log(torch.tensor(self.intra_patient_boost))
            )

        targets = torch.arange(bsz, device=za.device, dtype=torch.long)
        return F.cross_entropy(logits, targets)


class TrackCLossSuite(nn.Module):
    """Unified Track C loss coordinator for Colab GPU & local smoke training."""

    def __init__(
        self,
        teacher_dims: Mapping[str, int],
        nested_dims: Sequence[int] = (64, 128, 256, 512, 768),
        queue_size: int = 2048,
        w_overlap: float = 0.60,
        w_serial_uot: float = 0.35,
        w_intra_nce: float = 0.25,
    ) -> None:
        super().__init__()
        self.mrl_kd = MatryoshkaMultiTeacherLoss(
            teacher_dims=teacher_dims,
            nested_dims=nested_dims,
            queue_size=queue_size,
        )
        self.overlap_equiv = MultiViewOverlapEquivarianceLoss()
        self.serial_uot = DebiasedUnbalancedSinkhornLoss()
        self.intra_nce = IntraPatientHardNegativeNCELoss()
        self.w_overlap = float(w_overlap)
        self.w_serial_uot = float(w_serial_uot)
        self.w_intra_nce = float(w_intra_nce)

    def forward(
        self,
        out_view_a: Mapping[str, object],
        out_view_b: Mapping[str, object],
        teacher_targets_a: Mapping[str, torch.Tensor],
        homography_a_to_b_3x3: torch.Tensor,
        patient_ids: Sequence[str],
        serial_he_teacher_bag: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        student_embs_a = out_view_a["teacher_embeddings"]  # type: ignore[assignment]
        kd_loss, kd_metrics = self.mrl_kd(student_embs_a, teacher_targets_a)  # type: ignore[arg-type]

        ov_loss, ov_metrics = self.overlap_equiv(
            stride8_a=out_view_a["stride8_feat"],  # type: ignore[arg-type]
            stride8_b=out_view_b["stride8_feat"],  # type: ignore[arg-type]
            homography_img_a_to_b_3x3=homography_a_to_b_3x3,
            tissue_mask_a=out_view_a["tissue_mask"],  # type: ignore[arg-type]
            tissue_mask_b=out_view_b["tissue_mask"],  # type: ignore[arg-type]
            z_shared_a=out_view_a["z_shared"],  # type: ignore[arg-type]
            z_shared_b=out_view_b["z_shared"],  # type: ignore[arg-type]
        )

        nce_loss = self.intra_nce(
            z_anchor=out_view_a["z_shared"],  # type: ignore[arg-type]
            z_pos=out_view_b["z_shared"],  # type: ignore[arg-type]
            patient_ids=patient_ids,
        )

        uot_loss = kd_loss.new_tensor(0.0)
        if serial_he_teacher_bag:
            n_t = 0
            for t_key, s_bag in student_embs_a.items():  # type: ignore[union-attr]
                if t_key in serial_he_teacher_bag:
                    uot_loss = uot_loss + self.serial_uot(s_bag, serial_he_teacher_bag[t_key])
                    n_t += 1
            if n_t > 0:
                uot_loss = uot_loss / float(n_t)

        total = (
            kd_loss
            + self.w_overlap * ov_loss
            + self.w_intra_nce * nce_loss
            + self.w_serial_uot * uot_loss
        )
        metrics: Dict[str, float] = {
            "loss_total": float(total.detach().item()),
            "loss_intra_nce": float(nce_loss.detach().item()),
            "loss_serial_uot": float(uot_loss.detach().item()),
        }
        metrics.update(kd_metrics)
        metrics.update(ov_metrics)
        return total, metrics
