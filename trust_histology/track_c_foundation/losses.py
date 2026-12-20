"""Loss Suite for Track C (`DryBridge-MRL`): Matryoshka Multi-Teacher KD, `MuCoDi` Queue Contrast,
`3x3` Multi-View Overlap Equivariance, Intra-Patient Hard-Negative NCE, & Debiased UOT Sinkhorn.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import HaarDeGritStem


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

    # To sample frame A at each target pixel (x_b, y_b) of frame B, invert H_{A->B} strictly in FP32
    dev_type = feat.device.type if feat.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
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
        total_cos_sim = 0.0
        per_teacher_metrics: Dict[str, float] = {}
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
            per_teacher_metrics[f"loss_mrl_{t_key}"] = float(t_mrl.detach().item())

            # MuCoDi cached teacher queue InfoNCE
            s_full = F.normalize(s_vec, p=2, dim=-1, eps=1e-6)
            t_full = F.normalize(t_vec, p=2, dim=-1, eps=1e-6)
            pos_cos = (s_full * t_full).sum(dim=-1)
            total_cos_sim += float(pos_cos.mean().detach().item())
            queue: torch.Tensor = getattr(self, f"queue_{t_key}")
            q_snap = queue.detach().clone()
            pos_logits = pos_cos.unsqueeze(-1) / self.temperature
            neg_logits = torch.matmul(s_full, q_snap.T) / self.temperature
            # Mask exact/near-duplicate teacher keys in queue (false negatives) so MuCoDi
            # never repels a student embedding from its own identical teacher target.
            dup_mask = torch.matmul(t_full, q_snap.T) > 0.995
            neg_logits = neg_logits.masked_fill(dup_mask, -1e4)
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
        metrics: Dict[str, float] = {
            "loss_mrl": float(mean_mrl.detach().item()),
            "loss_mucodi": float(mean_mucodi.detach().item()),
            "mrl_cos_sim": total_cos_sim / float(active_teachers),
        }
        metrics.update(per_teacher_metrics)
        return loss, metrics


class MultiViewOverlapEquivarianceLoss(nn.Module):
    """Physical same-cell multi-view overlap equivariance + variance-covariance anti-collapse."""

    def __init__(
        self,
        var_target: float = 1.0,
        cov_weight: float = 0.04,
        var_cov_weight: float = 1.0,
        spatial_var_target: float = 0.50,
        spatial_var_weight: float = 0.50,
    ) -> None:
        super().__init__()
        self.var_target = float(var_target)
        self.cov_weight = float(cov_weight)
        self.var_cov_weight = float(var_cov_weight)
        self.spatial_var_target = float(spatial_var_target)
        self.spatial_var_weight = float(spatial_var_weight)

    def _var_cov_reg(self, z: torch.Tensor) -> torch.Tensor:
        """Scale-decoupled VICReg variance + finite-batch-calibrated correlation decorrelation.

        Computes off-diagonal correlation on standardized channels (`z_centered / std`) so the
        covariance penalty cannot be cheated by shrinking `std -> 0`, and calibrates the
        high-dimensional Wishart baseline when `batch_size < dim` (`min(1, (B-1)/(D-1))`).
        """
        zf = z.float()
        bsz, dim = zf.shape
        if bsz < 2:
            return zf.new_tensor(0.0)
        z_centered = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.var_target - std).mean()

        z_unit = z_centered / std.clamp_min(1e-4)
        corr = (z_unit.T @ z_unit) / float(max(1, bsz - 1))
        off_diag = corr - torch.diag(torch.diag(corr))
        batch_scale = min(1.0, float(max(1, bsz - 1)) / float(max(1, dim - 1)))
        cov_loss = (off_diag.pow(2).sum() / float(dim)) * batch_scale
        return var_loss + self.cov_weight * cov_loss

    def _spatial_var_reg(self, feat_map: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Prevent `stride8_feat` from collapsing to a spatially constant vector."""
        ff = feat_map.float()
        flat = ff.permute(0, 2, 3, 1).reshape(-1, ff.shape[1])
        if flat.shape[0] < 2:
            return ff.new_tensor(0.0), 0.0
        std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-4)
        return F.relu(self.spatial_var_target - std).mean(), float(std.mean().detach().item())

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
        mask_denom = joint_mask.sum().clamp_min(1.0)

        # Symmetric stop-grad cosine equivariance balances gradients across views A and B
        ua = F.normalize(warped_a, p=2, dim=1, eps=1e-6)
        ub = F.normalize(stride8_b.float(), p=2, dim=1, eps=1e-6)
        cos_a_to_b = 1.0 - (ua.detach() * ub).sum(dim=1, keepdim=True)
        cos_b_to_a = 1.0 - (ua * ub.detach()).sum(dim=1, keepdim=True)
        spatial_equiv = 0.5 * ((cos_a_to_b + cos_b_to_a) * joint_mask).sum() / mask_denom

        reg = 0.5 * (self._var_cov_reg(z_shared_a) + self._var_cov_reg(z_shared_b))
        s8_reg_a, s8_std_a = self._spatial_var_reg(stride8_a)
        s8_reg_b, s8_std_b = self._spatial_var_reg(stride8_b)
        s8_reg = 0.5 * (s8_reg_a + s8_reg_b)

        with torch.no_grad():
            za_f = z_shared_a.float()
            zb_f = z_shared_b.float()
            z_std = (
                0.5
                * (
                    torch.sqrt(za_f.var(dim=0, unbiased=False) + 1e-4).mean()
                    + torch.sqrt(zb_f.var(dim=0, unbiased=False) + 1e-4).mean()
                )
                if bsz >= 2
                else za_f.new_tensor(0.0)
            )

        total = (
            spatial_equiv
            + self.var_cov_weight * reg
            + self.spatial_var_weight * s8_reg
        )
        return total, {
            "loss_overlap_spatial": float(spatial_equiv.detach().item()),
            "loss_var_cov": float(reg.detach().item()),
            "z_shared_std": float(z_std.item()),
            "stride8_std": 0.5 * (s8_std_a + s8_std_b),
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

        logits_ab = (za @ zp.T) / self.temperature  # (B, B)
        logits_ba = logits_ab.T

        pat_map: Dict[str, int] = {}
        pat_indices = [pat_map.setdefault(str(p), len(pat_map)) for p in patient_ids]
        pat_tensor = torch.tensor(pat_indices, device=za.device, dtype=torch.long)
        eye = torch.eye(bsz, device=za.device, dtype=torch.bool)
        same_pat = (pat_tensor.unsqueeze(1) == pat_tensor.unsqueeze(0)) & (~eye)

        # Upweight off-diagonal intra-patient negatives so learning patient exposure signature fails
        if bool(same_pat.any().item()):
            boost_log = float(torch.log(torch.tensor(self.intra_patient_boost)))
            boost_mat = same_pat.float() * boost_log
            logits_ab = logits_ab + boost_mat
            logits_ba = logits_ba + boost_mat

        targets = torch.arange(bsz, device=za.device, dtype=torch.long)
        return 0.5 * (
            F.cross_entropy(logits_ab, targets) + F.cross_entropy(logits_ba, targets)
        )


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
        w_haar_hh: float = 0.20,
        haar_rho_max: float = 0.35,
        haar_gamma_ll: float = 0.60,
        haar_hh_l2_weight: float = 0.15,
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
        self.w_haar_hh = float(w_haar_hh)
        self.haar_rho_max = float(haar_rho_max)
        self.haar_gamma_ll = float(haar_gamma_ll)
        self.haar_hh_l2_weight = float(haar_hh_l2_weight)

    def forward(
        self,
        out_view_a: Mapping[str, object],
        out_view_b: Mapping[str, object],
        teacher_targets_a: Mapping[str, torch.Tensor],
        homography_a_to_b_3x3: torch.Tensor,
        patient_ids: Sequence[str],
        serial_he_teacher_bag: Optional[Mapping[str, torch.Tensor]] = None,
        serial_student_out: Optional[Mapping[str, object]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Strictly pair pointwise KD, 3x3 overlap equivariance, and intra-patient NCE on
        # spatially aligned `(out_view_a, out_view_b, teacher_targets_a)` views.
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

        # Unpaired real unstained slides align solely at the distributional level (Debiased UOT)
        # plus variance-covariance anti-collapse — never falsely matched 1-to-1 to random H&E crops.
        uot_loss = kd_loss.new_tensor(0.0)
        serial_reg = kd_loss.new_tensor(0.0)
        if serial_he_teacher_bag:
            serial_src = serial_student_out if serial_student_out is not None else out_view_a
            serial_embs = serial_src["teacher_embeddings"]  # type: ignore[assignment]
            n_t = 0
            for t_key, s_bag in serial_embs.items():  # type: ignore[union-attr]
                if t_key in serial_he_teacher_bag:
                    uot_loss = uot_loss + self.serial_uot(s_bag, serial_he_teacher_bag[t_key])
                    n_t += 1
            if n_t > 0:
                uot_loss = uot_loss / float(n_t)

        if serial_student_out is not None:
            serial_reg = self.overlap_equiv._var_cov_reg(
                serial_student_out["z_shared"]  # type: ignore[arg-type]
            )

        haar_loss = kd_loss.new_tensor(0.0)
        haar_metrics: Dict[str, float] = {}
        if self.w_haar_hh > 0.0:
            gates = []
            for view_out in (out_view_a, out_view_b, serial_student_out):
                if isinstance(view_out, Mapping) and isinstance(view_out.get("freq_gate"), torch.Tensor):
                    gates.append(view_out["freq_gate"])
            if gates:
                h_losses = []
                h_ll_vals, h_hh_vals = [], []
                for g in gates:
                    hl, hm = HaarDeGritStem.compute_hh_attenuation_loss(
                        g,
                        rho_max=self.haar_rho_max,
                        gamma_ll=self.haar_gamma_ll,
                        hh_l2_weight=self.haar_hh_l2_weight,
                    )
                    h_losses.append(hl)
                    h_ll_vals.append(hm["haar_ll_gate"])
                    h_hh_vals.append(hm["haar_hh_gate"])
                haar_loss = torch.stack(h_losses, dim=0).mean()
                ll_avg = float(sum(h_ll_vals) / len(h_ll_vals))
                hh_avg = float(sum(h_hh_vals) / len(h_hh_vals))
                haar_metrics = {
                    "loss_haar_hh": float(haar_loss.detach().item()),
                    "haar_ll_gate": ll_avg,
                    "haar_hh_gate": hh_avg,
                    "haar_hh_to_ll_ratio": hh_avg / max(ll_avg, 1e-6),
                }

        total = (
            kd_loss
            + self.w_overlap * (ov_loss + 0.5 * self.overlap_equiv.var_cov_weight * serial_reg)
            + self.w_intra_nce * nce_loss
            + self.w_serial_uot * uot_loss
            + self.w_haar_hh * haar_loss
        )
        metrics: Dict[str, float] = {
            "loss_total": float(total.detach().item()),
            "loss_intra_nce": float(nce_loss.detach().item()),
            "loss_serial_uot": float(uot_loss.detach().item()),
        }
        metrics.update(kd_metrics)
        metrics.update(ov_metrics)
        metrics.update(haar_metrics)
        if serial_student_out is not None:
            metrics["loss_var_cov_serial"] = float(serial_reg.detach().item())
        return total, metrics
