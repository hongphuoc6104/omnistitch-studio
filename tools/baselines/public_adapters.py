"""Zero-shot & fast-finetune adapters for public and internal checkpoints.

All heavy checkpoints reside strictly on the Colab VM SSD (`/content/local_weights`,
`/content/baseline_repos`) per disk rule #29. Every adapter exposes the universal
`vs_bench.tiled_infer.infer` contract: `(B, 3, H, W)` in `[-1, 1]` -> `(B, 3, H, W)` in `[-1, 1]`.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import (
    SLIDE_WHITE_01,
    compute_adaptive_tissue_glass_masks,
    white_balance_he_and_chromatic_mask,
)


class _DSDResidualBlock(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class DSDResNetGenerator(nn.Module):
    """Pure-PyTorch Python-3.13-compatible `Generator` matching `DSD_U.pth` / `DSD_P.pth`.

    Eliminates broken Python 3.13 legacy imports (`tkinter.tix`, custom `SynchronizedBatchNorm2d`)
    from `wwxb2012/digital_staining_knowledge_distillation/Model/CycleGan.py` while matching
    100% of parameter keys (`model_head`, `model_body`, `model_tail`).
    """

    def __init__(
        self,
        input_nc: int = 4,
        output_nc: int = 3,
        n_residual_blocks: int = 9,
        ndf: int = 64,
    ) -> None:
        super().__init__()
        model_head: List[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ndf, 7),
            nn.InstanceNorm2d(ndf),
            nn.ReLU(inplace=True),
        ]
        in_features = ndf
        out_features = in_features * 2
        for _ in range(2):
            model_head += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features * 2
        self.model_head = nn.Sequential(*model_head)

        self.model_body = nn.Sequential(*[_DSDResidualBlock(in_features) for _ in range(n_residual_blocks)])

        model_tail: List[nn.Module] = []
        out_features = in_features // 2
        for _ in range(2):
            model_tail += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features // 2
        model_tail += [nn.ReflectionPad2d(3), nn.Conv2d(ndf, output_nc, 7), nn.Tanh()]
        self.model_tail = nn.Sequential(*model_tail)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.model_head(x)
        h = self.model_body(h)
        return self.model_tail(h)


class DSDKDAdapter(nn.Module):
    """Zero-shot adapter for `DigitalStainingKD` (`DSD_U.pth` / `DSD_P.pth`, IEEE TMI 2025).

    `DSD` was trained on 4-channel inputs `[A_darkfield_rgb, C_light_enhanced_gray]`.
    Supports:
    - `polarity="darkfield_matched"`: maps brightfield `THÔ` tissue attenuation to simulated
      dark-field scattering (`A = (I_0 - I_THÔ) * m_tissue`) + brightfield luminance (`C`),
      honoring the checkpoint's physical input domain.
    - `polarity="raw_brightfield"`: feeds raw brightfield `[THÔ_rgb, THÔ_gray]` directly
      to quantify cross-modality brightfield->darkfield failure without polarity matching.
    """

    def __init__(
        self,
        ckpt_path: Union[str, Path],
        polarity: str = "darkfield_matched",
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.polarity = polarity
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "netG_A2B" in sd:
            sd = sd["netG_A2B"]
        elif isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        cleaned = {k.replace("module.", ""): v for k, v in sd.items()}
        first_w = cleaned["model_head.1.weight"]
        in_nc = int(first_w.shape[1])
        ndf = int(first_w.shape[0])
        n_res = sum(1 for k in cleaned if k.startswith("model_body.") and k.endswith(".conv_block.1.weight"))
        self.net = DSDResNetGenerator(input_nc=in_nc, output_nc=3, n_residual_blocks=n_res, ndf=ndf)
        self.net.load_state_dict(cleaned, strict=True)
        self.in_nc = in_nc
        self.to(device)
        self.eval()

    @torch.no_grad()
    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        x_01 = (x_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        gray_01 = x_01.mean(dim=1, keepdim=True)
        if self.polarity == "darkfield_matched":
            _, m_tissue = compute_adaptive_tissue_glass_masks(x_01)
            # Simulate dark-field scattering intensity from brightfield optical attenuation
            att_01 = ((SLIDE_WHITE_01 - x_01).clamp(0.0, 1.0) * 2.4 * m_tissue).clamp(0.0, 1.0)
            a_m11 = att_01 * 2.0 - 1.0
            # Light-enhanced brightfield channel matched to H&E intensity range
            c_01 = (SLIDE_WHITE_01 - (SLIDE_WHITE_01 - gray_01).clamp(0.0, 1.0) * 1.35 * m_tissue).clamp(0.0, 1.0)
            c_m11 = c_01 * 2.0 - 1.0
        elif self.polarity == "raw_brightfield":
            a_m11 = x_m11
            c_m11 = gray_01 * 2.0 - 1.0
        else:
            raise ValueError(f"Unknown polarity: {self.polarity}")

        inp = torch.cat([a_m11, c_m11], dim=1) if self.in_nc == 4 else a_m11
        return self.net(inp).clamp(-1.0, 1.0)


class DTRAttentionGANAdapter(nn.Module):
    """Zero-shot adapter for `birkhoffkiki/DTR` (`af2he_weight.pth`, Nat Commun 2026 DGR)."""

    def __init__(
        self,
        dtr_repo_dir: Union[str, Path],
        ckpt_path: Union[str, Path],
        polarity: str = "tissue_inverted",
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.polarity = polarity
        repo_str = str(Path(dtr_repo_dir).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        import Attention_GAN  # type: ignore

        if hasattr(Attention_GAN, "Generator"):
            net = Attention_GAN.Generator(64, 3, 3)
        else:
            net = Attention_GAN.Attention_GAN_Generator(64, 3, 3)

        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        cleaned = {k.replace("module.", ""): v for k, v in sd.items()}
        net.load_state_dict(cleaned, strict=False)
        self.net = net
        self.to(device)
        self.eval()

    @torch.no_grad()
    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        x_01 = (x_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        if self.polarity == "tissue_inverted":
            _, m_tissue = compute_adaptive_tissue_glass_masks(x_01)
            inv_01 = ((1.0 - x_01) * m_tissue).clamp(0.0, 1.0)
            inp_m11 = inv_01 * 2.0 - 1.0
        elif self.polarity == "raw_brightfield":
            inp_m11 = x_m11
        else:
            raise ValueError(f"Unknown polarity: {self.polarity}")
        out = self.net(inp_m11)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.clamp(-1.0, 1.0)


def _patch_dvst_repo_for_py313(dvst_repo_dir: Path) -> None:
    """Apply @code-scout's (#79) PyTorch 2.6+ `weights_only=False` patch idempotently."""
    model_py = dvst_repo_dir / "models" / "dvst_modules" / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(f"D-VST model.py not found at {model_py}")
    txt = model_py.read_text(encoding="utf-8")
    old = 'torch.load(checkpoint_path, map_location="cpu")'
    new = 'torch.load(checkpoint_path, map_location="cpu", weights_only=False)'
    if old in txt and "weights_only=" not in txt:
        model_py.write_text(txt.replace(old, new), encoding="utf-8")


class DVSTAdapter(nn.Module):
    """Zero-shot & fast `attn_adapter`-finetunable wrapper for `yangshurong/D-VST` (`FFPE2HE.ckpt`).

    Decouples Pathology morphology (`pose_image` = CTU_P unstained `THÔ`) from Tone reference
    (`source_image` = `51x51` Gaussian-blurred CTU_P `train`-split H&E patch).
    """

    def __init__(
        self,
        dvst_repo_dir: Union[str, Path],
        pretrained_dir: Union[str, Path],
        tone_ref_rgb_01: np.ndarray,
        checkpoint_filename: str = "FFPE2HE.ckpt",
        num_inference_steps: int = 20,
        guidance_scale: Tuple[float, float] = (1.5, 1.5),
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        repo_path = Path(dvst_repo_dir).resolve()
        weights_path = Path(pretrained_dir).resolve()
        _patch_dvst_repo_for_py313(repo_path)

        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        from accelerate import Accelerator
        from omegaconf import OmegaConf
        from models.dvst_modules.model import ModelPipeline  # type: ignore

        base_cfg_path = repo_path / "configs" / "eval" / "infer2_HE2IHC.yaml"
        cfg = OmegaConf.load(str(base_cfg_path))
        cfg.pretrained_model_path = str(weights_path)
        # Critical fix: empty string forces subfolder="vae" lookup inside dvst_pretrained
        cfg.pretrained_vae_path = ""
        cfg.checkpoint_path = str(weights_path / checkpoint_filename)
        cfg.enable_xformers_memory_efficient_attention = False

        self.accelerator = Accelerator()
        self.dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.weight_dtype = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.cfg = cfg
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = list(guidance_scale)

        self.pipeline_model = ModelPipeline(
            config=cfg,
            train_batch_size=1,
            device=self.dev,
            unet_additional_kwargs=OmegaConf.to_container(cfg.unet_additional_kwargs),
            accelerator=self.accelerator,
        )
        self.pipeline_model.to(self.dev, dtype=self.weight_dtype)
        self.pipeline_model.eval()

        # Prepare blurred 51x51 CTU_P train-split H&E tone reference tensor in [-1, 1]
        self.set_tone_reference(tone_ref_rgb_01)

    def set_tone_reference(self, tone_ref_rgb_01: np.ndarray) -> None:
        u8 = np.clip(np.round(tone_ref_rgb_01 * 255.0), 0, 255).astype(np.uint8)
        if u8.shape[0] != 512 or u8.shape[1] != 512:
            u8 = cv2.resize(u8, (512, 512), interpolation=cv2.INTER_AREA)
        blurred_bgr = cv2.GaussianBlur(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), (51, 51), sigmaX=0, sigmaY=0)
        blurred_rgb = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2RGB)
        ref_t = torch.from_numpy(blurred_rgb).permute(2, 0, 1).unsqueeze(0).to(self.dev, dtype=self.weight_dtype)
        self.tone_ref_m11 = ref_t / 127.5 - 1.0
        self.tone_ref_pil_u8 = blurred_rgb

    @torch.no_grad()
    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        """Infer virtual H&E for `(B, 3, H, W)` `[-1, 1]` tiles (native 512x512 supported)."""
        self.pipeline_model.eval()
        outs: List[torch.Tensor] = []
        context_dict = {"context_frames": 32, "context_stride": 1, "context_overlap": 0}

        for b_idx in range(x_m11.shape[0]):
            pose_1 = x_m11[b_idx : b_idx + 1].to(self.dev, dtype=self.weight_dtype)
            _, _, h, w = pose_1.shape
            # D-VST DiT patchify expects multiple of 16 (optimal 512x512)
            th = max(64, ((h + 15) // 16) * 16)
            tw = max(64, ((w + 15) // 16) * 16)
            if (th, tw) != (h, w):
                pose_pad = F.pad(pose_1, (0, tw - w, 0, th - h), mode="reflect")
            else:
                pose_pad = pose_1

            src_ref = self.tone_ref_m11
            if src_ref.shape[-2:] != (th, tw):
                src_ref = F.interpolate(src_ref, size=(th, tw), mode="bilinear", align_corners=False)

            sample_01 = self.pipeline_model.infer(
                source_image=src_ref,
                prompt_embeddings=None,
                pose_image=pose_pad,
                step=self.num_inference_steps,
                guidance_scale=self.guidance_scale,
                context=context_dict,
                size=[th, tw],
                video_length=1,
                random_seed=42,
                accelerator=self.accelerator,
                alpha=1.0,
                block_size=32,
            )
            if sample_01.ndim == 5:
                sample_01 = sample_01[:, :, 0]
            sample_01 = sample_01[:, :, :h, :w].float().clamp(0.0, 1.0)
            outs.append(sample_01 * 2.0 - 1.0)

        return torch.cat(outs, dim=0).to(x_m11.device, dtype=x_m11.dtype)


def finetune_dvst_adapter_fast(
    dvst_adapter: DVSTAdapter,
    aligned_train_loader: Any,
    max_steps: int = 80,
    max_wall_seconds: float = 300.0,
    min_pair_iou: float = 0.35,
    lr: float = 2e-5,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Fast fine-tune `D-VST FFPE2HE` `attn_adapter` + `pos_embed.proj` on CTU_P `train` quasi-pairs.

    Strictly uses `split="train"` coarse-3x3-aligned bilateral pairs passing `pair_iou >= min_pair_iou`.
    Keeps VAE, CLIP Vision encoder, and base PixArt DiT blocks frozen in FP16 while optimizing
    only the lightweight adapter parameters in FP32 master weights for numerical stability on T4.
    """
    ds = getattr(aligned_train_loader, "dataset", None)
    if ds is not None and getattr(ds, "split", "train") != "train":
        raise ValueError("Refusing to fine-tune D-VST on non-train split!")

    pm = dvst_adapter.pipeline_model
    dev = dvst_adapter.dev

    # Freeze everything, unfreeze only attn_adapter & pose input projection in FP32
    pm.requires_grad_(False)
    trainable_params: List[nn.Parameter] = []
    trainable_names: List[str] = []
    for name, param in pm.unet.named_parameters():
        if ("attn_adapter" in name) or ("pos_embed.proj" in name):
            param.data = param.data.float()
            param.requires_grad_(True)
            trainable_params.append(param)
            trainable_names.append(name)

    if not trainable_params:
        # Fallback if checkpoint naming uses adapter/proj_out in cross-attention
        for name, param in pm.unet.named_parameters():
            if "attn2" in name or "pos_embed.proj" in name:
                param.data = param.data.float()
                param.requires_grad_(True)
                trainable_params.append(param)
                trainable_names.append(name)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4, eps=1e-6)
    from models.variational_lower_bound_loss import IDDPM  # type: ignore

    vlb_loss_func = IDDPM(str(1000), learn_sigma=True, pred_sigma=True, snr=False)
    noise_sched = pm.scheduler
    vae_scale = float(getattr(pm.vae.config, "scaling_factor", 0.18215))

    t0 = time.monotonic()
    step = 0
    skipped_low_iou = 0
    losses: List[float] = []
    epoch = 0

    while step < max_steps and (time.monotonic() - t0) < max_wall_seconds:
        if ds is not None and hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)
        epoch += 1
        for batch in aligned_train_loader:
            if step >= max_steps or (time.monotonic() - t0) >= max_wall_seconds:
                break
            ious = batch["pair_iou"]
            mean_iou = float(ious.mean().item()) if isinstance(ious, torch.Tensor) else float(ious)
            if mean_iou < min_pair_iou:
                skipped_low_iou += 1
                continue

            x_pose_m11 = batch["unstained"].to(dev)  # (B, 3, H, W) [-1, 1]
            x_gt_m11 = batch["he"].to(dev)
            gt_01 = (x_gt_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
            gt_wb_01, _, _ = white_balance_he_and_chromatic_mask(gt_01)
            x_gt_m11 = gt_wb_01 * 2.0 - 1.0

            b_sz, _, h, w = x_pose_m11.shape
            # Prepare blurred self-tone reference (51x51 Gaussian blur of target H&E)
            ref_list = []
            clip_imgs = []
            for bi in range(b_sz):
                arr_u8 = (gt_wb_01[bi].permute(1, 2, 0).detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                blur_bgr = cv2.GaussianBlur(cv2.cvtColor(arr_u8, cv2.COLOR_RGB2BGR), (51, 51), 0, 0)
                blur_rgb = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2RGB)
                ref_list.append(torch.from_numpy(blur_rgb).permute(2, 0, 1).float() / 127.5 - 1.0)
                clip_in = pm.clip_image_processor(images=blur_rgb, return_tensors="pt").pixel_values[0]
                clip_imgs.append(clip_in)

            ref_m11 = torch.stack(ref_list, dim=0).to(dev, dtype=dvst_adapter.weight_dtype)
            clip_tensor = torch.stack(clip_imgs, dim=0).to(dev, dtype=dvst_adapter.weight_dtype)

            with torch.no_grad():
                latents = pm.vae.encode(x_gt_m11.to(dtype=dvst_adapter.weight_dtype)).latent_dist.sample()
                latents = (latents * vae_scale).unsqueeze(2)  # (B, 4, 1, H/8, W/8)

            noise = torch.randn_like(latents)
            noise = noise + 0.1 * torch.randn(
                latents.shape[0], latents.shape[1], 1, 1, 1, device=dev, dtype=latents.dtype
            )
            timesteps = torch.randint(0, noise_sched.config.num_train_timesteps, (b_sz,), device=dev).long()
            noisy_latents = vlb_loss_func.q_sample(latents, timesteps, noise=noise).to(
                dev, dtype=dvst_adapter.weight_dtype
            )

            motion_seq = x_pose_m11.unsqueeze(1).to(dtype=dvst_adapter.weight_dtype)  # (B, 1, 3, H, W)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                noise_pred = pm(
                    init_latents=noisy_latents,
                    prompt_embeddings=None,
                    timestep=timesteps,
                    source_image=ref_m11,
                    motion_sequence=motion_seq,
                    clip_image=clip_tensor,
                    guidance_scale=1.0,
                )
                target = (
                    noise
                    if noise_sched.config.prediction_type == "epsilon"
                    else noise_sched.get_velocity(latents, noise, timesteps)
                )
                loss = vlb_loss_func(
                    noise_pred.float(),
                    noisy_latents.float(),
                    latents.float(),
                    timesteps,
                    {},
                    target.float(),
                )
                if isinstance(loss, dict):
                    loss = loss["loss"].mean()
                elif loss.ndim > 0:
                    loss = loss.mean()

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                losses.append(float(loss.item()))
                step += 1
                if log_fn is not None and (step == 1 or step % 20 == 0):
                    log_fn(f"[dvst_ffpe2he_ft] step={step}/{max_steps} ({time.monotonic()-t0:.1f}s) mse={loss.item():.5f}")

    # Restore uniform inference dtype
    pm.to(dev, dtype=dvst_adapter.weight_dtype)
    pm.eval()
    return {
        "completed_steps": step,
        "skipped_low_iou_batches": skipped_low_iou,
        "trainable_param_tensors": len(trainable_params),
        "trainable_params_M": round(sum(p.numel() for p in trainable_params) / 1e6, 3),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "mean_last10_mse": round(float(np.mean(losses[-10:])), 5) if losses else None,
    }


class HistoSynthV9Adapter(nn.Module):
    """Wrapper around `tools.histosynth_v9` supporting legacy checkpoint eval & clean-split train."""

    def __init__(
        self,
        ckpt_path: Optional[Union[str, Path]] = None,
        tile_size: int = 1024,
        overlap: int = 128,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        from tools.histosynth_v9.models import HistoSynthGenerator

        self.dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.ckpt_meta: Dict[str, Any] = {}

        if ckpt_path is not None and Path(ckpt_path).is_file():
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
            self.netG = HistoSynthGenerator(
                base_ch=int(cfg.get("base_ch", 48)),
                use_checkpoint=False,
            )
            sd = payload.get("netG_ema") or payload.get("netG") or payload
            cleaned = {k.replace("module.", ""): v for k, v in sd.items()}
            self.netG.load_state_dict(cleaned, strict=False)
            self.ckpt_meta = {
                "loaded_from": str(ckpt_path),
                "epoch": payload.get("epoch") if isinstance(payload, dict) else None,
                "global_step": payload.get("global_step") if isinstance(payload, dict) else None,
                "format_version": payload.get("format_version") if isinstance(payload, dict) else None,
            }
        else:
            self.netG = HistoSynthGenerator(base_ch=48, use_checkpoint=False)

        self.netG.to(self.dev)
        self.netG.eval()

    @torch.no_grad()
    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        from tools.histosynth_v9.infer_fullfov import infer_fullfov_tiled

        rec_m11, _ = infer_fullfov_tiled(
            self.netG,
            x_m11.to(self.dev),
            tile_size=self.tile_size,
            overlap=self.overlap,
            use_amp=False,
        )
        return rec_m11.to(x_m11.device, dtype=x_m11.dtype)
