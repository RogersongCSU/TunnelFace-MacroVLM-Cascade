"""Unified External SOTA & Proposed Model Zoo for CACIE Multi-Benchmark Evaluation.

Every model exposes a clean, identical forward signature:
    logits = model(rgb, prior=None, clahe=None, p_global=None, return_aux=False)
where:
    rgb      : [B, 3, H, W] float32 in [0, 1]
    prior    : [B, 5, H, W] float32 in [0, 1] (optional, ignored by pure-RGB baselines)
    clahe    : [B, 1, H, W] float32 in [0, 1] (optional, used by CLAHE-enabled proposed models)
    p_global : [B, 1, H, W] float32 in [0, 1] (optional, used by Stage II-B cascade models)

Supports standard online/cached HuggingFace/timm/SMP pretrained weights or optional local paths.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch
from torch import nn
from torch.nn import functional as F
import segmentation_models_pytorch as smp
from safetensors.torch import load_file
import timm

from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))
PROJECT_ROOT = _SRC_DIR.parent

from cascade_v4 import (  # noqa: E402
    ASPPLite,
    ConvNeXtLocalFiLMNet,
    build_convnext_encoder,
    extract_convnext_features,
)
from models_v2 import DoubleConv  # noqa: E402
from train_stage2_cascade import (  # noqa: E402
    ConvNeXtRGBLocalNet,
    ConvNeXtWholeCLAHEFiLMNet,
    SWIN_BASE_BACKBONE,
)

SOURCE_DEFAULT: Path | None = None
CACHE_ROOT = Path(os.path.expanduser("~/.cache"))

LOCAL_R50_WEIGHTS = CACHE_ROOT / "torch/hub/checkpoints/resnet50-11ad3fa6.pth"
LOCAL_MITB1_WEIGHTS = (
    CACHE_ROOT
    / "huggingface/hub/models--smp-hub--mit_b1.imagenet/snapshots"
    / "a04bf4f13a549bce677cf79b04852e7510782817/model.safetensors"
)
CNXV2_BACKBONE = "convnextv2_tiny.fcmae_ft_in22k_in1k"

EXTERNAL_SOTA_VARIANTS = (
    "deeplabv3plus_r50",
    "unetplusplus_r50",
    "segformer_mit_b1",
    "manet_r50",
    "upernet_swin_base",
    "clipseg_ft",
    "vlm_hardcrop_cnxv2",
)

EXTRA_CACIE_SOTA_VARIANTS = (
    "crackformer",   # H. Liu et al. (CVPR 2021) — crack-dedicated self-attention & scaling-attention transformer
    "sam2_ft",       # Rostami et al. (2026) paradigm — frozen SAM 2 Hiera-L encoder + fine-tuned multi-scale mask decoder
)

PROPOSED_VARIANTS = (
    "swin_base_whole_rgb",       # Stage II-A Swin-Base + CLAHE (no VLM prior, e.g. DeepCrack)
    "swin_base_whole_vlm",       # Stage II-A Swin-Base + CLAHE + 5ch VLM FiLM
    "cnxv2_local_rgb",           # Pure RGB ConvNeXt-V2 local baseline
    "hetero_cascade_noprior",    # Proposed Swin-Base -> ConvNeXt-V2 Cascade (no VLM prior, e.g. DeepCrack)
    "hetero_cascade_vlm",        # Full Proposed VLM-Prior + Swin-Base -> ConvNeXt-V2 Heterogeneous Cascade
)


def _load_r50_encoder_weights(encoder: nn.Module) -> None:
    if LOCAL_R50_WEIGHTS.is_file():
        state = torch.load(LOCAL_R50_WEIGHTS, map_location="cpu", weights_only=True)
        state.pop("fc.weight", None)
        state.pop("fc.bias", None)
        encoder.load_state_dict(state, strict=True)


def _fix_smp_gn_for_small_batch(module: nn.Module) -> None:
    """Replace 1x1-pooled BatchNorm2d (e.g., ASPP global pooling branch) with GroupNorm so BS=1/2 works."""
    for child in module.modules():
        if isinstance(child, nn.Sequential) and len(child) >= 3 and isinstance(child[0], nn.AdaptiveAvgPool2d):
            for idx, sub in enumerate(child):
                if isinstance(sub, nn.BatchNorm2d):
                    nf = sub.num_features
                    groups = 8 if nf % 8 == 0 else (4 if nf % 4 == 0 else 1)
                    child[idx] = nn.GroupNorm(groups, nf)


class SMPSegWrapper(nn.Module):
    """Unified wrapper for standard SMP external SOTA architectures (DeepLabV3+, U-Net++, SegFormer, MA-Net)."""

    def __init__(self, variant: str, pretrained: bool = True):
        super().__init__()
        self.variant = variant
        self.use_clahe = False
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = False
        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

        use_local_r50 = pretrained and LOCAL_R50_WEIGHTS.is_file()
        r50_w = None if (not pretrained or use_local_r50) else "imagenet"
        if variant == "deeplabv3plus_r50":
            self.net = smp.DeepLabV3Plus(
                encoder_name="resnet50", encoder_weights=r50_w, classes=1,
                encoder_output_stride=16, decoder_atrous_rates=(6, 12, 18),
            )
            _fix_smp_gn_for_small_batch(self.net.decoder)
            if use_local_r50:
                _load_r50_encoder_weights(self.net.encoder)
        elif variant == "unetplusplus_r50":
            self.net = smp.UnetPlusPlus(
                encoder_name="resnet50", encoder_weights=r50_w, classes=1,
                decoder_channels=(256, 128, 64, 32, 16),
            )
            if use_local_r50:
                _load_r50_encoder_weights(self.net.encoder)
        elif variant == "manet_r50":
            self.net = smp.MAnet(
                encoder_name="resnet50", encoder_weights=r50_w, classes=1,
                decoder_channels=(256, 128, 64, 32, 16),
            )
            if use_local_r50:
                _load_r50_encoder_weights(self.net.encoder)
        elif variant == "segformer_mit_b1":
            use_local_mit = pretrained and LOCAL_MITB1_WEIGHTS.is_file()
            mit_w = None if (not pretrained or use_local_mit) else "imagenet"
            self.net = smp.Segformer(
                encoder_name="mit_b1", encoder_weights=mit_w, classes=1,
                decoder_segmentation_channels=256,
            )
            if use_local_mit:
                state = load_file(str(LOCAL_MITB1_WEIGHTS), device="cpu")
                state.pop("head.weight", None)
                state.pop("head.bias", None)
                nn.Module.load_state_dict(self.net.encoder, state, strict=True)
        else:
            raise ValueError(f"Unsupported SMP variant: {variant}")

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        h, w = rgb.shape[-2:]
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        pad_h = (-h) % 32
        pad_w = (-w) % 32
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        out = self.net(x)[..., :h, :w]
        return (out, ()) if return_aux else out

    def gate_summary(self) -> dict[str, float]:
        return {}


class PPMBlock(nn.Module):
    """Pyramid Pooling Module (Xiao et al., UPerNet ECCV 2018) with GroupNorm for small-batch stability."""

    def __init__(self, in_ch: int, out_ch: int, bins=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(b),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.GroupNorm(8, out_ch),
                nn.ReLU(inplace=True),
            )
            for b in bins
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_ch + len(bins) * out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [x] + [F.interpolate(st(x), size=(h, w), mode="bilinear", align_corners=False) for st in self.stages]
        return self.bottleneck(torch.cat(feats, dim=1))


class UPerNetSwinBase(nn.Module):
    """Pure-RGB External SOTA: Swin-Base-IN22K + UPerNet (PPM + FPN, Xiao et al. ECCV 2018 / Liu et al. ICCV 2021)."""

    def __init__(self, img_size: int = 512, fpn_dim: int = 256, drop_path: float = 0.25, pretrained: bool = True):
        super().__init__()
        self.variant = "upernet_swin_base"
        self.use_clahe = False
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = False
        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

        self.encoder = timm.create_model(
            SWIN_BASE_BACKBONE,
            pretrained=bool(pretrained),
            features_only=True,
            out_indices=(0, 1, 2, 3),
            drop_path_rate=drop_path,
            img_size=img_size,
            strict_img_size=False,
            dynamic_img_pad=True,
        )
        c1, c2, c3, c4 = [int(c) for c in self.encoder.feature_info.channels()]
        self.enc_channels = (c1, c2, c3, c4)
        self.ppm = PPMBlock(c4, fpn_dim, bins=(1, 2, 3, 6))
        self.lat3 = nn.Sequential(nn.Conv2d(c3, fpn_dim, 1, bias=False), nn.GroupNorm(8, fpn_dim), nn.ReLU(inplace=True))
        self.lat2 = nn.Sequential(nn.Conv2d(c2, fpn_dim, 1, bias=False), nn.GroupNorm(8, fpn_dim), nn.ReLU(inplace=True))
        self.lat1 = nn.Sequential(nn.Conv2d(c1, fpn_dim, 1, bias=False), nn.GroupNorm(8, fpn_dim), nn.ReLU(inplace=True))
        self.fpn3 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.GroupNorm(8, fpn_dim), nn.ReLU(inplace=True))
        self.fpn2 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.GroupNorm(8, fpn_dim), nn.ReLU(inplace=True))
        self.fpn1 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.GroupNorm(8, fpn_dim), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, fpn_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, fpn_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(fpn_dim, 1, 1),
        )

    def _to_nchw(self, t: torch.Tensor, expected_c: int) -> torch.Tensor:
        if t.ndim == 4 and t.shape[1] != expected_c and t.shape[-1] == expected_c:
            return t.permute(0, 3, 1, 2).contiguous()
        return t

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        h, w = rgb.shape[-2:]
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        feats = self.encoder(x)
        f1, f2, f3, f4 = [self._to_nchw(f, c) for f, c in zip(feats, self.enc_channels)]
        p4 = self.ppm(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        o3 = self.fpn3(p3)
        o2 = self.fpn2(p2)
        o1 = self.fpn1(p1)
        sz = o1.shape[-2:]
        cat = torch.cat([
            o1,
            F.interpolate(o2, size=sz, mode="bilinear", align_corners=False),
            F.interpolate(o3, size=sz, mode="bilinear", align_corners=False),
            F.interpolate(p4, size=sz, mode="bilinear", align_corners=False),
        ], dim=1)
        out = F.interpolate(self.fuse(cat), size=(h, w), mode="bilinear", align_corners=False)
        return (out, ()) if return_aux else out

    def gate_summary(self) -> dict[str, float]:
        return {}


class CLIPSegFineTuneBaseline(nn.Module):
    """End-to-End Fine-Tuned VLM Baseline (CLIPSeg decoder + top vision layers, 352x352 prompt-guided)."""

    def __init__(self, source_root: str | Path | None = SOURCE_DEFAULT, prompt: str = "rock crack and fracture line"):
        super().__init__()
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        from p1_engine import _resolve_clipseg_source

        src_str, local_only = _resolve_clipseg_source(source_root)
        self.variant = "clipseg_ft"
        self.use_clahe = False
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = False
        self.prompt = prompt

        kwargs = {"local_files_only": True} if local_only else {}
        self.model = CLIPSegForImageSegmentation.from_pretrained(src_str, **kwargs)
        proc = CLIPSegProcessor.from_pretrained(src_str, **kwargs)
        tok = proc.tokenizer([prompt], padding=True, return_tensors="pt")
        self.register_buffer("input_ids", tok["input_ids"], persistent=False)
        self.register_buffer("attention_mask", tok["attention_mask"], persistent=False)
        self.register_buffer("clip_mean", torch.tensor((0.48145466, 0.4578275, 0.40821073))[None, :, None, None], persistent=False)
        self.register_buffer("clip_std", torch.tensor((0.26862954, 0.26130258, 0.27577711))[None, :, None, None], persistent=False)

        # Freeze text encoder & bottom vision layers; fine-tune decoder + last 2 vision transformer blocks (PEFT-comparable)
        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.model.decoder.parameters():
            p.requires_grad = True
        for blk in self.model.clip.vision_model.encoder.layers[-2:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.model.clip.vision_model.post_layernorm.parameters():
            p.requires_grad = True

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        b, _, h, w = rgb.shape
        x = F.interpolate(rgb, size=(352, 352), mode="bilinear", align_corners=False)
        x = (x - self.clip_mean.to(x)) / self.clip_std.to(x)
        ids = self.input_ids.to(rgb.device).expand(b, -1)
        attn = self.attention_mask.to(rgb.device).expand(b, -1)
        out = self.model(input_ids=ids, attention_mask=attn, pixel_values=x).logits
        if out.ndim == 2:
            out = out[None, None]
        elif out.ndim == 3:
            out = out[:, None]
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return (out, ()) if return_aux else out

    def gate_summary(self) -> dict[str, float]:
        return {}


class VLMHardCropConvNeXtBaseline(nn.Module):
    """VTECSeg-style Hard-Masking VLM Proposal Baseline: restricts input/output strictly to hard P5 >= 0.5 ROI."""

    def __init__(self, drop_path: float = 0.25, roi_thr: float = 0.50, pretrained: bool = True):
        super().__init__()
        self.variant = "vlm_hardcrop_cnxv2"
        self.use_clahe = False
        self.use_prior = True
        self.use_global_cond = False
        self.is_whole = False
        self.roi_thr = float(roi_thr)
        self.core = ConvNeXtRGBLocalNet(None, drop_path=drop_path, use_aspp=True, backbone=CNXV2_BACKBONE, pretrained=pretrained)

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        if prior is not None:
            hard_roi = (prior[:, 4:5] >= self.roi_thr).to(rgb.dtype)
            # Hard-masked ROI input (mimicking hard crop/region proposal zeroing background)
            rgb_in = rgb * hard_roi
        else:
            hard_roi = None
            rgb_in = rgb
        if return_aux:
            main_logit, aux = self.core(rgb_in, return_aux=True)
            if hard_roi is not None:
                # Hard background suppression outside proposal ROI
                main_logit = main_logit * hard_roi + (-10.0) * (1.0 - hard_roi)
            return main_logit, aux
        main_logit = self.core(rgb_in, return_aux=False)
        if hard_roi is not None:
            main_logit = main_logit * hard_roi + (-10.0) * (1.0 - hard_roi)
        return main_logit

    def gate_summary(self) -> dict[str, float]:
        return self.core.gate_summary()


class ProposedNoPriorWholeNet(nn.Module):
    """Stage II-A Swin-Base + Zero-Init CLAHE + ASPP-Lite (no VLM FiLM, for close-up benchmarks like DeepCrack)."""

    def __init__(self, img_size: int = 512, drop_path: float = 0.25, use_clahe: bool = True, pretrained: bool = True):
        super().__init__()
        self.variant = "swin_base_whole_rgb"
        self.use_clahe = use_clahe
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = True
        self.core = ConvNeXtLocalFiLMNet(
            "convnext_film_tile", None, use_clahe=use_clahe,
            stochastic_depth_prob=drop_path, use_aspp=True,
            backbone=SWIN_BASE_BACKBONE, img_size=img_size, pretrained=pretrained,
        )
        # Freeze unused VLM FiLM parameters so parameter count & gradients reflect pure no-prior mode
        for attr in ("film3", "film2", "film1"):
            m = getattr(self.core, attr, None)
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = False

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        zero_p = torch.zeros((rgb.shape[0], 5, rgb.shape[2], rgb.shape[3]), device=rgb.device, dtype=rgb.dtype)
        return self.core(rgb, zero_p, clahe, None, return_aux=return_aux)

    def gate_summary(self) -> dict[str, float]:
        return self.core.gate_summary()


class ProposedNoPriorCascadeNet(nn.Module):
    """Stage II-B ConvNeXt-V2 Local Cascade receiving Stage II-A Swin-Base P_global via Glob-FiLM (no VLM prior)."""

    def __init__(self, drop_path: float = 0.25, use_clahe: bool = True, pretrained: bool = True):
        super().__init__()
        self.variant = "hetero_cascade_noprior"
        self.use_clahe = use_clahe
        self.use_prior = False
        self.use_global_cond = True
        self.is_whole = False
        self.core = ConvNeXtLocalFiLMNet(
            "convnext_film_hetero_cascade", None, use_clahe=use_clahe,
            stochastic_depth_prob=drop_path, use_aspp=True,
            backbone=CNXV2_BACKBONE, pretrained=pretrained,
        )
        for attr in ("film3", "film2", "film1"):
            m = getattr(self.core, attr, None)
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = False

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        zero_p = torch.zeros((rgb.shape[0], 5, rgb.shape[2], rgb.shape[3]), device=rgb.device, dtype=rgb.dtype)
        return self.core(rgb, zero_p, clahe, p_global, return_aux=return_aux)

    def gate_summary(self) -> dict[str, float]:
        return self.core.gate_summary()


class _CrackFormerSelfAttn(nn.Module):
    """Spatial Self-Attention Block (SAB) for CrackFormer (H. Liu et al., CVPR 2021)."""

    def __init__(self, dim: int, num_heads: int = 4, sr_ratio: int = 1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio
        self.norm1 = nn.GroupNorm(min(8, dim), dim)
        self.q = nn.Conv2d(dim, dim, 1, bias=False)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio, bias=False)
            self.sr_norm = nn.GroupNorm(min(8, dim), dim)
        else:
            self.sr = None
        self.kv = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.ffn = nn.Sequential(
            nn.GroupNorm(min(8, dim), dim),
            nn.Conv2d(dim, dim * 2, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        xn = self.norm1(x)
        q = self.q(xn).reshape(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)
        kv_in = self.sr_norm(self.sr(xn)) if self.sr is not None else xn
        kv = self.kv(kv_in).reshape(b, 2, self.num_heads, self.head_dim, -1)
        k, v = kv[:, 0].transpose(-2, -1), kv[:, 1].transpose(-2, -1)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(-2, -1).reshape(b, c, h, w)
        x = x + self.proj(out)
        x = x + self.ffn(x)
        return x


class _ScalingAttentionBridge(nn.Module):
    """Scaling-Attention Block (SCB) fusing encoder & decoder crack features (CrackFormer, CVPR 2021)."""

    def __init__(self, ch: int):
        super().__init__()
        mid = max(16, ch // 2)
        self.enc_conv = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=1, bias=False), nn.GroupNorm(8, mid), nn.ReLU(inplace=True))
        self.dec_conv = nn.Sequential(nn.Conv2d(ch, mid, 3, padding=1, bias=False), nn.GroupNorm(8, mid), nn.ReLU(inplace=True))
        self.gate = nn.Sequential(nn.Conv2d(mid * 2, ch, 1, bias=False), nn.Sigmoid())
        self.out_conv = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(8, ch), nn.ReLU(inplace=True))

    def forward(self, enc: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        w = self.gate(torch.cat([self.enc_conv(enc), self.dec_conv(dec)], dim=1))
        return self.out_conv(dec + enc * w)


class CrackFormerBaseline(nn.Module):
    """Crack-Dedicated Transformer Baseline: CrackFormer (H. Liu et al., CVPR 2021).

    5-stage SegNet-style max-unpooling hierarchy + spatial self-attention blocks + scaling-attention
    cross-stage bridges + 5-level side-output crack fusion head.
    """

    def __init__(self):
        super().__init__()
        self.variant = "crackformer"
        self.use_clahe = False
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = False
        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

        def _conv_blk(ic, oc):
            return nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1, bias=False), nn.GroupNorm(8, oc), nn.ReLU(inplace=True),
                nn.Conv2d(oc, oc, 3, padding=1, bias=False), nn.GroupNorm(8, oc), nn.ReLU(inplace=True),
            )

        self.enc1 = _conv_blk(3, 64)
        self.enc2 = _conv_blk(64, 128)
        self.enc3 = nn.Sequential(_conv_blk(128, 256), _CrackFormerSelfAttn(256, num_heads=4, sr_ratio=4))
        self.enc4 = nn.Sequential(_conv_blk(256, 384), _CrackFormerSelfAttn(384, num_heads=6, sr_ratio=2))
        self.enc5 = nn.Sequential(_conv_blk(384, 384), _CrackFormerSelfAttn(384, num_heads=6, sr_ratio=1))

        self.pool = nn.MaxPool2d(2, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(2, stride=2)

        self.scb5 = _ScalingAttentionBridge(384)
        self.dec5 = _conv_blk(384, 384)
        self.scb4 = _ScalingAttentionBridge(384)
        self.dec4 = _conv_blk(384, 256)
        self.scb3 = _ScalingAttentionBridge(256)
        self.dec3 = _conv_blk(256, 128)
        self.scb2 = _ScalingAttentionBridge(128)
        self.dec2 = _conv_blk(128, 64)
        self.scb1 = _ScalingAttentionBridge(64)
        self.dec1 = _conv_blk(64, 64)

        self.side5 = nn.Conv2d(384, 1, 1)
        self.side4 = nn.Conv2d(256, 1, 1)
        self.side3 = nn.Conv2d(128, 1, 1)
        self.side2 = nn.Conv2d(64, 1, 1)
        self.side1 = nn.Conv2d(64, 1, 1)
        self.fuse = nn.Conv2d(5, 1, 1)

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        h, w = rgb.shape[-2:]
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        pad_h = (-h) % 32
        pad_w = (-w) % 32
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        ph, pw = x.shape[-2:]

        e1 = self.enc1(x); p1, idx1 = self.pool(e1)
        e2 = self.enc2(p1); p2, idx2 = self.pool(e2)
        e3 = self.enc3(p2); p3, idx3 = self.pool(e3)
        e4 = self.enc4(p3); p4, idx4 = self.pool(e4)
        e5 = self.enc5(p4); p5, idx5 = self.pool(e5)

        u5 = self.unpool(p5, idx5, output_size=e5.size())
        d5 = self.dec5(self.scb5(e5, u5))
        u4 = self.unpool(d5, idx4, output_size=e4.size())
        d4 = self.dec4(self.scb4(e4, u4))
        u3 = self.unpool(d4, idx3, output_size=e3.size())
        d3 = self.dec3(self.scb3(e3, u3))
        u2 = self.unpool(d3, idx2, output_size=e2.size())
        d2 = self.dec2(self.scb2(e2, u2))
        u1 = self.unpool(d2, idx1, output_size=e1.size())
        d1 = self.dec1(self.scb1(e1, u1))

        s1 = self.side1(d1)
        s2 = F.interpolate(self.side2(d2), size=(ph, pw), mode="bilinear", align_corners=False)
        s3 = F.interpolate(self.side3(d3), size=(ph, pw), mode="bilinear", align_corners=False)
        s4 = F.interpolate(self.side4(d4), size=(ph, pw), mode="bilinear", align_corners=False)
        s5 = F.interpolate(self.side5(d5), size=(ph, pw), mode="bilinear", align_corners=False)
        out = self.fuse(torch.cat([s1, s2, s3, s4, s5], dim=1))[..., :h, :w]
        if return_aux:
            return out, (s1[..., :h, :w], s2[..., :h, :w], s3[..., :h, :w])
        return out

    def gate_summary(self) -> dict[str, float]:
        return {}


SAM2_DEFAULT_ROOT: Path | None = None


class SAM2FineTuneBaseline(nn.Module):
    """Segment Any Crack-Style Fine-Tuned SAM 2 Baseline (Rostami et al., 2026 paradigm).

    Freezes the offline SAM 2 Hiera-L vision trunk while fine-tuning the SAM 2 FPN neck and a
    dedicated high-resolution multi-scale crack mask decoder directly on RGB tiles.
    """

    def __init__(self, sam2_root: str | Path | None = SAM2_DEFAULT_ROOT):
        super().__init__()
        import p1_engine as pe

        self.variant = "sam2_ft"
        self.use_clahe = False
        self.use_prior = False
        self.use_global_cond = False
        self.is_whole = False
        self.register_buffer("rgb_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

        pred, _ = pe._load_sam(sam2_root, torch.device("cpu"))
        self.image_encoder = pred.model.image_encoder
        del pred

        # Freeze Hiera-L vision trunk; unfreeze SAM 2 FPN neck + trainable crack mask decoder
        for p in self.image_encoder.parameters():
            p.requires_grad = False
        if hasattr(self.image_encoder, "neck"):
            for p in self.image_encoder.neck.parameters():
                p.requires_grad = True

        self.dec_16 = DoubleConv(256, 256)
        self.dec_8 = DoubleConv(256 + 256, 192)
        self.dec_4 = DoubleConv(192 + 256, 128)
        self.dec_2 = DoubleConv(128, 64)
        self.shallow = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(inplace=True),
        )
        self.dec_1 = DoubleConv(64 + 32, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.aux_4 = nn.Conv2d(128, 1, 1)
        self.aux_8 = nn.Conv2d(192, 1, 1)

    def forward(self, rgb, prior=None, clahe=None, p_global=None, return_aux: bool = False):
        h, w = rgb.shape[-2:]
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        pad_h = (-h) % 64
        pad_w = (-w) % 64
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        ph, pw = x.shape[-2:]

        enc_out = self.image_encoder(x)
        f4, f8, f16 = enc_out["backbone_fpn"][0], enc_out["backbone_fpn"][1], enc_out["backbone_fpn"][2]

        d16 = self.dec_16(f16)
        d8 = self.dec_8(torch.cat([F.interpolate(d16, size=f8.shape[-2:], mode="bilinear", align_corners=False), f8], dim=1))
        d4 = self.dec_4(torch.cat([F.interpolate(d8, size=f4.shape[-2:], mode="bilinear", align_corners=False), f4], dim=1))
        d2 = self.dec_2(F.interpolate(d4, size=(ph // 2, pw // 2), mode="bilinear", align_corners=False))
        d1 = self.dec_1(torch.cat([F.interpolate(d2, size=(ph, pw), mode="bilinear", align_corners=False), self.shallow(x)], dim=1))
        out = self.head(d1)[..., :h, :w]
        if return_aux:
            a4 = F.interpolate(self.aux_4(d4), size=(ph, pw), mode="bilinear", align_corners=False)[..., :h, :w]
            a8 = F.interpolate(self.aux_8(d8), size=(ph, pw), mode="bilinear", align_corners=False)[..., :h, :w]
            return out, (a8, a4)
        return out

    def gate_summary(self) -> dict[str, float]:
        return {}


def build_cacie_model(
    variant: str,
    *,
    source_root: str | Path | None = SOURCE_DEFAULT,
    sam2_checkpoint: str | Path | None = SAM2_DEFAULT_ROOT,
    img_size: int = 512,
    whole_size: int = 1024,
    drop_path: float = 0.25,
    clipseg_prompt: str = "rock crack and fracture line",
    pretrained: bool = True,
) -> nn.Module:
    if variant in ("deeplabv3plus_r50", "unetplusplus_r50", "segformer_mit_b1", "manet_r50"):
        return SMPSegWrapper(variant, pretrained=pretrained)
    if variant == "upernet_swin_base":
        return UPerNetSwinBase(img_size=img_size, drop_path=drop_path, pretrained=pretrained)
    if variant == "clipseg_ft":
        return CLIPSegFineTuneBaseline(source_root=source_root, prompt=clipseg_prompt)
    if variant == "vlm_hardcrop_cnxv2":
        return VLMHardCropConvNeXtBaseline(drop_path=drop_path, pretrained=pretrained)
    if variant == "crackformer":
        return CrackFormerBaseline()
    if variant == "sam2_ft":
        return SAM2FineTuneBaseline(sam2_root=sam2_checkpoint)
    if variant == "cnxv2_local_rgb":
        return ConvNeXtRGBLocalNet(None, drop_path=drop_path, use_aspp=True, backbone=CNXV2_BACKBONE, pretrained=pretrained)
    if variant == "swin_base_whole_rgb":
        return ProposedNoPriorWholeNet(img_size=whole_size, drop_path=drop_path, use_clahe=True, pretrained=pretrained)
    if variant == "swin_base_whole_vlm":
        return ConvNeXtWholeCLAHEFiLMNet(
            None, use_clahe=True, drop_path=drop_path, use_aspp=True,
            backbone=SWIN_BASE_BACKBONE, img_size=whole_size, pretrained=pretrained,
        )
    if variant == "hetero_cascade_noprior":
        return ProposedNoPriorCascadeNet(drop_path=drop_path, use_clahe=True, pretrained=pretrained)
    if variant == "hetero_cascade_vlm":
        m = ConvNeXtLocalFiLMNet(
            "convnext_film_hetero_cascade", None, use_clahe=True,
            stochastic_depth_prob=drop_path, use_aspp=True, backbone=CNXV2_BACKBONE, pretrained=pretrained,
        )
        m.use_prior = True
        m.is_whole = False
        return m
    raise ValueError(f"Unknown CACIE benchmark variant: {variant!r}")


def count_params_m(model: nn.Module) -> tuple[float, float]:
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return total, trainable


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgb = torch.rand(2, 3, 512, 512, device=device)
    pri = torch.rand(2, 5, 512, 512, device=device)
    clh = torch.rand(2, 1, 512, 512, device=device)
    pg = torch.rand(2, 1, 512, 512, device=device)
    all_v = EXTERNAL_SOTA_VARIANTS + PROPOSED_VARIANTS
    print(f"Testing {len(all_v)} CACIE models on {device}:")
    for v in all_v:
        sz = 512
        m = build_cacie_model(v, img_size=sz, whole_size=sz).to(device).eval()
        tot, trn = count_params_m(m)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            y = m(rgb, pri, clh, pg)
        assert y.shape == (2, 1, 512, 512), f"Bad shape {y.shape}"
        print(f"  OK {v:24s} | total={tot:6.2f}M | trainable={trn:6.2f}M | out={tuple(y.shape)}")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
