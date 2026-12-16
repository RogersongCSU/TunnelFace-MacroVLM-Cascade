"""RGB segmentation baselines supporting standard torchvision/SMP pretrained weights or local caches."""
from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))

import os
from pathlib import Path


import torch
from torch import nn
from torch.nn import functional as F


BASELINE_VARIANTS = ("deeplabv3plus_r50", "convnext_tiny_unet", "segformer_mit_b1")
_CACHE = Path(os.path.expanduser("~/.cache"))
_WEIGHTS = {
    "deeplabv3plus_r50": _CACHE / "torch/hub/checkpoints/resnet50-11ad3fa6.pth",
    "convnext_tiny_unet": _CACHE / "torch/hub/checkpoints/convnext_tiny-983f1562.pth",
    "segformer_mit_b1": _CACHE / "huggingface/hub/models--smp-hub--mit_b1.imagenet/snapshots"
                        / "a04bf4f13a549bce677cf79b04852e7510782817/model.safetensors",
}


def resolve_baseline_weights(variant, source_root=None):
    """Prefer the local cache; also accept the same filename under a supplied asset package."""
    candidate = _WEIGHTS[variant]
    if candidate.is_file():
        return candidate
    if source_root is not None:
        asset = Path(source_root) / "resources" / "weights" / (
            "mit_b1_imagenet.safetensors" if variant == "segformer_mit_b1" else candidate.name)
        if asset.is_file():
            return asset
    return None  # Fall back to standard torchvision / SMP pretrained weights


class ConvNeXtTinyUNet(nn.Module):
    """Use the four torchvision ConvNeXt stages as the skips of a GN U-Net."""

    def __init__(self, weights):
        super().__init__()
        from torchvision.models import convnext_tiny
        if __package__:
            from .models_v2 import DoubleConv
        else:
            from models_v2 import DoubleConv

        if weights is not None:
            network = convnext_tiny(weights=None)
            network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        else:
            network = convnext_tiny(weights="DEFAULT")
        self.encoder = network.features
        self.decode = nn.ModuleList([DoubleConv(768 + 384, 256),
                                     DoubleConv(256 + 192, 128),
                                     DoubleConv(128 + 96, 64)])
        self.half_res = DoubleConv(64, 32)
        self.full_res = DoubleConv(32 + 3, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        features = []
        feature = x
        for i, module in enumerate(self.encoder):
            feature = module(feature)
            if i % 2 == 1:  # stage outputs at 1/4, 1/8, 1/16 and 1/32
                features.append(feature)
        for decoder, skip in zip(self.decode, reversed(features[:-1])):
            feature = F.interpolate(feature, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            feature = decoder(torch.cat((feature, skip), dim=1))
        feature = self.half_res(F.interpolate(feature, scale_factor=2., mode="bilinear", align_corners=False))
        feature = F.interpolate(feature, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.full_res(torch.cat((feature, x), dim=1)))


def _smp_network(variant, weights):
    import segmentation_models_pytorch as smp
    if variant == "deeplabv3plus_r50":
        network = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, classes=1,
                                    encoder_output_stride=16, decoder_atrous_rates=(6, 12, 18))
        # The global-pooling ASPP branch has one spatial pixel even with 512px images.
        # Use GroupNorm there so a one-photo minibatch remains trainable.
        for branch in network.decoder.modules():
            if isinstance(branch, nn.Sequential) and len(branch) >= 3 and isinstance(branch[0], nn.AdaptiveAvgPool2d):
                if not isinstance(branch[2], nn.BatchNorm2d):
                    raise RuntimeError("Unknown SMP ASPP pooling normalization")
                branch[2] = nn.GroupNorm(8, branch[2].num_features)
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            for key in ("fc.weight", "fc.bias"):
                state.pop(key)
    else:
        from safetensors.torch import load_file
        network = smp.Segformer(encoder_name="mit_b1", encoder_weights=None, classes=1,
                                decoder_segmentation_channels=256)
        if weights is not None:
            state = load_file(str(weights), device="cpu")
            for key in ("head.weight", "head.bias"):
                state.pop(key)
    if weights is not None:
        nn.Module.load_state_dict(network.encoder, state, strict=True)
    return network


class RGBBaseline(nn.Module):
    def __init__(self, variant, encoder_weights=None):
        super().__init__()
        if variant not in BASELINE_VARIANTS:
            raise ValueError(f"Unknown RGB baseline {variant!r}")
        self.network = (ConvNeXtTinyUNet(encoder_weights) if variant == "convnext_tiny_unet"
                        else _smp_network(variant, encoder_weights))
        self.variant = variant
        self.register_buffer("rgb_mean", torch.tensor((.485, .456, .406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((.229, .224, .225))[None, :, None, None], persistent=False)
        self.train()

    @property
    def encoder(self):
        return self.network.encoder

    def train(self, mode=True):
        super().train(mode)
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def alpha_values(self):
        return {}

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("Expected floating-point RGB with shape [B,3,H,W]")
        h, w = rgb.shape[-2:]
        x = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        # Preserve original pixel centers on odd native sizes; crop only the temporary padding.
        x = F.pad(x, (0, -w % 32, 0, -h % 32))
        return self.network(x)[..., :h, :w]
