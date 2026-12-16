"""ResNet34-UNet ablations for RGB and registered whole-photo semantic priors."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from safetensors.torch import load_file

if __package__:
    from .baselines_v2 import BASELINE_VARIANTS, RGBBaseline, resolve_baseline_weights
else:
    from baselines_v2 import BASELINE_VARIANTS, RGBBaseline, resolve_baseline_weights


P2_VARIANTS = ("rgb", "rgb_capacity", "late_fusion_5ch", "multiscale_film_4ch",
               "multiscale_film_5ch", "mismatched_film_5ch", "constant_film_5ch")
VARIANTS = P2_VARIANTS + BASELINE_VARIANTS
RGB_VARIANTS = frozenset(("rgb", "rgb_capacity", *BASELINE_VARIANTS))
LEVELS = (("up3", 256), ("up2", 128), ("up1", 64))


class DoubleConv(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(8, outputs), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(8, outputs), nn.ReLU())


class MultiScaleResidualFiLM(nn.Module):
    """One scale of spatial FiLM. Only the scalar gate is initialized to zero."""
    def __init__(self, prior_channels, channels):
        super().__init__()
        self.condition = nn.Sequential(nn.Conv2d(prior_channels, 32, 3, padding=1),
                                       nn.GroupNorm(8, 32), nn.SiLU(),
                                       nn.Conv2d(32, 2 * channels, 3, padding=1))
        nn.init.normal_(self.condition[-1].weight, std=1e-3)
        nn.init.zeros_(self.condition[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, feature, prior):
        context = F.interpolate(prior.to(feature), size=feature.shape[-2:],
                                mode="bilinear", align_corners=False)
        gamma, beta = self.condition(context).chunk(2, dim=1)
        return feature * (1 + self.alpha * gamma.tanh()) + self.alpha * beta


class RGBSelfModulation(nn.Module):
    """Learn a compact five-channel conditioning signal entirely from decoder features."""
    def __init__(self, channels):
        super().__init__()
        self.visual_projection = nn.Conv2d(channels, 5, 1)
        self.modulation = MultiScaleResidualFiLM(5, channels)

    def forward(self, feature):
        return self.modulation(feature, self.visual_projection(feature))


class CenterDifferenceResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, groups=channels, bias=False)
        self.project = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, feature):
        kernel_sum = self.depthwise.weight.sum(dim=(1, 2, 3))[None, :, None, None]
        differenced = self.depthwise(F.pad(feature, (1, 1, 1, 1), mode="replicate")) - kernel_sum * feature
        return feature + self.project(F.silu(differenced))


def _load_encoder(encoder, path):
    state = load_file(str(Path(path).resolve(strict=True)), device="cpu")
    state = {k.removeprefix("module.").removeprefix("encoder."): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    for name, value in encoder.state_dict().items():
        if name.endswith("num_batches_tracked"):
            state.setdefault(name, value)
    encoder.load_state_dict(state, strict=True)


def _resize(feature, reference):
    return F.interpolate(feature, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class _RegionUNet(nn.Module):
    def __init__(self, variant, encoder_weights, edge_branch):
        super().__init__()
        if variant not in P2_VARIANTS or edge_branch not in ("none", "pdc_lite"):
            raise ValueError(f"Unknown variant or edge branch: {variant}, {edge_branch}")
        self.variant = variant
        self.register_buffer("rgb_mean", torch.tensor((.485, .456, .406))[None, :, None, None], persistent=False)
        self.register_buffer("rgb_std", torch.tensor((.229, .224, .225))[None, :, None, None], persistent=False)
        # Identical construction order to the old RGB baseline; initialize optional branches last.
        self.encoder = resnet34(weights=None)
        self.encoder.fc = nn.Identity()
        if encoder_weights is not None:
            _load_encoder(self.encoder, encoder_weights)
        self.up3 = DoubleConv(512 + 256, 256)
        self.up2 = DoubleConv(256 + 128, 128)
        self.up1 = DoubleConv(128 + 64, 64)
        self.up0 = DoubleConv(64 + 64, 32)
        self.full = DoubleConv(32 + 3, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.modulators = nn.ModuleDict()
        self.fusion = None
        self.edge = None
        self.prior_channels = 4 if variant == "multiscale_film_4ch" else 5
        if variant == "rgb_capacity":
            self.modulators.update({name: RGBSelfModulation(c) for name, c in LEVELS})
        elif variant == "late_fusion_5ch":
            self.fusion = nn.Sequential(nn.Conv2d(32 + 5, 32, 3, padding=1), nn.ReLU(),
                                        nn.Conv2d(32, 32, 3, padding=1))
            # Zero the residual output while retaining an active hidden representation.
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)
        elif variant not in RGB_VARIANTS:
            self.modulators.update({name: MultiScaleResidualFiLM(self.prior_channels, c)
                                    for name, c in LEVELS})
        if edge_branch == "pdc_lite":
            self.edge = CenterDifferenceResidual(32)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        for layer in self.encoder.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def alpha_values(self):
        return {name: float((block.modulation if isinstance(block, RGBSelfModulation)
                             else block).alpha.detach().cpu()) for name, block in self.modulators.items()}

    def _decode(self, rgb, priors):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("Expected floating-point RGB with shape [B,3,H,W]")
        e = self.encoder
        normalized = (rgb - self.rgb_mean.to(rgb)) / self.rgb_std.to(rgb)
        f0 = e.relu(e.bn1(e.conv1(normalized)))
        f1 = e.layer1(e.maxpool(f0))
        f2 = e.layer2(f1)
        f3 = e.layer3(f2)
        feature = e.layer4(f3)
        for (level, _), skip in zip(LEVELS, (f3, f2, f1)):
            feature = getattr(self, level)(torch.cat((_resize(feature, skip), skip), dim=1))
            if level in self.modulators:
                block = self.modulators[level]
                feature = block(feature) if self.variant == "rgb_capacity" else block(feature, priors)
        feature = self.up0(torch.cat((_resize(feature, f0), f0), dim=1))
        feature = _resize(feature, rgb)
        if self.edge is not None:
            feature = self.edge(feature)
        feature = self.full(torch.cat((feature, rgb), dim=1))
        if self.fusion is not None:
            feature = feature + self.fusion(torch.cat((feature, priors.to(feature)), dim=1))
        return self.head(feature)


class RGBRegionUNet(_RegionUNet):
    def forward(self, rgb):
        return self._decode(rgb, None)


class PriorRegionUNet(_RegionUNet):
    def forward(self, rgb, priors):
        if (not isinstance(priors, torch.Tensor) or priors.ndim != 4
                or priors.shape[0] != rgb.shape[0] or priors.shape[-2:] != rgb.shape[-2:]
                or priors.shape[1] not in (self.prior_channels, 5)):
            raise ValueError(f"Expected aligned Bx{self.prior_channels}xHxW semantic priors")
        return self._decode(rgb, priors[:, :self.prior_channels])


def build_model(variant, encoder_weights=None, edge_branch="none"):
    """Pass local ImageNet weights for training, or None before loading a full checkpoint."""
    if variant in BASELINE_VARIANTS:
        if edge_branch != "none":
            raise ValueError("pdc_lite is supported only for the ResNet34 ablations")
        return RGBBaseline(variant, encoder_weights)
    cls = RGBRegionUNet if variant in RGB_VARIANTS else PriorRegionUNet
    return cls(variant, encoder_weights, edge_branch)
