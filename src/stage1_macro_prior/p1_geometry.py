"""Geometry for whole-image [5,H,W] priors and original-raster tile boxes."""
import math
from numbers import Real
from operator import index

import numpy as np
import torch
from torch.nn import functional as F


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def cache_size(source_w, source_h):
    """Return (width, height), rounding each scaled side to its nearest integer."""
    w = _positive_int(source_w, "source_w")
    h = _positive_int(source_h, "source_h")
    longest = max(w, h)
    if longest <= 1024:
        return w, h
    # Integer arithmetic gives the nearest positive raster size (ties round up).
    return tuple(max(1, (2 * side * 1024 + longest) // (2 * longest)) for side in (w, h))


def slice_whole_prior_for_tile(prior_5hw, source_w, source_h, x0, y0, x1, y1, out_h, out_w):
    """Bilinearly sample [x0,x1) × [y0,y1) in original-image edge coordinates.

    Input must be a NumPy array or PyTorch tensor with shape [5,H_cache,W_cache]
    covering the entire source field of view, with no letterbox padding or EXIF
    rotation. Return [5,out_h,out_w] with the same object type, floating dtype,
    and device. Half precision is promoted internally for CPU/GPU interpolation.

    Output pixel j has source edge coordinate x=x0+(j+0.5)*(x1-x0)/out_w.
    Its normalized location 2*x/source_w-1 maps to the cache pixel index
    x*W_cache/source_w-0.5 under align_corners=False. The vertical map is
    identical. Border replication covers half-pixel support at image edges.
    """
    source_w = _positive_int(source_w, "source_w")
    source_h = _positive_int(source_h, "source_h")
    out_h = _positive_int(out_h, "out_h")
    out_w = _positive_int(out_w, "out_w")
    coords = (x0, y0, x1, y1)
    if not all(isinstance(v, Real) and math.isfinite(v) for v in coords):
        raise ValueError("Tile coordinates must be finite real values")
    if not (0 <= x0 < x1 <= source_w and 0 <= y0 < y1 <= source_h):
        raise ValueError(f"Empty or out-of-bounds tile {coords} in {source_w}x{source_h}")

    numpy_input = isinstance(prior_5hw, np.ndarray)
    if numpy_input:
        if prior_5hw.dtype not in (np.float16, np.float32, np.float64):
            raise ValueError("Expected floating-point prior data")
        # PyTorch cannot wrap arrays that use negative strides.
        prior = torch.from_numpy(np.ascontiguousarray(prior_5hw))
    elif isinstance(prior_5hw, torch.Tensor):
        prior = prior_5hw
    else:
        raise TypeError("prior_5hw must be a NumPy array or torch.Tensor")
    if prior.ndim != 3 or prior.shape[0] != 5 or min(prior.shape[1:]) < 1:
        raise ValueError("Expected a nonempty [5,H_cache,W_cache] prior")
    if prior.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("Expected floating-point prior data")

    dtype = torch.float64 if prior.dtype == torch.float64 else torch.float32
    def axis(start, stop, count, source_length):
        # Form edge coordinates in double precision, then cast the final grid.
        centers = torch.arange(count, dtype=torch.float64, device=prior.device) + 0.5
        return ((float(start) + centers * ((stop - start) / count)) * (2.0 / source_length) - 1).to(dtype)

    ys, xs = torch.meshgrid(axis(y0, y1, out_h, source_h),
                            axis(x0, x1, out_w, source_w), indexing="ij")
    grid = torch.stack((xs, ys), dim=-1)[None]
    result = F.grid_sample(prior.to(dtype)[None], grid, mode="bilinear", padding_mode="border",
                           align_corners=False)[0].to(prior.dtype)
    return result.numpy() if numpy_input else result
