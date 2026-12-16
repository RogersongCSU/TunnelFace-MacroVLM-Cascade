"""Pixel counts and projected centerline geometry for a single native raster."""
from pathlib import Path as _Path
import sys as _sys
_SRC_DIR = _Path(__file__).resolve().parents[1]
for _sub in (_SRC_DIR, _SRC_DIR / 'stage1_macro_prior', _SRC_DIR / 'stage2_hetero_cascade', _SRC_DIR / 'stage3_geology', _SRC_DIR / 'benchmarks'):
    if str(_sub) not in _sys.path:
        _sys.path.insert(0, str(_sub))

from math import hypot, sqrt

import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize

if __package__:
    from .skeleton_polylines_v2 import skeleton_polylines
else:
    from skeleton_polylines_v2 import skeleton_polylines


TOLERANCES = ("3px", "0.5pct_diag", "1.0pct_diag")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def defined_mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def pixel_counts(pred, truth, valid):
    tp = int(np.count_nonzero(pred & truth & valid))
    fp = int(np.count_nonzero(pred & ~truth & valid))
    fn = int(np.count_nonzero(~pred & truth & valid))
    return dict(tp=tp, fp=fp, fn=fn, tn=int(np.count_nonzero(valid)) - tp - fp - fn)


def pixel_metrics(counts):
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    fg_iou = ratio(tp, tp + fp + fn)
    dice = ratio(2 * tp, 2 * tp + fp + fn)
    if fg_iou is None and tn:
        fg_iou = dice = 1.
    bg_iou = ratio(tn, tn + fp + fn)
    if bg_iou is None and tp:
        bg_iou = 1.
    return dict(iou=fg_iou, dice=dice,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                binary_miou=defined_mean((fg_iou, bg_iou)),
                background_fp_density=ratio(fp, tn + fp))


def region_counts(pred, truth, valid, proxy_rock):
    regions = {}
    for key, region in (("nonrock", ~proxy_rock), ("rock", proxy_rock)):
        valid_region = region & valid
        background = valid_region & ~truth
        regions[key] = density_record(int(np.count_nonzero(background & pred)),
                                      int(np.count_nonzero(valid_region)),
                                      int(np.count_nonzero(background)))
    return regions


def density_record(fp, total_valid, background_pixels):
    return dict(fp=fp, total_valid=total_valid, background_pixels=background_pixels,
                fp_per_valid_pixel=ratio(fp, total_valid),
                fp_per_background_pixel=ratio(fp, background_pixels))


def _edge_bands(skeleton):
    """Unique graph edges as two endpoint slices, an edge mask and its length."""
    height = skeleton.shape[0]
    for y0 in range(0, height, 256):
        y1 = min(y0 + 256, height)
        rows = slice(y0, y1)
        left, right = slice(None, -1), slice(1, None)
        start, end = (rows, left), (rows, right)
        yield start, end, skeleton[start] & skeleton[end], 1.

        y1 = min(y1, height - 1)
        top, bottom = slice(y0, y1), slice(y0+1, y1+1)
        start, end = (top, slice(None)), (bottom, slice(None))
        yield start, end, skeleton[start] & skeleton[end], 1.
        tl, tr, bl, br = (top, left), (top, right), (bottom, left), (bottom, right)
        for p, q, side1, side2 in ((tl, br, tr, bl), (tr, bl, tl, br)):
            mask = skeleton[p] & skeleton[q] & ~skeleton[side1] & ~skeleton[side2]
            yield p, q, mask, sqrt(2.)


def skeleton_arc_length_in_region(skeleton, region):
    """Sum existing edges with BOTH endpoints in the region; preserve corner topology."""
    skeleton, region = np.asarray(skeleton, dtype=bool), np.asarray(region, dtype=bool)
    if skeleton.ndim != 2 or skeleton.shape != region.shape:
        raise ValueError("skeleton and region must have the same two-dimensional shape")
    length = 0.
    for p, q, edges, weight in _edge_bands(skeleton):
        edges &= region[p]
        edges &= region[q]
        length += weight * int(np.count_nonzero(edges))
    return length


def skeleton_geometry(skeleton):
    """8-connected components. Count each pixel-center graph edge once.

    A diagonal edge is suppressed if an adjacent orthogonal step already links
    the same corner. The path then follows the resolved right-angle turn.
    PCA uses +x right, +y up; an isotropic component has no unique direction.
    """
    skeleton = np.asarray(skeleton, dtype=bool)
    labels, count = ndimage.label(skeleton, structure=np.ones((3, 3), np.uint8))
    size = count + 1
    population, sx, sy, sxx, syy, sxy, length = np.zeros((7, size), np.float64)
    # Block coordinate generation avoids materializing x/y grids for 48 MP photos.
    for y0 in range(0, skeleton.shape[0], 256):
        y, x = np.nonzero(skeleton[y0:y0 + 256])
        y += y0
        groups = labels[y, x]
        x, y = x.astype(np.float64), -y.astype(np.float64)
        # add.at accumulates only groups present in this block.
        for histogram, weight in ((population, 1), (sx, x), (sy, y), (sxx, x*x),
                                  (syy, y*y), (sxy, x*y)):
            np.add.at(histogram, groups, weight)
    for p, _, edges, weight in _edge_bands(skeleton):
        np.add.at(length, labels[p][edges], weight)
    del labels
    group_sizes = population[1:]
    dx = (sxx[1:] - sx[1:]**2 / group_sizes) - (syy[1:] - sy[1:]**2 / group_sizes)
    dy = 2 * (sxy[1:] - sx[1:]*sy[1:] / group_sizes)
    determined = np.hypot(dx, dy) > 1e-8
    angles = np.mod(np.rad2deg(.5*np.arctan2(dy, dx)), 180.)
    histogram, edges = np.histogram(angles[determined], bins=np.arange(0., 181., 10.))
    weighted, _ = np.histogram(angles[determined], bins=edges, weights=length[1:][determined])
    components = [
        dict(component=i+1, skeleton_pixels=int(group_sizes[i]), arc_length_px=float(length[i+1]),
             major_axis_deg=float(angles[i]) if determined[i] else None)
        for i in range(count)]
    return dict(skeleton_pixels=int(group_sizes.sum()), arc_length_px=float(length.sum()),
                component_count=int(count), components=components,
                orientation_histogram=dict(edges_deg=edges.tolist(), component_counts=histogram.tolist(),
                                           arc_lengths_px=weighted.tolist(),
                                           undetermined_components=int(np.count_nonzero(~determined))))


def _hits(query, target, radii):
    if not query.any() or not target.any():
        return [0] * len(radii)
    # Exact Euclidean transform in float32; one distance raster at a time.
    distances = cv2.distanceTransform(np.logical_not(target).astype(np.uint8),
                                      cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    counts = [0] * len(radii)
    for y in range(0, query.shape[0], 256):
        values = distances[y:y+256][query[y:y+256]]
        for j, radius in enumerate(radii):
            counts[j] += int(np.count_nonzero(values <= radius))
    return counts


def _orientation_error(pred_bins, truth_bins):
    """One minus the Bhattacharyya coefficient, evaluated as squared Hellinger distance."""
    p, q = np.asarray(pred_bins, dtype=np.float64), np.asarray(truth_bins, dtype=np.float64)
    if q.sum() == 0:
        return None
    if p.sum() == 0:
        return 1.
    difference = np.sqrt(p / p.sum()) - np.sqrt(q / q.sum())
    return float(np.clip(.5 * np.dot(difference, difference), 0., 1.))


def geology_fidelity(pred_geometry, truth_geometry, valid_area, *, rock_area=None,
                     pred_rock_length_px=None, truth_rock_length_px=None):
    """Per-photo errors from the same skeleton graphs used for centerline evaluation.

    Isolated pixels have zero length. A complete miss against a positive reference
    incurs unit error in all three terms, including normalized W1 against a point
    at zero. Otherwise an undefined reference direction leaves its error undefined.
    """
    pred_length = pred_geometry["arc_length_px"]
    truth_length = truth_geometry["arc_length_px"]
    pred_lengths, truth_lengths = (
        [c["arc_length_px"] for c in g["components"] if c["arc_length_px"] > 0]
        for g in (pred_geometry, truth_geometry))
    pred_hist, truth_hist = (g["orientation_histogram"] for g in (pred_geometry, truth_geometry))
    p21_pred, p21_truth = ratio(pred_length, valid_area), ratio(truth_length, valid_area)
    result = dict(p21_pred=p21_pred, p21_truth=p21_truth, p21_units="px/px^2; uncalibrated 2D projection",
                  pred_positive_components=len(pred_lengths), truth_positive_components=len(truth_lengths),
                  e_p21=None, e_ori=None, e_ori_count=None, e_len=None, e_geo=None,
                  p21_rock_pred=None, p21_rock_truth=None, rock_area_fraction=None, e_p21_rock=None)
    if rock_area is not None:
        if pred_rock_length_px is None or truth_rock_length_px is None:
            raise ValueError("both clipped skeleton lengths are required when rock_area is supplied")
        rock_pred = ratio(pred_rock_length_px, rock_area)
        rock_truth = ratio(truth_rock_length_px, rock_area)
        result.update(p21_rock_pred=rock_pred, p21_rock_truth=rock_truth,
                      rock_area_fraction=ratio(rock_area, valid_area),
                      e_p21_rock=abs(rock_pred - rock_truth) / rock_truth if rock_truth else None)

    if not p21_truth or not truth_lengths:
        return result
    if pred_length == 0 or not pred_lengths:
        result.update(e_p21=1., e_ori=1., e_ori_count=1., e_len=1., e_geo=3.)
        return result
    e_ori = _orientation_error(pred_hist["arc_lengths_px"], truth_hist["arc_lengths_px"])
    e_ori_count = _orientation_error(pred_hist["component_counts"], truth_hist["component_counts"])
    if sum(truth_hist["arc_lengths_px"]) > 0 and sum(pred_hist["arc_lengths_px"]) == 0:
        e_p21, e_len = 1., 1.
    else:
        e_p21 = abs(p21_pred - p21_truth) / p21_truth
        e_len = float(wasserstein_distance(pred_lengths, truth_lengths) / np.mean(truth_lengths))
    result.update(e_p21=e_p21, e_ori=e_ori, e_ori_count=e_ori_count, e_len=e_len,
                  e_geo=e_p21 + e_ori + e_len if e_ori is not None else None)
    return result


def match_metrics(pred_hits, truth_hits, pred_n, truth_n):
    precision, recall = ratio(pred_hits, pred_n), ratio(truth_hits, truth_n)
    if pred_n or truth_n:
        f1 = 2 * (precision or 0.) * (recall or 0.) / ((precision or 0.) + (recall or 0.) or 1.)
    else:
        f1 = None
    return dict(pred_hits=pred_hits, truth_hits=truth_hits, prediction_pixels=pred_n,
                truth_pixels=truth_n, precision=precision, recall=recall, f1=f1)


def valid_skeletons(pred, truth, valid):
    return skeletonize(pred & valid), skeletonize(truth & valid)


def centerlines(pred, truth, valid):
    return centerlines_from_skeletons(*valid_skeletons(pred, truth, valid))


def centerlines_from_skeletons(pred_skeleton, truth_skeleton):
    pred_skeleton = np.asarray(pred_skeleton, dtype=bool)
    truth_skeleton = np.asarray(truth_skeleton, dtype=bool)
    predicted, reference = skeleton_geometry(pred_skeleton), skeleton_geometry(truth_skeleton)
    diagonal = hypot(*pred_skeleton.shape)
    radii = (3., .005 * diagonal, .01 * diagonal)
    matched_pred = _hits(pred_skeleton, truth_skeleton, radii)
    matched_truth = _hits(truth_skeleton, pred_skeleton, radii)
    matches = {name: dict(tolerance_px=radius, **match_metrics(p, t, predicted["skeleton_pixels"],
                                                               reference["skeleton_pixels"]))
               for name, radius, p, t in zip(TOLERANCES, radii, matched_pred, matched_truth)}
    summary = dict(matches=matches, pred_length_px=predicted["arc_length_px"],
                   truth_length_px=reference["arc_length_px"], pred_components=predicted["component_count"],
                   length_ratio=ratio(predicted["arc_length_px"], reference["arc_length_px"]))
    return summary, dict(prediction=predicted, ground_truth=reference,
                         units="2D projected pixel-center distance; uncalibrated",
                         orientation="8-connected component PCA, +x right / +y up, 0 <= angle < 180 degrees",
                         length="orthogonal edge 1 px, diagonal sqrt(2) px; suppress corner shortcuts")
