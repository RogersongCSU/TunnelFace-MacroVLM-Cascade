"""Split-scoped tile records, verified P1 priors, synchronized transforms and sampling.

Image pixels come only from the canonical tile manifest. Raster masks are supplied
by the caller's records. This module does not open annotation JSONs. A prediction
records file may omit all mask columns.
"""
import csv
import hashlib
import io
import json
import math
import re
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

if __package__:
    from .models_v2 import RGB_VARIANTS, VARIANTS
    from ..stage1_macro_prior.p1_geometry import cache_size, slice_whole_prior_for_tile
else:
    from models_v2 import RGB_VARIANTS, VARIANTS
    from p1_geometry import cache_size, slice_whole_prior_for_tile


CHANNEL_NAMES = ["rock_face_t1", "arch_lining_t1", "floor_rubble_t1", "machinery_t1",
                 "sam2_rock_prior"]
BUNDLE = "annotation_tiles_512"
SPLITS = {"train", "val"}
GEOMETRY = ("x0", "y0", "x1", "y1", "source_width", "source_height", "width", "height")


def validate_split(split, *, allow_test_eval=False):
    if split not in SPLITS and not (split == "test" and allow_test_eval is True):
        raise ValueError(f"Disallowed split {split!r}; test evaluation requires explicit opt-in")
    return split


def checked_split_path(path, split, *, allow_test_eval=False):
    """Guard both the supplied path and its resolved target before file access."""
    validate_split(split, allow_test_eval=allow_test_eval)
    path = Path(path)
    prohibited = {"quarantine"} if split == "test" else {"test", "quarantine"}
    if prohibited.intersection(part.lower() for part in path.parts):
        raise ValueError(f"Disallowed {split} asset path: {path}")
    resolved = path.resolve()
    if prohibited.intersection(part.lower() for part in resolved.parts):
        raise ValueError(f"Disallowed {split} asset target: {resolved}")
    return resolved


def _under(path, root, split, allow_test_eval):
    path = checked_split_path(path, split, allow_test_eval=allow_test_eval)
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Disallowed asset path {path} under {root}")
    return path


def _csv(path, required=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing required CSV columns {required} in {path}")
        yield from reader


def _bool(value, name):
    value = str(value or "").strip().lower()
    if value in ("1", "true", "yes", "y"):
        return True
    if value in ("0", "false", "no", "n", ""):
        return False
    raise ValueError(f"Invalid boolean {name}={value!r}")


def _review_flag(value):
    if value is None or not str(value).strip():
        return None
    return _bool(value, "full_image_reviewed")


def canonical_study_mode(mode):
    if mode in (None, "", "reviewed", "reviewed_annotations"):
        return "reviewed_annotations"
    if mode == "synthetic_smoke_only":
        return mode
    raise ValueError(f"Unknown study_mode {mode!r}")


def _label_path(value, base, *, root, allow_package_relative, split, allow_test_eval):
    if not value:
        return None
    ref = Path(value)
    if ref.suffix.lower() not in {".png", ".tif", ".tiff", ".bmp"}:
        raise ValueError(f"Expected a lossless raster mask, got {value!r}")
    # Legacy prepare_regions writes root-relative masks. Synthetic records and
    # an explicit --mask-root always use their designated label directory.
    base_ref = _under(base / ref, base, split, allow_test_eval)
    if allow_package_relative and not ref.is_absolute() and not base_ref.is_file():
        package_ref = _under(root / ref, root, split, allow_test_eval)
        if package_ref.is_file():
            return package_ref
    return base_ref


def load_records(source_root, records_csv, split, *, source_ids=None, mask_root=None,
                 allow_test_eval=False, allow_empty=False):
    """Join an explicit reviewed/synthetic/prediction CSV onto authoritative geometry."""
    root = checked_split_path(source_root, split, allow_test_eval=allow_test_eval)
    bundle = root / "data" / BUNDLE
    records_csv = checked_split_path(records_csv, split, allow_test_eval=allow_test_eval)
    if records_csv.suffix.lower() != ".csv":
        raise ValueError("Expected a tile records CSV")
    base = (checked_split_path(mask_root, split, allow_test_eval=allow_test_eval)
            if mask_root else records_csv.parent)
    allow = None if source_ids is None else set(source_ids)
    selected = {}
    for rec in _csv(records_csv, required=("split", "tile_id")):
        if rec["split"] != split:
            continue
        sid = rec.get("source_id") or rec.get("sample_id")
        if allow is not None and sid not in allow:
            continue
        tid = rec["tile_id"]
        if (not sid or Path(sid).name != sid or sid in (".", "..")
                or tid in selected or (rec.get("sample_id") and rec["sample_id"] != sid)):
            raise ValueError(f"Duplicate or ambiguous source identity for {tid}")
        selected[tid] = (sid, rec)
    if not selected:
        if allow_empty and not allow:
            return []
        raise ValueError(f"No {split} records selected in {records_csv}")
    sources = {sid for sid, _ in selected.values()}
    if allow is not None and sources != allow:
        raise ValueError(f"Missing requested {split} sources: {sorted(allow - sources)}")
    projects = {r["sample_id"]: r for r in _csv(bundle / "source_manifest.csv")
                if r["split"] == split and r["sample_id"] in sources}
    result = {}
    for tile in _csv(bundle / "tile_manifest.csv"):
        tid = tile["tile_id"]
        if tile["split"] != split or tid not in selected:
            continue
        sid, rec = selected[tid]
        if sid != tile["sample_id"] or sid not in projects or tid in result:
            raise ValueError(f"Manifest source/split conflict for {tid}")
        geom = {k: int(tile[k]) for k in GEOMETRY}
        w, h = geom["source_width"], geom["source_height"]
        x0, y0, x1, y1 = (geom[k] for k in ("x0", "y0", "x1", "y1"))
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
                and (x1-x0, y1-y0) == (geom["width"], geom["height"])):
            raise ValueError(f"Invalid or non-native tile geometry for {tid}")
        source = projects[sid]
        source_hash = tile["source_image_sha256"]
        if (not re.fullmatch("[0-9a-f]{64}", source_hash)
                or source_hash != source["source_image_sha256"]
                or (w, h) != (int(source["width"]), int(source["height"]))
                or tile["source_group"] != source["source_group"]):
            raise ValueError(f"Conflicting source metadata for {sid}")
        for k, expected in {**geom, "source_image_sha256": source_hash,
                            "image_sha256": tile["image_sha256"]}.items():
            if rec.get(k) and rec[k] != str(expected):
                raise ValueError(f"Record {k} disagrees with manifest for {tid}")
        image = _under(bundle / tile["image_path"], bundle / split / sid, split, allow_test_eval)
        original = _under(bundle / tile["source_image_path"], root / "data" / "raw", split, allow_test_eval)
        if image.stem != tid or original.stem != sid:
            raise ValueError(f"Unexpected identity in manifest asset paths for {tid}")
        if rec.get("image_path"):
            ref = Path(rec["image_path"])
            if image not in ((root / ref).resolve(), (bundle / ref).resolve()):
                raise ValueError(f"Records image differs from canonical tile {tid}")
        mode = canonical_study_mode(rec.get("study_mode"))
        paths = {k: _label_path(rec.get(k), base, root=root, split=split, allow_test_eval=allow_test_eval,
                                allow_package_relative=(mask_root is None
                                                        and mode != "synthetic_smoke_only"))
                 for k in ("mask_path", "valid_path", "ignore_path")}
        pos = rec.get("positive_pixels")
        pos = int(pos) if pos not in (None, "") else None
        if pos is not None and not 0 <= pos <= geom["width"] * geom["height"]:
            raise ValueError(f"Impossible positive pixel count for {tid}")
        result[tid] = {**rec, **geom, **paths, "tile_id": tid, "sample_id": sid, "source_id": sid,
                       "split": split, "source_project": source["source_project"],
                       "source_group": source["source_group"], "image_sha256": tile["image_sha256"],
                       "source_image_sha256": source_hash, "source_image_path": original,
                       "image_path": image, "study_mode": mode, "positive_pixels": pos,
                       "full_image_reviewed": _review_flag(rec.get("full_image_reviewed")),
                       "confirmed_empty": _bool(rec.get("confirmed_empty"), "confirmed_empty")}
    missing = selected.keys() - result.keys()
    if missing:
        raise ValueError(f"Tiles absent from {split} manifest: {sorted(missing)[:5]}")
    return [result[tid] for tid in selected]


def _binary_raster(path, shape):
    with Image.open(path) as image:
        arr = np.asarray(image)
    if arr.shape != shape or not np.isin(arr, (0, 1, 255)).all():
        raise ValueError(f"Expected binary mask {shape} containing only 0, 1, 255 at {path}")
    return arr != 0


def load_mask_valid(row, *, allow_test_eval=False):
    """Read explicit label rasters. Both 1 and 255 encode foreground."""
    split = validate_split(row["split"], allow_test_eval=allow_test_eval)
    shape = (row["height"], row["width"])
    if not row.get("mask_path"):
        raise ValueError(f"Missing reviewed/synthetic mask for {row['tile_id']}")
    def read_raster(field):
        path = checked_split_path(row[field], split, allow_test_eval=allow_test_eval)
        return _binary_raster(path, shape)

    mask = read_raster("mask_path")
    valid = (read_raster("valid_path") if row.get("valid_path")
             else np.ones(shape, dtype=bool))
    if row.get("ignore_path"):
        valid &= ~read_raster("ignore_path")
    return mask, valid


def load_rgb(row, *, allow_test_eval=False):
    """Use the primary frame, including on PIL MPO containers, in unrotated raster XY."""
    path = checked_split_path(row["image_path"], row["split"], allow_test_eval=allow_test_eval)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image digest mismatch for {row['tile_id']}")
    with Image.open(io.BytesIO(raw)) as image:
        image.seek(0)
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"Unexpected tile dimensions for {row['tile_id']}")
        return np.array(image.convert("RGB"), copy=True)


@lru_cache(maxsize=256)
def _source_digest(path, size, mtime_ns):
    # File metadata keys invalidate cached checks if a source file changes.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class WholePriorStore:
    """Verify split, source and payload signatures before exposing bounded-LRU priors."""
    def __init__(self, cache_root, split, rows, lru_size=2, *, allow_test_eval=False):
        self.split = validate_split(split, allow_test_eval=allow_test_eval)
        self.allow_test_eval = allow_test_eval
        self.directory = _under(Path(cache_root) / split, cache_root, split, allow_test_eval)
        self.lru_size = int(lru_size)
        self._lru = OrderedDict()
        if self.lru_size < 1:
            raise ValueError("lru_size must be positive")
        source_rows = {}
        for row in rows:
            if row["split"] != split:
                raise ValueError("Mixed splits in prior store")
            sid = row["source_id"]
            source_rows[sid] = row
        index_path = _under(self.directory / "cache_index.csv", self.directory, split, allow_test_eval)
        self.index_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest()
        spec_path = _under(self.directory / "specification.json", self.directory, split, allow_test_eval)
        specification = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        if specification["channel_names"] != CHANNEL_NAMES or specification["storage_dtype"] != "float16":
            raise ValueError("Unexpected P1 channel specification or dtype")
        canonical = json.dumps(specification, sort_keys=True, ensure_ascii=True,
                               separators=(",", ":"), allow_nan=False)
        self.specification_sha256 = hashlib.sha256(canonical.encode()).hexdigest()
        self.index = {}
        seen = set()
        for rec in _csv(index_path):
            sid = rec["sample_id"]
            if rec["split"] != split or sid in seen:
                raise ValueError(f"Cross-split or duplicate key in {index_path}: {sid}")
            seen.add(sid)
            if sid not in source_rows:
                continue
            row = source_rows[sid]
            w, h = row["source_width"], row["source_height"]
            if (rec["cache_path"] != f"{sid}.npz" or Path(sid).name != sid
                    or json.loads(rec["channel_names"]) != CHANNEL_NAMES
                    or rec["source_image_sha256"] != row["source_image_sha256"]
                    or rec["source_group"] != row["source_group"]
                    or rec["specification_sha256"] != self.specification_sha256
                    or not re.fullmatch("[0-9a-f]{64}", rec["priors_sha256"])
                    or (int(rec["source_width"]), int(rec["source_height"])) != (w, h)
                    or (int(rec["cache_width"]), int(rec["cache_height"])) != cache_size(w, h)):
                raise ValueError(f"Invalid index provenance for {sid}")
            raw_path = checked_split_path(row["source_image_path"], split, allow_test_eval=allow_test_eval)
            stat = raw_path.stat()
            if _source_digest(raw_path, stat.st_size, stat.st_mtime_ns) != rec["source_image_sha256"]:
                raise ValueError(f"Original photo digest disagrees with P1 cache for {sid}")
            self.index[sid] = rec
        if self.index.keys() != source_rows.keys():
            raise ValueError(f"Missing P1 priors for {sorted(source_rows.keys() - self.index.keys())}")

    def get(self, sid):
        if sid in self._lru:
            self._lru.move_to_end(sid)
            return self._lru[sid]
        rec = self.index[sid]
        path = _under(self.directory / rec["cache_path"], self.directory, self.split, self.allow_test_eval)
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
            arr = archive["priors"]
        for field in ("sample_id", "split", "source_group", "source_image_sha256", "source_width",
                      "source_height", "cache_width", "cache_height", "priors_sha256",
                      "specification_sha256"):
            if str(meta[field]) != rec[field]:
                raise ValueError(f"P1 {field} differs from index for {sid}")
        if (meta["channel_names"] != CHANNEL_NAMES or arr.dtype != np.float16
                or arr.shape != (5, int(rec["cache_height"]), int(rec["cache_width"]))
                or hashlib.sha256(np.ascontiguousarray(arr)).hexdigest() != rec["priors_sha256"]
                or not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1):
            raise ValueError(f"Invalid P1 payload for {sid}")
        self._lru[sid] = arr
        if len(self._lru) > self.lru_size:
            self._lru.popitem(last=False)
        return arr

    def training_constants(self):
        if self.split != "train" or not self.index:
            raise ValueError("Constant means may be fitted only to the nonempty training subset")
        means = [self.get(sid).mean(axis=(1, 2), dtype=np.float64) for sid in sorted(self.index)]
        return np.mean(means, axis=0).astype(np.float32)


def _rng(*parts):
    # String-based source IDs and integer IDs remain stable across worker processes.
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:16], "little"))


def _geometry(tensor, flip_h, flip_v, turns):
    if flip_h:
        tensor = tensor.flip((-1,))
    if flip_v:
        tensor = tensor.flip((-2,))
    return torch.rot90(tensor, turns, (-2, -1)).contiguous()


def _affine_grid(image, scale, angle, shift_x, shift_y):
    """Inverse of a centred pixel-space zoom/rotation followed by fractional shifts."""
    _, h, w = image.shape
    radians = math.radians(angle)
    c, s = math.cos(radians) / scale, math.sin(radians) / scale
    # align_corners=False maps one pixel to 2/W or 2/H in normalized coordinates.
    xy, yx = s * h / w, -s * w / h
    theta = image.new_tensor([[c, xy, -2 * (c * shift_x + xy * shift_y)],
                              [yx, c, -2 * (yx * shift_x + c * shift_y)]])
    return F.affine_grid(theta[None], (1, 1, h, w), align_corners=False)


def _rgb_photometry(image, rng):
    brightness, contrast, gamma = rng.uniform(.75, 1.25, size=3)
    channel_gains = image.new_tensor(rng.uniform(.90, 1.10, size=3))[:, None, None]
    mean = image.mean(dim=(-1, -2), keepdim=True)
    image = ((image - mean) * contrast + mean).mul(brightness).clamp(0, 1).pow(gamma)
    sigma = rng.uniform(0, .02)
    noise = rng.standard_normal(tuple(image.shape), dtype=np.float32)
    return (image * channel_gains + torch.from_numpy(noise).to(image).mul_(sigma)).clamp_(0, 1)


def _augment(sample, rng):
    flip_h, flip_v = rng.random(2) < .5
    turns = int(rng.integers(4))
    for name in ("image", "mask", "valid", "prior"):
        if name in sample:
            sample[name] = _geometry(sample[name], flip_h, flip_v, turns)
    if rng.random() < .7:
        scale = rng.uniform(.85, 1.15)
        angle = rng.uniform(-15., 15.)
        shift_x, shift_y = rng.uniform(-.05, .05, size=2)
        grid = _affine_grid(sample["image"], scale, angle, shift_x, shift_y)
        for name in ("image", "mask", "valid", "prior"):
            if name in sample:
                mode = "nearest" if name in ("mask", "valid") else "bilinear"
                sample[name] = F.grid_sample(sample[name][None], grid, mode=mode,
                                             padding_mode="zeros", align_corners=False)[0]
    sample["image"] = _rgb_photometry(sample["image"], rng)


class RegionDatasetV2(Dataset):
    def __init__(self, rows, p1_cache_root, *, variant="rgb", train=False, seed=42,
                 need_masks=True, constants=None, lru_size=2, allow_test_eval=False):
        self.rows = list(rows)
        self.allow_test_eval = allow_test_eval
        splits = {validate_split(r["split"], allow_test_eval=allow_test_eval) for r in self.rows}
        if len(splits) != 1 or variant not in VARIANTS:
            raise ValueError("Dataset requires a supported variant and exactly one nonempty split")
        self.split = splits.pop()
        if train and self.split != "train":
            raise ValueError("Augmentation is available only on training data")
        if need_masks and any(not r.get("mask_path") for r in self.rows):
            raise ValueError("A record has no reviewed/synthetic mask")
        self.variant, self.train, self.need_masks = variant, train, need_masks
        self.seed, self.epoch = int(seed), 0
        self.store = (None if variant in RGB_VARIANTS
                      else WholePriorStore(p1_cache_root, self.split, self.rows, lru_size,
                                           allow_test_eval=allow_test_eval))
        self.constants = None
        self.mismatch = {}
        if variant == "constant_film_5ch":
            self.constants = (self.store.training_constants() if constants is None
                              else np.asarray(constants, dtype=np.float32))
            if (self.constants.shape != (5,) or not np.isfinite(self.constants).all()
                    or self.constants.min() < 0 or self.constants.max() > 1):
                raise ValueError("Expected five finite training-subset channel means in [0,1]")
        if variant == "mismatched_film_5ch":
            ids = sorted(self.store.index)
            if len(ids) < 2:
                raise ValueError("Mismatched controls require at least two sources in this split")
            _rng(seed, self.split, "donor").shuffle(ids)
            self.mismatch = dict(zip(ids, ids[1:] + ids[:1]))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        index = int(index)
        row = self.rows[index]
        sid = row["source_id"]
        sample = {"source_id": sid, "tile_id": row["tile_id"],
                  "image": torch.from_numpy(load_rgb(row, allow_test_eval=self.allow_test_eval))
                           .permute(2, 0, 1).float().div_(255)}
        if self.need_masks:
            mask, valid = load_mask_valid(row, allow_test_eval=self.allow_test_eval)
            sample.update(mask=torch.from_numpy(mask[None]).float(), valid=torch.from_numpy(valid[None]).float())
        if self.store is not None:
            h, w = row["height"], row["width"]
            if self.constants is not None:
                prior = torch.from_numpy(self.constants)[:, None, None].expand(-1, h, w)
            else:
                donor = self.mismatch.get(sid, sid)
                rec = self.store.index[donor]
                dw, dh = int(rec["source_width"]), int(rec["source_height"])
                sw, sh = row["source_width"], row["source_height"]
                # Multiply before division so a right/bottom edge always maps exactly.
                box = (row["x0"] * dw / sw, row["y0"] * dh / sh,
                       row["x1"] * dw / sw, row["y1"] * dh / sh)
                tile = slice_whole_prior_for_tile(self.store.get(donor), dw, dh, *box, h, w)
                if self.variant == "multiscale_film_4ch":
                    tile = tile[:4]
                prior = torch.from_numpy(tile).float()
            sample["prior"] = prior
        if self.train:
            _augment(sample, _rng(self.seed, self.epoch, index))
        return sample


class PhotoBalancedTileSampler(Sampler):
    """Equal draws per source. Advance deterministic shuffled cycles across epochs."""
    def __init__(self, rows_or_dataset, tiles_per_photo=8, seed=42, pos_tile_ratio=None):
        rows = getattr(rows_or_dataset, "rows", rows_or_dataset)
        self.n = int(tiles_per_photo)
        if self.n <= 0 or (pos_tile_ratio is not None and not 0 <= pos_tile_ratio <= 1):
            raise ValueError("Expected positive tiles_per_photo and pos_tile_ratio in [0,1]")
        self.seed, self.epoch = int(seed), 0
        groups = defaultdict(lambda: [[], []])
        for i, row in enumerate(rows):
            if row["split"] != "train":
                raise ValueError("PhotoBalancedTileSampler supports only the train split")
            positive = False
            if pos_tile_ratio is not None:
                count = row.get("positive_pixels")
                if count is None:
                    mask, valid = load_mask_valid(row)
                    count = np.count_nonzero(mask & valid)
                positive = int(count) > 0
            groups[row["source_id"]][int(positive)].append(i)
        if not groups:
            raise ValueError("Cannot sample an empty dataset")
        self.groups = {}
        for sid in sorted(groups):
            neg, pos = groups[sid]
            # Preserve uniqueness when N>=K. Above N, visit every tile before
            # repeating and then approximate the requested class mix.
            q = 0 if pos_tile_ratio is None else math.floor(self.n * pos_tile_ratio + 0.5)
            if not neg:
                q = self.n
            elif not pos:
                q = 0
            elif len(neg) + len(pos) >= self.n:
                q = min(min(self.n, len(pos)), max(self.n-len(neg), q))
            else:
                q = min(self.n-len(neg), max(len(pos), q))
            if neg and pos and self.n > 1 and 0 < pos_tile_ratio < 1:
                q = min(self.n-1, max(1, q))
            for bucket, items in enumerate((neg, pos)):
                _rng(seed, sid, bucket, "cycle").shuffle(items)
            self.groups[sid] = ((neg, self.n-q), (pos, q))

    def set_epoch(self, epoch):
        if int(epoch) < 0:
            raise ValueError("Epoch must be nonnegative")
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.groups) * self.n

    def __iter__(self):
        result = []
        for buckets in self.groups.values():
            for indices, budget in buckets:
                for j in range(budget):
                    result.append(indices[(self.epoch * budget + j) % len(indices)])
        _rng(self.seed, self.epoch, "order").shuffle(result)
        return iter(result)
