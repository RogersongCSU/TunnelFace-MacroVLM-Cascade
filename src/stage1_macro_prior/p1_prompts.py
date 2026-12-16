"""Deterministic macro-face SAM2 prompts in the original, unrotated image frame."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _largest_component(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return np.zeros_like(mask)
    sizes = np.zeros(count + 1, dtype=np.int64)
    for y in range(0, labels.shape[0], 128):
        sizes += np.bincount(labels[y:y+128].ravel(), minlength=count + 1)
    sizes[0] = 0
    return labels == np.argmax(sizes)


def _choose(candidates, score, previous_xy, xs, ys, width, height):
    """First maximize response, then use source-metric FPS with deterministic ties."""
    rr, cc = np.nonzero(candidates)
    if not len(rr):
        raise ValueError("Empty prompt selection domain")
    if previous_xy:
        distance = np.full(len(rr), np.inf)
        for x, y in previous_xy:
            distance = np.minimum(distance, (xs[cc] - x)**2 + (ys[rr] - y)**2)
        keep = distance == distance.max()
        rr, cc = rr[keep], cc[keep]
    values = score[rr, cc]
    keep = values == values.max()
    rr, cc = rr[keep], cc[keep]
    center_distance = (xs[cc] - (width-1)/2)**2 + (ys[rr] - (height-1)/2)**2
    k = int(np.argmin(center_distance))
    return int(rr[k]), int(cc[k])


def make_prompts(margin, rock, arch, rubble, machinery, image_size):
    """Return original-pixel XY coordinates, labels, inclusive XYXY box and an audit trail.

    All inputs are probability planes restored to the original H x W raster.
    Their array indices are original pixel-center XY positions.
    """
    width, height = map(int, image_size)
    margin, rock, arch, rubble, machinery = [
        np.asarray(a, dtype=np.float32) for a in (margin, rock, arch, rubble, machinery)]
    if margin.ndim != 2:
        raise ValueError("Expected two-dimensional CLIPSeg response planes")
    gh, gw = margin.shape
    if min(gh, gw) < 8 or gh > height or gw > width:
        raise ValueError("Response grid must be at least 8 by 8 and no larger than its source")
    if (width, height) != (gw, gh):
        raise ValueError("Use full-resolution original-raster probabilities for P1 prompt estimation")
    for plane in (margin, rock, arch, rubble, machinery):
        if plane.shape != margin.shape:
            raise ValueError("Mismatched probability geometry")
        for y in range(0, gh, 128):
            block = plane[y:y+128]
            if not np.isfinite(block).all() or block.min() < -1e-6 or block.max() > 1.000001:
                raise ValueError("Invalid CLIPSeg probability")
    xs, ys = np.arange(gw, dtype=np.int64), np.arange(gh, dtype=np.int64)
    left, top = int(np.ceil(.12 * width)), int(np.ceil(.12 * height))
    crop = np.s_[top:gh-top, left:gw-left]
    inside = margin[crop]
    if inside.size < 8:
        raise ValueError("Too few interior cells for four independent positive prompts")
    p65, p75, p80 = map(float, np.percentile(inside, [65, 75, 80]))
    threshold = max(.50, p65)
    region = inside >= threshold
    initial_fraction = float(region.mean())
    stage = "max(0.50,p65_interior)"
    if initial_fraction < .05 or region.sum() < 4:
        # Removing the absolute floor allows a relative threshold to expand
        # the candidate domain on globally weak images. P75 normally suffices.
        for stage, threshold in (("p75_interior_no_absolute_floor", p75),
                                 ("p80_interior_no_absolute_floor", p80)):
            region = inside >= threshold
            if region.sum() >= 4:
                break
    n_high = int(region.sum())
    if n_high < 4:
        raise ValueError("Insufficient interior quantile support for four distinct prompts")
    body = _largest_component(region)
    body_y, body_x = np.flatnonzero(body.any(axis=1)), np.flatnonzero(body.any(axis=0))
    y0, y1 = int(body_y[0]), int(body_y[-1])+1
    x0, x1 = int(body_x[0]), int(body_x[-1])+1
    main_pixels = int(body.sum())
    body_roi = body[y0:y1,x0:x1]
    # The one-pixel background frame gives the identical EDT as a full-raster
    # transform even when the original high region touches the inset boundary.
    padded = np.pad(body_roi,1,constant_values=False)
    edt = ndimage.distance_transform_edt(padded)[1:-1,1:-1]
    deepest = float(edt.max())
    roi_ys, roi_xs = ys[top+y0:top+y1], xs[left+x0:left+x1]
    core_y, core_x = _choose(edt == deepest, margin[top+y0:top+y1,left+x0:left+x1],
                             [], roi_xs, roi_ys, width, height)
    first = (int(roi_ys[core_y]),int(roi_xs[core_x]))
    box = [left+x0,top+y0,left+x1-1,top+y1-1]
    # A one-pixel-wide component is unusual for bilinearly restored neural
    # maps; add one pixel on that axis only to make a valid SAM box.
    if box[2] == box[0]:
        box[2] += 1
    if box[3] == box[1]:
        box[3] += 1
    # The first anchor, box, thresholds and support counts above all use full
    # source resolution. Bound subsequent FPS cost by using a uniform pixel
    # lattice, retaining the exact globally selected anchor even off-lattice.
    step = max(1,int(np.ceil(np.sqrt((gw*gh)/250000))))
    sy = np.arange(step//2, gh, step, dtype=np.int64)
    sx = np.arange(step//2, gw, step, dtype=np.int64)
    def from_roi(field,row_start,col_start):
        out = np.zeros((len(sy),len(sx)),dtype=bool)
        iy=np.flatnonzero((sy>=row_start)&(sy<row_start+field.shape[0]))
        ix=np.flatnonzero((sx>=col_start)&(sx<col_start+field.shape[1]))
        out[np.ix_(iy,ix)]=field[np.ix_(sy[iy]-row_start,sx[ix]-col_start)]
        return out
    subject = from_roi(body_roi, top+y0, left+x0)
    safe_body = from_roi(edt >= deepest*.25, top+y0, left+x0)
    protected = from_roi(edt >= deepest*.50, top+y0, left+x0)
    high = from_roi(region,top,left)
    del padded,edt,body,body_roi
    grid = np.ix_(sy,sx)
    m, rrk, a, fl, mach = (v[grid] for v in (margin,rock,arch,rubble,machinery))
    chosen = [first]
    rows = [("rock_core_edt",first,"largest_component_edt_max")]
    def choose_on_grid(pool,score,previous_rc):
        gy,gx = _choose(pool,score,[(c,r) for r,c in previous_rc],sx,sy,width,height)
        return int(sy[gy]),int(sx[gx])
    for _ in range(3):
        distinct=np.ones_like(high)
        for r,c in chosen:
            distinct &= (sy[:,None]!=r) | (sx[None,:]!=c)
        for level,zone in (("subject_inner_fps",safe_body),("subject_fps",subject),("all_high_fps",high)):
            pool=zone & distinct
            if pool.any():
                break
        if pool.any():
            rc=choose_on_grid(pool,m,chosen)
        else:
            # Preserve full-resolution high-domain guarantees if an unusually
            # thin component aliases completely away on the bounded lattice.
            pool=region.copy()
            for r,c in chosen:
                pool[r-top,c-left]=False
            dy,dx=_choose(pool,inside,[(c,r) for r,c in chosen],xs[left:gw-left],ys[top:gh-top],width,height)
            rc=(dy+top,dx+left)
            level="full_raster_high_fps"
        chosen.append(rc)
        rows.append(("rock_spread",rc,level))
    # Half-width side zones are complements of the central 50% on the lower
    # half, i.e. all upper-half pixels and outer horizontal quarters.
    arch_zone=(sy[:,None]<=.50*(height-1))|(sx[None,:]<=.25*(width-1))|(sx[None,:]>=.75*(width-1))
    floor_zone=np.broadcast_to(sy[:,None]>=.50*(height-1),high.shape)
    all_cells=np.ones_like(high)
    machine_p99=float(np.percentile(machinery,99))
    metadata = {
        "grid_wh": [gw,gh], "source_wh":[width,height], "interior_inset":.12,
        "interior_cells":int(inside.size),"p65_interior":p65,"p75_interior":p75,"p80_interior":p80,
        "initial_high_fraction_of_interior":initial_fraction,"threshold_stage":stage,
        "positive_cut":float(threshold),"eligible_high_cells":n_high,"component_connectivity":8,
        "main_component_cells":main_pixels,"core_edt_radius_source_px":deepest,
        "first_positive_edt_source_px":deepest,"box_basis":"largest interior high component only",
        "fps_lattice_stride_px":step,"fps_grid_wh":[len(sx),len(sy)],
        "machinery_t1_p99":machine_p99,"machinery_gate":.45,"negative_thresholds":{},
    }
    for name,score,zone,number in (("arch_negative",a,arch_zone,2),
                                   ("rubble_negative",fl,floor_zone,2),
                                   ("machinery_negative",mach,all_cells,int(machine_p99>=.45))):
        if not number:
            continue
        cutoff=machine_p99 if name=="machinery_negative" else float(np.percentile(score[zone],85))
        metadata["negative_thresholds"][name]=cutoff
        strong=zone & (score >= cutoff)
        own=[]
        for _ in range(number):
            distinct=all_cells.copy()
            separate=all_cells.copy()
            gap2=(.04*min(width,height))**2
            for r,c in chosen:
                dist2=(sx[None,:]-c)**2 + (sy[:,None]-r)**2
                distinct &= dist2>0
                separate &= dist2>=gap2
            for level,domain in (
                ("high_outside_subject_class_ge_rock",strong & ~subject & (score>=rrk) & separate),
                ("high_outside_subject",strong & ~subject & separate),
                ("high_outside_core",strong & ~protected & separate),
                ("high_outside_core_reduced_gap",strong & ~protected & distinct),
                ("outside_core_below_high_cut",zone & ~protected & separate),
                ("outside_core_reduced_gap",zone & ~protected & distinct)):
                if domain.any():
                    break
            if not domain.any():
                raise ValueError(f"Cannot place a distinct {name} outside the positive core")
            rc=choose_on_grid(domain,score,own)
            chosen.append(rc)
            own.append(rc)
            rows.append((name,rc,level))
    points=[]
    for i,(role,(r,c),level) in enumerate(rows):
        points.append({"role":role,"label":int(i<4),"xy":[c,r],"grid_xy":[c,r],"selection_stage":level,
                       "margin":float(margin[r,c]),"rock_t1":float(rock[r,c]),"arch_t1":float(arch[r,c]),
                       "rubble_t1":float(rubble[r,c]),"machinery_t1":float(machinery[r,c])})
    return {"point_coords":[p["xy"] for p in points],"point_labels":[p["label"] for p in points],
            "box":box,"points":points,"metadata":metadata}
