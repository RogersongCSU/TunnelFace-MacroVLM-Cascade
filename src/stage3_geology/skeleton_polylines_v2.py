"""Native-grid crack branches on the sparse, corner-resolved skeleton graph."""
import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _pixel_graph(skeleton, x, y):
    """Build undirected CSR on foreground pixels, ordered by raster position."""
    n = len(x)
    stride = skeleton.shape[1] + 2  # two guard columns prevent row wraparound
    keys = y * stride + x
    search_keys = np.append(keys, np.iinfo(keys.dtype).max)
    starts, ends = [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        target = keys + dy * stride + dx
        dest = np.searchsorted(search_keys, target)
        src = np.flatnonzero(search_keys[dest] == target)
        dest = dest[src]
        if dx and dy:
            # A corner already joined through either orthogonal neighbour must
            # not have a second, diagonal shortcut (same graph as arc lengths).
            direct = (skeleton[y[src], x[dest]] == 0) & (skeleton[y[dest], x[src]] == 0)
            src, dest = src[direct], dest[direct]
        starts.append(src.astype(np.int32))
        ends.append(dest.astype(np.int32))
    a, b = np.concatenate(starts), np.concatenate(ends)
    edges = coo_matrix((np.ones(2 * len(a), dtype=np.uint8),
                       (np.concatenate((a, b)), np.concatenate((b, a)))), shape=(n, n))
    return edges.tocsr()


def _rdp(points, epsilon):
    """Open RDP on each subchain, keeping the selected endpoints exactly."""
    return cv2.approxPolyDP(np.ascontiguousarray(points), epsilon, False).reshape(-1, 2)


def _loop_nodes(points, epsilon):
    # For closed paths an unconditional open RDP could discard the anchor,
    # especially with a large epsilon. Pin three non-collinear cycle vertices.
    delta = points[:-1].astype(np.float64) - points[0]
    opposite = int(np.argmax(np.einsum("ij,ij->i", delta, delta)))
    dx, dy = delta[opposite]
    off_axis = int(np.argmax(np.abs(dx * delta[:, 1] - dy * delta[:, 0])))
    cuts = sorted((0, opposite, off_axis, len(points) - 1))
    parts = [_rdp(points[i:j+1], epsilon)[:-1] for i, j in zip(cuts, cuts[1:])]
    return np.concatenate([*parts, points[:1]]), delta[opposite]


def _describe(points, arc, steps, component_id, polyline_id, epsilon):
    closed = len(points) > 1 and np.array_equal(points[0], points[-1])
    chord = (points[-1] - points[0]).astype(float)
    angle_vector = chord
    basis = "endpoint_chord"
    if closed:
        nodes, diameter = _loop_nodes(points, epsilon)
        xy = points[:-1].astype(np.float64)
        xy -= xy.mean(axis=0)
        cov = xy.T @ xy
        dx, dy = cov[0, 0] - cov[1, 1], 2 * cov[0, 1]
        if math.hypot(dx, dy) > 1e-8:
            theta = .5 * math.atan2(dy, dx)
            angle_vector = (math.cos(theta), math.sin(theta))
            basis = "closed_pca"
        else:
            angle_vector, basis = diameter, "isotropic_cycle_anchor_to_farthest"
    elif len(points) == 1:
        nodes, basis = points, "isolated_pixel_convention"
    else:
        nodes = _rdp(points, epsilon)
    if len(steps):
        distance = np.cumsum(steps)
        i = int(np.searchsorted(distance, arc * .5))
        before = distance[i-1] if i else 0.
        t = (arc * .5 - before) / steps[i]
        midpoint = points[i] + t * (points[i+1] - points[i])
    else:
        midpoint = points[0]
    angle = math.degrees(math.atan2(-float(angle_vector[1]), float(angle_vector[0]))) % 180.
    return dict(polyline_id=polyline_id, component_id=component_id, is_closed=closed,
                arc_length_px=arc, chord_length_px=math.hypot(*chord),
                orientation_deg=angle % 180., orientation_basis=basis,
                midpoint_xy=np.round(midpoint, 1).tolist(), node_count=len(nodes), nodes_xy=nodes.tolist())


def skeleton_polylines(skeleton, min_length_px=3.0, epsilon_px=2.0):
    """Split a skeleton into edge-disjoint maximal chains and isolated pixels.

    Coordinates are original integer pixel centers (x right, y down). Direction
    is axial in Cartesian coordinates (+y up). Arc and midpoint use the pixel
    chain before simplification. A junction is shared by the incident chains.
    Isolated pixels are zero-length candidates, discarded by the default minimum.
    Auxiliary graph storage scales with foreground pixels and edges.
    """
    skeleton = np.asarray(skeleton)
    if skeleton.ndim != 2:
        raise ValueError("A skeleton must be a 2D array")
    for value in (min_length_px, epsilon_px):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Branch length threshold and simplification epsilon must be finite and nonnegative")
    result = dict(total_branches=0, filtered_short_branches=0, polyline_count=0,
                  isolated_pixels=0, unfiltered_arc_length_px=0., retained_arc_length_px=0., polylines=[])
    y, x = np.nonzero(skeleton)
    if not len(x):
        return result
    graph = _pixel_graph(skeleton, x, y)
    # CSR node IDs inherit row-major order; component IDs follow the first
    # occupied pixel, as in scipy.ndimage.label used for per-component geometry.
    _, labels = connected_components(graph, directed=False)
    ptr, adjacent = memoryview(graph.indptr), memoryview(graph.indices)
    degree = np.diff(graph.indptr)
    ordinary = np.flatnonzero(degree == 2)
    # For a degree-two vertex the other neighbour is sum(neighbours) - previous.
    neighbour_sums = np.zeros(len(x), dtype=np.int64)
    j = graph.indptr[ordinary]
    neighbour_sums[ordinary] = graph.indices[j].astype(np.int64) + graph.indices[j+1]
    next_sum = memoryview(neighbour_sums)
    degrees = memoryview(degree)
    visited = bytearray(len(x))
    points_xy = np.column_stack((x, y)).astype(np.int32)
    diagonal_cost = math.sqrt(2.)

    def record(chain):
        points = points_xy[chain]
        diagonal = np.all(np.diff(points, axis=0) != 0, axis=1)
        steps = np.where(diagonal, diagonal_cost, 1.)
        arc = float(steps.sum())
        result["total_branches"] += 1
        result["unfiltered_arc_length_px"] += arc
        if arc < min_length_px:
            result["filtered_short_branches"] += 1
            return
        result["polyline_count"] += 1
        result["retained_arc_length_px"] += arc
        result["polylines"].append(_describe(points, arc, steps, int(labels[chain[0]]) + 1,
                                             result["polyline_count"], epsilon_px))

    def walk(start, neighbour):
        chain = [start]
        prev, cur = start, neighbour
        while cur != start and degrees[cur] == 2:
            chain.append(cur)
            visited[cur] = 1
            prev, cur = cur, next_sum[cur] - prev
        chain.append(cur)
        return chain

    for start in np.flatnonzero(degree != 2).tolist():
        if degrees[start] == 0:
            result["isolated_pixels"] += 1
            record([start])
        for offset in range(ptr[start], ptr[start+1]):
            neighbour = adjacent[offset]
            if degrees[neighbour] == 2:
                if visited[neighbour]:
                    continue
            elif neighbour < start:  # edge directly between two critical vertices
                continue
            record(walk(start, neighbour))

    # Any degree-two pixel not reached from a critical point is on a pure ring.
    for start in ordinary[~np.frombuffer(visited, dtype=np.bool_)[ordinary]].tolist():
        if not visited[start]:
            visited[start] = 1
            record(walk(start, adjacent[ptr[start]]))
    return result
