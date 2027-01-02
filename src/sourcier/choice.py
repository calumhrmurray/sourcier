"""WHICH OBJECTS OF A COADD ARE KEPT.

A filter that follows the PSF decides *which* objects of a tile are detected;
their outlines, splits and measurements come from a compact round filter.

Why: near the limit a round filter selects noise excesses that deconvolve
anti-aligned with the PSF, so detection must carry the PSF's anisotropy. But
outlines drawn on the PSF-filtered image, which is wider and elongated along
the PSF, merge close pairs lying along the PSF's axis into one unflagged
object, which is a PSF leakage of its own. So the PSF-filtered image only
answers yes or no. Its pixels above threshold form *islands*, however it would
split them:

* an object of the round image is kept if an island overlaps its footprint;
* an island touching no footprint belongs to the nearest one if that is
  closer than ``MIN_SEP`` pixels: the same object with its noise peak
  displaced, or a companion the round image does not separate;
* an island on light that no footprint holds but a brighter object spreads
  there (``NO_ROW``) is that light;
* any other island is a new object, at the island's peak.

A new object's footprint is a disc of ``DISC_RADIUS`` pixels. The round image
holds no isophote for it at its threshold, one at a lower threshold would be
shaped by the noise, and the PSF-filtered image's would carry the PSF's shape
into its neighbours' masks. A disc favours no direction.
"""

import numpy as np
from numba import get_num_threads, njit, prange
from scipy import ndimage
from scipy.spatial import cKDTree

from .core import NO_ROW

# Closest an island may lie to a round footprint (pixels, centre to centre)
# and still be a new object. Larger than a new object's disc.
MIN_SEP = 5.0

# Footprint of a new object. Its 21 pixels exceed the 3 to 14 of the faintest
# quarter of round footprints on real tiles, so neighbours mask it generously.
DISC_RADIUS = 2.5

# PSF_DET column: how the PSF-filtered image detected the object.
DET_OWN, DET_SHARED, DET_NEAR, DET_NEW = 1, 2, 3, 4

_EIGHT = np.ones((3, 3), int)


@njit(cache=True)
def _uf_find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _ccl_band(mask, islands, y0, y1):
    """8-connected component labeling on rows ``[y0, y1)`` with local union-find."""
    nx = mask.shape[1]
    cap = 1024
    parent = np.empty(cap, np.int32)
    parent[0] = 0
    n_loc = np.int32(0)
    for y in range(y0, y1):
        has_prev = y > y0
        for x in range(nx):
            if mask[y, x] <= 0:
                islands[y, x] = 0
                continue
            best = np.int32(0)
            if has_prev:
                if x > 0:
                    nb = islands[y - 1, x - 1]
                    if nb > 0:
                        best = _uf_find(parent, nb)
                nb = islands[y - 1, x]
                if nb > 0:
                    r = _uf_find(parent, nb)
                    if best == 0:
                        best = r
                    elif r != best:
                        if r < best:
                            parent[best] = r
                            best = r
                        else:
                            parent[r] = best
                if x + 1 < nx:
                    nb = islands[y - 1, x + 1]
                    if nb > 0:
                        r = _uf_find(parent, nb)
                        if best == 0:
                            best = r
                        elif r != best:
                            if r < best:
                                parent[best] = r
                                best = r
                            else:
                                parent[r] = best
            if x > 0:
                nb = islands[y, x - 1]
                if nb > 0:
                    r = _uf_find(parent, nb)
                    if best == 0:
                        best = r
                    elif r != best:
                        if r < best:
                            parent[best] = r
                            best = r
                        else:
                            parent[r] = best
            if best == 0:
                n_loc += 1
                if n_loc >= cap:
                    new_cap = cap * 2
                    p2 = np.empty(new_cap, np.int32)
                    p2[:cap] = parent
                    parent = p2
                    cap = new_cap
                parent[n_loc] = n_loc
                best = n_loc
            islands[y, x] = best

    # Compress local union-find and renumber roots compactly 1..n_roots.
    lut = np.zeros(n_loc + 1, np.int32)
    n_roots = np.int32(0)
    for i in range(1, n_loc + 1):
        r = _uf_find(parent, i)
        if r == i:
            n_roots += 1
            lut[i] = n_roots
        else:
            lut[i] = lut[r]
    for y in range(y0, y1):
        for x in range(nx):
            v = islands[y, x]
            if v > 0:
                islands[y, x] = lut[v]
    return n_roots


@njit(cache=True, parallel=True)
def _label_8cc_and_stats(mask, seg, islands, n_threads):
    """Parallel 8-connected component labeling of ``mask > 0`` into ``islands``
    plus fused per-island bounding boxes, ``NO_ROW`` lit flags, and run-length
    deduplicated ``(island, seg)`` overlap pairs."""
    ny, nx = mask.shape
    P = min(n_threads, max(ny // 64, 1)) if (ny * nx >= 262144 and n_threads > 1) else 1
    y_cuts = np.empty(P + 1, np.int64)
    for b in range(P):
        y_cuts[b] = (ny * b) // P
    y_cuts[P] = ny

    band_n = np.empty(P, np.int32)
    for b in prange(P):
        band_n[b] = _ccl_band(mask, islands, y_cuts[b], y_cuts[b + 1])

    band_off = np.empty(P + 1, np.int32)
    tot = np.int32(0)
    for b in range(P):
        band_off[b] = tot
        tot += band_n[b]
    band_off[P] = tot

    if tot == 0:
        return (
            np.int32(0),
            np.empty((0, 4), np.int32),
            np.zeros(1, np.bool_),
            np.empty(0, np.int64),
        )

    # Merge components across the P - 1 horizontal band seams.
    g_parent = np.arange(tot + 1, dtype=np.int32)
    for b in range(1, P):
        sy = y_cuts[b]
        off_top = band_off[b - 1]
        off_bot = band_off[b]
        for x in range(nx):
            lt = islands[sy - 1, x]
            if lt <= 0:
                continue
            rt = _uf_find(g_parent, off_top + lt)
            x_lo = x - 1 if x > 0 else 0
            x_hi = x + 2 if x + 1 < nx else nx
            for xx in range(x_lo, x_hi):
                lb = islands[sy, xx]
                if lb > 0:
                    rb = _uf_find(g_parent, off_bot + lb)
                    if rb != rt:
                        if rb < rt:
                            g_parent[rt] = rb
                            rt = rb
                        else:
                            g_parent[rb] = rt

    g_lut = np.zeros(tot + 1, np.int32)
    n_isl = np.int32(0)
    for i in range(1, tot + 1):
        r = _uf_find(g_parent, i)
        if r == i:
            n_isl += 1
            g_lut[i] = n_isl
        else:
            g_lut[i] = g_lut[r]

    # Pass 2: remap islands globally, compute bboxes, lit flags, and overlap runs.
    bbox_t = np.empty((P, n_isl, 4), np.int32)
    lit_t = np.zeros((P, n_isl + 1), np.bool_)
    pair_cnt = np.zeros(P, np.int64)
    for b in prange(P):
        for k in range(n_isl):
            bbox_t[b, k, 0] = ny
            bbox_t[b, k, 1] = -1
            bbox_t[b, k, 2] = nx
            bbox_t[b, k, 3] = -1
        off = band_off[b]
        y0, y1 = y_cuts[b], y_cuts[b + 1]
        cnt = np.int64(0)
        for y in range(y0, y1):
            prev_isl = np.int32(0)
            prev_seg = np.int32(0)
            for x in range(nx):
                loc = islands[y, x]
                if loc <= 0:
                    prev_isl = np.int32(0)
                    continue
                isl = g_lut[off + loc]
                islands[y, x] = isl
                km = isl - 1
                if y < bbox_t[b, km, 0]:
                    bbox_t[b, km, 0] = y
                if y + 1 > bbox_t[b, km, 1]:
                    bbox_t[b, km, 1] = y + 1
                if x < bbox_t[b, km, 2]:
                    bbox_t[b, km, 2] = x
                if x + 1 > bbox_t[b, km, 3]:
                    bbox_t[b, km, 3] = x + 1
                sv = seg[y, x]
                if sv > 0:
                    if isl != prev_isl or sv != prev_seg:
                        cnt += 1
                        prev_isl = isl
                        prev_seg = sv
                else:
                    if sv == NO_ROW:
                        lit_t[b, isl] = True
                    prev_isl = np.int32(0)
        pair_cnt[b] = cnt

    pair_off = np.empty(P + 1, np.int64)
    ptot = np.int64(0)
    for b in range(P):
        pair_off[b] = ptot
        ptot += pair_cnt[b]
    pair_off[P] = ptot

    pairs_raw = np.empty(ptot, np.int64)
    for b in prange(P):
        pos = pair_off[b]
        y0, y1 = y_cuts[b], y_cuts[b + 1]
        for y in range(y0, y1):
            prev_isl = np.int32(0)
            prev_seg = np.int32(0)
            for x in range(nx):
                isl = islands[y, x]
                if isl <= 0:
                    prev_isl = np.int32(0)
                    continue
                sv = seg[y, x]
                if sv > 0:
                    if isl != prev_isl or sv != prev_seg:
                        pairs_raw[pos] = (np.int64(isl) << np.int64(32)) | np.int64(sv)
                        pos += 1
                        prev_isl = isl
                        prev_seg = sv
                else:
                    prev_isl = np.int32(0)

    bbox = np.empty((n_isl, 4), np.int32)
    lit = np.zeros(n_isl + 1, np.bool_)
    for k in prange(n_isl):
        b0 = np.int32(ny)
        b1 = np.int32(-1)
        b2 = np.int32(nx)
        b3 = np.int32(-1)
        is_lit = False
        for b in range(P):
            if bbox_t[b, k, 0] < b0:
                b0 = bbox_t[b, k, 0]
            if bbox_t[b, k, 1] > b1:
                b1 = bbox_t[b, k, 1]
            if bbox_t[b, k, 2] < b2:
                b2 = bbox_t[b, k, 2]
            if bbox_t[b, k, 3] > b3:
                b3 = bbox_t[b, k, 3]
            if lit_t[b, k + 1]:
                is_lit = True
        bbox[k, 0] = b0
        bbox[k, 1] = b1
        bbox[k, 2] = b2
        bbox[k, 3] = b3
        lit[k + 1] = is_lit

    return n_isl, bbox, lit, pairs_raw


@njit(cache=True, parallel=True)
def _relabel_labels(labels, out, number):
    """Apply ``number`` lookup table to ``labels`` into ``out`` (may alias)."""
    ny, nx = labels.shape
    limit = len(number) - 1
    no_row_val = number[limit]
    for y in prange(ny):
        for x in range(nx):
            v = labels[y, x]
            if v < 0 or v >= limit:
                out[y, x] = no_row_val
            else:
                out[y, x] = number[v]


def _assign_islands_core(seg, mask, min_sep=MIN_SEP, islands_buf=None):
    """Fast core of :func:`assign_islands`; accepts bool or int32 ``mask`` and
    optional reusable ``islands_buf``."""
    n_threads = max(int(get_num_threads()), 1)
    if islands_buf is None:
        islands = np.empty(mask.shape, dtype=np.int32)
    else:
        islands = islands_buf
    n_isl, bbox, lit, pairs_raw = _label_8cc_and_stats(mask, seg, islands, n_threads)
    if n_isl == 0:
        return {}, islands, np.empty(0, int), bbox, lit

    if len(pairs_raw):
        uniq = np.unique(pairs_raw)
        p_isl = (uniq >> np.int64(32)).astype(np.int32)
        p_lab = (uniq & np.int64(0xFFFFFFFF)).astype(np.int32)
        n_obj = np.bincount(p_isl, minlength=int(n_isl) + 1)
        status = {}
        for isl_v, lab_v in zip(p_isl.tolist(), p_lab.tolist()):
            one = DET_OWN if n_obj[isl_v] == 1 else DET_SHARED
            prev = status.get(lab_v, 0)
            if one > prev:
                status[lab_v] = one
    else:
        n_obj = np.zeros(int(n_isl) + 1, dtype=np.int64)
        status = {}

    ny, nx = seg.shape
    pad = int(np.ceil(min_sep))
    min_sep2 = float(min_sep) ** 2
    new = []
    for isl in np.flatnonzero(n_obj[1:] == 0) + 1:
        b = bbox[isl - 1]
        y0 = max(int(b[0]) - pad, 0)
        y1 = min(int(b[1]) + pad, ny)
        x0 = max(int(b[2]) - pad, 0)
        x1 = min(int(b[3]) + pad, nx)
        seg_box = seg[y0:y1, x0:x1]
        near = np.argwhere(seg_box > 0)
        if len(near):
            pts = np.argwhere(islands[y0:y1, x0:x1] == isl)
            if len(pts) * len(near) <= 4096:
                diff = pts[:, None, :] - near[None, :, :]
                d2 = np.einsum("ijk,ijk->ij", diff, diff)
                flat_k = int(np.argmin(d2))
                _, j_near = divmod(flat_k, len(near))
                if d2.flat[flat_k] < min_sep2:
                    lab = int(seg_box[tuple(near[j_near])])
                    status.setdefault(lab, DET_NEAR)
                    continue
            else:
                dist, idx = cKDTree(near).query(pts)
                k = int(np.argmin(dist))
                if dist[k] < min_sep:
                    lab = int(seg_box[tuple(near[idx[k]])])
                    status.setdefault(lab, DET_NEAR)
                    continue
        new.append(int(isl))
    return status, islands, np.array(new, int), bbox, lit


def assign_islands(seg, detected, min_sep=MIN_SEP):
    """Match the PSF-filtered image's islands to the round image's footprints.

    Parameters
    ----------
    seg : numpy.ndarray
        Footprints on the round image (labels, 0 on sky)
    detected : numpy.ndarray of bool
        Pixels detected on the PSF-filtered image
    min_sep : float
        An island closer than this to a footprint is not a new object

    Returns
    -------
    status : dict
        Label to ``DET_OWN`` (an island of its own), ``DET_SHARED`` (an
        island that covers several footprints) or ``DET_NEAR`` (claimed by
        distance), for each detected label of ``seg``
    islands : numpy.ndarray
        Island labels
    new : numpy.ndarray of int
        Islands that are new objects
    boxes : list
        ``ndimage.find_objects(islands)``, for :func:`island_peaks`
    """
    mask = np.asarray(detected, dtype=np.int8)
    status, islands, new, bbox, _ = _assign_islands_core(seg, mask, min_sep=min_sep)
    boxes = [
        (slice(int(b[0]), int(b[1])), slice(int(b[2]), int(b[3])))
        for b in bbox
    ]
    return status, islands, new, boxes


def island_peaks(image, islands, which, boxes=None):
    """0-based (x, y) of the brightest pixel of ``image`` in each island of ``which``."""
    if boxes is None:
        boxes = ndimage.find_objects(islands)
    peaks = np.empty((len(which), 2))
    for k, isl in enumerate(which):
        sl_y, sl_x = boxes[int(isl) - 1]
        inside = np.where(islands[sl_y, sl_x] == isl, image[sl_y, sl_x], -np.inf)
        y, x = np.unravel_index(np.argmax(inside), inside.shape)
        peaks[k] = sl_x.start + x, sl_y.start + y
    return peaks


def _island_peaks_bbox(image, islands, which, bbox):
    """Fast island peak finder using the compact ``(n_isl, 4)`` bbox array."""
    peaks = np.empty((len(which), 2))
    for k, isl in enumerate(which):
        b = bbox[int(isl) - 1]
        y0, y1, x0, x1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        inside = np.where(islands[y0:y1, x0:x1] == isl, image[y0:y1, x0:x1], -np.inf)
        y, x = np.unravel_index(np.argmax(inside), inside.shape)
        peaks[k] = x0 + x, y0 + y
    return peaks


def draw_discs(seg, peaks, first, radius=DISC_RADIUS):
    """Write a disc around each peak on the sky pixels of ``seg``, in place.

    The labels count up from ``first``. Where discs overlap, a pixel goes to
    the nearest peak.
    """
    half = int(np.ceil(radius)) + 1
    ny, nx = seg.shape
    for lab, (x, y) in enumerate(peaks, first):
        x0, x1 = max(int(x) - half, 0), min(int(x) + half + 2, nx)
        y0, y1 = max(int(y) - half, 0), min(int(y) + half + 2, ny)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        cut = seg[y0:y1, x0:x1]
        r2 = (gx - x) ** 2 + (gy - y) ** 2
        free = cut == 0
        ours = cut >= first
        px, py = peaks[cut[ours] - first].T
        free[ours] = r2[ours] < (gx[ours] - px) ** 2 + (gy[ours] - py) ** 2
        cut[(r2 <= radius**2) & free] = lab


def _choose_impl(labels, level, mask, image, *, inplace=False, islands_buf=None):
    status, islands, new, bbox, lit = _assign_islands_core(
        labels, mask, islands_buf=islands_buf
    )
    if len(new):
        new = new[~lit[new]]
    kept = np.array(sorted(status), int)
    n_labels = len(level)
    max_lab = max(int(kept[-1]) if len(kept) else 0, n_labels)
    # The last entry is that of the label NO_ROW, -1.
    number = np.full(max_lab + 2, NO_ROW, labels.dtype)
    number[0] = 0
    if len(kept):
        number[kept] = np.arange(1, len(kept) + 1)
    out = labels if inplace else np.empty_like(labels)
    _relabel_labels(labels, out, number)
    draw_discs(
        out,
        _island_peaks_bbox(image, islands, new, bbox),
        len(kept) + 1,
    )
    return out, np.r_[level[kept - 1], np.zeros(len(new))], np.array(
        [status[k] for k in kept] + [DET_NEW] * len(new), np.int32
    )


def choose(labels, level, detected, image):
    """Keep the objects that the PSF-filtered image detects, and add its own.

    Parameters
    ----------
    labels : numpy.ndarray
        Footprints on the round image, 1 to n, 0 for sky
    level : numpy.ndarray
        Light each of the n stands on
    detected : numpy.ndarray of bool
        Pixels detected on the PSF-filtered image
    image : numpy.ndarray
        The PSF-filtered image

    Returns
    -------
    labels : numpy.ndarray
        Footprints of the kept objects, then of the new ones, 1 to m;
        ``NO_ROW`` for those of the others
    level : numpy.ndarray
        Light each of the m objects stands on, 0 for a new one
    status : numpy.ndarray
        ``PSF_DET`` of the m objects
    """
    mask = np.asarray(detected, dtype=np.int8)
    return _choose_impl(labels, level, mask, image, inplace=False)
