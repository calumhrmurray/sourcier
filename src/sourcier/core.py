"""OBJECT DETECTION.

Finds and measures the objects of an image: the sky and its noise
(:func:`sky`), the objects' footprints (:func:`segment`), and their positions,
fluxes and sizes (:func:`measure`).

Footprints. The pixels of the filtered image above threshold are taken from
the brightest down. A pixel with no labelled neighbour starts an object;
any other joins the object of its brightest neighbour. Where two groups of
objects meet, the fainter one's peak stays an object of its own if it stands
high enough above the meeting point, the saddle: by ``DEPTH`` sigma of the
filtered noise. Otherwise it is absorbed. So one rule thresholds, groups and
splits, it has no order or direction, and it takes one pass.

Light of brighter objects lifts noise above the threshold. So an object is
dropped if its peak would be below threshold without the light it stands on
(:func:`detect`): the wings of brighter objects (:func:`wings`) and, inside the
footprint of a halo, a spike or a large galaxy, what surrounds it
(:func:`_under`).

Measurements follow SExtractor's definitions (Bertin & Arnouts 1996), so that
``MAG_AUTO``, ``FLUX_RADIUS``, ``XWIN_IMAGE`` and ``SNR_WIN`` keep their meaning.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit, prange
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter
from scipy.signal import oaconvolve
from scipy.spatial import cKDTree

# How far a peak must stand above its saddle to be an object, in sigma of the
# filtered noise.
# @sc [decision:detection.deblending_policy]
DEPTH = 2.0

# Slope of the wings that brighter objects are given beyond their footprints.
# @sc [decision:detection.spurious_detection_cleaning]
WING_BETA = 2.0

# Fewest pixels of a footprint.
MIN_AREA = 3


# --------------------------------------------------------------------------- #
# Sky
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _mode(values):
    """Sky level and noise of a mesh: ``2.5 median - 1.5 mean`` after clipping
    at 3 sigma about the median until sigma settles; the median if the
    clipped distribution is still skewed."""
    v = np.sort(values)
    n = v.size
    s1 = np.zeros(n + 1)
    s2 = np.zeros(n + 1)
    zero = v[n // 2]
    for i in range(n):
        d = v[i] - zero
        s1[i + 1] = s1[i] + d
        s2[i + 1] = s2[i] + d * d
    lo, hi = 0, n
    # A first cut at 2 sigma about the mean takes the brightest objects out.
    mean = s1[n] / n
    sigma = np.sqrt(max(s2[n] / n - mean * mean, 0.0))
    med = mean
    cut = 2.0
    for _ in range(100):
        lo = np.searchsorted(v, zero + med - cut * sigma)
        hi = np.searchsorted(v, zero + med + cut * sigma, side="right")
        m = hi - lo
        if m < 2:
            break
        mean = (s1[hi] - s1[lo]) / m
        last = sigma
        sigma = np.sqrt(max((s2[hi] - s2[lo]) / m - mean * mean, 0.0))
        med = 0.5 * (v[lo + (m - 1) // 2] + v[lo + m // 2]) - zero
        if cut == 3.0 and abs(sigma - last) <= 1e-4 * last:
            break
        cut = 3.0
    if sigma > 0 and abs(mean - med) < 0.3 * sigma:
        return zero + 2.5 * med - 1.5 * mean, sigma
    return zero + med, sigma


@njit(cache=True, parallel=True)
def _meshes(image, weight, size):
    """Level, noise and median weight of each mesh; NaN where fewer than half
    the pixels have weight."""
    ny, nx = image.shape
    my, mx = (ny - 1) // size + 1, (nx - 1) // size + 1
    level = np.full((my, mx), np.nan)
    noise = np.full((my, mx), np.nan)
    typical = np.full((my, mx), np.nan)
    for k in prange(my * mx):
        j, i = k // mx, k % mx
        a = image[j * size:(j + 1) * size, i * size:(i + 1) * size]
        w = weight[j * size:(j + 1) * size, i * size:(i + 1) * size]
        good, weights = np.empty(a.size), np.empty(a.size)
        n = 0
        for r in range(a.shape[0]):
            for c in range(a.shape[1]):
                if w[r, c] > 0 and np.isfinite(a[r, c]):
                    good[n] = a[r, c]
                    weights[n] = w[r, c]
                    n += 1
        if 2 * n >= a.size and n > 1:
            level[j, i], noise[j, i] = _mode(good[:n])
            typical[j, i] = np.median(weights[:n])
    return level, noise, typical


def _prepare_mesh(mesh, width):
    """Fill empty meshes from the nearest filled ones and median-filter."""
    empty = np.isnan(mesh)
    if empty.all():
        return None
    if empty.any():
        jj, ii = np.nonzero(~empty)
        filled = mesh.copy()
        for j, i in zip(*np.nonzero(empty)):
            d2 = (jj - j) ** 2 + (ii - i) ** 2
            filled[j, i] = mesh[jj, ii][d2 == d2.min()].mean()
        mesh = filled
    return median_filter(mesh, size=width, mode="nearest")


def _eval_smooth_mesh(mesh, size, shape):
    """Evaluate a prepared mesh (or None) on ``shape`` with natural cubic splines."""
    if mesh is None:
        return np.zeros(shape, np.float32)
    out = mesh
    for axis, n in enumerate(shape):
        nodes = (np.arange(mesh.shape[axis]) + 0.5) * size - 0.5
        if len(nodes) > 1:
            out = CubicSpline(nodes, out, axis=axis, bc_type="natural")(np.arange(n))
        else:
            out = np.repeat(out, n, axis=axis)
    return out.astype(np.float32)


def _smooth_map(mesh, size, shape, width):
    """A mesh's map: empty meshes take the mean of the nearest filled ones, a median filter of
    ``width`` meshes, natural cubic splines between the meshes' centres."""
    return _eval_smooth_mesh(_prepare_mesh(mesh, width), size, shape)


def sky(image, weight, size, width=3):
    """The sky of an image.

    @sc [decision:detection.background_model]
    @sc [decision:detection.weight_map_usage]

    Parameters
    ----------
    image, weight : numpy.ndarray
        Image and its inverse variance, up to a constant factor; 0 where
        there are no data.
    size : int
        Side of a mesh [pixels].
    width : int
        Side of the median filter [meshes].

    Returns
    -------
    level, noise : numpy.ndarray
        Sky level and noise per pixel, float32 maps.
    scale : float
        ``scale / weight`` is the noise variance: the weight's missing factor.
    """
    level, noise, typical = _meshes(image, weight, size)
    ratio = noise ** 2 * typical
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return (
        _smooth_map(level, size, image.shape, width),
        _smooth_map(noise, size, image.shape, width),
        float(np.median(ratio)) if ratio.size else 1.0,
    )


# --------------------------------------------------------------------------- #
# Filter
# --------------------------------------------------------------------------- #

# Rows filtered at a time.
STRIP = 512


def smooth(image, var, kernel):
    """Filter an image for detection with inverse-variance weights.

    Each valid pixel enters with weight ``1 / var``; pixels without data
    (infinite or non-positive ``var``, or non-finite ``image``) enter with
    weight 0. The filtered value ``((w * I) * K) / (w * K)`` and its exact
    noise ``sqrt(w * K^2) / (w * K)`` give the optimal matched-filter
    signal-to-noise ``((w * I) * K) / sqrt(w * K^2)`` right up to mask edges
    and across weight steps. Where more than half of the kernel's unweighted
    support lies on masked pixels, both ``filt`` and ``noise`` are scaled down
    by ``share / 0.5`` so significance is unchanged while no peak forms inside
    a mask.

    Parameters
    ----------
    image : numpy.ndarray
        The image, sky subtracted.
    var : numpy.ndarray
        Its noise variance; infinite or non-positive where there are no data.
    kernel : numpy.ndarray
        The filter, of odd sides.

    Returns
    -------
    filt, noise : numpy.ndarray
        Filtered image and its noise, float32; both 0 where the filter finds
        no data.
    """
    kernel = np.asarray(kernel, np.float32) / np.sum(kernel, dtype=np.float32)
    kernel2 = kernel * kernel
    half = kernel.shape[0] // 2
    filt = np.empty(image.shape, np.float32)
    noise = np.empty(image.shape, np.float32)

    def fill(top):
        """Rows ``top`` to ``top + STRIP``."""
        low = max(top - half, 0)
        rows, own = slice(low, top + STRIP + half), slice(top - low, top - low + STRIP)
        img_s = image[rows]
        var_s = var[rows]
        good = np.isfinite(var_s) & (var_s > 0) & np.isfinite(img_s)
        if not np.any(good):
            filt[top:top + STRIP] = 0
            noise[top:top + STRIP] = 0
            return

        # Scale weights to O(1) in float32; v_ref cancels identically in both
        # filt and noise and prevents float32 overflow/underflow at extreme scales.
        v_ref = float(np.median(var_s[good]))
        v_ref32 = np.float32(v_ref)
        clean_var = np.where(good, var_s, v_ref32).astype(np.float32)
        w = np.where(good, v_ref32 / clean_var, np.float32(0.0)).astype(np.float32)
        clean_img = np.where(good, img_s, np.float32(0.0)).astype(np.float32)

        def blur(values, weights):
            return oaconvolve(values, weights, "same")[own]

        num = blur(w * clean_img, kernel)
        w_sum = blur(w, kernel)
        v_sum = np.maximum(blur(w, kernel2), np.float32(0.0))
        share = blur(good.astype(np.float32), kernel)
        some = (share > 1e-3) & (w_sum > 0) & (v_sum > 0)
        safe_w = np.where(some, w_sum, np.float32(1.0))
        scale_mask = np.where(
            good[own],
            np.float32(1.0),
            np.minimum(np.float32(1.0), share / np.float32(0.5)),
        )
        light = (num / safe_w) * scale_mask
        sigma = (np.sqrt(v_ref32) * np.sqrt(v_sum) / safe_w) * scale_mask
        filt[top:top + STRIP] = np.where(some, light, np.float32(0.0))
        noise[top:top + STRIP] = np.where(some, sigma, np.float32(0.0))

    with ThreadPoolExecutor(get_num_threads()) as pool:
        list(pool.map(fill, range(0, len(image), STRIP)))
    return filt, noise


# --------------------------------------------------------------------------- #
# Footprints
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _flood(filt, noise, order, depth, minarea, min_contrast=0.0):
    """Labels of :func:`segment`; ``order`` holds the flat indices of the pixels
    above threshold, brightest first."""
    ny, nx = filt.shape
    labels = np.zeros((ny, nx), np.int32)
    cap = 1024
    peak = np.empty(cap, np.int64)
    obj = np.empty(cap, np.int32)     # object that absorbed this one
    group = np.empty(cap, np.int32)   # connected group, named by its highest peak
    n = 0
    near = np.empty(8, np.int32)
    light = np.empty(8, filt.dtype)
    for p in order:
        y, x = p // nx, p % nx
        value = filt[y, x]
        best, brightest, m = -1, -np.inf, 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                yy, xx = y + dy, x + dx
                if (dy == 0 and dx == 0) or yy < 0 or xx < 0 or yy >= ny or xx >= nx:
                    continue
                lab = labels[yy, xx]
                if lab == 0:
                    continue
                o = _find(obj, lab - 1)
                near[m], light[m] = o, filt[yy, xx]
                m += 1
                if filt[yy, xx] > brightest:
                    brightest, best = filt[yy, xx], o
        if m == 0:
            if n == cap:
                cap *= 2
                peak = np.append(peak, np.empty(cap // 2, np.int64))
                obj = np.append(obj, np.empty(cap // 2, np.int32))
                group = np.append(group, np.empty(cap // 2, np.int32))
            peak[n], obj[n], group[n] = p, n, n
            n += 1
            labels[y, x] = n
            continue
        # Of the groups that meet here the one with the highest peak, and its
        # brightest pixel's object.
        top, j = _find(group, near[0]), 0
        for k in range(1, m):
            g = _find(group, near[k])
            if g < top or (g == top and light[k] > light[j]):
                top, j = g, k
        host = near[j]
        for k in range(m):
            g = _find(group, near[k])
            if g == top:
                continue
            high = filt.flat[peak[g]]
            req = depth * noise.flat[peak[g]]
            if min_contrast > 0.0 and min_contrast * value > req:
                req = min_contrast * value
            if high - value < req:
                obj[g] = _find(obj, host)
            group[g] = top
        labels[y, x] = _find(obj, best) + 1
    area = np.zeros(n, np.int64)
    for p in order:
        o = _find(obj, labels.flat[p] - 1)
        labels.flat[p] = o + 1
        area[o] += 1
    # Number the objects down the image, as they are read.
    number = np.zeros(n + 1, np.int32)
    keep = [i for i in range(n) if obj[i] == i and area[i] >= minarea]
    peaks = np.empty(len(keep), np.int64)
    for k, i in enumerate(keep):
        peaks[k] = peak[i]
    rank = np.argsort(peaks)
    for new, k in enumerate(rank):
        number[keep[k] + 1] = new + 1
    # The brightest object of the connected group each belongs to, itself if so.
    host = np.empty(len(keep), np.int64)
    for new, k in enumerate(rank):
        host[new] = number[_find(obj, _find(group, keep[k])) + 1] - 1
    for p in order:
        labels.flat[p] = number[labels.flat[p]]
    return labels, peaks[rank], host


def segment(filt, noise, nsigma, depth=DEPTH, minarea=MIN_AREA, min_contrast=0.0):
    """Footprints of the objects of a filtered image.

    Parameters
    ----------
    filt : numpy.ndarray
        Filtered image, sky subtracted.
    noise : numpy.ndarray
        Its noise at each pixel; 0 or infinite where there are no data.
    nsigma : float
        Threshold, in units of ``noise``.
    depth : float, optional
        Minimum peak prominence above a saddle, in units of ``noise``
        (default :data:`DEPTH`).
    minarea : int, optional
        Fewest pixels of a footprint (default :data:`MIN_AREA`).
    min_contrast : float, optional
        Minimum fractional prominence ``(peak - saddle) / saddle`` required to
        split a secondary peak from a brighter host (default ``0.0``). Guards
        against shredding bright spirals when using lower ``depth`` or sharper
        deblending kernels.

    Returns
    -------
    labels : numpy.ndarray
        1 to n, 0 for sky.
    peaks : numpy.ndarray
        ``(n, 2)`` pixel ``(row, col)`` of each object's peak.
    host : numpy.ndarray
        Index of the brightest object connected to each, its own if that is it.
    """
    noise = np.where(np.isfinite(noise) & (noise > 0), noise, 0).astype(np.float32)
    above = np.flatnonzero((filt > nsigma * noise) & (noise > 0))
    order = above[np.argsort(-filt.ravel()[above], kind="stable")]
    labels, peaks, host = _flood(
        np.ascontiguousarray(filt), noise, order, float(depth), int(minarea), float(min_contrast)
    )
    return labels, np.column_stack(np.divmod(peaks, filt.shape[1])), host


# --------------------------------------------------------------------------- #
# Noise lifted by the wings of bright objects
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _moments(labels, weight, n):
    """Of each footprint: the sum of ``weight``, and the centre ``(row, col)``
    and second moments ``(yy, xx, xy)`` it gives."""
    out = np.zeros((n, 6))
    first = np.full((n, 2), -1.0)
    ny, nx = labels.shape
    for y in range(ny):
        for x in range(nx):
            k = labels[y, x] - 1
            if k < 0:
                continue
            m = out[k]
            if first[k, 0] < 0:
                first[k] = (y, x)
            dy, dx = y - first[k, 0], x - first[k, 1]
            w = weight[y, x]
            m[0] += w
            m[1] += w * dy
            m[2] += w * dx
            m[3] += w * dy * dy
            m[4] += w * dx * dx
            m[5] += w * dx * dy
    for k in range(n):
        m = out[k]
        m[1:] /= m[0]
        # A pixel is a square, of variance 1/12.
        m[3] += 1 / 12 - m[1] ** 2
        m[4] += 1 / 12 - m[2] ** 2
        m[5] -= m[1] * m[2]
        m[1:3] += first[k]
    return out


def wings(labels, peaks, height, threshold, beta=WING_BETA):
    """Light of brighter objects' wings at each object's peak.

    A brighter object is given a Moffat profile of slope ``beta`` through its
    peak and its footprint's edge, where it falls to the threshold, with the
    footprint's elliptical shape.

    Parameters
    ----------
    labels, peaks : numpy.ndarray
        From :func:`segment`.
    height, threshold : numpy.ndarray
        The filtered image and the threshold at each peak.
    """
    out = np.zeros(len(peaks))
    if len(peaks) == 0:
        return out
    ones = np.broadcast_to(np.float32(1), labels.shape)
    area, cy, cx, yy, xx, xy = _moments(labels, ones, len(peaks)).T
    det = np.maximum(yy * xx - xy ** 2, 1e-3)
    slope = np.maximum(height / threshold, 1.0) ** (1 / beta) - 1
    # Out to where the wing is a hundredth of the threshold.
    reach = np.sqrt(area / np.pi) * 100 ** (0.5 / beta) * np.sqrt(xx + yy) / det ** 0.25
    tree = cKDTree(peaks)
    for j in np.flatnonzero(area > MIN_AREA):
        k = np.array(tree.query_ball_point((cy[j], cx[j]), reach[j]))
        k = k[height[k] < height[j]] if len(k) else k
        if len(k) == 0:
            continue
        dy, dx = peaks[k, 0] - cy[j], peaks[k, 1] - cx[j]
        # Squared radius in units of the edge: a filled ellipse has a quarter
        # of its squared axes as second moments.
        r2 = (yy[j] * dx * dx + xx[j] * dy * dy - 2 * xy[j] * dx * dy) / (4 * det[j])
        out[k] += height[j] * (1 + slope[j] * r2) ** -beta
    return out


# Annulus [pixels] whose median is the light an object stands on.
RING = 7, 11


def _half_ring_offsets(inner, outer):
    """Integer ``(dy, dx)`` offsets for one half of the annulus ``inner <= r <= outer``."""
    h = int(np.ceil(outer))
    dy, dx = np.mgrid[0:h + 1, -h:h + 1]
    r = np.hypot(dy, dx)
    half = (r >= inner) & (r <= outer) & ((dy > 0) | (dx > 0))
    return dy[half].astype(np.int64), dx[half].astype(np.int64)


@njit(cache=True, parallel=True)
def _ring_background_nb(image, noise, rows, cols, dy, dx, quantile):
    """Opposite-pair ring quantile excluding off-image and masked pixels."""
    ny, nx = image.shape
    n_obj = len(rows)
    n_pairs = len(dy)
    out = np.zeros(n_obj, np.float64)
    for k in prange(n_obj):
        y0 = rows[k]
        x0 = cols[k]
        buf = np.empty(n_pairs, np.float64)
        m = 0
        for p in range(n_pairs):
            yp = y0 + dy[p]
            xp = x0 + dx[p]
            ym = y0 - dy[p]
            xm = x0 - dx[p]
            if 0 <= yp < ny and 0 <= xp < nx and 0 <= ym < ny and 0 <= xm < nx:
                np_ = noise[yp, xp]
                nm_ = noise[ym, xm]
                if np_ > 0 and nm_ > 0 and np.isfinite(np_) and np.isfinite(nm_):
                    vp = image[yp, xp]
                    vm = image[ym, xm]
                    if np.isfinite(vp) and np.isfinite(vm):
                        buf[m] = 0.5 * (vp + vm)
                        m += 1
        if m > 0:
            s = np.sort(buf[:m])
            pos = quantile * (m - 1)
            lo = int(np.floor(pos))
            hi = min(lo + 1, m - 1)
            out[k] = s[lo] + (pos - lo) * (s[hi] - s[lo])
    return out


def ring_background(image, noise, rows, cols, inner, outer, quantile=0.5):
    """Surrounding light at ``(rows, cols)`` via opposite-pair ring averages.

    For each offset ``(dy, dx)`` in the half-annulus ``inner <= r <= outer``,
    averages ``image[y + dy, x + dx]`` and ``image[y - dy, x - dx]`` so linear
    halo gradients cancel identically, and takes ``quantile`` across all valid
    pairs. Pairs touching masked pixels (``noise <= 0`` or non-finite) or the
    image boundary are excluded; returns ``0`` where no valid pair exists.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size == 0:
        return np.empty(0, dtype=np.float64)
    dy, dx = _half_ring_offsets(inner, outer)
    if dy.size == 0:
        return np.zeros(rows.size, dtype=np.float64)
    return _ring_background_nb(
        np.ascontiguousarray(image, dtype=np.float64),
        np.ascontiguousarray(noise, dtype=np.float64),
        np.ascontiguousarray(rows),
        np.ascontiguousarray(cols),
        dy,
        dx,
        float(quantile),
    )


def rise(image, noise, rows, cols, inner, outer):
    """How far ``image`` at ``(rows, cols)`` stands above the light around it,
    in units of ``noise`` there.

    The surrounding light is the median of opposite-pair averages in the
    annulus ``inner <= r <= outer`` pixels (:func:`ring_background`). Opposite
    pairs cancel linear halo gradients, the median rejects neighbouring
    sources, and pairs touching masked pixels (``noise <= 0`` or non-finite)
    or the image boundary are excluded.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size == 0:
        return np.empty(0, dtype=np.float64)
    bg = ring_background(image, noise, rows, cols, inner, outer, quantile=0.5)
    val = np.asarray(image, dtype=np.float64)[rows, cols]
    sig = np.asarray(noise, dtype=np.float64)[rows, cols]
    good = np.isfinite(sig) & (sig > 0) & np.isfinite(val)
    out = np.zeros(rows.size, dtype=np.float64)
    out[good] = (val[good] - bg[good]) / sig[good]
    return out


@njit(cache=True)
def _windowed_centres(labels, image, box, ids):
    """Isotropic Gaussian-windowed centroids ``(row, col)`` of footprints ``ids``."""
    n = len(ids)
    cy_out = np.empty(n, np.float64)
    cx_out = np.empty(n, np.float64)
    for idx in range(n):
        lab = ids[idx]
        y0, y1, x0, x1 = box[lab - 1]
        cnt = 0
        for r in range(y0, y1 + 1):
            for c in range(x0, x1 + 1):
                if labels[r, c] == lab:
                    cnt += 1
        if cnt == 0:
            cy_out[idx] = np.nan
            cx_out[idx] = np.nan
            continue
        yy = np.empty(cnt, np.float64)
        xx = np.empty(cnt, np.float64)
        pos = np.empty(cnt, np.float64)
        k = 0
        pos_sum = 0.0
        sy = sx = 0.0
        for r in range(y0, y1 + 1):
            for c in range(x0, x1 + 1):
                if labels[r, c] == lab:
                    yy[k] = float(r)
                    xx[k] = float(c)
                    v = float(image[r, c])
                    if not np.isfinite(v) or v < 0.0:
                        v = 0.0
                    pos[k] = v
                    pos_sum += v
                    sy += r
                    sx += c
                    k += 1
        if pos_sum <= 0.0:
            cy_out[idx] = sy / cnt
            cx_out[idx] = sx / cnt
            continue
        cy = cx = 0.0
        for it in range(4):
            total = wy = wx = 0.0
            if it == 0:
                for i in range(cnt):
                    w = pos[i]
                    total += w
                    wy += w * yy[i]
                    wx += w * xx[i]
            else:
                for i in range(cnt):
                    dy_i = yy[i] - cy
                    dx_i = xx[i] - cx
                    w = pos[i] * np.exp(-0.125 * (dy_i * dy_i + dx_i * dx_i))
                    total += w
                    wy += w * yy[i]
                    wx += w * xx[i]
            if total > 0.0:
                cy = wy / total
                cx = wx / total
        cy_out[idx] = cy
        cx_out[idx] = cx
    return cy_out, cx_out


def footprint_centres(labels, image, ids=None):
    """Gaussian-windowed centroids ``(row, col)`` of footprints ``ids`` (1..n)."""
    n_max = int(labels.max()) if labels.size else 0
    if ids is None:
        ids = np.arange(1, n_max + 1, dtype=np.int64)
    else:
        ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0 or n_max <= 0:
        return np.empty((0, 2), dtype=np.float64)
    box, _ = _boxes(labels, n_max)
    cy, cx = _windowed_centres(labels, np.ascontiguousarray(image, dtype=np.float64), box, ids)
    return np.column_stack([cy, cx])


def _filter_by_rise(labels, under, status, filt, noise, light, rise_nsigma, ring):
    """Drop post-choose detections whose windowed centroid rise falls below ``rise_nsigma``."""
    if rise_nsigma is None or len(under) == 0:
        return labels, under, status
    ny, nx = filt.shape
    cen = footprint_centres(labels, np.maximum(light, 0.0))
    ok = np.isfinite(cen[:, 0]) & np.isfinite(cen[:, 1])
    iy = np.clip(np.rint(np.where(ok, cen[:, 0], 0.0)).astype(np.int64), 0, ny - 1)
    ix = np.clip(np.rint(np.where(ok, cen[:, 1], 0.0)).astype(np.int64), 0, nx - 1)
    keep = ok & (rise(filt, noise, iy, ix, ring[0], ring[1]) >= rise_nsigma)
    if keep.all():
        return labels, under, status
    number = np.full(len(under) + 2, NO_ROW, labels.dtype)
    number[0] = 0
    number[1:-1][keep] = np.arange(1, int(keep.sum()) + 1, dtype=labels.dtype)
    return number[labels], under[keep], (None if status is None else status[keep])


@njit(cache=True)
def _under(filt, noise, labels, peaks, host, dy, dx):
    """Light that each object connected to a brighter one stands on, 0 for the
    others.

    ``most``, for the choice of objects: the median of opposite-pair averages
    in a ring about its peak (excluding masked pixels where ``noise <= 0``),
    or, if larger, the light opposite that brighter one's centre, whose spikes
    and rings are alike on both sides. ``level``, for its footprint and
    photometry: the ring's lower quartile, since a close companion fills part
    of the ring."""
    ny, nx = filt.shape
    n_pairs = len(dy)
    most = np.zeros(len(peaks))
    level = np.zeros(len(peaks))
    pairs = np.empty(max(n_pairs, 1))
    single = np.empty((2 * RING[1] + 1) ** 2)
    for k in range(len(peaks)):
        if host[k] == k or host[k] < 0:
            continue
        y0, x0 = peaks[k]
        m = 0
        for p in range(n_pairs):
            yp = y0 + dy[p]
            xp = x0 + dx[p]
            ym = y0 - dy[p]
            xm = x0 - dx[p]
            if 0 <= yp < ny and 0 <= xp < nx and 0 <= ym < ny and 0 <= xm < nx:
                np_ = noise[yp, xp]
                nm_ = noise[ym, xm]
                if np_ > 0 and nm_ > 0 and np.isfinite(np_) and np.isfinite(nm_):
                    vp = filt[yp, xp]
                    vm = filt[ym, xm]
                    if np.isfinite(vp) and np.isfinite(vm):
                        pairs[m] = 0.5 * (vp + vm)
                        m += 1
        if m > 0:
            most[k] = np.median(pairs[:m])
            level[k] = np.percentile(pairs[:m], 25)
        else:
            # Fallback near a wide mask where no opposite pair is valid on both sides.
            n = 0
            for y in range(max(y0 - RING[1], 0), min(y0 + RING[1] + 1, ny)):
                for x in range(max(x0 - RING[1], 0), min(x0 + RING[1] + 1, nx)):
                    if RING[0] ** 2 <= (y - y0) ** 2 + (x - x0) ** 2 <= RING[1] ** 2:
                        sig = noise[y, x]
                        if sig > 0 and np.isfinite(sig) and np.isfinite(filt[y, x]):
                            single[n] = filt[y, x]
                            n += 1
            if n > 0:
                most[k] = np.median(single[:n])
                level[k] = np.percentile(single[:n], 25)
        y, x = 2 * peaks[host[k]] - peaks[k]
        if (
            0 <= y < ny
            and 0 <= x < nx
            and labels[y, x] > 0
            and noise[y, x] > 0
            and np.isfinite(noise[y, x])
        ):
            most[k] = max(most[k], filt[y, x])
    return most, np.maximum(level, 0)


# Label of light that is no object's own.
NO_ROW = -1


@njit(cache=True)
def _trim(labels, filt, threshold, level):
    """Take the pixels that are below threshold without the light their object
    stands on out of its footprint."""
    for i in range(labels.size):
        k = labels.flat[i] - 1
        if k >= 0 and level[k] > 0 and filt.flat[i] - level[k] <= threshold.flat[i]:
            labels.flat[i] = NO_ROW


def detect(filt, noise, nsigma, *, rise_nsigma=None, rise_ring=RING, **rule):
    """Objects of a filtered image: :func:`segment`, less those whose peak is
    below threshold without the light of brighter objects that they stand on.

    Parameters
    ----------
    filt : numpy.ndarray
        Filtered image, sky subtracted.
    noise : numpy.ndarray
        Its noise at each pixel; 0 or infinite where there are no data.
    nsigma : float
        Threshold, in units of ``noise``.
    rise_nsigma : float, optional
        If set, require every detection's windowed centroid to stand at least
        ``rise_nsigma`` sigma above the mask-aware opposite-pair ring median
        (:func:`rise`).
    rise_ring : tuple of (float, float), optional
        Inner and outer annulus radii [pixels] for :func:`rise` (default ``RING``).

    Returns
    -------
    labels : numpy.ndarray
        1 to n, 0 for sky, :data:`NO_ROW` for the light a footprint would hold
        only thanks to a brighter object.
    peaks : numpy.ndarray
        ``(n, 2)`` pixel ``(row, col)`` of each object's peak.
    level : numpy.ndarray
        Light each object stands on; 0 if no brighter one is connected to it.
    """
    labels, peaks, host = segment(filt, noise, nsigma, **rule)
    at = tuple(peaks.T)
    height, threshold = filt[at].astype(float), nsigma * noise[at].astype(float)
    dy, dx = _half_ring_offsets(RING[0], RING[1])
    most, level = _under(filt, noise, labels, peaks, host, dy, dx)
    light = np.maximum(wings(labels, peaks, height, threshold), most)
    keep = height - light > threshold
    number = np.zeros(len(peaks) + 1, labels.dtype)
    number[1:][keep] = np.arange(1, keep.sum() + 1)
    labels = number[labels]
    peaks = peaks[keep]
    level = level[keep]
    _trim(labels, filt, noise * np.float32(nsigma), level)
    if rise_nsigma is not None and len(peaks) > 0:
        ny, nx = filt.shape
        cen = footprint_centres(labels, filt)
        bad_c = ~np.isfinite(cen[:, 0]) | ~np.isfinite(cen[:, 1])
        if bad_c.any():
            cen[bad_c] = peaks[bad_c]
        iy = np.clip(np.rint(cen[:, 0]).astype(np.int64), 0, ny - 1)
        ix = np.clip(np.rint(cen[:, 1]).astype(np.int64), 0, nx - 1)
        r_sig = rise(filt, noise, iy, ix, rise_ring[0], rise_ring[1])
        keep_r = r_sig >= rise_nsigma
        if not keep_r.all():
            remap = np.zeros(len(peaks) + 2, labels.dtype)
            remap[-1] = NO_ROW
            remap[1:-1][keep_r] = np.arange(1, int(keep_r.sum()) + 1, dtype=labels.dtype)
            labels = remap[labels]
            peaks = peaks[keep_r]
            level = level[keep_r]
    return labels, peaks, level


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #

# SExtractor's apertures, in units of the footprint's elliptical radius: how far
# the Kron radius and the growth curve are measured, and the Kron aperture as a
# multiple of the Kron radius, with its smallest value.
# @sc [decision:detection.photometry_parameters]
REACH = 6.0
# @sc [decision:detection.photometry_parameters]
KRON_FACTOR = 2.5
# @sc [decision:detection.photometry_parameters]
KRON_MIN = 3.5
GROWTH_STEPS, GROWTH_FINE = 64, 5

# SExtractor's FLAGS.
CROWDED, MERGED, SATURATED, TRUNCATED, APERTURE = 1, 2, 4, 8, 16


@njit(cache=True)
def _light(image, level, var, labels, own, y, x, cy, cx):
    """Light above ``level`` and noise variance of a pixel, and whether they are
    its own. A pixel of another object or without data takes those of the pixel opposite
    the centre ``(cy, cx)``, or nothing if that one is no better.

    @sc [decision:detection.blend_photometry_mask_type]
    """
    ny, nx = image.shape
    lab = labels[y, x]
    if (lab == 0 or lab == own) and var[y, x] < np.inf:
        return image[y, x] - level, var[y, x], True
    y, x = int(np.floor(2 * cy - y + 0.5)), int(np.floor(2 * cx - x + 0.5))
    if 0 <= y < ny and 0 <= x < nx:
        lab = labels[y, x]
        if (lab == 0 or lab == own) and var[y, x] < np.inf:
            return image[y, x] - level, var[y, x], False
    return 0.0, 0.0, False


@njit(cache=True)
def _box(cy, cx, ry, rx, shape):
    """Rows and columns within ``(ry, rx)`` of a centre, and whether the
    image's edge cuts them."""
    y0, y1 = int(np.floor(cy - ry + 0.5)), int(np.floor(cy + ry + 0.5)) + 1
    x0, x1 = int(np.floor(cx - rx + 0.5)), int(np.floor(cx + rx + 0.5)) + 1
    cut = y0 < 0 or x0 < 0 or y1 > shape[0] or x1 > shape[1]
    return max(y0, 0), min(y1, shape[0]), max(x0, 0), min(x1, shape[1]), cut


@njit(cache=True)
def _kron(image, level, var, labels, own, cy, cx, cyy, cxx, cxy, gain):
    """Kron flux, its variance, and the ``FLAGS`` it raises."""
    # Half-sizes of the ellipse of unit radius.
    ry = 1 / np.sqrt(cyy - cxy * cxy / (4 * cxx))
    rx = 1 / np.sqrt(cxx - cxy * cxy / (4 * cyy))
    flags = 0
    y0, y1, x0, x1, cut = _box(cy, cx, REACH * ry, REACH * rx, image.shape)
    if cut:
        flags |= APERTURE
    first = total = 0.0
    lost = area = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            dy, dx = y - cy, x - cx
            r2 = cyy * dy * dy + cxx * dx * dx + cxy * dx * dy
            if r2 > REACH ** 2:
                continue
            area += 1
            lab = labels[y, x]
            if (lab == 0 or lab == own) and var[y, x] < np.inf:
                first += np.sqrt(r2) * (image[y, x] - level)
                total += image[y, x] - level
            else:
                lost += 1
    if 10 * lost > area:
        flags |= CROWDED
    radius = KRON_MIN
    if first > 0 and total > 0:
        radius = max(KRON_FACTOR * first / total, KRON_MIN)
    y0, y1, x0, x1, cut = _box(cy, cx, radius * ry, radius * rx, image.shape)
    if cut:
        flags |= APERTURE
    flux = noise = 0.0
    lost = area = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            dy, dx = y - cy, x - cx
            if cyy * dy * dy + cxx * dx * dx + cxy * dx * dy > radius ** 2:
                continue
            value, v, good = _light(image, level, var, labels, own, y, x, cy, cx)
            area += 1
            lost += not good
            flux += value
            noise += v
            if gain > 0 and value > 0:
                noise += value / gain
    if 10 * lost > area:
        flags |= CROWDED
    return flux, noise, flags


@njit(cache=True)
def _half_light(image, level, var, labels, own, cy, cx, flux, limit):
    """Radius of the circle that holds half of ``flux``, out to ``limit``."""
    step = limit / GROWTH_STEPS
    growth = np.zeros(GROWTH_STEPS)
    y0, y1, x0, x1, _ = _box(cy, cx, limit + 1, limit + 1, image.shape)
    for y in range(y0, y1):
        for x in range(x0, x1):
            dy, dx = y - cy, x - cx
            if np.hypot(dy, dx) > limit + 0.75:
                continue
            value, _, _ = _light(image, level, var, labels, own, y, x, cy, cx)
            value /= GROWTH_FINE ** 2
            for i in range(GROWTH_FINE):
                fy = dy + (i + 0.5) / GROWTH_FINE - 0.5
                for j in range(GROWTH_FINE):
                    fx = dx + (j + 0.5) / GROWTH_FINE - 0.5
                    ring = int(np.sqrt(fy * fy + fx * fx) / step)
                    if ring < GROWTH_STEPS:
                        growth[ring] += value
    if flux <= 0:
        return 0.0
    inside = 0.0
    for i in range(GROWTH_STEPS):
        if inside + growth[i] >= 0.5 * flux:
            part = (0.5 * flux - inside) / growth[i] if growth[i] != 0 else 0.0
            return step * (i + part)
        inside += growth[i]
    return limit


@njit(cache=True)
def _windowed(image, level, var, labels, own, cy, cx, sigma, gain):
    """Centre, second moments, flux and its error under a Gaussian window of
    width ``sigma`` that is moved to the light's centre."""
    reach = 4 * sigma
    y, x = cy, cx
    cut = False
    for _ in range(16):
        y0, y1, x0, x1, off = _box(y, x, reach, reach, image.shape)
        cut |= off
        flux = noise = sy = sx = yy = xx = xy = 0.0
        for i in range(y0, y1):
            for j in range(x0, x1):
                dy, dx = i - y, j - x
                r2 = dy * dy + dx * dx
                if r2 > reach * reach:
                    continue
                w = np.exp(-0.5 * r2 / sigma ** 2)
                value, v, _ = _light(image, level, var, labels, own, i, j, y, x)
                if gain > 0 and value > 0:
                    v += value / gain
                noise += w * w * v
                value *= w
                flux += value
                sy += value * dy
                sx += value * dx
                yy += value * dy * dy
                xx += value * dx * dx
                xy += value * dx * dy
        if flux <= 0:
            break
        sy, sx = sy / flux, sx / flux
        # Twice the offset: the window pulls a Gaussian of its size half back.
        y, x = y + 2 * sy, x + 2 * sx
        if sy * sy + sx * sx < 1e-8:
            break
    if flux > 0:
        yy, xx, xy = yy / flux - sy * sy, xx / flux - sx * sx, xy / flux - sx * sy
    return y, x, yy, xx, xy, flux, np.sqrt(noise), cut


@njit(cache=True)
def _fwhm(image, level, var, labels, own, box, cy, cx, bottom, top, widest):
    """FWHM of the Gaussian fitted to the footprint's pixels between two levels."""
    s = sx = sxx = sy = sxy = 0.0
    for y in range(box[0], box[1] + 1):
        for x in range(box[2], box[3] + 1):
            value = image[y, x] - level
            if labels[y, x] != own or not bottom < value < top or var[y, x] == np.inf:
                continue
            w, r2, log = value * value, (y - cy) ** 2 + (x - cx) ** 2, np.log(value)
            s += w
            sx += w * r2
            sxx += w * r2 * r2
            sy += w * log
            sxy += w * r2 * log
    det = s * sxx - sx * sx
    if det <= 0:
        return 0.0
    slope = max(-(s * sxy - sx * sy) / det, 1 / (13 * widest))
    fwhm = 2 * np.sqrt(np.log(2) / slope)
    return fwhm - 1 / (4 * fwhm)


@njit(cache=True)
def _boxes(labels, n):
    """First and last row and column of each footprint, and whether it
    touches another's."""
    ny, nx = labels.shape
    box = np.empty((n, 4), np.int64)
    box[:, 0], box[:, 1], box[:, 2], box[:, 3] = ny, -1, nx, -1
    touches = np.zeros(n, np.bool_)
    for y in range(ny):
        for x in range(nx):
            k = labels[y, x] - 1
            if k < 0:
                continue
            b = box[k]
            b[0], b[1] = min(b[0], y), max(b[1], y)
            b[2], b[3] = min(b[2], x), max(b[3], x)
            for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
                yy, xx = y + dy, x + dx
                if yy < ny and 0 <= xx < nx:
                    other = labels[yy, xx] - 1
                    if other >= 0 and other != k:
                        touches[k] = touches[other] = True
    return box, touches


@njit(cache=True, parallel=True)
def _measure(image, var, labels, levels, moments, box, touches, gain, saturation):
    n = len(moments)
    out = np.zeros((n, 11))
    flags = np.zeros((n, 2), np.int32)
    ny, nx = image.shape
    for k in prange(n):
        own = k + 1
        _, cy, cx, yy, xx, xy = moments[k]
        det = yy * xx - xy * xy
        cyy, cxx, cxy = xx / det, yy / det, -2 * xy / det
        half = np.sqrt(0.25 * (xx - yy) ** 2 + xy * xy)
        a2, b2 = 0.5 * (xx + yy) + half, 0.5 * (xx + yy) - half
        b, level = box[k], levels[k]
        peak = -np.inf
        for y in range(b[0], b[1] + 1):
            for x in range(b[2], b[3] + 1):
                if labels[y, x] == own and var[y, x] < np.inf:
                    peak = max(peak, image[y, x])
        flag = MERGED if touches[k] else 0
        if peak >= saturation:
            flag |= SATURATED
        if b[0] == 0 or b[2] == 0 or b[1] == ny - 1 or b[3] == nx - 1:
            flag |= TRUNCATED
        flux, noise, more = _kron(
            image, level, var, labels, own, cy, cx, cyy, cxx, cxy, gain
        )
        flag |= more
        radius = _half_light(
            image, level, var, labels, own, cy, cx, flux, REACH * np.sqrt(a2)
        )
        w = _windowed(
            image, level, var, labels, own, cy, cx, max(radius, 0.5) * 2 / 2.35, gain
        )
        if w[7]:
            flag |= APERTURE
        # Unusable windowed values: the footprint's stand in for them.
        dy, dx = w[0] - cy, w[1] - cx
        bad = 0
        if dy * dy + dx * dx > 1 and (
            cyy * dy * dy + cxx * dx * dx + cxy * dx * dy > 1
        ):
            bad |= 8
        if w[5] <= 0:
            bad |= 4
        if w[2] < 0 or w[3] < 0:
            bad |= 2
        if w[2] * w[3] < w[4] ** 2:
            bad |= 1
        out[k, :5] = (cy, cx, yy, xx, xy) if bad else w[:5]
        out[k, 5] = w[5]
        out[k, 6] = w[6]
        out[k, 7] = flux
        out[k, 8] = np.sqrt(noise)
        out[k, 9] = radius
        out[k, 10] = _fwhm(
            image, level, var, labels, own, b, cy, cx, max(peak - level, 0) / 5,
            saturation - level, np.sqrt(a2 * b2),
        )
        flags[k] = flag, bad
    return out, flags


def measure(image, var, labels, level, filt, *, gain=0.0, saturation=np.inf):
    """Positions, fluxes and sizes of the objects of a segmented image.

    Light under another object's footprint, or where there are no data, is
    taken to be that opposite the object's centre.

    Parameters
    ----------
    image : numpy.ndarray
        The image, sky subtracted.
    var : numpy.ndarray
        Its noise variance; infinite where there are no data.
    labels : numpy.ndarray
        Footprints, 1 to n, from :func:`detect`.
    level : numpy.ndarray
        Light each object stands on, from :func:`detect`; it is subtracted.
    filt : numpy.ndarray
        The filtered image, whose light in the footprint gives the first
        centre and the apertures' ellipse.
    gain : float
        Electrons per unit of ``image``; 0 leaves out the objects' own noise.
    saturation : float
        Level at which a pixel is saturated, above the sky.

    Returns
    -------
    dict
        SExtractor's columns, positions counted from 1.
    """
    n = len(level)
    moments = _moments(labels, filt, n)
    box, touches = _boxes(labels, n)
    out, flags = _measure(
        image, var, labels, level, moments, box, touches, float(gain),
        float(saturation),
    )
    y, x, yy, xx, xy, win, win_err, auto, auto_err, radius, fwhm = out.T
    return {
        "NUMBER": np.arange(1, n + 1, dtype=np.int32),
        "X_IMAGE": moments[:, 2] + 1,
        "Y_IMAGE": moments[:, 1] + 1,
        "XWIN_IMAGE": x + 1,
        "YWIN_IMAGE": y + 1,
        "X2WIN_IMAGE": xx,
        "Y2WIN_IMAGE": yy,
        "XYWIN_IMAGE": xy,
        "FLUX_WIN": win,
        "FLUXERR_WIN": win_err,
        "SNR_WIN": win / np.where(win_err > 0, win_err, np.inf),
        "FLUX_AUTO": auto,
        "FLUXERR_AUTO": auto_err,
        "FLUX_RADIUS": radius,
        "FWHM_IMAGE": fwhm,
        "FLAGS": flags[:, 0],
        "FLAGS_WIN": flags[:, 1],
    }
