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
from numba import get_num_threads, prange
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import oaconvolve
from scipy.spatial import cKDTree

from ._runtime import njit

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
    if n == 0:
        return np.nan, np.nan
    if n == 1:
        return float(v[0]), 0.0
    # Compute mean and std directly over v[lo:hi] for numerical stability with outliers.
    s = 0.0
    for i in range(n):
        s += v[i]
    mean = s / n
    s2 = 0.0
    for i in range(n):
        d = v[i] - mean
        s2 += d * d
    sigma = np.sqrt(s2 / n)
    med = mean
    cut = 2.0
    for _ in range(100):
        lo = np.searchsorted(v, med - cut * sigma)
        hi = np.searchsorted(v, med + cut * sigma, side="right")
        m = hi - lo
        if m < 2:
            break
        s = 0.0
        for i in range(lo, hi):
            s += v[i]
        mean = s / m
        s2 = 0.0
        for i in range(lo, hi):
            d = v[i] - mean
            s2 += d * d
        last = sigma
        sigma = np.sqrt(s2 / m)
        med = 0.5 * (v[lo + (m - 1) // 2] + v[lo + m // 2])
        if cut == 3.0 and abs(sigma - last) <= 1e-4 * last:
            break
        cut = 3.0
    if sigma > 0 and abs(mean - med) < 0.3 * sigma:
        return 2.5 * med - 1.5 * mean, sigma
    return med, sigma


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
                if w[r, c] > 0 and np.isfinite(w[r, c]) and np.isfinite(a[r, c]):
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


def _eval_smooth_mesh(mesh, size, shape, *, positive=False):
    """Evaluate a prepared mesh (or None) on ``shape`` with natural cubic splines.

    When ``positive=True`` (for noise maps), interpolates in log space if all
    mesh values are positive (guaranteeing strictly positive output without
    negative overshoot at sharp noise steps), falling back to edge-clamped
    ``PchipInterpolator`` if any mesh is zero.
    """
    if mesh is None:
        return np.zeros(shape, np.float32)
    use_log = positive and bool(np.all(mesh > 0))
    out = np.log(mesh.astype(np.float64)) if use_log else mesh
    for axis, n in enumerate(shape):
        nodes = (np.arange(mesh.shape[axis]) + 0.5) * size - 0.5
        if len(nodes) > 1:
            if positive and not use_log:
                x = np.clip(np.arange(n, dtype=float), nodes[0], nodes[-1])
                out = PchipInterpolator(nodes, out, axis=axis)(x)
            else:
                out = CubicSpline(nodes, out, axis=axis, bc_type="natural")(np.arange(n))
        else:
            out = np.repeat(out, n, axis=axis)
    if use_log:
        out = np.exp(out)
    return out.astype(np.float32)


def _smooth_map(mesh, size, shape, width, *, positive=False):
    """A mesh's map: empty meshes take the mean of the nearest filled ones, a median filter of
    ``width`` meshes, natural cubic splines between the meshes' centres."""
    return _eval_smooth_mesh(
        _prepare_mesh(mesh, width), size, shape, positive=positive
    )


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
    if np.isnan(noise).all():
        good = (weight > 0) & np.isfinite(weight) & np.isfinite(image)
        vals = image[good]
        if vals.size > 1:
            lvl, sig = _mode(vals.astype(np.float64))
            level[:] = lvl
            noise[:] = sig
            typical[:] = float(np.median(weight[good]))
    ratio = noise ** 2 * typical
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return (
        _smooth_map(level, size, image.shape, width),
        _smooth_map(noise, size, image.shape, width, positive=True),
        float(np.median(ratio)) if ratio.size else 1.0,
    )


# --------------------------------------------------------------------------- #
# Filter
# --------------------------------------------------------------------------- #

# Rows filtered at a time.
STRIP = 512


def smooth(image, var, kernel):
    """Filter an image for detection.

    A pixel without data takes no part; the filter's weight goes to the
    others. So a footprint runs over the bad pixels at its edge or inside it,
    and a bad column does not split it. Where more than half of the filter's
    weight is on pixels without data, a bad pixel is as significant as the
    light around it but fainter, so no peak lies inside a masked area.

    @sc [decision:detection.zero_weight_interpolation]

    Parameters
    ----------
    image : numpy.ndarray
        The image, sky subtracted.
    var : numpy.ndarray
        Its noise variance; infinite where there are no data.
    kernel : numpy.ndarray
        The filter, of odd sides.

    Returns
    -------
    filt, noise : numpy.ndarray
        Filtered image and its noise, float32; both 0 where the filter finds
        no data.
    """
    kernel = np.asarray(kernel, np.float32)
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError(f"kernel must be 2D with odd sides, got shape {kernel.shape}")
    total = float(np.sum(kernel, dtype=np.float64))
    if not np.isfinite(kernel).all() or not np.isfinite(total) or total <= 0.0:
        raise ValueError("kernel must be finite with positive sum")
    kernel = kernel / np.float32(total)
    if image.size == 0:
        return np.zeros(image.shape, np.float32), np.zeros(image.shape, np.float32)
    half = kernel.shape[0] // 2
    filt = np.empty(image.shape, np.float32)
    noise = np.empty(image.shape, np.float32)

    def fill(top):
        """Rows ``top`` to ``top + STRIP``."""
        low = max(top - half, 0)
        rows, own = slice(low, top + STRIP + half), slice(top - low, top - low + STRIP)
        good = np.isfinite(var[rows]) & (var[rows] >= 0) & np.isfinite(image[rows])

        def blur(values, weights):
            values = np.where(good, values, 0).astype(np.float32)
            return oaconvolve(values, weights, "same")[own]

        # The filter's weight on pixels with data: 1 but near those without
        # and at the image's edge.
        share = blur(1, kernel)
        some = share > 1e-3
        share = np.maximum(share, np.where(good[own], 1e-3, 0.5))
        light = blur(image[rows], kernel) / share
        sigma = np.sqrt(np.maximum(blur(var[rows], kernel ** 2), 0)) / share
        filt[top:top + STRIP] = np.where(some, light, 0)
        noise[top:top + STRIP] = np.where(some, sigma, 0)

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
def _flood(filt, noise, order, depth, minarea):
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
    n_ord = len(order)
    idx_pos = 0
    while idx_pos < n_ord:
        p0 = order[idx_pos]
        value = filt.flat[p0]
        end = idx_pos + 1
        while end < n_ord and filt.flat[order[end]] == value:
            end += 1

        if end - idx_pos == 1:
            p = p0
            y, x = p // nx, p % nx
            best = -1
            brightest = -np.inf
            best_peak = -np.inf
            m = 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy, xx = y + dy, x + dx
                    if (dy == 0 and dx == 0) or yy < 0 or xx < 0 or yy >= ny or xx >= nx:
                        continue
                    lab = labels[yy, xx]
                    if lab == 0:
                        continue
                    o = _find(obj, lab - 1)
                    lv = filt[yy, xx]
                    near[m], light[m] = o, lv
                    m += 1
                    op = filt.flat[peak[o]]
                    if lv > brightest or (lv == brightest and op > best_peak):
                        brightest, best_peak, best = lv, op, o
            if m == 0:
                if n == cap:
                    cap *= 2
                    peak = np.append(peak, np.empty(cap // 2, np.int64))
                    obj = np.append(obj, np.empty(cap // 2, np.int32))
                    group = np.append(group, np.empty(cap // 2, np.int32))
                peak[n], obj[n], group[n] = p, n, n
                n += 1
                labels[y, x] = n
                idx_pos = end
                continue
            # Of the groups that meet here the one with the highest peak, and its
            # brightest pixel's object.
            top = _find(group, near[0])
            top_peak = filt.flat[peak[top]]
            j = 0
            j_peak = filt.flat[peak[near[0]]]
            for k in range(1, m):
                g = _find(group, near[k])
                gp = filt.flat[peak[g]]
                op = filt.flat[peak[near[k]]]
                if gp > top_peak or (gp == top_peak and g < top):
                    top, top_peak, j, j_peak = g, gp, k, op
                elif g == top and (
                    light[k] > light[j] or (light[k] == light[j] and op > j_peak)
                ):
                    j, j_peak = k, op
            host = near[j]
            for k in range(m):
                g = _find(group, near[k])
                if g == top:
                    continue
                high = filt.flat[peak[g]]
                if high - value < depth * noise.flat[peak[g]]:
                    obj[g] = _find(obj, host)
                group[g] = top
            labels[y, x] = _find(obj, best) + 1
            idx_pos = end
            continue

        # Tied level set: expand symmetrically by geodesic BFS waves from higher
        # terrain, assign flat local maxima to their centroid-closest pixel, then
        # merge groups across each connected component of reached plateau pixels.
        m_lvl = end - idx_pos
        for idx in range(idx_pos, end):
            labels.flat[order[idx]] = -1

        wave = np.empty(m_lvl, np.int64)
        next_wave = np.empty(m_lvl, np.int64)
        wave_lbl = np.empty(m_lvl, np.int32)
        reached = np.empty(m_lvl, np.int64)
        n_wave = 0
        n_reached = 0

        for idx in range(idx_pos, end):
            p = order[idx]
            y, x = p // nx, p % nx
            has_nbr = False
            for dy in range(-1, 2):
                yy = y + dy
                if yy < 0 or yy >= ny:
                    continue
                for dx in range(-1, 2):
                    xx = x + dx
                    if (dy == 0 and dx == 0) or xx < 0 or xx >= nx:
                        continue
                    if labels[yy, xx] > 0:
                        has_nbr = True
                        break
                if has_nbr:
                    break
            if has_nbr:
                labels[y, x] = -2
                wave[n_wave] = p
                n_wave += 1

        while n_wave > 0:
            for wi in range(n_wave):
                p = wave[wi]
                y, x = p // nx, p % nx
                best = -1
                brightest = -np.inf
                best_peak = -np.inf
                for dy in range(-1, 2):
                    yy = y + dy
                    if yy < 0 or yy >= ny:
                        continue
                    for dx in range(-1, 2):
                        xx = x + dx
                        if (dy == 0 and dx == 0) or xx < 0 or xx >= nx:
                            continue
                        lab = labels[yy, xx]
                        if lab <= 0:
                            continue
                        o = _find(obj, lab - 1)
                        lv = filt[yy, xx]
                        op = filt.flat[peak[o]]
                        if lv > brightest or (lv == brightest and op > best_peak):
                            brightest, best_peak, best = lv, op, o
                wave_lbl[wi] = best + 1
            for wi in range(n_wave):
                p = wave[wi]
                labels.flat[p] = wave_lbl[wi]
                reached[n_reached] = p
                n_reached += 1
            n_next = 0
            for wi in range(n_wave):
                p = wave[wi]
                y, x = p // nx, p % nx
                for dy in range(-1, 2):
                    yy = y + dy
                    if yy < 0 or yy >= ny:
                        continue
                    for dx in range(-1, 2):
                        xx = x + dx
                        if (dy == 0 and dx == 0) or xx < 0 or xx >= nx:
                            continue
                        if labels[yy, xx] == -1:
                            labels[yy, xx] = -2
                            next_wave[n_next] = yy * nx + xx
                            n_next += 1
            tmp = wave
            wave = next_wave
            next_wave = tmp
            n_wave = n_next

        # Unreached pixels at this level are flat local maxima (e.g. saturated cores).
        if n_reached < m_lvl:
            comp_q = np.empty(m_lvl - n_reached, np.int64)
            for idx in range(idx_pos, end):
                p_start = order[idx]
                if labels.flat[p_start] != -1:
                    continue
                if n == cap:
                    cap *= 2
                    peak = np.append(peak, np.empty(cap // 2, np.int64))
                    obj = np.append(obj, np.empty(cap // 2, np.int32))
                    group = np.append(group, np.empty(cap // 2, np.int32))
                new_lab = n + 1
                labels.flat[p_start] = new_lab
                comp_q[0] = p_start
                head = 0
                tail = 1
                sy = 0.0
                sx = 0.0
                while head < tail:
                    cp = comp_q[head]
                    head += 1
                    cy_i, cx_i = cp // nx, cp % nx
                    sy += cy_i
                    sx += cx_i
                    for dy in range(-1, 2):
                        yy = cy_i + dy
                        if yy < 0 or yy >= ny:
                            continue
                        for dx in range(-1, 2):
                            xx = cx_i + dx
                            if (dy == 0 and dx == 0) or xx < 0 or xx >= nx:
                                continue
                            if labels[yy, xx] == -1:
                                labels[yy, xx] = new_lab
                                comp_q[tail] = yy * nx + xx
                                tail += 1
                cy_c = sy / tail
                cx_c = sx / tail
                best_p = comp_q[0]
                best_d2 = np.inf
                for ci in range(tail):
                    cp = comp_q[ci]
                    dy_c = (cp // nx) - cy_c
                    dx_c = (cp % nx) - cx_c
                    d2 = dy_c * dy_c + dx_c * dx_c
                    if d2 < best_d2:
                        best_d2 = d2
                        best_p = cp
                peak[n], obj[n], group[n] = best_p, n, n
                n += 1

        # Merge groups meeting across each connected component of reached pixels.
        if n_reached > 0:
            for ri in range(n_reached):
                p = reached[ri]
                labels.flat[p] = -labels.flat[p]
            comp_q = np.empty(n_reached, np.int64)
            seen_g = np.empty(16, np.int32)
            for ri in range(n_reached):
                p_start = reached[ri]
                if labels.flat[p_start] >= 0:
                    continue
                labels.flat[p_start] = -labels.flat[p_start]
                comp_q[0] = p_start
                head = 0
                tail = 1
                n_seen = 0
                top = -1
                top_peak = -np.inf
                host_obj = -1
                host_val = -np.inf
                host_peak = -np.inf
                while head < tail:
                    cp = comp_q[head]
                    head += 1
                    cy_i, cx_i = cp // nx, cp % nx
                    for dy in range(-1, 2):
                        yy = cy_i + dy
                        if yy < 0 or yy >= ny:
                            continue
                        for dx in range(-1, 2):
                            xx = cx_i + dx
                            if xx < 0 or xx >= nx:
                                continue
                            raw = labels[yy, xx]
                            if raw == 0:
                                continue
                            if raw < 0:
                                labels[yy, xx] = -raw
                                comp_q[tail] = yy * nx + xx
                                tail += 1
                                lab = -raw
                            else:
                                lab = raw
                            o = _find(obj, lab - 1)
                            g = _find(group, o)
                            gp = filt.flat[peak[g]]
                            found_g = False
                            for si in range(n_seen):
                                if seen_g[si] == g:
                                    found_g = True
                                    break
                            if not found_g:
                                if n_seen == len(seen_g):
                                    seen_g = np.append(
                                        seen_g, np.empty(len(seen_g), np.int32)
                                    )
                                seen_g[n_seen] = g
                                n_seen += 1
                            lv = filt[yy, xx]
                            op = filt.flat[peak[o]]
                            if top < 0 or gp > top_peak or (gp == top_peak and g < top):
                                top = g
                                top_peak = gp
                                host_obj = o
                                host_val = lv
                                host_peak = op
                            elif g == top and (
                                lv > host_val or (lv == host_val and op > host_peak)
                            ):
                                host_obj = o
                                host_val = lv
                                host_peak = op
                if n_seen > 1:
                    host_root = _find(obj, host_obj)
                    for si in range(n_seen):
                        g = _find(group, seen_g[si])
                        if g == top:
                            continue
                        high = filt.flat[peak[g]]
                        if high - value < depth * noise.flat[peak[g]]:
                            obj[g] = host_root
                        group[g] = top

        idx_pos = end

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
    # The brightest kept object of the connected group each belongs to, itself if so.
    grp_best_val = np.full(n, -np.inf)
    grp_best_id = np.full(n, n, np.int32)
    grp_host = np.full(n, -1, np.int64)
    for new, k in enumerate(rank):
        i = keep[k]
        g = _find(group, i)
        val = filt.flat[peak[i]]
        if val > grp_best_val[g] or (val == grp_best_val[g] and i < grp_best_id[g]):
            grp_best_val[g] = val
            grp_best_id[g] = i
            grp_host[g] = new
    host = np.empty(len(keep), np.int64)
    for new, k in enumerate(rank):
        host[new] = grp_host[_find(group, keep[k])]
    for p in order:
        labels.flat[p] = number[labels.flat[p]]
    return labels, peaks[rank], host


def segment(filt, noise, nsigma, depth=DEPTH, minarea=MIN_AREA):
    """Footprints of the objects of a filtered image.

    Parameters
    ----------
    filt : numpy.ndarray
        Filtered image, sky subtracted.
    noise : numpy.ndarray
        Its noise at each pixel; 0 or infinite where there are no data.
    nsigma : float
        Threshold, in units of ``noise``.

    Returns
    -------
    labels : numpy.ndarray
        1 to n, 0 for sky.
    peaks : numpy.ndarray
        ``(n, 2)`` pixel ``(row, col)`` of each object's peak.
    host : numpy.ndarray
        Index of the brightest object connected to each, its own if that is it.
    """
    filt = np.ascontiguousarray(filt)
    if filt.dtype.kind != "f":
        filt = filt.astype(np.float64)
    noise = np.where(np.isfinite(noise) & (noise > 0), noise, 0).astype(np.float32)
    above = np.flatnonzero((filt > nsigma * noise) & (noise > 0))
    if above.size == 0:
        return (
            np.zeros(filt.shape, np.int32),
            np.empty((0, 2), np.int64),
            np.empty(0, np.int64),
        )
    order = above[np.argsort(-filt.ravel()[above], kind="stable")]
    labels, peaks, host = _flood(filt, noise, order, depth, minarea)
    if peaks.size == 0:
        return labels, np.empty((0, 2), np.int64), host
    return labels, np.column_stack(np.divmod(peaks, filt.shape[1])), host


# --------------------------------------------------------------------------- #
# Noise lifted by the wings of bright objects
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _moments(labels, weight, n):
    """Of each footprint: the sum of ``weight``, and the centre ``(row, col)``
    and second moments ``(yy, xx, xy)`` it gives.

    Falls back to unweighted footprint moments when ``weight`` sums to zero or
    gives degenerate second moments; empty labels return zero weight and unit
    pixel variance ``1/12``.
    """
    out = np.zeros((n, 6))
    first = np.full((n, 2), -1.0)
    cnt = np.zeros(n, np.int64)
    ny, nx = labels.shape
    for y in range(ny):
        for x in range(nx):
            k = labels[y, x] - 1
            if k < 0 or k >= n:
                continue
            cnt[k] += 1
            if first[k, 0] < 0:
                first[k, 0], first[k, 1] = y, x
            w = weight[y, x]
            if not np.isfinite(w):
                continue
            m = out[k]
            dy, dx = y - first[k, 0], x - first[k, 1]
            m[0] += w
            m[1] += w * dy
            m[2] += w * dx
            m[3] += w * dy * dy
            m[4] += w * dx * dx
            m[5] += w * dx * dy
    need_unweighted = np.zeros(n, np.bool_)
    any_unweighted = False
    for k in range(n):
        m = out[k]
        if cnt[k] == 0:
            m[0] = 0.0
            m[1] = 0.0
            m[2] = 0.0
            m[3] = 1.0 / 12.0
            m[4] = 1.0 / 12.0
            m[5] = 0.0
            continue
        if m[0] > 0.0 and np.isfinite(m[0]):
            my = m[1] / m[0]
            mx = m[2] / m[0]
            yy = m[3] / m[0] + 1.0 / 12.0 - my * my
            xx = m[4] / m[0] + 1.0 / 12.0 - mx * mx
            xy = m[5] / m[0] - my * mx
            if yy > 0.0 and xx > 0.0 and yy * xx - xy * xy > 0.0:
                m[1] = my + first[k, 0]
                m[2] = mx + first[k, 1]
                m[3] = yy
                m[4] = xx
                m[5] = xy
                continue
        need_unweighted[k] = True
        any_unweighted = True
        for j in range(6):
            m[j] = 0.0
    if any_unweighted:
        for y in range(ny):
            for x in range(nx):
                k = labels[y, x] - 1
                if k < 0 or k >= n or not need_unweighted[k]:
                    continue
                m = out[k]
                dy, dx = y - first[k, 0], x - first[k, 1]
                m[0] += 1.0
                m[1] += dy
                m[2] += dx
                m[3] += dy * dy
                m[4] += dx * dx
                m[5] += dx * dy
        for k in range(n):
            if not need_unweighted[k]:
                continue
            m = out[k]
            m[1:] /= m[0]
            m[3] += 1.0 / 12.0 - m[1] ** 2
            m[4] += 1.0 / 12.0 - m[2] ** 2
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
    ratio = np.where(threshold > 0, height / np.where(threshold > 0, threshold, 1.0), 1.0)
    slope = np.maximum(ratio, 1.0) ** (1 / beta) - 1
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
# @sc [decision:detection.spurious_detection_cleaning]
RING = 7, 11


@njit(cache=True)
def _under(filt, labels, peaks, host, noise=None):
    """Light that each object connected to a brighter one stands on, 0 for the
    others.

    ``most``, for the choice of objects: the median of the filtered image in a
    ring about its peak, or, if larger, the light opposite that brighter one's
    centre, whose spikes and rings are alike on both sides. ``level``, for its
    footprint and photometry: the ring's lower quartile, since a close
    companion fills part of the ring."""
    ny, nx = filt.shape
    most = np.zeros(len(peaks))
    level = np.zeros(len(peaks))
    ring = np.empty((2 * RING[1] + 1) ** 2)
    for k in range(len(peaks)):
        if host[k] == k or host[k] < 0:
            continue
        y0, x0 = peaks[k]
        n = 0
        for y in range(max(y0 - RING[1], 0), min(y0 + RING[1] + 1, ny)):
            for x in range(max(x0 - RING[1], 0), min(x0 + RING[1] + 1, nx)):
                if RING[0] ** 2 <= (y - y0) ** 2 + (x - x0) ** 2 <= RING[1] ** 2:
                    if not np.isfinite(filt[y, x]):
                        continue
                    if noise is not None and not (0.0 < noise[y, x] < np.inf):
                        continue
                    ring[n] = filt[y, x]
                    n += 1
        if n > 0:
            most[k] = np.median(ring[:n])
            level[k] = np.percentile(ring[:n], 25)
        y, x = 2 * peaks[host[k]] - peaks[k]
        if (
            0 <= y < ny
            and 0 <= x < nx
            and labels[y, x] > 0
            and np.isfinite(filt[y, x])
            and (noise is None or 0.0 < noise[y, x] < np.inf)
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


def detect(filt, noise, nsigma, **rule):
    """Objects of a filtered image: :func:`segment`, less those whose peak is
    below threshold without the light of brighter objects that they stand on.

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
    noise_clean = np.where(np.isfinite(noise) & (noise > 0), noise, 0).astype(
        np.float32
    )
    labels, peaks, host = segment(filt, noise_clean, nsigma, **rule)
    at = tuple(peaks.T)
    height = filt[at].astype(float)
    threshold = nsigma * noise_clean[at].astype(float)
    most, level = _under(filt, labels, peaks, host, noise_clean)
    light = np.maximum(wings(labels, peaks, height, threshold), most)
    keep = height - light > threshold
    number = np.zeros(len(peaks) + 1, labels.dtype)
    number[1:][keep] = np.arange(1, keep.sum() + 1)
    labels = number[labels]
    _trim(labels, filt, noise_clean * np.float32(nsigma), level[keep])
    return labels, peaks[keep], level[keep]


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
    if (lab == 0 or lab == own) and var[y, x] < np.inf and np.isfinite(image[y, x]):
        return image[y, x] - level, var[y, x], True
    y, x = int(np.floor(2 * cy - y + 0.5)), int(np.floor(2 * cx - x + 0.5))
    if 0 <= y < ny and 0 <= x < nx:
        lab = labels[y, x]
        if (lab == 0 or lab == own) and var[y, x] < np.inf and np.isfinite(image[y, x]):
            return image[y, x] - level, var[y, x], False
    return 0.0, 0.0, False


@njit(cache=True)
def _box(cy, cx, ry, rx, shape):
    """Rows and columns within ``(ry, rx)`` of a centre, and whether the
    image's edge cuts them."""
    ny, nx = shape
    if not (
        np.isfinite(cy) and np.isfinite(cx) and np.isfinite(ry) and np.isfinite(rx)
    ):
        return 0, 0, 0, 0, True
    fy0, fy1 = np.floor(cy - ry + 0.5), np.floor(cy + ry + 0.5) + 1.0
    fx0, fx1 = np.floor(cx - rx + 0.5), np.floor(cx + rx + 0.5) + 1.0
    cut = fy0 < 0.0 or fx0 < 0.0 or fy1 > ny or fx1 > nx
    if fy1 <= 0.0 or fy0 >= ny or fx1 <= 0.0 or fx0 >= nx:
        return 0, 0, 0, 0, True
    return (
        int(max(fy0, 0.0)),
        int(min(fy1, float(ny))),
        int(max(fx0, 0.0)),
        int(min(fx1, float(nx))),
        cut,
    )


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
    if flux <= 0 or limit <= 0:
        return 0.0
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
    return y, x, yy, xx, xy, flux, np.sqrt(max(noise, 0.0)), cut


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
    min_slope = 1.0 / (13.0 * widest) if widest > 0.0 else 0.0
    slope = max(-(s * sxy - sx * sy) / det, min_slope)
    if slope <= 0.0:
        return 0.0
    fwhm = 2.0 * np.sqrt(np.log(2.0) / slope)
    return max(fwhm - 1.0 / (4.0 * fwhm), 0.0)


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
        b = box[k]
        if b[1] < b[0]:
            continue
        own = k + 1
        _, cy, cx, yy, xx, xy = moments[k]
        det = yy * xx - xy * xy
        cyy, cxx, cxy = xx / det, yy / det, -2 * xy / det
        half = np.sqrt(0.25 * (xx - yy) ** 2 + xy * xy)
        a2, b2 = 0.5 * (xx + yy) + half, 0.5 * (xx + yy) - half
        level = levels[k]
        peak = -np.inf
        for y in range(b[0], b[1] + 1):
            for x in range(b[2], b[3] + 1):
                if labels[y, x] == own and var[y, x] < np.inf and np.isfinite(image[y, x]):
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
        out[k, 8] = np.sqrt(max(noise, 0.0))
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
