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
def _radix_sort_f32_inplace(vals, keys, tmp, c0, c1, c2, n):
    """In-place ascending LSD radix sort (11/11/10-bit) for finite float32."""
    c0[:] = 0
    c1[:] = 0
    c2[:] = 0
    uview = vals.view(np.uint32)
    mask11 = np.uint32(0x7FF)
    sign_bit = np.uint32(0x80000000)
    all_ones = np.uint32(0xFFFFFFFF)
    for i in range(n):
        u = uview[i]
        k = (u ^ sign_bit) if (u < sign_bit) else (u ^ all_ones)
        keys[i] = k
        c0[k & mask11] += 1
        c1[(k >> np.uint32(11)) & mask11] += 1
        c2[k >> np.uint32(22)] += 1

    do0 = True
    s = np.int32(0)
    for b in range(2048):
        cnt = c0[b]
        if cnt == n:
            do0 = False
        c0[b] = s
        s += cnt

    do1 = True
    s = np.int32(0)
    for b in range(2048):
        cnt = c1[b]
        if cnt == n:
            do1 = False
        c1[b] = s
        s += cnt

    do2 = True
    s = np.int32(0)
    for b in range(1024):
        cnt = c2[b]
        if cnt == n:
            do2 = False
        c2[b] = s
        s += cnt

    src_is_keys = True
    if do0:
        for i in range(n):
            k = keys[i]
            b = k & mask11
            pos = c0[b]
            tmp[pos] = k
            c0[b] = pos + 1
        src_is_keys = False
    if do1:
        if src_is_keys:
            for i in range(n):
                k = keys[i]
                b = (k >> np.uint32(11)) & mask11
                pos = c1[b]
                tmp[pos] = k
                c1[b] = pos + 1
            src_is_keys = False
        else:
            for i in range(n):
                k = tmp[i]
                b = (k >> np.uint32(11)) & mask11
                pos = c1[b]
                keys[pos] = k
                c1[b] = pos + 1
            src_is_keys = True
    if do2:
        if src_is_keys:
            for i in range(n):
                k = keys[i]
                b = k >> np.uint32(22)
                pos = c2[b]
                tmp[pos] = k
                c2[b] = pos + 1
            src_is_keys = False
        else:
            for i in range(n):
                k = tmp[i]
                b = k >> np.uint32(22)
                pos = c2[b]
                keys[pos] = k
                c2[b] = pos + 1
            src_is_keys = True

    if src_is_keys:
        for i in range(n):
            k = keys[i]
            uview[i] = (k ^ sign_bit) if (k >= sign_bit) else (k ^ all_ones)
    else:
        for i in range(n):
            k = tmp[i]
            uview[i] = (k ^ sign_bit) if (k >= sign_bit) else (k ^ all_ones)


@njit(cache=True)
def _median_3way(a, n):
    """Exact median of ``a[:n]`` in-place via 3-way quickselect."""
    if n == 0:
        return np.nan
    if n == 1:
        return float(a[0])
    target = n // 2
    lo = 0
    hi = n - 1
    lt = 0
    while lo < hi:
        mid = (lo + hi) >> 1
        x0, x1, x2 = a[lo], a[mid], a[hi]
        if x0 > x1:
            x0, x1 = x1, x0
        if x1 > x2:
            x1, x2 = x2, x1
        if x0 > x1:
            x0, x1 = x1, x0
        pivot = x1
        lt = lo
        gt = hi
        i = lo
        while i <= gt:
            v = a[i]
            if v < pivot:
                a[i], a[lt] = a[lt], v
                lt += 1
                i += 1
            elif v > pivot:
                a[i], a[gt] = a[gt], v
                gt -= 1
            else:
                i += 1
        if target < lt:
            hi = lt - 1
        elif target > gt:
            lo = gt + 1
        else:
            break
    hi_med = float(a[target])
    if (n & 1) == 1:
        return hi_med
    if lo < hi and lt < target:
        return hi_med
    lo_med = a[0]
    for i in range(1, target):
        if a[i] > lo_med:
            lo_med = a[i]
    return 0.5 * (float(lo_med) + hi_med)


@njit(cache=True)
def _mode_sorted(v, n):
    """Sky level and noise from a sorted 1D array ``v[:n]``."""
    zero = float(v[n // 2])
    sum1 = 0.0
    sum2 = 0.0
    for i in range(n):
        d = float(v[i]) - zero
        sum1 += d
        sum2 += d * d
    mean = sum1 / n
    sigma = np.sqrt(max(sum2 / n - mean * mean, 0.0))
    med = mean
    cut = 2.0
    prev_lo = 0
    prev_hi = n
    fresh_clipped = True
    for _ in range(100):
        lo = np.searchsorted(v[:n], zero + med - cut * sigma)
        hi = np.searchsorted(v[:n], zero + med + cut * sigma, side="right")
        m = hi - lo
        if m < 2:
            break
        # Recompute fresh on the first clip (removes bright outliers cleanly)
        # or if the delta is larger than the remaining interval; otherwise
        # incrementally update sum1/sum2 on the moved boundaries only.
        delta = abs(lo - prev_lo) + abs(hi - prev_hi)
        if fresh_clipped or lo >= prev_hi or hi <= prev_lo or delta >= m:
            sum1 = 0.0
            sum2 = 0.0
            for i in range(lo, hi):
                d = float(v[i]) - zero
                sum1 += d
                sum2 += d * d
            fresh_clipped = False
        else:
            if lo > prev_lo:
                for i in range(prev_lo, lo):
                    d = float(v[i]) - zero
                    sum1 -= d
                    sum2 -= d * d
            elif lo < prev_lo:
                for i in range(lo, prev_lo):
                    d = float(v[i]) - zero
                    sum1 += d
                    sum2 += d * d
            if hi < prev_hi:
                for i in range(hi, prev_hi):
                    d = float(v[i]) - zero
                    sum1 -= d
                    sum2 -= d * d
            elif hi > prev_hi:
                for i in range(prev_hi, hi):
                    d = float(v[i]) - zero
                    sum1 += d
                    sum2 += d * d
        prev_lo, prev_hi = lo, hi
        mean = sum1 / m
        last = sigma
        sigma = np.sqrt(max(sum2 / m - mean * mean, 0.0))
        med = 0.5 * (float(v[lo + (m - 1) // 2]) + float(v[lo + m // 2])) - zero
        if cut == 3.0 and abs(sigma - last) <= 1e-4 * last:
            break
        cut = 3.0
    if sigma > 0 and abs(mean - med) < 0.3 * sigma:
        return zero + 2.5 * med - 1.5 * mean, sigma
    return zero + med, sigma


@njit(cache=True)
def _mode(values):
    """Sky level and noise of a mesh: ``2.5 median - 1.5 mean`` after clipping
    at 3 sigma about the median until sigma settles; the median if the
    clipped distribution is still skewed."""
    v = np.sort(values)
    return _mode_sorted(v, v.size)


@njit(cache=True, parallel=True)
def _meshes_f32(image, weight, size, need_scale, n_threads):
    """Fast float32 mesh statistics using per-thread buffers, radix sort, and
    3-way quickselect for median weight."""
    ny, nx = image.shape
    my, mx = (ny - 1) // size + 1, (nx - 1) // size + 1
    total = my * mx
    level = np.full((my, mx), np.nan)
    noise = np.full((my, mx), np.nan)
    typical = np.full((my, mx), np.nan)
    n_workers = min(n_threads, max(total, 1))
    cap = size * size
    for tid in prange(n_workers):
        good = np.empty(cap, np.float32)
        keys = np.empty(cap, np.uint32)
        tmp = np.empty(cap, np.uint32)
        c0 = np.empty(2048, np.int32)
        c1 = np.empty(2048, np.int32)
        c2 = np.empty(1024, np.int32)
        weights = np.empty(cap if need_scale else 1, np.float32)
        for k in range(tid, total, n_workers):
            j, i = k // mx, k % mx
            y0 = j * size
            y1 = min(y0 + size, ny)
            x0 = i * size
            x1 = min(x0 + size, nx)
            cell_size = (y1 - y0) * (x1 - x0)
            n = 0
            if need_scale:
                w_min = np.float32(np.inf)
                w_max = np.float32(-np.inf)
                for r in range(y0, y1):
                    for c in range(x0, x1):
                        wv = weight[r, c]
                        av = image[r, c]
                        if wv > 0.0 and np.isfinite(av):
                            good[n] = av
                            weights[n] = wv
                            if wv < w_min:
                                w_min = wv
                            if wv > w_max:
                                w_max = wv
                            n += 1
            else:
                for r in range(y0, y1):
                    for c in range(x0, x1):
                        av = image[r, c]
                        if weight[r, c] > 0.0 and np.isfinite(av):
                            good[n] = av
                            n += 1
            if 2 * n >= cell_size and n > 1:
                if n >= 512:
                    _radix_sort_f32_inplace(good, keys, tmp, c0, c1, c2, n)
                else:
                    good[:n].sort()
                level[j, i], noise[j, i] = _mode_sorted(good, n)
                if need_scale:
                    if w_min == w_max:
                        typical[j, i] = float(w_min)
                    else:
                        typical[j, i] = _median_3way(weights, n)
    return level, noise, typical


@njit(cache=True, parallel=True)
def _meshes_generic(image, weight, size, need_scale, n_threads):
    """Fallback mesh statistics for non-float32 arrays."""
    ny, nx = image.shape
    my, mx = (ny - 1) // size + 1, (nx - 1) // size + 1
    total = my * mx
    level = np.full((my, mx), np.nan)
    noise = np.full((my, mx), np.nan)
    typical = np.full((my, mx), np.nan)
    n_workers = min(n_threads, max(total, 1))
    cap = size * size
    for tid in prange(n_workers):
        good = np.empty(cap, np.float64)
        weights = np.empty(cap if need_scale else 1, np.float64)
        for k in range(tid, total, n_workers):
            j, i = k // mx, k % mx
            y0 = j * size
            y1 = min(y0 + size, ny)
            x0 = i * size
            x1 = min(x0 + size, nx)
            cell_size = (y1 - y0) * (x1 - x0)
            n = 0
            if need_scale:
                w_min = np.inf
                w_max = -np.inf
                for r in range(y0, y1):
                    for c in range(x0, x1):
                        wv = weight[r, c]
                        av = image[r, c]
                        if wv > 0.0 and np.isfinite(av):
                            good[n] = av
                            weights[n] = wv
                            if wv < w_min:
                                w_min = wv
                            if wv > w_max:
                                w_max = wv
                            n += 1
            else:
                for r in range(y0, y1):
                    for c in range(x0, x1):
                        av = image[r, c]
                        if weight[r, c] > 0.0 and np.isfinite(av):
                            good[n] = av
                            n += 1
            if 2 * n >= cell_size and n > 1:
                good[:n].sort()
                level[j, i], noise[j, i] = _mode_sorted(good, n)
                if need_scale:
                    if w_min == w_max:
                        typical[j, i] = w_min
                    else:
                        typical[j, i] = _median_3way(weights, n)
    return level, noise, typical


def _meshes(image, weight, size, need_scale=True):
    """Level, noise and median weight of each mesh; NaN where fewer than half
    the pixels have weight."""
    n_threads = max(int(get_num_threads()), 1)
    if image.dtype == np.float32 and weight.dtype == np.float32:
        return _meshes_f32(image, weight, size, need_scale, n_threads)
    return _meshes_generic(image, weight, size, need_scale, n_threads)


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


@njit(cache=True, parallel=True)
def _eval_spline_x_f32(coeffs, x_starts, x_stops, dx, out):
    """Evaluate 1D cubic spline along axis 1 directly into float32 ``out``."""
    ny = out.shape[0]
    nseg = len(x_starts)
    for y in prange(ny):
        for s in range(nseg):
            c0 = coeffs[y, s, 0]
            c1 = coeffs[y, s, 1]
            c2 = coeffs[y, s, 2]
            c3 = coeffs[y, s, 3]
            xs = x_starts[s]
            xe = x_stops[s]
            for x in range(xs, xe):
                d = dx[x]
                out[y, x] = np.float32(((c0 * d + c1) * d + c2) * d + c3)


@njit(cache=True, parallel=True)
def _eval_sub_spline_x_f32(src, coeffs, x_starts, x_stops, dx, out):
    """Compute ``out = src - spline`` directly in float32 without a level buffer."""
    ny = out.shape[0]
    nseg = len(x_starts)
    for y in prange(ny):
        for s in range(nseg):
            c0 = coeffs[y, s, 0]
            c1 = coeffs[y, s, 1]
            c2 = coeffs[y, s, 2]
            c3 = coeffs[y, s, 3]
            xs = x_starts[s]
            xe = x_stops[s]
            for x in range(xs, xe):
                d = dx[x]
                out[y, x] = src[y, x] - np.float32(((c0 * d + c1) * d + c2) * d + c3)


@njit(cache=True, parallel=True)
def _eval_noise_f_spline_f32(
    coeffs_f, coeffs_0, x_starts, x_stops, dx, image_in, weight_in, scale_f32, out
):
    """Compute ``(spline_f / spline_0) * sqrt(scale / weight)`` in one pass."""
    ny = out.shape[0]
    nseg = len(x_starts)
    f0 = np.float32(0.0)
    f_inf = np.float32(np.inf)
    f_nan = np.float32(np.nan)
    for y in prange(ny):
        for s in range(nseg):
            f_c0 = coeffs_f[y, s, 0]
            f_c1 = coeffs_f[y, s, 1]
            f_c2 = coeffs_f[y, s, 2]
            f_c3 = coeffs_f[y, s, 3]
            n_c0 = coeffs_0[y, s, 0]
            n_c1 = coeffs_0[y, s, 1]
            n_c2 = coeffs_0[y, s, 2]
            n_c3 = coeffs_0[y, s, 3]
            xs = x_starts[s]
            xe = x_stops[s]
            for x in range(xs, xe):
                w = weight_in[y, x]
                if w > f0 and np.isfinite(image_in[y, x]):
                    d = dx[x]
                    nf = np.float32(((f_c0 * d + f_c1) * d + f_c2) * d + f_c3)
                    n0 = np.float32(((n_c0 * d + n_c1) * d + n_c2) * d + n_c3)
                    if n0 != f0:
                        out[y, x] = (nf / n0) * np.sqrt(scale_f32 / w)
                    else:
                        out[y, x] = f_nan if nf == f0 else f_inf
                else:
                    out[y, x] = f_inf


@njit(cache=True, parallel=True)
def _repeat_col_f32(col, out):
    ny, nx = out.shape
    for y in prange(ny):
        v = np.float32(col[y])
        for x in range(nx):
            out[y, x] = v


def _spline_x_parts(mesh, size, shape):
    """Build per-row 1D cubic spline coefficients along axis 1 for ``mesh``."""
    ny, nx = shape
    my, mx = mesh.shape
    nodes_y = (np.arange(my) + 0.5) * size - 0.5
    if my > 1:
        col_eval = CubicSpline(nodes_y, mesh, axis=0, bc_type="natural")(np.arange(ny))
    else:
        col_eval = np.repeat(mesh, ny, axis=0)
    if mx == 1:
        return None, np.ascontiguousarray(col_eval[:, 0], np.float64), None, None, None
    nodes_x = (np.arange(mx) + 0.5) * size - 0.5
    cs = CubicSpline(nodes_x, col_eval.T, axis=0, bc_type="natural")
    # cs.c has shape (4, mx - 1, ny); reorder to (ny, mx - 1, 4) for cache locality.
    coeffs = np.ascontiguousarray(np.transpose(cs.c, (2, 1, 0)))
    xs = np.arange(nx, dtype=np.float64)
    nseg = mx - 1
    seg = np.clip(np.searchsorted(nodes_x, xs, side="right") - 1, 0, nseg - 1)
    dx = xs - nodes_x[seg]
    x_starts = np.searchsorted(seg, np.arange(nseg), side="left").astype(np.int64)
    x_stops = np.searchsorted(seg, np.arange(nseg), side="right").astype(np.int64)
    return coeffs, None, x_starts, x_stops, dx


def _eval_smooth_mesh(mesh, size, shape):
    """Evaluate a prepared mesh (or None) on ``shape`` with natural cubic splines."""
    if mesh is None:
        return np.zeros(shape, np.float32)
    coeffs, col, x_starts, x_stops, dx = _spline_x_parts(mesh, size, shape)
    out = np.empty(shape, np.float32)
    if coeffs is None:
        _repeat_col_f32(col, out)
    else:
        _eval_spline_x_f32(coeffs, x_starts, x_stops, dx, out)
    return out


def _eval_sub_smooth_mesh(src, mesh, size):
    """Evaluate ``src - _eval_smooth_mesh(mesh, size, src.shape)`` in one pass."""
    if mesh is None:
        return np.array(src, dtype=np.float32, copy=True)
    coeffs, col, x_starts, x_stops, dx = _spline_x_parts(mesh, size, src.shape)
    if coeffs is None:
        return (src - col[:, None].astype(np.float32)).astype(np.float32, copy=False)
    out = np.empty(src.shape, np.float32)
    _eval_sub_spline_x_f32(src, coeffs, x_starts, x_stops, dx, out)
    return out


def _eval_noise_f_from_meshes(noi_f_mesh, noi_mesh, size, image_in, weight_in, scale):
    """Compute filtered noise map directly from prepared noise meshes."""
    shape = image_in.shape
    if noi_f_mesh is None or noi_mesh is None:
        return np.zeros(shape, np.float32)
    coeffs_f, col_f, x_starts, x_stops, dx = _spline_x_parts(noi_f_mesh, size, shape)
    coeffs_0, col_0, _, _, _ = _spline_x_parts(noi_mesh, size, shape)
    if coeffs_f is None or coeffs_0 is None:
        nf = _eval_smooth_mesh(noi_f_mesh, size, shape)
        n0 = _eval_smooth_mesh(noi_mesh, size, shape)
        good = (weight_in > 0) & np.isfinite(image_in)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.where(good, np.float32(scale) / np.where(good, weight_in, 1), np.inf)
            return (nf / n0 * np.sqrt(var)).astype(np.float32, copy=False)
    out = np.empty(shape, np.float32)
    _eval_noise_f_spline_f32(
        coeffs_f, coeffs_0, x_starts, x_stops, dx,
        image_in, weight_in, np.float32(scale), out,
    )
    return out


@njit(cache=True, parallel=True)
def _exact_median_f32_par(flat, n_threads):
    """Exact median of a large 1D float32 array via 2-pass 16-bit histogram
    without copying the full array."""
    n = len(flat)
    P = min(n_threads, max(n // 65536, 1))
    uview = flat.view(np.uint32)
    starts = np.empty(P + 1, np.int64)
    for t in range(P):
        starts[t] = (n * t) // P
    starts[P] = n

    sign_bit = np.uint32(0x80000000)
    all_ones = np.uint32(0xFFFFFFFF)
    abs_mask = np.uint32(0x7FFFFFFF)
    exp_inf = np.uint32(0x7F800000)
    hist = np.zeros((P, 65536), np.int64)
    has_nan = np.zeros(P, np.bool_)
    for t in prange(P):
        s, e = starts[t], starts[t + 1]
        for i in range(s, e):
            u = uview[i]
            if (u & abs_mask) > exp_inf:
                has_nan[t] = True
                break
            if u == sign_bit:
                u = np.uint32(0)
            k = (u ^ sign_bit) if (u < sign_bit) else (u ^ all_ones)
            hist[t, k >> np.uint32(16)] += 1

    for t in range(P):
        if has_nan[t]:
            return np.nan

    target_hi = n // 2
    target_lo = (n - 1) // 2
    cum = np.int64(0)
    b_lo = -1
    b_hi = -1
    cum_before_hi = np.int64(0)
    for b in range(65536):
        c = np.int64(0)
        for t in range(P):
            c += hist[t, b]
        if c == 0:
            continue
        if b_lo < 0 and cum + c > target_lo:
            b_lo = b
        if b_hi < 0 and cum + c > target_hi:
            b_hi = b
            cum_before_hi = cum
            break
        cum += c

    mask16 = np.uint32(0xFFFF)
    if b_lo == b_hi:
        b_u = np.uint32(b_hi)
        lo_hist = np.zeros((P, 65536), np.int64)
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            for i in range(s, e):
                u = uview[i]
                if u == sign_bit:
                    u = np.uint32(0)
                k = (u ^ sign_bit) if (u < sign_bit) else (u ^ all_ones)
                if (k >> np.uint32(16)) == b_u:
                    lo_hist[t, k & mask16] += 1
        r_lo = target_lo - cum_before_hi
        r_hi = target_hi - cum_before_hi
        acc = np.int64(0)
        l_lo = -1
        l_hi = -1
        for lb in range(65536):
            c = np.int64(0)
            for t in range(P):
                c += lo_hist[t, lb]
            if c == 0:
                continue
            if l_lo < 0 and acc + c > r_lo:
                l_lo = lb
            if l_hi < 0 and acc + c > r_hi:
                l_hi = lb
                break
            acc += c
        k_lo = (np.uint32(b_lo) << np.uint32(16)) | np.uint32(l_lo)
        k_hi = (np.uint32(b_hi) << np.uint32(16)) | np.uint32(l_hi)
    else:
        blo_u = np.uint32(b_lo)
        bhi_u = np.uint32(b_hi)
        max_lo = np.zeros(P, np.uint32)
        min_hi = np.full(P, np.uint32(0xFFFF), np.uint32)
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            ml = np.uint32(0)
            mh = np.uint32(0xFFFF)
            for i in range(s, e):
                u = uview[i]
                if u == sign_bit:
                    u = np.uint32(0)
                k = (u ^ sign_bit) if (u < sign_bit) else (u ^ all_ones)
                hi_part = k >> np.uint32(16)
                if hi_part == blo_u:
                    lp = k & mask16
                    if lp > ml:
                        ml = lp
                elif hi_part == bhi_u:
                    lp = k & mask16
                    if lp < mh:
                        mh = lp
            max_lo[t] = ml
            min_hi[t] = mh
        l_lo_u = np.uint32(0)
        l_hi_u = np.uint32(0xFFFF)
        for t in range(P):
            if max_lo[t] > l_lo_u:
                l_lo_u = max_lo[t]
            if min_hi[t] < l_hi_u:
                l_hi_u = min_hi[t]
        k_lo = (blo_u << np.uint32(16)) | l_lo_u
        k_hi = (bhi_u << np.uint32(16)) | l_hi_u

    u_pair = np.empty(2, np.uint32)
    u_pair[0] = (k_lo ^ sign_bit) if (k_lo >= sign_bit) else (k_lo ^ all_ones)
    u_pair[1] = (k_hi ^ sign_bit) if (k_hi >= sign_bit) else (k_hi ^ all_ones)
    f_pair = u_pair.view(np.float32)
    return 0.5 * (float(f_pair[0]) + float(f_pair[1]))


def _exact_median_f32(arr):
    """Exact float32 median with O(1) extra memory for large arrays."""
    flat = np.ascontiguousarray(arr, np.float32).ravel()
    if flat.size <= 1_000_000:
        return float(np.median(flat))
    return float(_exact_median_f32_par(flat, max(int(get_num_threads()), 1)))


def _smooth_map(mesh, size, shape, width):
    """A mesh's map: empty meshes take the mean of the nearest filled ones, a median filter of
    ``width`` meshes, natural cubic splines between the meshes' centres."""
    return _eval_smooth_mesh(_prepare_mesh(mesh, width), size, shape)


def _sky(image, weight, size, width=3, need_scale=True):
    level, noise, typical = _meshes(image, weight, size, need_scale=need_scale)
    if need_scale:
        ratio = noise ** 2 * typical
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        scale = float(np.median(ratio)) if ratio.size else 1.0
    else:
        scale = 1.0
    return (
        _smooth_map(level, size, image.shape, width),
        _smooth_map(noise, size, image.shape, width),
        scale,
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
    return _sky(image, weight, size, width, need_scale=True)


# --------------------------------------------------------------------------- #
# Filter
# --------------------------------------------------------------------------- #

# Rows filtered at a time in the fallback convolution path.
STRIP = 512


@njit(cache=True, parallel=True)
def _smooth_1x1(image, var, filt, noise):
    """Fast path for a normalized 1x1 detection kernel."""
    ny, nx = image.shape
    for y in prange(ny):
        for x in range(nx):
            v = var[y, x]
            if np.isfinite(v):
                filt[y, x] = np.float32(image[y, x])
                noise[y, x] = np.sqrt(np.float32(v)) if v > 0.0 else np.float32(0.0)
            else:
                filt[y, x] = np.float32(0.0)
                noise[y, x] = np.float32(0.0)


@njit(cache=True, parallel=True)
def _smooth_sep(image, var, ky, kx, ky2, kx2, filt, noise, n_threads):
    """Tiled separable masked convolution of ``image`` and ``var``."""
    ny, nx = image.shape
    kh = len(ky)
    kw = len(kx)
    hy = kh // 2
    hx = kw // 2
    BY = 64
    BX = 512
    nty = (ny + BY - 1) // BY
    ntx = (nx + BX - 1) // BX
    n_tiles = nty * ntx
    n_workers = min(n_threads, max(n_tiles, 1))
    buf_h = BY + 2 * hy
    row_pad = BX + 2 * hx
    f0 = np.float32(0.0)
    f_min = np.float32(1e-3)
    f_half = np.float32(0.5)

    for tid in prange(n_workers):
        h_img = np.empty((buf_h, BX), np.float32)
        h_var = np.empty((buf_h, BX), np.float32)
        h_msk = np.empty((buf_h, BX), np.float32)
        row_i = np.empty(row_pad, np.float32)
        row_v = np.empty(row_pad, np.float32)
        row_g = np.empty(row_pad, np.float32)
        out_f = np.empty(BX, np.float32)
        out_v = np.empty(BX, np.float32)
        out_s = np.empty(BX, np.float32)

        for tile in range(tid, n_tiles, n_workers):
            ty = tile // ntx
            tx = tile % ntx
            y0 = ty * BY
            y1 = min(y0 + BY, ny)
            x0 = tx * BX
            x1 = min(x0 + BX, nx)
            th = y1 - y0
            tw = x1 - x0
            h_rows = th + 2 * hy

            interior = (y0 >= hy) and (y1 + hy <= ny) and (x0 >= hx) and (x1 + hx <= nx)
            all_good = interior
            if all_good:
                for r in range(y0 - hy, y1 + hy):
                    for c in range(x0 - hx, x1 + hx):
                        if not np.isfinite(var[r, c]):
                            all_good = False
                            break
                    if not all_good:
                        break

            if all_good:
                # Fast path: every pixel in the halo is valid so share == 1.
                for r_loc in range(h_rows):
                    r = y0 - hy + r_loc
                    k0 = kx[0]
                    k02 = kx2[0]
                    base = x0 - hx
                    for c in range(tw):
                        col = base + c
                        h_img[r_loc, c] = np.float32(image[r, col]) * k0
                        h_var[r_loc, c] = np.float32(var[r, col]) * k02
                    for tap in range(1, kw):
                        kt = kx[tap]
                        kt2 = kx2[tap]
                        off = base + tap
                        for c in range(tw):
                            col = off + c
                            h_img[r_loc, c] += np.float32(image[r, col]) * kt
                            h_var[r_loc, c] += np.float32(var[r, col]) * kt2
                for y_loc in range(th):
                    k0 = ky[0]
                    k02 = ky2[0]
                    for c in range(tw):
                        out_f[c] = h_img[y_loc, c] * k0
                        out_v[c] = h_var[y_loc, c] * k02
                    for tap in range(1, kh):
                        kt = ky[tap]
                        kt2 = ky2[tap]
                        src_r = y_loc + tap
                        for c in range(tw):
                            out_f[c] += h_img[src_r, c] * kt
                            out_v[c] += h_var[src_r, c] * kt2
                    ry = y0 + y_loc
                    for c in range(tw):
                        filt[ry, x0 + c] = out_f[c]
                        vv = out_v[c]
                        noise[ry, x0 + c] = np.sqrt(vv) if vv > f0 else f0
            else:
                # General path: handles masked pixels and image boundaries.
                rw = tw + 2 * hx
                for r_loc in range(h_rows):
                    r = y0 - hy + r_loc
                    if r < 0 or r >= ny:
                        for c in range(tw):
                            h_img[r_loc, c] = f0
                            h_var[r_loc, c] = f0
                            h_msk[r_loc, c] = f0
                        continue
                    base = x0 - hx
                    for c in range(rw):
                        col = base + c
                        if 0 <= col < nx:
                            vv = var[r, col]
                            if np.isfinite(vv):
                                row_i[c] = np.float32(image[r, col])
                                row_v[c] = np.float32(vv)
                                row_g[c] = np.float32(1.0)
                            else:
                                row_i[c] = f0
                                row_v[c] = f0
                                row_g[c] = f0
                        else:
                            row_i[c] = f0
                            row_v[c] = f0
                            row_g[c] = f0
                    k0 = kx[0]
                    k02 = kx2[0]
                    for c in range(tw):
                        h_img[r_loc, c] = row_i[c] * k0
                        h_var[r_loc, c] = row_v[c] * k02
                        h_msk[r_loc, c] = row_g[c] * k0
                    for tap in range(1, kw):
                        kt = kx[tap]
                        kt2 = kx2[tap]
                        for c in range(tw):
                            sc = c + tap
                            h_img[r_loc, c] += row_i[sc] * kt
                            h_var[r_loc, c] += row_v[sc] * kt2
                            h_msk[r_loc, c] += row_g[sc] * kt

                for y_loc in range(th):
                    k0 = ky[0]
                    k02 = ky2[0]
                    for c in range(tw):
                        out_f[c] = h_img[y_loc, c] * k0
                        out_v[c] = h_var[y_loc, c] * k02
                        out_s[c] = h_msk[y_loc, c] * k0
                    for tap in range(1, kh):
                        kt = ky[tap]
                        kt2 = ky2[tap]
                        src_r = y_loc + tap
                        for c in range(tw):
                            out_f[c] += h_img[src_r, c] * kt
                            out_v[c] += h_var[src_r, c] * kt2
                            out_s[c] += h_msk[src_r, c] * kt
                    ry = y0 + y_loc
                    for c in range(tw):
                        share = out_s[c]
                        if share > f_min:
                            if not np.isfinite(var[ry, x0 + c]):
                                if share < f_half:
                                    share = f_half
                            inv_s = np.float32(1.0) / share
                            filt[ry, x0 + c] = out_f[c] * inv_s
                            vv = out_v[c]
                            noise[ry, x0 + c] = (
                                np.sqrt(vv) * inv_s if vv > f0 else f0
                            )
                        else:
                            filt[ry, x0 + c] = f0
                            noise[ry, x0 + c] = f0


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
    kernel = np.asarray(kernel, np.float32) / np.sum(kernel, dtype=np.float32)
    kh, kw = kernel.shape
    filt = np.empty(image.shape, np.float32)
    noise = np.empty(image.shape, np.float32)

    if kh == 1 and kw == 1:
        _smooth_1x1(image, var, filt, noise)
        return filt, noise

    if (kh & 1) == 1 and (kw & 1) == 1 and kh <= 31 and kw <= 31:
        kf = np.ascontiguousarray(kernel[::-1, ::-1], np.float64)
        u, s, vt = np.linalg.svd(kf, full_matrices=False)
        if s[0] > 0.0:
            ky = u[:, 0] * np.sqrt(s[0])
            kx = vt[0, :] * np.sqrt(s[0])
            if ky.sum() < 0.0:
                ky = -ky
                kx = -kx
            ky_f = np.ascontiguousarray(ky, np.float32)
            kx_f = np.ascontiguousarray(kx, np.float32)
            kmax = float(np.max(np.abs(kf)))
            if kmax > 0.0 and float(np.max(np.abs(kf - np.outer(ky_f, kx_f)))) <= 1e-6 * kmax:
                n_threads = max(int(get_num_threads()), 1)
                _smooth_sep(
                    image, var, ky_f, kx_f, ky_f * ky_f, kx_f * kx_f,
                    filt, noise, n_threads,
                )
                return filt, noise

    half = kh // 2

    def fill(top):
        """Rows ``top`` to ``top + STRIP``."""
        low = max(top - half, 0)
        rows, own = slice(low, top + STRIP + half), slice(top - low, top - low + STRIP)
        good = np.isfinite(var[rows])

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

@njit(cache=True, parallel=True)
def _extract_above_f32(filt, noise, nsigma):
    """Extract flat indices and values of pixels with ``noise > 0`` and
    ``filt > float32(nsigma) * float32(noise)`` in ascending flat order."""
    ny, nx = filt.shape
    ns = np.float32(nsigma)
    counts = np.empty(ny, np.int64)
    for y in prange(ny):
        cnt = np.int64(0)
        for x in range(nx):
            nv = noise[y, x]
            if np.isfinite(nv) and nv > 0.0:
                nf = np.float32(nv)
                if filt[y, x] > ns * nf:
                    cnt += 1
        counts[y] = cnt
    offsets = np.empty(ny + 1, np.int64)
    total = np.int64(0)
    for y in range(ny):
        offsets[y] = total
        total += counts[y]
    offsets[ny] = total
    above_idx = np.empty(total, np.int64)
    above_val = np.empty(total, np.float32)
    nx_i = np.int64(nx)
    for y in prange(ny):
        pos = offsets[y]
        if pos == offsets[y + 1]:
            continue
        row_base = np.int64(y) * nx_i
        for x in range(nx):
            nv = noise[y, x]
            if np.isfinite(nv) and nv > 0.0:
                nf = np.float32(nv)
                fv = filt[y, x]
                if fv > ns * nf:
                    above_idx[pos] = row_base + x
                    above_val[pos] = fv
                    pos += 1
    return above_idx, above_val


@njit(cache=True, parallel=True)
def _extract_above_generic(filt, noise, nsigma):
    """Generic extractor for non-float32 filtered arrays."""
    ny, nx = filt.shape
    counts = np.empty(ny, np.int64)
    for y in prange(ny):
        cnt = np.int64(0)
        for x in range(nx):
            nv = noise[y, x]
            if np.isfinite(nv) and nv > 0.0:
                nf = float(np.float32(nv))
                if filt[y, x] > nsigma * nf:
                    cnt += 1
        counts[y] = cnt
    offsets = np.empty(ny + 1, np.int64)
    total = np.int64(0)
    for y in range(ny):
        offsets[y] = total
        total += counts[y]
    offsets[ny] = total
    above_idx = np.empty(total, np.int64)
    above_val = np.empty(total, np.float64)
    nx_i = np.int64(nx)
    for y in prange(ny):
        pos = offsets[y]
        if pos == offsets[y + 1]:
            continue
        row_base = np.int64(y) * nx_i
        for x in range(nx):
            nv = noise[y, x]
            if np.isfinite(nv) and nv > 0.0:
                nf = float(np.float32(nv))
                fv = filt[y, x]
                if fv > nsigma * nf:
                    above_idx[pos] = row_base + x
                    above_val[pos] = fv
                    pos += 1
    return above_idx, above_val


@njit(cache=True, parallel=True)
def _radix_sort_desc_f32_idx(vals, idx, n_threads):
    """Stable parallel 3-pass LSD radix sort returning ``idx`` ordered by
    descending finite float32 ``vals``."""
    n = len(vals)
    P = min(n_threads, max(n // 4096, 1))
    uview = vals.view(np.uint32)
    keys0 = np.empty(n, np.uint32)
    keys1 = np.empty(n, np.uint32)
    idx1 = np.empty(n, np.int64)
    idx0 = idx

    starts = np.empty(P + 1, np.int64)
    for t in range(P):
        starts[t] = (n * t) // P
    starts[P] = n

    mask11 = np.uint32(0x7FF)
    sign_bit = np.uint32(0x80000000)
    flip_pos = np.uint32(0x7FFFFFFF)
    h0 = np.zeros((P, 2048), np.int64)

    # Pass 0: build descending uint32 keys and per-thread histograms for bits 0..10.
    for t in prange(P):
        s, e = starts[t], starts[t + 1]
        for i in range(s, e):
            u = uview[i]
            if u == sign_bit:
                u = np.uint32(0)
            k = (u ^ flip_pos) if (u < sign_bit) else u
            keys0[i] = k
            h0[t, k & mask11] += 1

    do0 = True
    tot = np.int64(0)
    for b in range(2048):
        bsum = np.int64(0)
        for t in range(P):
            c = h0[t, b]
            h0[t, b] = tot
            tot += c
            bsum += c
        if bsum == n:
            do0 = False

    src_is_0 = True
    if do0:
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            for i in range(s, e):
                k = keys0[i]
                b = k & mask11
                pos = h0[t, b]
                keys1[pos] = k
                idx1[pos] = idx0[i]
                h0[t, b] = pos + 1
        src_is_0 = False

    # Pass 1: bits 11..21 (histogram computed on the post-pass-0 layout).
    h1 = np.zeros((P, 2048), np.int64)
    if src_is_0:
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            for i in range(s, e):
                h1[t, (keys0[i] >> np.uint32(11)) & mask11] += 1
    else:
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            for i in range(s, e):
                h1[t, (keys1[i] >> np.uint32(11)) & mask11] += 1

    do1 = True
    tot = np.int64(0)
    for b in range(2048):
        bsum = np.int64(0)
        for t in range(P):
            c = h1[t, b]
            h1[t, b] = tot
            tot += c
            bsum += c
        if bsum == n:
            do1 = False

    if do1:
        if src_is_0:
            for t in prange(P):
                s, e = starts[t], starts[t + 1]
                for i in range(s, e):
                    k = keys0[i]
                    b = (k >> np.uint32(11)) & mask11
                    pos = h1[t, b]
                    keys1[pos] = k
                    idx1[pos] = idx0[i]
                    h1[t, b] = pos + 1
            src_is_0 = False
        else:
            for t in prange(P):
                s, e = starts[t], starts[t + 1]
                for i in range(s, e):
                    k = keys1[i]
                    b = (k >> np.uint32(11)) & mask11
                    pos = h1[t, b]
                    keys0[pos] = k
                    idx0[pos] = idx1[i]
                    h1[t, b] = pos + 1
            src_is_0 = True

    # Pass 2: bits 22..31 (histogram computed on the post-pass-1 layout).
    h2 = np.zeros((P, 1024), np.int64)
    if src_is_0:
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            for i in range(s, e):
                h2[t, keys0[i] >> np.uint32(22)] += 1
    else:
        for t in prange(P):
            s, e = starts[t], starts[t + 1]
            for i in range(s, e):
                h2[t, keys1[i] >> np.uint32(22)] += 1

    do2 = True
    tot = np.int64(0)
    for b in range(1024):
        bsum = np.int64(0)
        for t in range(P):
            c = h2[t, b]
            h2[t, b] = tot
            tot += c
            bsum += c
        if bsum == n:
            do2 = False

    if do2:
        if src_is_0:
            for t in prange(P):
                s, e = starts[t], starts[t + 1]
                for i in range(s, e):
                    k = keys0[i]
                    b = k >> np.uint32(22)
                    pos = h2[t, b]
                    idx1[pos] = idx0[i]
                    h2[t, b] = pos + 1
            src_is_0 = False
        else:
            for t in prange(P):
                s, e = starts[t], starts[t + 1]
                for i in range(s, e):
                    k = keys1[i]
                    b = k >> np.uint32(22)
                    pos = h2[t, b]
                    idx0[pos] = idx1[i]
                    h2[t, b] = pos + 1
            src_is_0 = True

    return idx0 if src_is_0 else idx1


@njit(cache=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def _flood_sub(
    filt_flat, noise_flat, lab_flat, sub_order, ny, nx, depth, minarea,
    out_peaks, out_host, out_off,
):
    """Flood an isolated set of pixels ``sub_order`` (sorted brightest first)
    and write pre-rank labels ``out_off + 1..n_kept`` into ``lab_flat``."""
    m_ord = len(sub_order)
    if m_ord == 0:
        return 0
    cap = 1024
    peak = np.empty(cap, np.int64)
    peak_val = np.empty(cap, filt_flat.dtype)
    peak_dn = np.empty(cap, np.float64)
    obj = np.empty(cap, np.int32)
    group = np.empty(cap, np.int32)
    n = 0
    near = np.empty(8, np.int32)
    light = np.empty(8, filt_flat.dtype)
    nx_i = np.int64(nx)
    ny_m1 = ny - 1
    nx_m1 = nx - 1

    for idx in range(m_ord):
        p = sub_order[idx]
        y = p // nx_i
        x = p - y * nx_i

        # Fast path for interior pixels: single-label neighbours need no
        # union-find, no filt reads, and no merge checks.
        if 0 < y < ny_m1 and 0 < x < nx_m1:
            l0 = lab_flat[p - nx_i - 1]
            l1 = lab_flat[p - nx_i]
            l2 = lab_flat[p - nx_i + 1]
            l3 = lab_flat[p - 1]
            l4 = lab_flat[p + 1]
            l5 = lab_flat[p + nx_i - 1]
            l6 = lab_flat[p + nx_i]
            l7 = lab_flat[p + nx_i + 1]
            first_lab = np.int32(0)
            same = True
            if l0 > 0:
                first_lab = l0
            if l1 > 0:
                if first_lab == 0:
                    first_lab = l1
                elif l1 != first_lab:
                    same = False
            if l2 > 0:
                if first_lab == 0:
                    first_lab = l2
                elif l2 != first_lab:
                    same = False
            if l3 > 0:
                if first_lab == 0:
                    first_lab = l3
                elif l3 != first_lab:
                    same = False
            if l4 > 0:
                if first_lab == 0:
                    first_lab = l4
                elif l4 != first_lab:
                    same = False
            if l5 > 0:
                if first_lab == 0:
                    first_lab = l5
                elif l5 != first_lab:
                    same = False
            if l6 > 0:
                if first_lab == 0:
                    first_lab = l6
                elif l6 != first_lab:
                    same = False
            if l7 > 0:
                if first_lab == 0:
                    first_lab = l7
                elif l7 != first_lab:
                    same = False

            if first_lab == 0:
                if n == cap:
                    new_cap = cap * 2
                    p2 = np.empty(new_cap, np.int64)
                    pv2 = np.empty(new_cap, filt_flat.dtype)
                    pd2 = np.empty(new_cap, np.float64)
                    o2 = np.empty(new_cap, np.int32)
                    g2 = np.empty(new_cap, np.int32)
                    p2[:cap] = peak
                    pv2[:cap] = peak_val
                    pd2[:cap] = peak_dn
                    o2[:cap] = obj
                    g2[:cap] = group
                    peak, peak_val, peak_dn, obj, group = p2, pv2, pd2, o2, g2
                    cap = new_cap
                peak[n] = p
                peak_val[n] = filt_flat[p]
                peak_dn[n] = depth * float(noise_flat[p])
                obj[n] = n
                group[n] = n
                n += 1
                lab_flat[p] = n
                continue
            if same:
                lab_flat[p] = first_lab
                continue

        # General path: border pixel or meeting of distinct raw labels.
        value = filt_flat[p]
        best = np.int32(-1)
        brightest = -np.inf
        m = 0
        for dy in range(-1, 2):
            yy = y + dy
            if yy < 0 or yy >= ny:
                continue
            row_off = yy * nx_i
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                xx = x + dx
                if xx < 0 or xx >= nx:
                    continue
                q = row_off + xx
                lab = lab_flat[q]
                if lab <= 0:
                    continue
                o = _find(obj, lab - 1)
                fv = filt_flat[q]
                near[m] = o
                light[m] = fv
                m += 1
                if fv > brightest:
                    brightest = fv
                    best = o
        if m == 0:
            if n == cap:
                new_cap = cap * 2
                p2 = np.empty(new_cap, np.int64)
                pv2 = np.empty(new_cap, filt_flat.dtype)
                pd2 = np.empty(new_cap, np.float64)
                o2 = np.empty(new_cap, np.int32)
                g2 = np.empty(new_cap, np.int32)
                p2[:cap] = peak
                pv2[:cap] = peak_val
                pd2[:cap] = peak_dn
                o2[:cap] = obj
                g2[:cap] = group
                peak, peak_val, peak_dn, obj, group = p2, pv2, pd2, o2, g2
                cap = new_cap
            peak[n] = p
            peak_val[n] = value
            peak_dn[n] = depth * float(noise_flat[p])
            obj[n] = n
            group[n] = n
            n += 1
            lab_flat[p] = n
            continue
        top = _find(group, near[0])
        j = 0
        for k in range(1, m):
            g = _find(group, near[k])
            if g < top or (g == top and light[k] > light[j]):
                top = g
                j = k
        host_o = near[j]
        for k in range(m):
            g = _find(group, near[k])
            if g == top:
                continue
            if peak_val[g] - value < peak_dn[g]:
                obj[g] = _find(obj, host_o)
            group[g] = top
        lab_flat[p] = _find(obj, best) + 1

    # Compress all union-find chains once so lookups are O(1).
    for i in range(n):
        obj[i] = _find(obj, i)
    area = np.zeros(n, np.int64)
    for idx in range(m_ord):
        p = sub_order[idx]
        area[obj[lab_flat[p] - 1]] += 1
    number = np.zeros(n + 1, np.int32)
    n_kept = 0
    for i in range(n):
        if obj[i] == i and area[i] >= minarea:
            n_kept += 1
            number[i + 1] = n_kept
    lut = np.zeros(n + 1, np.int32)
    for i in range(n):
        nb = number[obj[i] + 1]
        lut[i + 1] = (out_off + nb) if nb > 0 else np.int32(0)
    for idx in range(m_ord):
        p = sub_order[idx]
        lab_flat[p] = lut[lab_flat[p]]
    k = 0
    for i in range(n):
        if obj[i] == i and area[i] >= minarea:
            out_peaks[out_off + k] = peak[i]
            h_loc = number[obj[_find(group, i)] + 1] - 1
            out_host[out_off + k] = (out_off + h_loc) if h_loc >= 0 else np.int64(-1)
            k += 1
    return n_kept


@njit(cache=True, parallel=True)
def _flood_single(filt, noise, order, depth, minarea):
    """Single-band fast flood."""
    ny, nx = filt.shape
    labels = np.empty((ny, nx), np.int32)
    for y in prange(ny):
        for x in range(nx):
            labels[y, x] = 0
    m_ord = len(order)
    if m_ord == 0:
        return labels, np.empty(0, np.int64), np.empty(0, np.int64)
    max_kept = m_ord // max(minarea, 1) + 1
    peaks = np.empty(max_kept, np.int64)
    host_raw = np.empty(max_kept, np.int64)
    lab_flat = labels.ravel()
    n_kept = _flood_sub(
        filt.ravel(), noise.ravel(), lab_flat, order, ny, nx,
        depth, minarea, peaks, host_raw, np.int32(0),
    )
    if n_kept == 0:
        return labels, np.empty(0, np.int64), np.empty(0, np.int64)
    p_kept = peaks[:n_kept]
    rank = np.argsort(p_kept)
    remap = np.zeros(n_kept + 1, np.int32)
    inv0 = np.empty(n_kept, np.int64)
    for new in range(n_kept):
        old_k = rank[new]
        remap[old_k + 1] = new + 1
        inv0[old_k] = new
    host = np.empty(n_kept, np.int64)
    for new in range(n_kept):
        h = host_raw[rank[new]]
        host[new] = inv0[h] if h >= 0 else np.int64(-1)
    for idx in prange(m_ord):
        p = order[idx]
        lab_flat[p] = remap[lab_flat[p]]
    return labels, p_kept[rank], host


@njit(cache=True, parallel=True)
def _flood_parallel(filt, noise, order, depth, minarea, n_threads):
    """Exact parallel band flood: isolates 8-connected components crossing
    horizontal band seams via a tiny BFS, floods all bands independently in
    parallel, and renumbers peaks globally."""
    ny, nx = filt.shape
    labels = np.empty((ny, nx), np.int32)
    for y in prange(ny):
        for x in range(nx):
            labels[y, x] = 0
    m_ord = len(order)
    if m_ord == 0:
        return labels, np.empty(0, np.int64), np.empty(0, np.int64)

    lab_flat = labels.ravel()
    for idx in prange(m_ord):
        lab_flat[order[idx]] = -1

    P = n_threads
    y_cuts = np.empty(P + 1, np.int64)
    for b in range(P):
        y_cuts[b] = (ny * b) // P
    y_cuts[P] = ny
    nx_i = np.int64(nx)

    # Mark every 8-connected component touching a seam row with -2.
    queue = np.empty(m_ord, np.int64)
    q_head = np.int64(0)
    q_tail = np.int64(0)
    for b in range(1, P):
        sy = y_cuts[b]
        row_off = sy * nx_i
        for x in range(nx):
            p = row_off + x
            if lab_flat[p] == -1:
                lab_flat[p] = -2
                queue[q_tail] = p
                q_tail += 1
    while q_head < q_tail:
        p = queue[q_head]
        q_head += 1
        y = p // nx_i
        x = p - y * nx_i
        for dy in range(-1, 2):
            yy = y + dy
            if yy < 0 or yy >= ny:
                continue
            r_off = yy * nx_i
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                xx = x + dx
                if xx < 0 or xx >= nx:
                    continue
                q = r_off + xx
                if lab_flat[q] == -1:
                    lab_flat[q] = -2
                    queue[q_tail] = q
                    q_tail += 1

    # Stable parallel partition of `order` into P bands + 1 seam bucket.
    n_tasks = P + 1
    c_starts = np.empty(P + 1, np.int64)
    for t in range(P):
        c_starts[t] = (m_ord * t) // P
    c_starts[P] = m_ord
    counts = np.zeros((P, n_tasks), np.int64)
    for t in prange(P):
        s, e = c_starts[t], c_starts[t + 1]
        for i in range(s, e):
            p = order[i]
            if lab_flat[p] == -2:
                b = P
            else:
                y = p // nx_i
                b = (y * P) // ny
                while b + 1 < P and y >= y_cuts[b + 1]:
                    b += 1
                while b > 0 and y < y_cuts[b]:
                    b -= 1
            counts[t, b] += 1

    part_starts = np.empty(n_tasks + 1, np.int64)
    tot = np.int64(0)
    for b in range(n_tasks):
        part_starts[b] = tot
        for t in range(P):
            c = counts[t, b]
            counts[t, b] = tot
            tot += c
    part_starts[n_tasks] = tot

    part_order = np.empty(m_ord, np.int64)
    for t in prange(P):
        s, e = c_starts[t], c_starts[t + 1]
        for i in range(s, e):
            p = order[i]
            if lab_flat[p] == -2:
                b = P
            else:
                y = p // nx_i
                b = (y * P) // ny
                while b + 1 < P and y >= y_cuts[b + 1]:
                    b += 1
                while b > 0 and y < y_cuts[b]:
                    b -= 1
            pos = counts[t, b]
            part_order[pos] = p
            counts[t, b] = pos + 1

    # Allocate disjoint pre-rank output slots for every task.
    step_div = max(minarea, 1)
    out_off = np.empty(n_tasks + 1, np.int32)
    off_acc = np.int32(0)
    for task in range(n_tasks):
        out_off[task] = off_acc
        m_t = part_starts[task + 1] - part_starts[task]
        if m_t > 0:
            off_acc += np.int32(m_t // step_div + 1)
    out_off[n_tasks] = off_acc

    all_peaks = np.empty(off_acc, np.int64)
    all_host = np.empty(off_acc, np.int64)
    task_nkept = np.empty(n_tasks, np.int32)
    filt_flat = filt.ravel()
    noise_flat = noise.ravel()

    # Run all P bands + seam task in parallel (8-disconnected pixel sets).
    for task in prange(n_tasks):
        s = part_starts[task]
        e = part_starts[task + 1]
        task_nkept[task] = _flood_sub(
            filt_flat, noise_flat, lab_flat, part_order[s:e],
            ny, nx, depth, minarea, all_peaks, all_host, out_off[task],
        )

    total_kept = np.int64(0)
    for task in range(n_tasks):
        total_kept += task_nkept[task]
    if total_kept == 0:
        return labels, np.empty(0, np.int64), np.empty(0, np.int64)

    c_peaks = np.empty(total_kept, np.int64)
    c_host = np.empty(total_kept, np.int64)
    c_slot = np.empty(total_kept, np.int32)
    pos = 0
    for task in range(n_tasks):
        base = out_off[task]
        nk = task_nkept[task]
        for k in range(nk):
            sl = base + k
            c_peaks[pos] = all_peaks[sl]
            c_host[pos] = all_host[sl]
            c_slot[pos] = sl
            pos += 1

    rank = np.argsort(c_peaks)
    slot_to_new = np.zeros(off_acc + 1, np.int32)
    slot_to_new0 = np.full(off_acc, -1, np.int64)
    for new in range(total_kept):
        sl = c_slot[rank[new]]
        slot_to_new[sl + 1] = new + 1
        slot_to_new0[sl] = new

    host = np.empty(total_kept, np.int64)
    for new in range(total_kept):
        h = c_host[rank[new]]
        host[new] = slot_to_new0[h] if h >= 0 else np.int64(-1)

    for idx in prange(m_ord):
        p = order[idx]
        lab_flat[p] = slot_to_new[lab_flat[p]]

    return labels, c_peaks[rank], host


def _flood(filt, noise, order, depth, minarea):
    """Labels of :func:`segment`; ``order`` holds the flat indices of the pixels
    above threshold, brightest first."""
    n_threads = max(int(get_num_threads()), 1)
    filt_c = np.ascontiguousarray(filt)
    noise_c = np.ascontiguousarray(noise)
    if n_threads > 1 and len(order) >= 65536 and filt_c.shape[0] >= 64 * n_threads:
        return _flood_parallel(
            filt_c, noise_c, order, float(depth), int(minarea), n_threads
        )
    return _flood_single(filt_c, noise_c, order, float(depth), int(minarea))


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
    filt_c = np.ascontiguousarray(filt)
    noise_c = np.ascontiguousarray(noise)
    n_threads = max(int(get_num_threads()), 1)
    if filt_c.dtype == np.float32:
        above_idx, above_val = _extract_above_f32(filt_c, noise_c, float(nsigma))
        if len(above_idx) >= 4096:
            order = _radix_sort_desc_f32_idx(above_val, above_idx, n_threads)
        elif len(above_idx) > 0:
            order = above_idx[np.argsort(-above_val, kind="stable")]
        else:
            order = above_idx
    else:
        above_idx, above_val = _extract_above_generic(filt_c, noise_c, float(nsigma))
        order = (
            above_idx[np.argsort(-above_val, kind="stable")]
            if len(above_idx) > 0
            else above_idx
        )
    labels, peaks, host = _flood(filt_c, noise_c, order, depth, minarea)
    return labels, np.column_stack(np.divmod(peaks, filt_c.shape[1])), host


# --------------------------------------------------------------------------- #
# Noise lifted by the wings of bright objects
# --------------------------------------------------------------------------- #

@njit(cache=True, parallel=True)
def _moments_weighted_par(labels, weight, n, n_threads):
    """Parallel per-footprint weighted moments merged via parallel-axis shifts."""
    ny, nx = labels.shape
    if n == 0:
        return np.zeros((0, 6), np.float64)
    P = min(n_threads, max(ny // 64, 1)) if (ny * nx >= 262144 and n_threads > 1) else 1
    out_t = np.zeros((P, n, 6), np.float64)
    first_t = np.full((P, n, 2), -1.0, np.float64)
    for t in prange(P):
        y0 = (ny * t) // P
        y1 = (ny * (t + 1)) // P
        for y in range(y0, y1):
            for x in range(nx):
                k = labels[y, x] - 1
                if k < 0:
                    continue
                fy = first_t[t, k, 0]
                if fy < 0.0:
                    first_t[t, k, 0] = y
                    first_t[t, k, 1] = x
                    fy = float(y)
                    fx = float(x)
                else:
                    fx = first_t[t, k, 1]
                dy = y - fy
                dx = x - fx
                w = float(weight[y, x])
                out_t[t, k, 0] += w
                out_t[t, k, 1] += w * dy
                out_t[t, k, 2] += w * dx
                out_t[t, k, 3] += w * dy * dy
                out_t[t, k, 4] += w * dx * dx
                out_t[t, k, 5] += w * dx * dy

    out = np.zeros((n, 6), np.float64)
    for k in prange(n):
        ref_y = -1.0
        ref_x = -1.0
        W = 0.0
        SY = 0.0
        SX = 0.0
        SYY = 0.0
        SXX = 0.0
        SXY = 0.0
        for t in range(P):
            fy = first_t[t, k, 0]
            if fy < 0.0:
                continue
            fx = first_t[t, k, 1]
            w = out_t[t, k, 0]
            sy = out_t[t, k, 1]
            sx = out_t[t, k, 2]
            syy = out_t[t, k, 3]
            sxx = out_t[t, k, 4]
            sxy = out_t[t, k, 5]
            if ref_y < 0.0:
                ref_y, ref_x = fy, fx
                W, SY, SX, SYY, SXX, SXY = w, sy, sx, syy, sxx, sxy
            else:
                oy = fy - ref_y
                ox = fx - ref_x
                W += w
                SY += sy + w * oy
                SX += sx + w * ox
                SYY += syy + 2.0 * oy * sy + w * oy * oy
                SXX += sxx + 2.0 * ox * sx + w * ox * ox
                SXY += sxy + oy * sx + ox * sy + w * ox * oy
        out[k, 0] = W
        my = SY / W
        mx = SX / W
        out[k, 1] = my + ref_y
        out[k, 2] = mx + ref_x
        out[k, 3] = SYY / W + 1.0 / 12.0 - my * my
        out[k, 4] = SXX / W + 1.0 / 12.0 - mx * mx
        out[k, 5] = SXY / W - my * mx
    return out


@njit(cache=True, parallel=True)
def _moments_ones_par(labels, n, n_threads):
    """Parallel per-footprint unweighted moments (unit pixel weight)."""
    ny, nx = labels.shape
    if n == 0:
        return np.zeros((0, 6), np.float64)
    P = min(n_threads, max(ny // 64, 1)) if (ny * nx >= 262144 and n_threads > 1) else 1
    out_t = np.zeros((P, n, 6), np.float64)
    first_t = np.full((P, n, 2), -1.0, np.float64)
    for t in prange(P):
        y0 = (ny * t) // P
        y1 = (ny * (t + 1)) // P
        for y in range(y0, y1):
            for x in range(nx):
                k = labels[y, x] - 1
                if k < 0:
                    continue
                fy = first_t[t, k, 0]
                if fy < 0.0:
                    first_t[t, k, 0] = y
                    first_t[t, k, 1] = x
                    fy = float(y)
                    fx = float(x)
                else:
                    fx = first_t[t, k, 1]
                dy = y - fy
                dx = x - fx
                out_t[t, k, 0] += 1.0
                out_t[t, k, 1] += dy
                out_t[t, k, 2] += dx
                out_t[t, k, 3] += dy * dy
                out_t[t, k, 4] += dx * dx
                out_t[t, k, 5] += dx * dy

    out = np.zeros((n, 6), np.float64)
    for k in prange(n):
        ref_y = -1.0
        ref_x = -1.0
        W = 0.0
        SY = 0.0
        SX = 0.0
        SYY = 0.0
        SXX = 0.0
        SXY = 0.0
        for t in range(P):
            fy = first_t[t, k, 0]
            if fy < 0.0:
                continue
            fx = first_t[t, k, 1]
            w = out_t[t, k, 0]
            sy = out_t[t, k, 1]
            sx = out_t[t, k, 2]
            syy = out_t[t, k, 3]
            sxx = out_t[t, k, 4]
            sxy = out_t[t, k, 5]
            if ref_y < 0.0:
                ref_y, ref_x = fy, fx
                W, SY, SX, SYY, SXX, SXY = w, sy, sx, syy, sxx, sxy
            else:
                oy = fy - ref_y
                ox = fx - ref_x
                W += w
                SY += sy + w * oy
                SX += sx + w * ox
                SYY += syy + 2.0 * oy * sy + w * oy * oy
                SXX += sxx + 2.0 * ox * sx + w * ox * ox
                SXY += sxy + oy * sx + ox * sy + w * ox * oy
        out[k, 0] = W
        my = SY / W
        mx = SX / W
        out[k, 1] = my + ref_y
        out[k, 2] = mx + ref_x
        out[k, 3] = SYY / W + 1.0 / 12.0 - my * my
        out[k, 4] = SXX / W + 1.0 / 12.0 - mx * mx
        out[k, 5] = SXY / W - my * mx
    return out


def _moments(labels, weight, n):
    """Of each footprint: the sum of ``weight``, and the centre ``(row, col)``
    and second moments ``(yy, xx, xy)`` it gives."""
    n_threads = max(int(get_num_threads()), 1)
    return _moments_weighted_par(labels, weight, int(n), n_threads)


@njit(cache=True, parallel=True)
def _wings_grid(
    ny, nx, peaks, area, cy, cx, yy, xx, xy, height, threshold, beta, min_area, n_threads
):
    """Evaluate Moffat wing light at every peak using a parallel uniform spatial grid."""
    n = len(peaks)
    out = np.zeros(n, np.float64)
    if n == 0:
        return out
    CELL = 64
    gy = (ny - 1) // CELL + 1
    gx = (nx - 1) // CELL + 1
    ncells = gy * gx

    # Build CSR spatial index over peak coordinates.
    cell_counts = np.zeros(ncells, np.int32)
    peak_cell = np.empty(n, np.int32)
    for k in range(n):
        cy_i = int(peaks[k, 0]) // CELL
        cx_i = int(peaks[k, 1]) // CELL
        if cy_i < 0:
            cy_i = 0
        elif cy_i >= gy:
            cy_i = gy - 1
        if cx_i < 0:
            cx_i = 0
        elif cx_i >= gx:
            cx_i = gx - 1
        cid = cy_i * gx + cx_i
        peak_cell[k] = cid
        cell_counts[cid] += 1

    cell_start = np.empty(ncells + 1, np.int32)
    tot = np.int32(0)
    for cid in range(ncells):
        cell_start[cid] = tot
        tot += cell_counts[cid]
    cell_start[ncells] = tot

    cell_fill = cell_start[:-1].copy()
    cell_ids = np.empty(n, np.int32)
    for k in range(n):
        cid = peak_cell[k]
        pos = cell_fill[cid]
        cell_ids[pos] = k
        cell_fill[cid] = pos + 1

    py_arr = np.empty(n, np.float64)
    px_arr = np.empty(n, np.float64)
    for k in range(n):
        py_arr[k] = float(peaks[k, 0])
        px_arr[k] = float(peaks[k, 1])

    P = min(n_threads, max(n // 256, 1)) if n_threads > 1 else 1
    local_out = np.zeros((P, n), np.float64)
    reach_scale = 100.0 ** (0.5 / beta) / np.sqrt(np.pi)
    inv_beta = 1.0 / beta
    beta_is_two = beta == 2.0

    for tid in prange(P):
        for j in range(tid, n, P):
            aj = area[j]
            if aj <= min_area:
                continue
            yyj = yy[j]
            xxj = xx[j]
            xyj = xy[j]
            det = yyj * xxj - xyj * xyj
            if det < 1e-3:
                det = 1e-3
            hj = height[j]
            ratio = hj / threshold[j]
            if ratio < 1.0:
                ratio = 1.0
            slope = (np.sqrt(ratio) - 1.0) if beta_is_two else (ratio ** inv_beta - 1.0)
            r = np.sqrt(aj) * reach_scale * np.sqrt(xxj + yyj) / (det ** 0.25)
            r2_max = r * r
            cyj = cy[j]
            cxj = cx[j]

            y_lo = cyj - r
            y_hi = cyj + r
            x_lo = cxj - r
            x_hi = cxj + r
            cy_lo = 0 if y_lo <= 0.0 else min(int(np.floor(y_lo)) // CELL, gy - 1)
            cy_hi = (gy - 1) if y_hi >= ny else max(int(np.floor(y_hi)) // CELL, 0)
            cx_lo = 0 if x_lo <= 0.0 else min(int(np.floor(x_lo)) // CELL, gx - 1)
            cx_hi = (gx - 1) if x_hi >= nx else max(int(np.floor(x_hi)) // CELL, 0)

            inv_4det = 1.0 / (4.0 * det)
            for c_y in range(cy_lo, cy_hi + 1):
                row_cid = c_y * gx
                for c_x in range(cx_lo, cx_hi + 1):
                    cid = row_cid + c_x
                    s = cell_start[cid]
                    e = cell_start[cid + 1]
                    for idx in range(s, e):
                        k = cell_ids[idx]
                        if height[k] < hj:
                            dy = py_arr[k] - cyj
                            dx = px_arr[k] - cxj
                            if dy * dy + dx * dx <= r2_max:
                                r2 = (
                                    yyj * dx * dx + xxj * dy * dy - 2.0 * xyj * dx * dy
                                ) * inv_4det
                                u = 1.0 + slope * r2
                                if beta_is_two:
                                    local_out[tid, k] += hj / (u * u)
                                else:
                                    local_out[tid, k] += hj * (u ** (-beta))

    for k in prange(n):
        acc = 0.0
        for tid in range(P):
            acc += local_out[tid, k]
        out[k] = acc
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
    n = len(peaks)
    if n == 0:
        return np.zeros(0)
    n_threads = max(int(get_num_threads()), 1)
    mom = _moments_ones_par(labels, n, n_threads)
    ny, nx = labels.shape
    return _wings_grid(
        ny, nx, peaks, mom[:, 0], mom[:, 1], mom[:, 2],
        mom[:, 3], mom[:, 4], mom[:, 5], height, threshold,
        float(beta), float(MIN_AREA), n_threads,
    )


# Annulus [pixels] whose median is the light an object stands on.
# @sc [decision:detection.spurious_detection_cleaning]
RING = 7, 11


@njit(cache=True, parallel=True)
def _under_par(filt, labels, peaks, host, n_threads):
    ny, nx = filt.shape
    n_peaks = len(peaks)
    most = np.zeros(n_peaks)
    level = np.zeros(n_peaks)
    if n_peaks == 0:
        return most, level
    P = min(n_threads, max(n_peaks // 256, 1)) if n_threads > 1 else 1
    r_in2 = RING[0] * RING[0]
    r_out = RING[1]
    r_out2 = r_out * r_out
    ring_cap = (2 * r_out + 1) ** 2
    for tid in prange(P):
        ring = np.empty(ring_cap, np.float64)
        for k in range(tid, n_peaks, P):
            hk = host[k]
            if hk == k or hk < 0:
                continue
            y0, x0 = peaks[k, 0], peaks[k, 1]
            n = 0
            y_lo = max(y0 - r_out, 0)
            y_hi = min(y0 + r_out + 1, ny)
            x_lo = max(x0 - r_out, 0)
            x_hi = min(x0 + r_out + 1, nx)
            for y in range(y_lo, y_hi):
                dy2 = (y - y0) * (y - y0)
                for x in range(x_lo, x_hi):
                    d2 = dy2 + (x - x0) * (x - x0)
                    if r_in2 <= d2 <= r_out2:
                        ring[n] = filt[y, x]
                        n += 1
            most[k] = np.median(ring[:n])
            lv = np.percentile(ring[:n], 25)
            level[k] = lv if lv > 0.0 else 0.0
            y = 2 * peaks[hk, 0] - y0
            x = 2 * peaks[hk, 1] - x0
            if 0 <= y < ny and 0 <= x < nx and labels[y, x] > 0:
                fv = float(filt[y, x])
                if fv > most[k]:
                    most[k] = fv
    return most, level


def _under(filt, labels, peaks, host):
    """Light that each object connected to a brighter one stands on, 0 for the
    others.

    ``most``, for the choice of objects: the median of the filtered image in a
    ring about its peak, or, if larger, the light opposite that brighter one's
    centre, whose spikes and rings are alike on both sides. ``level``, for its
    footprint and photometry: the ring's lower quartile, since a close
    companion fills part of the ring."""
    n_threads = max(int(get_num_threads()), 1)
    return _under_par(filt, labels, peaks, host, n_threads)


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


@njit(cache=True, parallel=True)
def _relabel_and_trim(labels, filt, noise, nsigma, number, level):
    """In-place relabelling and wing-light trimming in one parallel pass."""
    ny, nx = labels.shape
    ns = np.float32(nsigma)
    for y in prange(ny):
        for x in range(nx):
            old = labels[y, x]
            if old > 0:
                new_lab = number[old]
                if new_lab > 0:
                    lv = level[new_lab - 1]
                    if lv > 0.0 and filt[y, x] - lv <= ns * np.float32(noise[y, x]):
                        new_lab = NO_ROW
                labels[y, x] = new_lab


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
    labels, peaks, host = segment(filt, noise, nsigma, **rule)
    at = tuple(peaks.T)
    height = filt[at].astype(float)
    threshold = nsigma * np.asarray(noise[at], dtype=np.float32).astype(float)
    most, level = _under(filt, labels, peaks, host)
    light = np.maximum(wings(labels, peaks, height, threshold), most)
    keep = height - light > threshold
    number = np.zeros(len(peaks) + 1, labels.dtype)
    number[1:][keep] = np.arange(1, keep.sum() + 1)
    level_keep = level[keep]
    _relabel_and_trim(labels, filt, noise, float(nsigma), number, level_keep)
    return labels, peaks[keep], level_keep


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
    ry = 1.0 / np.sqrt(cyy - cxy * cxy / (4.0 * cxx))
    rx = 1.0 / np.sqrt(cxx - cxy * cxy / (4.0 * cyy))
    flags = 0
    ny, nx = image.shape
    reach2 = REACH * REACH
    y0, y1, x0, x1, cut = _box(cy, cx, REACH * ry, REACH * rx, image.shape)
    if cut:
        flags |= APERTURE
    first = 0.0
    total = 0.0
    lost = 0
    area = 0
    for y in range(y0, y1):
        dy = y - cy
        cyy_dy2 = cyy * dy * dy
        cxy_dy = cxy * dy
        for x in range(x0, x1):
            dx = x - cx
            r2 = cyy_dy2 + dx * (cxx * dx + cxy_dy)
            if r2 > reach2:
                continue
            area += 1
            lab = labels[y, x]
            if (lab == 0 or lab == own) and var[y, x] < np.inf:
                val = image[y, x] - level
                first += np.sqrt(r2) * val
                total += val
            else:
                lost += 1
    if 10 * lost > area:
        flags |= CROWDED
    radius = KRON_MIN
    if first > 0.0 and total > 0.0:
        r_est = KRON_FACTOR * first / total
        if r_est > KRON_MIN:
            radius = r_est
    rad2 = radius * radius
    y0, y1, x0, x1, cut = _box(cy, cx, radius * ry, radius * rx, image.shape)
    if cut:
        flags |= APERTURE
    flux = 0.0
    noise = 0.0
    lost = 0
    area = 0
    inv_gain = 1.0 / gain if gain > 0.0 else 0.0
    two_cy = 2.0 * cy + 0.5
    two_cx = 2.0 * cx + 0.5
    for y in range(y0, y1):
        dy = y - cy
        cyy_dy2 = cyy * dy * dy
        cxy_dy = cxy * dy
        oy = int(np.floor(two_cy - y))
        for x in range(x0, x1):
            dx = x - cx
            if cyy_dy2 + dx * (cxx * dx + cxy_dy) > rad2:
                continue
            area += 1
            lab = labels[y, x]
            v = var[y, x]
            if (lab == 0 or lab == own) and v < np.inf:
                value = image[y, x] - level
                flux += value
                noise += v
                if inv_gain > 0.0 and value > 0.0:
                    noise += value * inv_gain
            else:
                lost += 1
                ox = int(np.floor(two_cx - x))
                if 0 <= oy < ny and 0 <= ox < nx:
                    olab = labels[oy, ox]
                    ov = var[oy, ox]
                    if (olab == 0 or olab == own) and ov < np.inf:
                        value = image[oy, ox] - level
                        flux += value
                        noise += ov
                        if inv_gain > 0.0 and value > 0.0:
                            noise += value * inv_gain
    if 10 * lost > area:
        flags |= CROWDED
    return flux, noise, flags


@njit(cache=True)
def _half_light(image, level, var, labels, own, cy, cx, flux, limit):
    """Radius of the circle that holds half of ``flux``, out to ``limit``."""
    if flux <= 0.0:
        return 0.0
    ny, nx = image.shape
    step = limit / GROWTH_STEPS
    inv_step = 1.0 / step
    growth = np.zeros(GROWTH_STEPS)
    rmax = limit + 0.75
    rmax2 = rmax * rmax
    lim_s2 = float(GROWTH_STEPS * GROWTH_STEPS)
    sub_scale = 1.0 / (GROWTH_FINE * GROWTH_FINE)
    two_cy = 2.0 * cy + 0.5
    two_cx = 2.0 * cx + 0.5
    y0, y1, x0, x1, _ = _box(cy, cx, limit + 1.0, limit + 1.0, image.shape)
    for y in range(y0, y1):
        dy = y - cy
        dy2 = dy * dy
        rem = rmax2 - dy2
        if rem < 0.0:
            continue
        dx_max = np.sqrt(rem)
        xl = int(np.ceil(cx - dx_max))
        if xl < x0:
            xl = x0
        xh = int(np.floor(cx + dx_max)) + 1
        if xh > x1:
            xh = x1
        while xl > x0 and dy2 + (xl - 1 - cx) * (xl - 1 - cx) <= rmax2:
            xl -= 1
        while xl < xh and dy2 + (xl - cx) * (xl - cx) > rmax2:
            xl += 1
        while xh < x1 and dy2 + (xh - cx) * (xh - cx) <= rmax2:
            xh += 1
        while xh > xl and dy2 + (xh - 1 - cx) * (xh - 1 - cx) > rmax2:
            xh -= 1
        if xl >= xh:
            continue
        oy = int(np.floor(two_cy - y))
        fy0 = (dy - 0.4) * inv_step
        fy1 = (dy - 0.2) * inv_step
        fy2 = dy * inv_step
        fy3 = (dy + 0.2) * inv_step
        fy4 = (dy + 0.4) * inv_step
        fy02 = fy0 * fy0
        fy12 = fy1 * fy1
        fy22 = fy2 * fy2
        fy32 = fy3 * fy3
        fy42 = fy4 * fy4
        for x in range(xl, xh):
            dx = x - cx
            lab = labels[y, x]
            if (lab == 0 or lab == own) and var[y, x] < np.inf:
                value = image[y, x] - level
            else:
                ox = int(np.floor(two_cx - x))
                if 0 <= oy < ny and 0 <= ox < nx:
                    olab = labels[oy, ox]
                    if (olab == 0 or olab == own) and var[oy, ox] < np.inf:
                        value = image[oy, ox] - level
                    else:
                        continue
                else:
                    continue
            if value == 0.0:
                continue
            r = np.sqrt(dy2 + dx * dx)
            r_lo = (r - 0.566) * inv_step
            if r_lo >= GROWTH_STEPS:
                continue
            r_hi = (r + 0.566) * inv_step
            if r_lo >= 0.0:
                i_lo = int(r_lo - 1e-9)
                i_hi = int(r_hi + 1e-9)
                if i_lo == i_hi:
                    if i_lo < GROWTH_STEPS:
                        growth[i_lo] += value
                    continue
                if i_hi == i_lo + 1:
                    t1 = float(i_hi * i_hi)
                    sub_val = value * sub_scale
                    fx0 = (dx - 0.4) * inv_step
                    fx1 = (dx - 0.2) * inv_step
                    fx2 = dx * inv_step
                    fx3 = (dx + 0.2) * inv_step
                    fx4 = (dx + 0.4) * inv_step
                    fx02 = fx0 * fx0
                    fx12 = fx1 * fx1
                    fx22 = fx2 * fx2
                    fx32 = fx3 * fx3
                    fx42 = fx4 * fx4
                    c_lo = 0
                    for fy_s2 in (fy02, fy12, fy22, fy32, fy42):
                        if fy_s2 + fx02 < t1:
                            c_lo += 1
                        if fy_s2 + fx12 < t1:
                            c_lo += 1
                        if fy_s2 + fx22 < t1:
                            c_lo += 1
                        if fy_s2 + fx32 < t1:
                            c_lo += 1
                        if fy_s2 + fx42 < t1:
                            c_lo += 1
                    if i_lo < GROWTH_STEPS:
                        growth[i_lo] += c_lo * sub_val
                    if i_hi < GROWTH_STEPS:
                        growth[i_hi] += (25 - c_lo) * sub_val
                    continue
                if i_hi == i_lo + 2:
                    t1 = float((i_lo + 1) * (i_lo + 1))
                    t2 = float(i_hi * i_hi)
                    sub_val = value * sub_scale
                    fx0 = (dx - 0.4) * inv_step
                    fx1 = (dx - 0.2) * inv_step
                    fx2 = dx * inv_step
                    fx3 = (dx + 0.2) * inv_step
                    fx4 = (dx + 0.4) * inv_step
                    fx02 = fx0 * fx0
                    fx12 = fx1 * fx1
                    fx22 = fx2 * fx2
                    fx32 = fx3 * fx3
                    fx42 = fx4 * fx4
                    c0 = 0
                    c1 = 0
                    for fy_s2 in (fy02, fy12, fy22, fy32, fy42):
                        for fx_s2 in (fx02, fx12, fx22, fx32, fx42):
                            s = fy_s2 + fx_s2
                            if s < t1:
                                c0 += 1
                            elif s < t2:
                                c1 += 1
                    if i_lo < GROWTH_STEPS:
                        growth[i_lo] += c0 * sub_val
                    if i_lo + 1 < GROWTH_STEPS:
                        growth[i_lo + 1] += c1 * sub_val
                    if i_hi < GROWTH_STEPS:
                        growth[i_hi] += (25 - c0 - c1) * sub_val
                    continue
            sub_val = value * sub_scale
            fx0 = (dx - 0.4) * inv_step
            fx1 = (dx - 0.2) * inv_step
            fx2 = dx * inv_step
            fx3 = (dx + 0.2) * inv_step
            fx4 = (dx + 0.4) * inv_step
            fx02 = fx0 * fx0
            fx12 = fx1 * fx1
            fx22 = fx2 * fx2
            fx32 = fx3 * fx3
            fx42 = fx4 * fx4
            for fy_s2 in (fy02, fy12, fy22, fy32, fy42):
                s0 = fy_s2 + fx02
                if s0 < lim_s2:
                    growth[int(np.sqrt(s0))] += sub_val
                s1 = fy_s2 + fx12
                if s1 < lim_s2:
                    growth[int(np.sqrt(s1))] += sub_val
                s2 = fy_s2 + fx22
                if s2 < lim_s2:
                    growth[int(np.sqrt(s2))] += sub_val
                s3 = fy_s2 + fx32
                if s3 < lim_s2:
                    growth[int(np.sqrt(s3))] += sub_val
                s4 = fy_s2 + fx42
                if s4 < lim_s2:
                    growth[int(np.sqrt(s4))] += sub_val
    inside = 0.0
    half_flux = 0.5 * flux
    for i in range(GROWTH_STEPS):
        g = growth[i]
        if inside + g >= half_flux:
            part = (half_flux - inside) / g if g != 0.0 else 0.0
            return step * (i + part)
        inside += g
    return limit


@njit(cache=True)
def _windowed(image, level, var, labels, own, cy, cx, sigma, gain):
    """Centre, second moments, flux and its error under a Gaussian window of
    width ``sigma`` that is moved to the light's centre."""
    ny, nx = image.shape
    reach = 4.0 * sigma
    reach2 = reach * reach
    c = -0.5 / (sigma * sigma)
    ratio = np.exp(2.0 * c)
    inv_gain = 1.0 / gain if gain > 0.0 else 0.0
    y, x = cy, cx
    cut = False
    flux = noise = sy = sx = yy = xx = xy = 0.0
    for _ in range(16):
        y0, y1, x0, x1, off = _box(y, x, reach, reach, image.shape)
        cut |= off
        flux = 0.0
        noise = 0.0
        sy = 0.0
        sx = 0.0
        yy = 0.0
        xx = 0.0
        xy = 0.0
        two_y = 2.0 * y + 0.5
        two_x = 2.0 * x + 0.5
        for i in range(y0, y1):
            dy = i - y
            dy2 = dy * dy
            rem = reach2 - dy2
            if rem < 0.0:
                continue
            dx_max = np.sqrt(rem)
            jl = int(np.ceil(x - dx_max))
            if jl < x0:
                jl = x0
            jh = int(np.floor(x + dx_max)) + 1
            if jh > x1:
                jh = x1
            while jl > x0 and dy2 + (jl - 1 - x) * (jl - 1 - x) <= reach2:
                jl -= 1
            while jl < jh and dy2 + (jl - x) * (jl - x) > reach2:
                jl += 1
            while jh < x1 and dy2 + (jh - x) * (jh - x) <= reach2:
                jh += 1
            while jh > jl and dy2 + (jh - 1 - x) * (jh - 1 - x) > reach2:
                jh -= 1
            if jl >= jh:
                continue
            dx0 = jl - x
            w = np.exp(c * (dy2 + dx0 * dx0))
            mult = np.exp(c * (2.0 * dx0 + 1.0))
            oy = int(np.floor(two_y - i))
            for j in range(jl, jh):
                dx = j - x
                lab = labels[i, j]
                v = var[i, j]
                if (lab == 0 or lab == own) and v < np.inf:
                    value = image[i, j] - level
                else:
                    ox = int(np.floor(two_x - j))
                    if 0 <= oy < ny and 0 <= ox < nx:
                        olab = labels[oy, ox]
                        ov = var[oy, ox]
                        if (olab == 0 or olab == own) and ov < np.inf:
                            value = image[oy, ox] - level
                            v = ov
                        else:
                            w *= mult
                            mult *= ratio
                            continue
                    else:
                        w *= mult
                        mult *= ratio
                        continue
                if inv_gain > 0.0 and value > 0.0:
                    v += value * inv_gain
                noise += w * w * v
                wv = value * w
                flux += wv
                wv_dy = wv * dy
                wv_dx = wv * dx
                sy += wv_dy
                sx += wv_dx
                yy += wv_dy * dy
                xx += wv_dx * dx
                xy += wv_dx * dy
                w *= mult
                mult *= ratio
        if flux <= 0.0:
            break
        inv_f = 1.0 / flux
        sy *= inv_f
        sx *= inv_f
        # Twice the offset: the window pulls a Gaussian of its size half back.
        y += 2.0 * sy
        x += 2.0 * sx
        if sy * sy + sx * sx < 1e-8:
            break
    if flux > 0.0:
        inv_f = 1.0 / flux
        yy = yy * inv_f - sy * sy
        xx = xx * inv_f - sx * sx
        xy = xy * inv_f - sx * sy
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


@njit(cache=True, parallel=True)
def _boxes_par(labels, n, n_threads):
    """Parallel first/last row and column and neighbour-contact scan."""
    ny, nx = labels.shape
    if n == 0:
        return np.empty((0, 4), np.int64), np.zeros(0, np.bool_)
    P = min(n_threads, max(ny // 64, 1)) if (ny * nx >= 262144 and n_threads > 1) else 1
    box_t = np.empty((P, n, 4), np.int64)
    touches_t = np.zeros((P, n), np.bool_)
    for t in prange(P):
        for k in range(n):
            box_t[t, k, 0] = ny
            box_t[t, k, 1] = -1
            box_t[t, k, 2] = nx
            box_t[t, k, 3] = -1
        y0 = (ny * t) // P
        y1 = (ny * (t + 1)) // P
        for y in range(y0, y1):
            has_next_y = y + 1 < ny
            for x in range(nx):
                k = labels[y, x] - 1
                if k < 0:
                    continue
                if y < box_t[t, k, 0]:
                    box_t[t, k, 0] = y
                if y > box_t[t, k, 1]:
                    box_t[t, k, 1] = y
                if x < box_t[t, k, 2]:
                    box_t[t, k, 2] = x
                if x > box_t[t, k, 3]:
                    box_t[t, k, 3] = x
                if x + 1 < nx:
                    other = labels[y, x + 1] - 1
                    if other >= 0 and other != k:
                        touches_t[t, k] = True
                        touches_t[t, other] = True
                if has_next_y:
                    if x > 0:
                        other = labels[y + 1, x - 1] - 1
                        if other >= 0 and other != k:
                            touches_t[t, k] = True
                            touches_t[t, other] = True
                    other = labels[y + 1, x] - 1
                    if other >= 0 and other != k:
                        touches_t[t, k] = True
                        touches_t[t, other] = True
                    if x + 1 < nx:
                        other = labels[y + 1, x + 1] - 1
                        if other >= 0 and other != k:
                            touches_t[t, k] = True
                            touches_t[t, other] = True
    box = np.empty((n, 4), np.int64)
    touches = np.zeros(n, np.bool_)
    for k in prange(n):
        b0 = ny
        b1 = -1
        b2 = nx
        b3 = -1
        tch = False
        for t in range(P):
            if box_t[t, k, 0] < b0:
                b0 = box_t[t, k, 0]
            if box_t[t, k, 1] > b1:
                b1 = box_t[t, k, 1]
            if box_t[t, k, 2] < b2:
                b2 = box_t[t, k, 2]
            if box_t[t, k, 3] > b3:
                b3 = box_t[t, k, 3]
            if touches_t[t, k]:
                tch = True
        box[k, 0] = b0
        box[k, 1] = b1
        box[k, 2] = b2
        box[k, 3] = b3
        touches[k] = tch
    return box, touches


def _boxes(labels, n):
    """First and last row and column of each footprint, and whether it
    touches another's."""
    n_threads = max(int(get_num_threads()), 1)
    return _boxes_par(labels, int(n), n_threads)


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


def _measure_from_moments(
    image, var, labels, level, moments, box, touches, *, gain=0.0, saturation=np.inf
):
    n = len(level)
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
    return _measure_from_moments(
        image, var, labels, level, moments, box, touches,
        gain=gain, saturation=saturation,
    )
