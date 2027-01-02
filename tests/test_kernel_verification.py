"""Independent kernel verification and property-based tests for sourcier.

Every numerical kernel is cross-checked against an independent pure-Python/NumPy
reference implementation or an exact analytical solution, plus seeded randomized
and Hypothesis property tests for symmetry, scaling, and mask invariants.
"""

import math

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import ndimage

from sourcier import choice as ch
from sourcier import core as det
from sourcier import geometry as geom
from sourcier import image as img_mod
from sourcier import psf_filter as pf

GAUSS7 = np.exp(
    -0.5 * np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 1.3**2
)


# --------------------------------------------------------------------------- #
# Independent reference implementations
# --------------------------------------------------------------------------- #


def _ref_mode(values):
    """Independent pure-NumPy iterative sigma-clipped mode."""
    v = np.asarray(values, dtype=np.float64)
    mean = float(v.mean())
    sigma = float(v.std())
    med = mean
    cut = 2.0
    for _ in range(100):
        keep = v[(v >= med - cut * sigma) & (v <= med + cut * sigma)]
        if keep.size < 2:
            break
        last = sigma
        mean = float(keep.mean())
        sigma = float(keep.std())
        med = float(np.median(keep))
        if cut == 3.0 and abs(sigma - last) <= 1e-4 * last:
            break
        cut = 3.0
    if sigma > 0 and abs(mean - med) < 0.3 * sigma:
        return 2.5 * med - 1.5 * mean, sigma
    return med, sigma


def _ref_smooth_direct(image, var, kernel):
    """Exact direct 2D masked convolution reference (O(N * K^2), no FFT)."""
    ker = np.asarray(kernel, dtype=np.float64)
    ker = ker / ker.sum()
    ky, kx = ker.shape
    hy, hx = ky // 2, kx // 2
    ny, nx = image.shape
    good = np.isfinite(var) & (var >= 0) & np.isfinite(image)
    img_clean = np.where(good, image.astype(np.float64), 0.0)
    var_clean = np.where(good, var.astype(np.float64), 0.0)
    # Direct convolution: (f * k)[y, x] = sum_{dy, dx} f[y - dy, x - dx] * k[hy + dy, hx + dx]
    filt = np.zeros((ny, nx), dtype=np.float64)
    noise = np.zeros((ny, nx), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            share = 0.0
            val = 0.0
            vsum = 0.0
            for ky_i in range(ky):
                dy = ky_i - hy
                sy = y - dy
                if sy < 0 or sy >= ny:
                    continue
                for kx_i in range(kx):
                    dx = kx_i - hx
                    sx = x - dx
                    if sx < 0 or sx >= nx:
                        continue
                    if good[sy, sx]:
                        w = ker[ky_i, kx_i]
                        share += w
                        val += w * img_clean[sy, sx]
                        vsum += (w * w) * var_clean[sy, sx]
            if share > 1e-3:
                denom = max(share, 1e-3 if good[y, x] else 0.5)
                filt[y, x] = val / denom
                noise[y, x] = math.sqrt(max(vsum, 0.0)) / denom
    return filt, noise


def _ref_segment_persistence(filt, noise, nsigma, depth=det.DEPTH, minarea=det.MIN_AREA):
    """Independent exact pure-Python persistence/watershed reference for distinct pixels."""
    ny, nx = filt.shape
    noise_c = np.where(np.isfinite(noise) & (noise > 0), noise, 0.0)
    above_mask = (filt > nsigma * noise_c) & (noise_c > 0)
    coords = [
        (y, x) for y in range(ny) for x in range(nx) if above_mask[y, x]
    ]
    # Sort strictly descending by value (distinct pixel test scenes)
    coords.sort(key=lambda rc: (-float(filt[rc]), rc[0], rc[1]))

    labels = np.zeros((ny, nx), dtype=np.int32)
    # Track components (groups) and objects explicitly with plain dicts/sets
    obj_parent = {}
    grp_parent = {}
    peak_of = {}
    n_obj = 0

    def find(p, x):
        while p[x] != x:
            x = p[x]
        return x

    for y, x in coords:
        val = float(filt[y, x])
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy, xx = y + dy, x + dx
                if 0 <= yy < ny and 0 <= xx < nx and labels[yy, xx] > 0:
                    o = find(obj_parent, int(labels[yy, xx]) - 1)
                    nbrs.append((o, float(filt[yy, xx])))
        if not nbrs:
            oid = n_obj
            n_obj += 1
            obj_parent[oid] = oid
            grp_parent[oid] = oid
            peak_of[oid] = (y, x)
            labels[y, x] = oid + 1
            continue
        # Brightest neighbor determines pixel's object
        best_o = max(nbrs, key=lambda t: t[1])[0]
        # Highest-peak connected group (smallest oid since sorted descending)
        top_g = min(find(grp_parent, o) for o, _ in nbrs)
        # Brightest neighbor belonging to top_g
        host_o = max((t for t in nbrs if find(grp_parent, t[0]) == top_g), key=lambda t: t[1])[0]
        other_groups = sorted({find(grp_parent, o) for o, _ in nbrs if find(grp_parent, o) != top_g})
        for g in other_groups:
            py, px = peak_of[g]
            if float(filt[py, px]) - val < depth * float(noise_c[py, px]):
                obj_parent[g] = find(obj_parent, host_o)
            grp_parent[g] = top_g
        labels[y, x] = find(obj_parent, best_o) + 1

    # Finalize labels and areas
    area = [0] * n_obj
    for y, x in coords:
        o = find(obj_parent, int(labels[y, x]) - 1)
        labels[y, x] = o + 1
        area[o] += 1

    kept = [i for i in range(n_obj) if obj_parent[i] == i and area[i] >= minarea]
    kept.sort(key=lambda i: (peak_of[i][0], peak_of[i][1]))
    remap = {i + 1: new + 1 for new, i in enumerate(kept)}
    remap[0] = 0
    out_lab = np.zeros_like(labels)
    for y, x in coords:
        out_lab[y, x] = remap.get(int(labels[y, x]), 0)

    # Host = brightest KEPT object in same connected group
    grp_best = {}
    for new_idx, oid in enumerate(kept):
        g = find(grp_parent, oid)
        if g not in grp_best or oid < grp_best[g][0]:
            grp_best[g] = (oid, new_idx)
    host = np.array([grp_best[find(grp_parent, oid)][1] for oid in kept], dtype=np.int64)
    peaks = np.array([peak_of[oid] for oid in kept], dtype=np.int64).reshape(-1, 2)
    return out_lab, peaks, host


def _ref_psf_filtered_direct(img, weight, grid, size):
    """Independent pixel-wise direct cross-correlation with bilinearly interpolated PSF."""
    ny, nx = img.shape
    xs, ys = np.unique(grid["x"]), np.unique(grid["y"])
    psf = np.asarray(grid["psf"], dtype=np.float64).copy()
    ok = grid["n_exp"] > 0
    psf[~ok] = np.nanmean(psf[ok], axis=0)
    c, h = psf.shape[1] // 2, size // 2
    ker = psf[:, c - h : c + h + 1, c - h : c + h + 1]
    ker = ker / ker.sum(axis=(1, 2), keepdims=True)
    grid_k = np.empty((len(ys), len(xs), size, size), dtype=np.float64)
    for idx in range(len(grid["x"])):
        ix = int(np.searchsorted(xs, grid["x"][idx]))
        iy = int(np.searchsorted(ys, grid["y"][idx]))
        grid_k[iy, ix] = ker[idx]

    src = np.where((weight > 0) & np.isfinite(img), img.astype(np.float64), 0.0)
    pad = np.pad(src, h, mode="constant", constant_values=0.0)

    def interp_1d(nodes, coord):
        if len(nodes) == 1 or coord <= nodes[0]:
            return [(0, 1.0)]
        if coord >= nodes[-1]:
            return [(len(nodes) - 1, 1.0)]
        hi = int(np.searchsorted(nodes, coord))
        lo = hi - 1
        t = (coord - nodes[lo]) / (nodes[hi] - nodes[lo])
        return [(lo, 1.0 - t), (hi, t)]

    out = np.zeros((ny, nx), dtype=np.float64)
    for r in range(ny):
        wy = interp_1d(ys, r)
        for col in range(nx):
            wx = interp_1d(xs, col)
            k_loc = np.zeros((size, size), dtype=np.float64)
            for j, wj in wy:
                for i, wi in wx:
                    k_loc += (wj * wi) * grid_k[j, i]
            patch = pad[r : r + size, col : col + size]
            out[r, col] = np.sum(patch * k_loc)
    return out


def _make_wcs(crval=(180.0, 30.0), scale_arcsec=0.187, rot_deg=0.0, flip_x=False, shear=(0.0, 0.0)):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(crval)
    w.wcs.crpix = [500.0, 500.0]
    s = scale_arcsec / 3600.0
    th = math.radians(rot_deg)
    c, sn = math.cos(th), math.sin(th)
    sx = -s if flip_x else s
    cd = np.array([[sx * c, -s * sn], [sx * sn, s * c]])
    g1, g2 = shear
    sh = np.array([[1.0 + g1, g2], [g2, 1.0 - g1]]) / math.sqrt(1.0 - g1 * g1 - g2 * g2)
    w.wcs.cd = sh @ cd
    return w


# --------------------------------------------------------------------------- #
# Kernel 1: _mode & sky
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_mode_matches_independent_reference(seed):
    rng = np.random.default_rng(seed)
    # Mix of Gaussian sky + bright positive source tail + negative glitches
    vals = np.concatenate([
        rng.normal(250.0, 7.5, 3800),
        250.0 + rng.exponential(80.0, 290),
        np.array([-500.0, -1e5, 1e6, 250.0, 250.0, 250.0]),
    ])
    got = det._mode(vals)
    ref = _ref_mode(vals)
    assert got[0] == pytest.approx(ref[0], rel=1e-10, abs=1e-10)
    assert got[1] == pytest.approx(ref[1], rel=1e-10, abs=1e-10)


def test_mode_constant_and_skewed():
    lvl, sig = det._mode(np.full(500, 42.0))
    assert lvl == 42.0 and sig == 0.0
    # Strongly skewed distribution: |mean - med| >= 0.3 * sigma -> returns median
    vals = np.concatenate([np.zeros(400), np.linspace(0.0, 10.0, 200)])
    got = det._mode(vals)
    ref = _ref_mode(vals)
    assert got[0] == pytest.approx(ref[0], abs=1e-12)
    assert got[1] == pytest.approx(ref[1], abs=1e-12)


# --------------------------------------------------------------------------- #
# Kernel 2: smooth vs exact direct 2D masked convolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kernel",
    [
        GAUSS7,
        np.array([[1.0, 2.0, 0.5], [0.2, 4.0, 1.5], [0.1, 0.3, 0.8]]),  # asymmetric 3x3
        np.arange(1, 22, dtype=np.float32).reshape(3, 7),  # non-square odd (3, 7)
        np.arange(1, 22, dtype=np.float32).reshape(7, 3),  # non-square odd (7, 3)
        np.ones((1, 1), np.float32),
    ],
)
def test_smooth_matches_exact_direct_masked_convolution(kernel):
    rng = np.random.default_rng(101)
    ny, nx = 37, 41
    image = rng.normal(2.0, 3.0, (ny, nx)).astype(np.float32)
    var = rng.uniform(0.5, 4.0, (ny, nx)).astype(np.float32)
    # Single-pixel holes, masked column, masked block, corner mask
    var[10, 10] = np.inf
    var[:, 20] = np.inf
    var[25:33, 25:35] = np.inf
    var[:3, :3] = np.inf
    image[var == np.inf] = 1e7  # garbage under mask must not leak

    got_f, got_n = det.smooth(image, var, kernel)
    ref_f, ref_n = _ref_smooth_direct(image, var, kernel)
    np.testing.assert_allclose(got_f, ref_f, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_n, ref_n, rtol=1e-5, atol=1e-5)


def test_smooth_all_masked_and_strip_boundary():
    """All-masked tile returns zeros; strip boundary at row 512 matches direct convolution."""
    image = np.ones((20, 20), np.float32) * 99.0
    var = np.full((20, 20), np.inf, np.float32)
    f, n = det.smooth(image, var, GAUSS7)
    assert (f == 0).all() and (n == 0).all()

    # Cross the STRIP=512 boundary with a non-square asymmetric kernel
    rng = np.random.default_rng(17)
    big_img = rng.normal(0.0, 1.0, (530, 32)).astype(np.float32)
    big_var = rng.uniform(0.5, 2.0, (530, 32)).astype(np.float32)
    big_var[510:515, 10:15] = np.inf
    ker = np.array([[0.5, 1.0, 2.0], [1.0, 4.0, 1.5], [0.2, 0.8, 0.3], [0.1, 0.5, 0.2], [0.3, 0.4, 0.1]], np.float32)
    got_f, got_n = det.smooth(big_img, big_var, ker)
    # Check rows 505..520 against direct convolution on the slice [500:525]
    ref_f, ref_n = _ref_smooth_direct(big_img[500:525], big_var[500:525], ker)
    np.testing.assert_allclose(got_f[505:520], ref_f[5:20], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_n[505:520], ref_n[5:20], rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# Kernel 3: _flood & segment vs independent persistence reference
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", range(20))
def test_segment_matches_independent_persistence_on_random_scenes(seed):
    """Compare segment() bit-for-bit against independent pure-Python persistence on 20 random scenes."""
    rng = np.random.default_rng(seed + 1000)
    ny, nx = 40, 45
    yy, xx = np.mgrid[:ny, :nx]
    filt = rng.normal(0.0, 0.8, (ny, nx))
    # Inject 8-15 overlapping Gaussian blobs of varied heights & widths
    for _ in range(int(rng.integers(8, 16))):
        cy, cx = rng.uniform(3, ny - 4), rng.uniform(3, nx - 4)
        amp = float(rng.uniform(3.0, 25.0))
        sig = float(rng.uniform(0.9, 3.5))
        filt += amp * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / sig**2)
    filt = filt.astype(np.float32)
    noise = rng.uniform(0.5, 2.5, (ny, nx)).astype(np.float32)
    # Mask a few pixels
    noise[rng.random((ny, nx)) < 0.05] = 0.0
    depth = float(rng.choice([1.0, 2.0, 3.5]))
    minarea = int(rng.choice([1, 3, 5]))

    got_lab, got_peaks, got_host = det.segment(filt, noise, 2.5, depth=depth, minarea=minarea)
    ref_lab, ref_peaks, ref_host = _ref_segment_persistence(
        filt, noise, 2.5, depth=depth, minarea=minarea
    )
    np.testing.assert_array_equal(got_lab, ref_lab)
    np.testing.assert_array_equal(got_peaks, ref_peaks)
    np.testing.assert_array_equal(got_host, ref_host)


def test_segment_multilevel_hierarchy_and_exact_saddle_boundary():
    """Verify 3-level nested peak absorption with spatially varying noise and exact saddle boundary."""
    # 3 peaks along row 5: P0=50 (col 3), P1=20 (col 10, high noise=5 -> thresh=10),
    # P2=19.5 (col 17, low noise=0.5 -> thresh=1).
    # P1 & P2 meet at saddle s12=17.0 (prominence(P2)=2.5 >= 1.0 -> P2 survives!).
    # Then group(P1, P2) meets P0 at saddle s01=15.0 (prominence(P1)=5.0 < 10.0 -> P1 absorbed into P0,
    # while P2 remains independent with host=P0!).
    filt = np.zeros((11, 23), np.float32)
    noise = np.ones((11, 23), np.float32)
    # Fill 3-row strip so each object has area >= 3
    for r in (4, 5, 6):
        profile = np.array([
            0, 0, 40, 50, 40, 25, 16, 15.0, 16.5, 18.5, 20.0, 19.0, 18.0, 17.0, 18.2, 18.8, 19.2, 19.5, 18.5, 17.5, 0, 0, 0
        ], dtype=np.float32)
        # Slightly perturb off-center rows so values are distinct
        filt[r] = profile - abs(r - 5) * 0.25
    noise[5, 10] = 5.0
    noise[5, 17] = 0.5

    # nsigma=3.0 keeps (5, 10) above threshold (3*5=15 < 20) while depth*5=10 absorbs P1 at saddle 15.
    got_lab, got_peaks, got_host = det.segment(filt, noise, 3.0, depth=2.0, minarea=3)
    ref_lab, ref_peaks, ref_host = _ref_segment_persistence(filt, noise, 3.0, depth=2.0, minarea=3)
    np.testing.assert_array_equal(got_lab, ref_lab)
    np.testing.assert_array_equal(got_peaks, ref_peaks)
    np.testing.assert_array_equal(got_host, ref_host)
    assert len(got_peaks) == 2
    np.testing.assert_array_equal(got_peaks, [[5, 3], [5, 17]])
    np.testing.assert_array_equal(got_host, [0, 0])

    # Exact saddle boundary test: high - value == depth * noise -> NOT absorbed (< is strict)
    line = np.zeros((5, 15), np.float32)
    line[1:4, 2:13] = 10.0
    line[2, 4] = 20.0
    line[2, 10] = 14.0
    # Make neighbors monotonically decreasing toward exact saddle 10.0 at col 7
    line[2, 5] = 16.0
    line[2, 6] = 12.0
    line[2, 8] = 11.5
    line[2, 9] = 13.0
    n1 = np.ones_like(line)
    # high(P1) - saddle = 14.0 - 10.0 = 4.0; depth = 4.0 -> 4.0 < 4.0 is False -> 2 objects!
    _, p_eq, _ = det.segment(line, n1, 5.0, depth=4.0, minarea=3)
    _, p_gt, _ = det.segment(line, n1, 5.0, depth=4.0001, minarea=3)
    assert len(p_eq) == 2
    assert len(p_gt) == 1


# --------------------------------------------------------------------------- #
# Kernel 4: wings & analytical Moffat formula
# --------------------------------------------------------------------------- #


def test_wings_matches_analytical_moffat_formula():
    """Verify wings() against the exact analytical elliptical Moffat formula."""
    ny, nx = 160, 160
    yy, xx = np.mgrid[:ny, :nx]
    labels = np.zeros((ny, nx), np.int32)
    # Object 1: filled ellipse centered at (80, 80) with semi-axes a=24 (x), b=12 (y)
    ell = ((xx - 80) / 24.0) ** 2 + ((yy - 80) / 12.0) ** 2 <= 1.0
    labels[ell] = 1
    # Object 2: small footprint at (80, 128) (along major axis, 2*a away -> r2 ≈ 4)
    labels[79:82, 127:130] = 2
    # Object 3: small footprint at (104, 80) (along minor axis, 2*b away -> r2 ≈ 4)
    labels[103:106, 79:82] = 3
    peaks = np.array([[80, 80], [80, 128], [104, 80]])
    height = np.array([1000.0, 20.0, 20.0])
    threshold = np.array([10.0, 10.0, 10.0])
    beta = 2.0

    got = det.wings(labels, peaks, height, threshold, beta=beta)
    assert got[0] == 0.0  # brightest gets no wing from fainter objects
    # Compute exact discrete moments of object 1 and evaluate Moffat formula
    ys, xs = np.nonzero(labels == 1)
    cy, cx = ys.mean(), xs.mean()
    m_yy = np.mean((ys - cy) ** 2) + 1.0 / 12.0
    m_xx = np.mean((xs - cx) ** 2) + 1.0 / 12.0
    m_xy = np.mean((ys - cy) * (xs - cx))
    det_m = m_yy * m_xx - m_xy**2
    slope = (height[0] / threshold[0]) ** (1.0 / beta) - 1.0
    for k in (1, 2):
        dy, dx = peaks[k, 0] - cy, peaks[k, 1] - cx
        r2 = (m_yy * dx * dx + m_xx * dy * dy - 2 * m_xy * dx * dy) / (4 * det_m)
        expected = height[0] * (1.0 + slope * r2) ** (-beta)
        assert got[k] == pytest.approx(expected, rel=1e-6)
    # By elliptical scaling, both objects at 2*a and 2*b must receive nearly identical wing light!
    assert got[1] == pytest.approx(got[2], rel=0.05)


# --------------------------------------------------------------------------- #
# Kernel 5: _moments, _kron, _half_light, _windowed, _fwhm, measure
# --------------------------------------------------------------------------- #


def test_measure_analytical_2d_gaussian():
    """Verify centroids, second moments, FLUX_AUTO, FLUX_RADIUS, FWHM_IMAGE, FLUX_WIN on an
    exact noiseless analytical 2D Gaussian."""
    ny, nx = 101, 101
    yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
    cy, cx = 50.3, 48.7
    sigma = 3.0
    flux_true = 10000.0
    # Normalized continuous 2D Gaussian sampled on pixels (sigma=3 >> 1 px so discrete ≈ exact)
    img = (
        flux_true
        / (2.0 * np.pi * sigma**2)
        * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / sigma**2)
    ).astype(np.float32)
    var = np.full_like(img, 1.0)
    labels = (img > 0.01 * img.max()).astype(np.int32)
    cat = det.measure(img, var, labels, np.zeros(1), img, gain=0.0)

    m = labels == 1
    w64 = img[m].astype(np.float64)
    cx_iso = float(np.sum(xx[m] * w64) / np.sum(w64))
    cy_iso = float(np.sum(yy[m] * w64) / np.sum(w64))
    assert cat["X_IMAGE"][0] - 1.0 == pytest.approx(cx_iso, abs=1e-6)
    assert cat["Y_IMAGE"][0] - 1.0 == pytest.approx(cy_iso, abs=1e-6)
    assert cat["X_IMAGE"][0] - 1.0 == pytest.approx(cx, abs=5e-3)
    assert cat["Y_IMAGE"][0] - 1.0 == pytest.approx(cy, abs=5e-3)
    assert cat["XWIN_IMAGE"][0] - 1.0 == pytest.approx(cx, abs=1e-3)
    assert cat["YWIN_IMAGE"][0] - 1.0 == pytest.approx(cy, abs=1e-3)
    # Half-light radius of circular 2D Gaussian: sigma * sqrt(2 ln 2)
    hlr_true = sigma * math.sqrt(2.0 * math.log(2.0))
    assert cat["FLUX_RADIUS"][0] == pytest.approx(hlr_true, rel=0.015)
    # FWHM of 2D Gaussian: 2 * sqrt(2 ln 2) * sigma (minus tiny 1/(4*fwhm) pixel-box correction)
    fwhm_true = 2.0 * hlr_true
    assert cat["FWHM_IMAGE"][0] == pytest.approx(fwhm_true - 1.0 / (4.0 * fwhm_true), rel=0.01)
    # Windowed moments with sigma_win ≈ sigma -> variance ≈ sigma^2 / 2
    assert cat["X2WIN_IMAGE"][0] == pytest.approx(0.5 * sigma**2, rel=0.03)
    assert cat["Y2WIN_IMAGE"][0] == pytest.approx(0.5 * sigma**2, rel=0.03)
    assert abs(cat["XYWIN_IMAGE"][0]) < 1e-3
    # Kron flux captures >99% of a Gaussian
    assert cat["FLUX_AUTO"][0] == pytest.approx(flux_true, rel=0.01)
    assert cat["FLAGS"][0] == 0
    assert cat["FLAGS_WIN"][0] == 0


# --------------------------------------------------------------------------- #
# Kernel 6: psf_filtered vs direct pixel-wise bilinear cross-correlation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n_grid,size,shape", [(1, 7, (25, 29)), (3, 9, (43, 51)), (4, 15, (64, 48))])
def test_psf_filtered_matches_direct_bilinear_cross_correlation(n_grid, size, shape):
    """Verify FFT cell-based psf_filtered matches exact pixel-wise bilinear PSF cross-correlation."""
    ny, nx = shape
    rng = np.random.default_rng(77 + n_grid)
    xs = (np.arange(n_grid) + 0.5) * nx / n_grid
    ys = (np.arange(n_grid) + 0.5) * ny / n_grid
    X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
    # Asymmetric spatially varying PSFs (shifted + tilted Gaussians)
    p_side = max(size, 15)
    c = p_side // 2
    yy, xx = np.mgrid[-c : c + 1, -c : c + 1].astype(np.float64)
    psfs = []
    for x, y in zip(X, Y):
        dx = 0.8 * (x / nx - 0.5)
        dy = -0.6 * (y / ny - 0.5)
        sx = 1.5 + 0.8 * (x / nx)
        sy = 2.2 - 0.5 * (y / ny)
        p = np.exp(-0.5 * (((xx - dx) / sx) ** 2 + ((yy - dy) / sy) ** 2 + 0.3 * (xx - dx) * (yy - dy) / (sx * sy)))
        psfs.append(p / p.sum())
    psfs = np.array(psfs)
    n_exp = np.full(len(X), 2, dtype=int)
    if len(X) > 1:
        psfs[0] = np.nan
        n_exp[0] = 0
    grid = dict(x=X, y=Y, psf=psfs, n_exp=n_exp)

    img = rng.normal(0.0, 2.0, (ny, nx)).astype(np.float32)
    wt = np.ones((ny, nx), dtype=np.float32)
    wt[ny // 2, :] = 0.0
    img[ny // 2, :] = 1e6
    wt[3, 5] = 0.0
    img[3, 5] = np.nan

    got = pf.psf_filtered(img, wt, grid, size=size)
    ref = _ref_psf_filtered_direct(img, wt, grid, size=size)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=2e-5)


# --------------------------------------------------------------------------- #
# Kernel 7: to_tile_grid & _to_tile_grid_flux under rotation/reflection/shear/scale
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "rot_deg,flip_x,scale_ratio,shear",
    [
        (0.0, False, 1.0, (0.0, 0.0)),
        (33.0, False, 1.0, (0.0, 0.0)),
        (127.0, True, 1.0, (0.0, 0.0)),
        (60.0, False, 1.4, (0.0, 0.0)),
        (-40.0, True, 0.75, (0.08, -0.05)),
    ],
)
def test_to_tile_grid_flux_and_covariance_conservation(rot_deg, flip_x, scale_ratio, shear):
    """_to_tile_grid_flux must conserve total flux and transform 2nd moments by a^{-1} Sigma a^{-T}."""
    s_in = 41
    c = (s_in - 1) / 2.0
    yy, xx = np.mgrid[:s_in, :s_in].astype(np.float64) - c
    # Anisotropic 2D Gaussian in CCD coordinates with known covariance Sigma_c
    cov_c = np.array([[6.5, 1.4], [1.4, 4.0]])
    inv_c = np.linalg.inv(cov_c)
    q = inv_c[0, 0] * xx**2 + 2 * inv_c[0, 1] * xx * yy + inv_c[1, 1] * yy**2
    stamp = np.exp(-0.5 * q)
    stamp /= stamp.sum()

    w_tile = _make_wcs(scale_arcsec=0.187, rot_deg=0.0, flip_x=False)
    w_ccd = _make_wcs(
        scale_arcsec=0.187 * scale_ratio, rot_deg=rot_deg, flip_x=flip_x, shear=shear
    )
    jt = pf.jacobians_batch(w_tile, [500.0], [500.0])[0]
    jc = pf.jacobians_batch(w_ccd, [500.0], [500.0])[0]

    res_flux = pf._to_tile_grid_flux(stamp, jc, jt, size=45)
    assert res_flux.sum() == pytest.approx(1.0, rel=1e-3)

    # Check transformed covariance matrix in tile coordinates: Sigma_t = a^{-1} Sigma_c a^{-T}
    a = np.linalg.solve(jc, jt)
    a_inv = np.linalg.inv(a)
    cov_t_expected = a_inv @ cov_c @ a_inv.T

    c_out = (45 - 1) / 2.0
    ty, tx = np.mgrid[:45, :45].astype(np.float64) - c_out
    w_sum = res_flux.sum()
    cov_t_got = np.array([
        [np.sum(res_flux * tx * tx) / w_sum, np.sum(res_flux * tx * ty) / w_sum],
        [np.sum(res_flux * tx * ty) / w_sum, np.sum(res_flux * ty * ty) / w_sum],
    ])
    np.testing.assert_allclose(cov_t_got, cov_t_expected, rtol=2e-2, atol=2e-2)


# --------------------------------------------------------------------------- #
# Kernel 8: solve_coadd_exposure_weights & coadd_r_psfs edge cases
# --------------------------------------------------------------------------- #


def test_solve_weights_collinear_footprints_and_coadd_r_psfs_nan_coords():
    """Collinear exposures split by 1/FSCALE prior; coadd_r_psfs handles NaN object coords."""
    w_tile = _make_wcs()
    ny, nx = 200, 200
    tile_wt = np.full((ny, nx), 3.0, dtype=np.float32)
    # Two exposures covering the exact same footprint -> rank=1, collinear!
    ccds = [
        dict(exp="e0", ccd=0, wcs=w_tile, shape=(ny, nx), psf_path="a", fscale=0.5),
        dict(exp="e1", ccd=0, wcs=w_tile, shape=(ny, nx), psf_path="b", fscale=1.0),
    ]
    solved, info = pf.solve_coadd_exposure_weights(w_tile, tile_wt, ccds, n_grid=32)
    assert info["rank"] == 1
    assert solved["e0"] + solved["e1"] == pytest.approx(3.0, rel=1e-3)
    # Ridge splits proportionally to 1/fscale: e0 / e1 ≈ 2.0
    assert solved["e0"] / solved["e1"] == pytest.approx(2.0, rel=1e-2)

    # coadd_r_psfs with mixed NaN and finite coordinates
    c = 15
    yy, xx = np.mgrid[-c : c + 1, -c : c + 1]
    p0 = np.exp(-0.5 * (xx**2 + yy**2) / 2.0**2)
    p0 /= p0.sum()
    res = pf.coadd_r_psfs(
        w_tile,
        (ny, nx),
        tile_wt,
        ccds,
        np.array([np.nan, 100.0, 110.0]),
        np.array([np.nan, 100.0, 110.0]),
        size=25,
        wing=False,
        eval_psf=lambda path, pos, **kw: np.repeat(p0[None], len(pos), axis=0),
    )
    assert res is not None
    assert np.isfinite(res["psf"]).all()
    assert len(res["index"]) == 3

    # All-NaN object positions return None cleanly
    res_all_nan = pf.coadd_r_psfs(
        w_tile,
        (ny, nx),
        tile_wt,
        ccds,
        np.array([np.nan, np.nan]),
        np.array([np.nan, np.nan]),
        size=25,
        wing=False,
        eval_psf=lambda path, pos, **kw: np.repeat(p0[None], len(pos), axis=0),
    )
    assert res_all_nan is None


# --------------------------------------------------------------------------- #
# Kernel 9: geometry.ccd_candidate_mask RA=0/360 wrap & poles
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("crval", [(0.0, 0.0), (359.98, -10.0), (120.0, 89.8), (45.0, -89.8)])
def test_ccd_candidate_mask_ra_wrap_and_poles(crval):
    """Candidate mask must be a strict superset of interior CCD points across RA=0/360 and poles."""
    w = _make_wcs(crval=crval, scale_arcsec=0.5)
    ccd_size = [0, 1000, 0, 1000]
    # Sample interior + corners + far points
    gx, gy = np.meshgrid(np.linspace(0, 1000, 11), np.linspace(0, 1000, 11))
    in_ra, in_dec = w.all_pix2world(gx.ravel(), gy.ravel(), 0)
    far_ra = (in_ra[:5] + 180.0) % 360.0
    far_dec = -in_dec[:5]
    ra = np.concatenate([in_ra, far_ra])
    dec = np.concatenate([in_dec, far_dec])
    trig = (np.radians(ra), np.sin(np.radians(dec)), np.cos(np.radians(dec)))

    m1 = geom.ccd_candidate_mask(w, ra, dec, ccd_size)
    m2 = geom.ccd_candidate_mask(w, ra, dec, ccd_size, _trig=trig)
    np.testing.assert_array_equal(m1, m2)
    assert m1[: len(in_ra)].all(), f"Dropped interior CCD points at crval={crval}"
    assert not m1[len(in_ra) :].any(), f"Accepted antipodal points at crval={crval}"


# --------------------------------------------------------------------------- #
# Property-based tests (Hypothesis & seeded invariants)
# --------------------------------------------------------------------------- #


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(0, 10000),
    alpha=st.floats(min_value=0.05, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_property_flux_scaling_equivariance(seed, alpha):
    """Scaling image by alpha and var by alpha^2 leaves footprints/centroids/sizes invariant
    and scales FLUX_AUTO and FLUX_WIN linearly by alpha."""
    rng = np.random.default_rng(seed)
    ny, nx = 64, 64
    yy, xx = np.mgrid[:ny, :nx]
    img = rng.normal(0.0, 1.0, (ny, nx)).astype(np.float64)
    img += 200.0 * np.exp(-0.5 * ((yy - 25.2) ** 2 + (xx - 30.7) ** 2) / 2.2**2)
    img += 120.0 * np.exp(-0.5 * ((yy - 42.1) ** 2 + (xx - 19.4) ** 2) / 1.8**2)
    var = np.ones((ny, nx), dtype=np.float64)

    def run(im, vr):
        f, n = det.smooth(im.astype(np.float32), vr.astype(np.float32), GAUSS7)
        lab, pks, lvl = det.detect(f, n, 4.0, minarea=3)
        cat = det.measure(im.astype(np.float32), vr.astype(np.float32), lab, lvl, np.maximum(f, 1e-6 * np.median(n)))
        return lab, pks, cat

    lab1, pks1, cat1 = run(img, var)
    lab2, pks2, cat2 = run(alpha * img, (alpha**2) * var)

    np.testing.assert_array_equal(lab1, lab2)
    np.testing.assert_array_equal(pks1, pks2)
    np.testing.assert_allclose(cat2["XWIN_IMAGE"], cat1["XWIN_IMAGE"], atol=1e-4)
    np.testing.assert_allclose(cat2["YWIN_IMAGE"], cat1["YWIN_IMAGE"], atol=1e-4)
    np.testing.assert_allclose(cat2["FLUX_RADIUS"], cat1["FLUX_RADIUS"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cat2["FWHM_IMAGE"], cat1["FWHM_IMAGE"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cat2["FLUX_AUTO"], alpha * cat1["FLUX_AUTO"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cat2["FLUX_WIN"], alpha * cat1["FLUX_WIN"], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(cat2["FLAGS"], cat1["FLAGS"])


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(0, 10000),
    turn_idx=st.integers(0, 3),
)
def test_property_dihedral_equivariance_with_quantized_plateaus(seed, turn_idx):
    """Quantized images with ties/plateaus still satisfy rotation/flip equivariance in segment."""
    turns = [np.fliplr, np.flipud, np.transpose, np.rot90]
    turn = turns[turn_idx]
    rng = np.random.default_rng(seed)
    ny, nx = 32, 32
    yy, xx = np.mgrid[:ny, :nx]
    # Distinct peak heights on an integer-quantized background/plateaus
    raw = np.zeros((ny, nx), dtype=np.float64)
    for k, amp in enumerate((25.0, 19.0, 14.0, 11.0)):
        cy, cx = rng.uniform(5, ny - 6), rng.uniform(5, nx - 6)
        raw += amp * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / rng.uniform(1.5, 3.0) ** 2)
    # Quantize to integers so many flat ties exist!
    quant = np.floor(raw).astype(np.float32)
    # Ensure distinct global peaks so mirror-identical peaks don't create an unbreakable tie
    noise = np.ones((ny, nx), dtype=np.float32)

    lab0, p0, _ = det.segment(quant, noise, 3.0, depth=2.0, minarea=3)
    lab1, p1, _ = det.segment(turn(quant), turn(noise), 3.0, depth=2.0, minarea=3)
    assert len(p0) == len(p1)
    # Check bijection of footprints whenever all peaks have distinct heights
    h0 = quant[tuple(p0.T)] if len(p0) else np.array([])
    if len(np.unique(h0)) == len(h0):
        pairs = np.unique(
            np.column_stack([turn(lab0).ravel(), lab1.ravel()]), axis=0
        )
        assert len(pairs) == len(np.unique(lab0)) == len(np.unique(lab1))


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(0, 10000),
    shift_y=st.integers(-5, 5),
    shift_x=st.integers(-5, 5),
)
def test_property_translation_and_mask_invariance(seed, shift_y, shift_x):
    """Interior isolated sources shift identically under translation; masked values have zero effect."""
    rng = np.random.default_rng(seed)
    ny, nx = 64, 64
    yy, xx = np.mgrid[:ny, :nx]
    base = rng.normal(0.0, 1.0, (ny, nx)).astype(np.float32)
    cy, cx = 32.3, 31.7
    base += (180.0 * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / 2.0**2)).astype(np.float32)
    var = np.ones_like(base)

    # Translation check (rolling interior image)
    shifted = np.roll(base, (shift_y, shift_x), axis=(0, 1))
    f0, n0 = det.smooth(base, var, GAUSS7)
    l0, p0, u0 = det.detect(f0, n0, 5.0, minarea=3)
    c0 = det.measure(base, var, l0, u0, np.maximum(f0, 1e-6))

    f1, n1 = det.smooth(shifted, var, GAUSS7)
    l1, p1, u1 = det.detect(f1, n1, 5.0, minarea=3)
    c1 = det.measure(shifted, var, l1, u1, np.maximum(f1, 1e-6))

    assert len(p0) == 1 and len(p1) == 1
    assert c1["XWIN_IMAGE"][0] == pytest.approx(c0["XWIN_IMAGE"][0] + shift_x, abs=1e-4)
    assert c1["YWIN_IMAGE"][0] == pytest.approx(c0["YWIN_IMAGE"][0] + shift_y, abs=1e-4)
    assert c1["FLUX_AUTO"][0] == pytest.approx(c0["FLUX_AUTO"][0], rel=1e-4)

    # Mask invariance: arbitrary garbage on masked pixels changes nothing
    var_m = var.copy()
    var_m[10:15, 10:15] = np.inf
    im_a = base.copy()
    im_b = base.copy()
    im_a[10:15, 10:15] = 0.0
    im_b[10:15, 10:15] = np.nan
    fa, na = det.smooth(im_a, var_m, GAUSS7)
    fb, nb = det.smooth(im_b, var_m, GAUSS7)
    np.testing.assert_array_equal(fa, fb)
    np.testing.assert_array_equal(na, nb)
