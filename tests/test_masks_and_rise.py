"""Tests for inverse-variance masks-as-weights filtering and mask-aware halo contrast (rise)."""

import numpy as np
import pytest
from scipy import ndimage

from sourcier import core, psf_filter as pf

GAUSS7 = np.exp(
    -0.5 * np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 1.3**2
)
GAUSS7 /= GAUSS7.sum()


def _gauss_psf(size, sigma, g1=0.0, g2=0.0):
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(float)
    a = 1.0 - g1
    b = 1.0 + g1
    c = -g2
    r2 = (a * x * x + b * y * y + 2.0 * c * x * y) / (sigma * sigma * (1.0 - g1 * g1 - g2 * g2))
    ker = np.exp(-0.5 * r2)
    return (ker / ker.sum()).astype(np.float64)


def _uniform_grid(ny, nx, psf, n_grid=4):
    xs = (np.arange(n_grid) + 0.5) * nx / n_grid
    ys = (np.arange(n_grid) + 0.5) * ny / n_grid
    X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
    return dict(
        x=X,
        y=Y,
        psf=np.repeat(psf[None, ...], len(X), axis=0),
        n_exp=np.full(len(X), 4, dtype=int),
    )


def test_smooth_inverse_variance_exact_calibration_across_masks_and_steps():
    """S/N = filt / noise has unit variance everywhere: interior, mask edges, and 10x weight steps."""
    rng = np.random.default_rng(42)
    ny, nx = 512, 512
    var = np.full((ny, nx), 4.0, dtype=np.float32)
    var[:, 256:] = 40.0  # 10x variance step (exposure boundary)
    var[:, 120:124] = np.inf  # 4-px masked column
    var[200:260, 200:260] = np.inf  # bright-star mask box
    var[380:381, :] = np.inf  # 1-px masked row
    good = np.isfinite(var)
    img = np.where(good, rng.normal(0.0, np.sqrt(np.where(good, var, 1.0))), 1e7).astype(np.float32)

    filt, noise = core.smooth(img, var, GAUSS7)
    snr = filt[good] / noise[good]
    assert np.isfinite(snr).all()
    assert abs(snr.mean()) < 0.03
    assert snr.std() == pytest.approx(1.0, abs=0.02)

    # Specifically test pixels right beside the masked box and along the 10x weight step
    dist_mask = ndimage.distance_transform_edt(good)
    edge = good & (dist_mask <= 2.5)
    assert (filt[edge] / noise[edge]).std() == pytest.approx(1.0, abs=0.04)

    step = good & (np.abs(np.arange(nx)[None, :] - 256) <= 2) & (dist_mask > 4)
    assert (filt[step] / noise[step]).std() == pytest.approx(1.0, abs=0.04)

    # Verify exact match to analytical inverse-variance formula on a direct reference
    w = np.where(good, 1.0 / np.where(good, var, 1.0), 0.0)
    ref_num = ndimage.convolve(np.where(good, w * img, 0.0), GAUSS7, mode="constant", cval=0.0)
    ref_w = ndimage.convolve(w, GAUSS7, mode="constant", cval=0.0)
    ref_v = ndimage.convolve(w, GAUSS7**2, mode="constant", cval=0.0)
    np.testing.assert_allclose(filt[good], ref_num[good] / ref_w[good], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(noise[good], np.sqrt(ref_v[good]) / ref_w[good], atol=1e-4, rtol=1e-4)


def test_smooth_beats_unweighted_snr_at_weight_step():
    """On a 10x weight step, inverse-variance smooth achieves strictly higher source S/N than unweighted."""
    ny, nx = 64, 64
    var = np.full((ny, nx), 1.0, dtype=np.float32)
    var[:, 32:] = 16.0  # 16x variance step right through source center
    y, x = np.mgrid[:ny, :nx]
    src = 20.0 * np.exp(-0.5 * ((x - 32) ** 2 + (y - 32) ** 2) / 1.3**2)

    filt, noise = core.smooth(src.astype(np.float32), var, GAUSS7)
    snr_iv = filt[32, 32] / noise[32, 32]

    # Compare to unweighted convolution variance (sum K^2 * var)
    unw_num = ndimage.convolve(src, GAUSS7, mode="constant", cval=0.0)[32, 32]
    unw_sig = np.sqrt(ndimage.convolve(var, GAUSS7**2, mode="constant", cval=0.0)[32, 32])
    snr_unw = unw_num / unw_sig
    assert snr_iv > 1.35 * snr_unw


def test_psf_filtered_inverse_variance_snr_and_mask_guard():
    """psf_filtered(return_noise=True) gives std(S/sigma)=1.000 right up to masks, edges, weight steps, and PSF jumps."""
    rng = np.random.default_rng(7)
    ny, nx = 512, 512
    # Spatially varying PSF with a 2x FWHM jump between left and right halves
    xs = (np.arange(4) + 0.5) * nx / 4
    ys = (np.arange(4) + 0.5) * ny / 4
    X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
    psfs = np.array([
        _gauss_psf(25, sigma=1.4 if x < nx / 2 else 2.8, g1=0.10 if x < nx / 2 else -0.10)
        for x in X
    ])
    grid = dict(x=X, y=Y, psf=psfs, n_exp=np.full(len(X), 3, dtype=int))

    weight = np.full((ny, nx), 0.25, dtype=np.float32)  # var = 4
    weight[:, 256:] = 0.04  # var = 25 (6.25x weight step)
    weight[:, 100:106] = 0.0  # masked column
    weight[300:360, 300:360] = 0.0  # star mask
    good = weight > 0
    img = np.where(good, rng.normal(0.0, 1.0 / np.sqrt(np.where(good, weight, 1.0))), np.nan).astype(np.float32)

    filt, noise = pf.psf_filtered(img, weight, grid, size=15, return_noise=True)
    assert np.isfinite(filt).all() and np.isfinite(noise).all()

    snr = filt[good] / noise[good]
    assert abs(snr.mean()) < 0.03
    assert snr.std() == pytest.approx(1.0, abs=0.02)

    # Check calibration right at mask boundaries, image border, and the PSF/weight transition
    # (1) Direct exact pixel-by-pixel check against analytical sum(w*I*K_p)/(w*K_p) and sqrt(w*K_p^2)/(w*K_p)
    dist_mask = ndimage.distance_transform_edt(good)
    wx = pf._hat(np.unique(X), nx)
    wy = pf._hat(np.unique(Y), ny)
    ker15 = psfs[:, 12 - 7 : 12 + 8, 12 - 7 : 12 + 8]
    ker15 = ker15 / ker15.sum(axis=(1, 2), keepdims=True)
    ker_grid = np.empty((4, 4, 15, 15))
    ker_grid[np.searchsorted(np.unique(Y), Y), np.searchsorted(np.unique(X), X)] = ker15
    edge_pts = np.argwhere(good & (dist_mask <= 3.0))[::15][:80]
    trans_pts = np.argwhere(good & (np.abs(np.arange(nx)[None, :] - 256) <= 10))[::40][:40]
    for r, c in np.vstack([edge_pts, trans_pts]):
        K = np.zeros((15, 15))
        for j in range(4):
            if wy[j, r] == 0:
                continue
            for i in range(4):
                if wx[i, c] == 0:
                    continue
                K += wy[j, r] * wx[i, c] * ker_grid[j, i]
        r0, r1 = max(r - 7, 0), min(r + 8, ny)
        c0, c1 = max(c - 7, 0), min(c + 8, nx)
        k_sl = K[r0 - (r - 7) : r1 - (r - 7), c0 - (c - 7) : c1 - (c - 7)]
        w_sl = np.where(good[r0:r1, c0:c1], weight[r0:r1, c0:c1], 0.0).astype(float)
        i_sl = np.where(good[r0:r1, c0:c1], img[r0:r1, c0:c1], 0.0).astype(float)
        wsum = float(np.sum(w_sl * k_sl))
        ref_f = float(np.sum(w_sl * i_sl * k_sl)) / wsum
        ref_n = float(np.sqrt(np.sum(w_sl * k_sl * k_sl))) / wsum
        assert filt[r, c] == pytest.approx(ref_f, abs=1e-4, rel=1e-4)
        assert noise[r, c] == pytest.approx(ref_n, abs=1e-4, rel=1e-4)

    # (2) Empirical S/N variance across transitions & near masks (averaged over 12 realizations)
    near_mask = good & (dist_mask <= 3.0)
    transition = good & (np.abs(np.arange(nx)[None, :] - 256) <= 10)
    var_near = []
    var_trans = []
    for seed in range(12):
        r_mc = np.random.default_rng(100 + seed)
        im_mc = np.where(
            good,
            r_mc.normal(0.0, 1.0 / np.sqrt(np.where(good, weight, 1.0))),
            np.nan,
        ).astype(np.float32)
        f_mc, n_mc = pf.psf_filtered(im_mc, weight, grid, size=15, return_noise=True)
        var_near.append(float(np.mean((f_mc[near_mask] / n_mc[near_mask]) ** 2)))
        var_trans.append(float(np.mean((f_mc[transition] / n_mc[transition]) ** 2)))
    assert np.sqrt(np.mean(var_near)) == pytest.approx(1.0, abs=0.025)
    assert np.sqrt(np.mean(var_trans)) == pytest.approx(1.0, abs=0.025)

    # Constant background B=500 must NOT droop near mask edges or tile borders
    flat = np.where(good, 500.0, -9999.0).astype(np.float32)
    f_flat = pf.psf_filtered(flat, weight, grid, size=15)
    np.testing.assert_allclose(f_flat[good], 500.0, rtol=1e-5, atol=1e-3)

    # Masked-pixel peak guard: star right next to a mask never peaks inside the mask
    y, x = np.mgrid[:128, :128]
    star = (1000.0 * np.exp(-0.5 * ((x - 60) ** 2 + (y - 60) ** 2) / 1.8**2)).astype(np.float32)
    w_star = np.ones((128, 128), dtype=np.float32)
    w_star[:, 61:] = 0.0
    g_small = _uniform_grid(128, 128, _gauss_psf(25, sigma=1.8), n_grid=2)
    fs, ns = pf.psf_filtered(star, w_star, g_small, size=15, return_noise=True)
    peak_y, peak_x = np.unravel_index(np.argmax(fs), fs.shape)
    assert w_star[peak_y, peak_x] > 0
    # Unattenuated flux at the edge pixel (60, 60): inverse-variance normalization
    # over the unmasked half-plane avoids the ~2x flux drop of zero-filling,
    # matching the exact analytical half-plane weighted average.
    ker_s = _gauss_psf(25, sigma=1.8)[5:20, 5:20]
    ker_s /= ker_s.sum()
    star_sl = star[60 - 7 : 60 + 8, 60 - 7 : 60 + 8].astype(float)
    w_sl = w_star[60 - 7 : 60 + 8, 60 - 7 : 60 + 8].astype(float)
    ref_edge = float(np.sum(w_sl * star_sl * ker_s) / np.sum(w_sl * ker_s))
    assert fs[60, 60] == pytest.approx(ref_edge, rel=1e-4)
    fs_clean, _ = pf.psf_filtered(star, np.ones_like(w_star), g_small, size=15, return_noise=True)
    assert fs[60, 60] > fs_clean[60, 60]


def test_rise_linear_gradient_cancellation_mask_invariance_and_d4_symmetry():
    """rise() cancels linear slopes exactly, ignores masked pixels, and is D4 rotation/flip invariant."""
    ny, nx = 80, 80
    y, x = np.mgrid[:ny, :nx].astype(float)
    # Steep linear halo gradient + a 6-sigma compact peak at (40, 40)
    slope = 100.0 + 3.5 * (x - 40.0) - 2.2 * (y - 40.0)
    noise = np.full((ny, nx), 2.0, dtype=np.float64)
    img = slope.copy()
    img[40, 40] += 12.0  # +6 sigma above local halo plane

    # Pure plane with no mask -> exact rise = 6.0000
    r0 = core.rise(img, noise, [40], [40], 5.0, 9.0)
    assert r0[0] == pytest.approx(6.0, abs=1e-12)

    # Mask one whole quadrant of the ring -> opposite pairs exclude it, linear slope STILL cancels!
    noise_m = noise.copy()
    img_m = img.copy()
    noise_m[43:52, 43:52] = 0.0
    img_m[43:52, 43:52] = 1e9  # garbage inside mask must have zero effect
    r_m = core.rise(img_m, noise_m, [40], [40], 5.0, 9.0)
    assert r_m[0] == pytest.approx(6.0, abs=1e-12)

    # Compare against independent NumPy reference on noisy masked image
    rng = np.random.default_rng(19)
    noisy = slope + rng.normal(0.0, 2.0, (ny, nx))
    noisy[40, 40] += 14.0
    noise_rand = np.where(rng.random((ny, nx)) > 0.15, 2.0, 0.0)
    noise_rand[40, 40] = 2.0
    pts_y = np.array([40, 10, 0, 79, 25])
    pts_x = np.array([40, 10, 0, 79, 60])
    got = core.rise(noisy, noise_rand, pts_y, pts_x, 5.0, 9.0)

    # Reference implementation matching ShapePipe's per_image_detection.rise
    h = 9
    dy, dx = np.mgrid[0 : h + 1, -h : h + 1]
    rr = np.hypot(dy, dx)
    half = (rr >= 5.0) & (rr <= 9.0) & ((dy > 0) | (dx > 0))
    dy, dx = dy[half], dx[half]
    padded = np.pad(np.where(noise_rand > 0, noisy, np.nan), h, constant_values=np.nan)
    pairs = 0.5 * (
        padded[pts_y[:, None] + h + dy, pts_x[:, None] + h + dx]
        + padded[pts_y[:, None] + h - dy, pts_x[:, None] + h - dx]
    )
    bg = np.array([
        float(np.nanmedian(row)) if np.isfinite(row).any() else 0.0
        for row in pairs
    ])
    ref = np.where(
        noise_rand[pts_y, pts_x] > 0,
        (noisy[pts_y, pts_x] - bg) / np.where(noise_rand[pts_y, pts_x] > 0, noise_rand[pts_y, pts_x], 1.0),
        0.0,
    )
    np.testing.assert_allclose(got, ref, atol=1e-12)

    # Exact D4 symmetry (transpose, flips, 90-deg rotations)
    base = core.rise(noisy, noise_rand, [25], [60], 5.0, 9.0)[0]
    assert core.rise(noisy.T, noise_rand.T, [60], [25], 5.0, 9.0)[0] == pytest.approx(base, abs=1e-13)
    assert core.rise(np.flipud(noisy), np.flipud(noise_rand), [ny - 1 - 25], [60], 5.0, 9.0)[0] == pytest.approx(base, abs=1e-13)
    assert core.rise(np.rot90(noisy), np.rot90(noise_rand), [nx - 1 - 60], [25], 5.0, 9.0)[0] == pytest.approx(base, abs=1e-13)


def test_detect_rise_cuts_disconnected_halo_noise_and_keeps_real_galaxies():
    """On a broad star halo disconnected from the star core, rise_nsigma cuts halo noise peaks while keeping real compact galaxies."""
    rng = np.random.default_rng(12)
    side = 300
    y, x = np.mgrid[:side, :side].astype(np.float32)
    # Broad smooth halo sitting around 2.5-4.5 sigma above sky (e.g. outer wing of a bright star):
    # noise peaks on top of it cross the 4-sigma sky threshold as disconnected islands (host == self)
    # that _under cannot suppress.
    r2 = (y - 150.0) ** 2 + (x - 150.0) ** 2
    halo = 1.75 * np.exp(-0.5 * r2 / 140.0**2)
    var = np.full((side, side), 4.0, dtype=np.float32)
    img = (halo + rng.normal(0.0, 2.0, (side, side))).astype(np.float32)
    # Inject 6 real compact galaxies (~10 sigma above halo) at asymmetric positions
    # (none diametrically opposite across the center).
    gal_pos = np.array([
        [60.0, 85.0],
        [65.0, 215.0],
        [135.0, 65.0],
        [165.0, 235.0],
        [225.0, 105.0],
        [240.0, 195.0],
    ])
    for gy, gx in gal_pos:
        img += (10.0 * np.exp(-0.5 * ((y - gy) ** 2 + (x - gx) ** 2) / 1.8**2)).astype(np.float32)

    filt, noise = core.smooth(img, var, GAUSS7)
    _, peaks_no_rise, _ = core.detect(filt, noise, 4.0, minarea=5)
    _, peaks_rise, _ = core.detect(filt, noise, 4.0, minarea=5, rise_nsigma=4.0, rise_ring=(7, 11))

    # Without rise, disconnected halo noise spawns many false detections; rise cuts them while keeping all 6 galaxies
    assert len(peaks_no_rise) >= len(peaks_rise) + 40
    for gy, gx in gal_pos:
        d = np.hypot(peaks_rise[:, 0] - gy, peaks_rise[:, 1] - gx)
        assert d.min() < 2.0
    assert len(peaks_rise) <= len(gal_pos) + 3


def test_min_contrast_stops_bright_ridge_shredding_while_splitting_close_pairs():
    """min_contrast merges tiny noise ripples on bright ridges/spirals while keeping real close pairs split."""
    # 1. Bright ridge/spiral arm (flux ~ 4000, noise = 1) with 1% ripple (40 sigma > depth=2!)
    ridge = np.zeros((25, 45), dtype=np.float32)
    ridge[10:15, 5:40] = 4000.0
    ridge[12, 12] = 4500.0  # main bright core
    ridge[12, 28] = 4040.0  # 1% spiral-arm knot (40 sigma above saddle=4000, but only 1% contrast)
    noise = np.ones_like(ridge)

    _, p_no_c, _ = core.segment(ridge, noise, 5.0, depth=1.0, min_contrast=0.0)
    _, p_with_c, _ = core.segment(ridge, noise, 5.0, depth=1.0, min_contrast=0.05)
    assert len(p_no_c) == 2
    assert len(p_with_c) == 1

    # 2. Real close galaxy pair at 6-px separation (flux 120 and 60, saddle 35 -> 71% contrast!)
    y, x = np.mgrid[:40, :40].astype(np.float32)
    pair = (
        120.0 * np.exp(-0.5 * ((y - 20.0) ** 2 + (x - 17.0) ** 2) / 1.9**2)
        + 60.0 * np.exp(-0.5 * ((y - 20.0) ** 2 + (x - 23.0) ** 2) / 1.9**2)
    ).astype(np.float32)
    n_pair = np.full_like(pair, 2.0)
    _, p_pair_d2, _ = core.segment(pair, n_pair, 4.0, depth=2.0, min_contrast=0.0)
    _, p_pair_d1c, _ = core.segment(pair, n_pair, 4.0, depth=1.0, min_contrast=0.05)
    assert len(p_pair_d1c) == 2
    assert len(p_pair_d1c) >= len(p_pair_d2)
