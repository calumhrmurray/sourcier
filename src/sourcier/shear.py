"""Shear-invariant PSF homogenization and first-class metadetection.

Implements pure NumPy/SciPy Fourier-space PSF deconvolution, area-preserving
affine shear, isotropic Gaussian reconvolution, and exact 90-degree rotated
noise symmetrization (Sheldon & Huff 2017; Sheldon et al. 2020) without
requiring GalSim at runtime.

Two distinct physical regimes are exposed cleanly:
- :func:`homogenize_psf`: single-image isotropic PSF homogenization with
  isotropic correlated noise (eliminates isolated-galaxy PSF anisotropy
  selection bias in one pass).
- :func:`metadetect`: paired-shear detection across ``(noshear, 1p, 1m, 2p, 2m)``
  so the empirical selection and deblending response (:func:`shear_response`)
  cancels both PSF anisotropy and close-pair shear detection bias.
"""

import math

import numpy as np
from astropy.wcs import WCS
from scipy import ndimage
from scipy.fft import irfft2, next_fast_len, rfft2, rfftfreq, fftfreq

from . import choice
from . import core as detection
from . import image as image_mod

_DEFAULT_KERNEL = np.array([
    [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
    [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
    [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
    [0.068707, 0.296069, 0.710525, 0.951108, 0.710525, 0.296069, 0.068707],
    [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
    [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
    [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
], dtype=np.float32)
_DEFAULT_KERNEL /= _DEFAULT_KERNEL.sum()

ARMS = (
    ("noshear", 0.0, 0.0),
    ("1p", 1.0, 0.0),
    ("1m", -1.0, 0.0),
    ("2p", 0.0, 1.0),
    ("2m", 0.0, -1.0),
)


def _psf_moments(psf):
    """Iterative Gaussian-weighted second moments (Ixx, Iyy, Ixy) and major-axis sigma."""
    p = np.asarray(psf, dtype=np.float64)
    ny, nx = p.shape
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
    dy, dx = yy - cy, xx - cx
    sig_w = max(min(ny, nx) / 6.0, 1.5)
    for _ in range(8):
        w = np.exp(-0.5 * (dx * dx + dy * dy) / (sig_w * sig_w)) * np.maximum(p, 0.0)
        s = float(w.sum())
        if s <= 0:
            return 2.0, 2.0, 0.0, 1.5
        ixx = float(np.sum(w * dx * dx) / s)
        iyy = float(np.sum(w * dy * dy) / s)
        ixy = float(np.sum(w * dx * dy) / s)
        # Deconvolve window variance: 1/M_obs = 1/M_psf + 1/M_w -> M_psf = M_w*M_obs/(M_w - M_obs)
        mw = sig_w * sig_w
        trace = max(ixx + iyy, 0.1)
        sig_est = math.sqrt(max(0.5 * trace * mw / max(mw - 0.5 * trace, 0.15 * mw), 0.25))
        sig_w = max(1.2 * sig_est, 1.0)
    # Final adaptive estimate with matched circular Gaussian window
    mw = sig_w * sig_w
    w = np.exp(-0.5 * (dx * dx + dy * dy) / mw) * np.maximum(p, 0.0)
    s = float(w.sum())
    oxx = float(np.sum(w * dx * dx) / s)
    oyy = float(np.sum(w * dy * dy) / s)
    oxy = float(np.sum(w * dx * dy) / s)
    # Exact 2x2 matrix inversion M_psf = (M_obs^{-1} - M_w^{-1})^{-1}
    det = oxx * oyy - oxy * oxy
    if det > 1e-8:
        inv_xx = oyy / det - 1.0 / mw
        inv_yy = oxx / det - 1.0 / mw
        inv_xy = -oxy / det
        det_p = inv_xx * inv_yy - inv_xy * inv_xy
        if det_p > 1e-8 and inv_xx > 0 and inv_yy > 0:
            pxx = inv_yy / det_p
            pyy = inv_xx / det_p
            pxy = -inv_xy / det_p
            half_diff = math.hypot(0.5 * (pxx - pyy), pxy)
            sig_maj = math.sqrt(max(0.5 * (pxx + pyy) + half_diff, 0.25))
            return pxx, pyy, pxy, sig_maj
    sig_maj = math.sqrt(max(oxx + oyy, 0.5))
    return oxx, oyy, oxy, sig_maj


def default_target_sigma(psf, dilation=1.20):
    """Isotropic reconvolution Gaussian sigma [pixels] safely wider than ``psf``."""
    _, _, _, sig_maj = _psf_moments(psf)
    return float(dilation * sig_maj)


def _shear_matrix_xy(g1, g2):
    """Area-preserving 2x2 shear matrix A in (x, y) coordinates (det A == 1)."""
    norm = 1.0 / math.sqrt(max(1.0 - g1 * g1 - g2 * g2, 1e-12))
    return np.array([[1.0 + g1, g2], [g2, 1.0 - g1]], dtype=np.float64) * norm


def _embed_centered(stamp, fy, fx):
    """Place a centered 2D stamp onto an ``(fy, fx)`` grid with center at ``(0, 0)``."""
    s = np.asarray(stamp, dtype=np.float64)
    sy, sx = s.shape
    cy, cx = (sy - 1) // 2, (sx - 1) // 2
    grid = np.zeros((fy, fx), dtype=np.float64)
    rows = (np.arange(sy) - cy) % fy
    cols = (np.arange(sx) - cx) % fx
    grid[np.ix_(rows, cols)] = s
    return grid


def _transfer_rfft(psf, fy, fx, target_sigma, g1=0.0, g2=0.0, psf_floor=1e-3):
    """Fourier transfer function G_rec(A^{-T} q) / P(q) on the (fy, fx) rfft2 grid."""
    p = np.asarray(psf, dtype=np.float64)
    p = p / float(p.sum())
    p_hat = rfft2(_embed_centered(p, fy, fx))
    fy_arr = fftfreq(fy)[:, None]   # cycles / pixel along y
    fx_arr = rfftfreq(fx)[None, :]  # cycles / pixel along x
    # A^{-1} in (x, y) has g -> -g; A^{-T} == A^{-1} since A is symmetric.
    a_inv = _shear_matrix_xy(-g1, -g2)
    qx = a_inv[0, 0] * fx_arr + a_inv[0, 1] * fy_arr
    qy = a_inv[1, 0] * fx_arr + a_inv[1, 1] * fy_arr
    g_hat = np.exp(-2.0 * (math.pi * target_sigma) ** 2 * (qx * qx + qy * qy))
    abs_p = np.abs(p_hat)
    p0 = float(abs_p[0, 0]) if abs_p[0, 0] > 0 else 1.0
    # Smoothly damp only where PSF Fourier amplitude drops below psf_floor
    # (far beyond target_sigma's cutoff for any reasonable dilation >= 1.1).
    safe = abs_p > (psf_floor * p0)
    t_hat = np.zeros_like(p_hat)
    t_hat[safe] = g_hat[safe] / p_hat[safe]
    return t_hat


def _rfft_parseval_mean(power_rfft, fx):
    """Mean of |H(k)|^2 over the full (fy, fx) Fourier grid from an rfft2 array."""
    fy, nf = power_rfft.shape
    w = np.full(nf, 2.0, dtype=np.float64)
    w[0] = 1.0
    if fx % 2 == 0:
        w[-1] = 1.0
    return float(np.sum(power_rfft * w[None, :])) / float(fy * fx)


def _rot90_psf_for_comoving_fixnoise(psf, g1, g2):
    """Build the PSF stamp ``h(x) = P(R_90 A_g^2 x)`` so that filtering white
    noise with ``G_rec(A_g^{-T} q) / h_hat(q)`` and shearing by ``+g`` (co-moving
    with the signal image) yields the exact 90-degree-rotated noise power
    spectrum ``|G_rec(k) / P_hat(A_g^T R_90 k)|^2``."""
    p = np.asarray(psf, dtype=np.float64)
    p = p / float(p.sum())
    if g1 == 0.0 and g2 == 0.0:
        return np.rot90(p, -1)
    a_xy = _shear_matrix_xy(g1, g2)
    r90_xy = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    m_yx = swap @ (r90_xy @ a_xy @ a_xy) @ swap
    ny, nx = p.shape
    c = np.array([(ny - 1) / 2.0, (nx - 1) / 2.0], dtype=np.float64)
    offset = c - m_yx @ c
    out = ndimage.affine_transform(p, m_yx, offset=offset, order=5, mode="constant", cval=0.0)
    s = float(out.sum())
    return out / s if s > 0 else np.rot90(p, -1)


def _apply_deconv_and_shear(arr, t_hat, fy, fx, g1, g2, pad, *, noise_arr=None, t_hat_n=None):
    """Apply transfer ``t_hat`` (plus optional co-moving fixnoise ``t_hat_n``) in
    padded Fourier space, then a single exact affine shear ``(g1, g2)``."""
    ny, nx = arr.shape
    buf = np.zeros((fy, fx), dtype=np.float64)
    buf[pad : pad + ny, pad : pad + nx] = arr
    j_hat = rfft2(buf) * t_hat
    if noise_arr is not None and t_hat_n is not None:
        buf_n = np.zeros((fy, fx), dtype=np.float64)
        buf_n[pad : pad + ny, pad : pad + nx] = noise_arr
        j_hat = j_hat + rfft2(buf_n) * t_hat_n
    j_full = irfft2(j_hat, s=(fy, fx))
    # Crop with enough margin around the active image for the shear warp
    margin = min(pad, max(8, int(math.ceil(0.05 * max(ny, nx))) + 8))
    y0, x0 = pad - margin, pad - margin
    sub = j_full[y0 : pad + ny + margin, x0 : pad + nx + margin]
    if g1 == 0.0 and g2 == 0.0:
        return sub[margin : margin + ny, margin : margin + nx].astype(np.float32)
    # Real-space affine warp out[y, x] = sub[A_yx^{-1} (y - cy, x - cx) + (cy, cx)]
    # In (y, x) coordinates: A_yx = [[1-g1, g2], [g2, 1+g1]] / sqrt(1 - g^2),
    # so A_yx^{-1} has g -> -g: [[1+g1, -g2], [-g2, 1-g1]] / sqrt(1 - g^2).
    norm = 1.0 / math.sqrt(max(1.0 - g1 * g1 - g2 * g2, 1e-12))
    m_yx = np.array([[1.0 + g1, -g2], [-g2, 1.0 - g1]], dtype=np.float64) * norm
    center = np.array([(ny - 1) / 2.0 + margin, (nx - 1) / 2.0 + margin], dtype=np.float64)
    offset = center - m_yx @ center
    warped = ndimage.affine_transform(
        sub, m_yx, offset=offset, order=5, mode="constant", cval=0.0
    )
    return warped[margin : margin + ny, margin : margin + nx].astype(np.float32)


def _gauss_stamp(size, sigma):
    h = size // 2
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1].astype(np.float64)
    k = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    return (k / k.sum()).astype(np.float32)


def metacal_shear(
    image,
    psf,
    var=None,
    g1=0.0,
    g2=0.0,
    *,
    target_sigma=None,
    fixnoise=True,
    rng=None,
    pad=32,
):
    """Apply metacalibration (deconvolve ``psf``, shear ``(g1, g2)``, reconvolve
    with an isotropic Gaussian of width ``target_sigma``) plus optional
    co-moving 90-degree-rotated noise symmetrization (``fixnoise``).

    Parameters
    ----------
    image : numpy.ndarray
        2D sky-subtracted image.
    psf : numpy.ndarray
        2D centered PSF stamp.
    var : float or numpy.ndarray, optional
        Pixel noise variance (scalar or 2D map, infinite/non-positive where
        masked). Required when ``fixnoise=True``.
    g1, g2 : float
        Reduced shear components to apply.
    target_sigma : float, optional
        Gaussian sigma [pixels] of the isotropic reconvolution PSF (default
        ``1.20 * sigma_major(psf)``).
    fixnoise : bool, optional
        Add independent co-moving 90-degree-rotated metacalibrated noise to
        cancel both PSF- and shear-induced correlated noise anisotropy while
        preserving realization cancellation across sheared arms (default True).
    rng : numpy.random.Generator, optional
        Random generator for ``fixnoise``.
    pad : int, optional
        Zero-padding border [pixels] for FFT (default 32).

    Returns
    -------
    out_image : numpy.ndarray
        Float32 metacalibrated image.
    info : dict
        ``target_sigma``, ``reconv_psf`` (2D unit-sum Gaussian stamp),
        ``transfer_rfft``, ``fy``, ``fx``, ``fixnoise``, and
        ``noise_factor(kernel)`` helper returning exact filtered noise scaling
        ``sigma_filt / sqrt(var_pix)``.
    """
    im = np.asarray(image, dtype=np.float64)
    ny, nx = im.shape
    if target_sigma is None:
        target_sigma = default_target_sigma(psf, dilation=1.20)
    target_sigma = float(target_sigma)

    if var is None:
        good = np.isfinite(im)
        clean_im = np.where(good, im, 0.0)
        var_arr = None
    elif np.ndim(var) == 0:
        v_val = float(var)
        good = np.isfinite(im) & (v_val > 0) & np.isfinite(v_val)
        clean_im = np.where(good, im, 0.0)
        var_arr = np.full((ny, nx), v_val, dtype=np.float64) if fixnoise else None
    else:
        var_arr = np.asarray(var, dtype=np.float64)
        good = np.isfinite(im) & np.isfinite(var_arr) & (var_arr > 0)
        clean_im = np.where(good, im, 0.0)

    fy = next_fast_len(ny + 2 * pad, real=True)
    fx = next_fast_len(nx + 2 * pad, real=True)
    t_hat = _transfer_rfft(psf, fy, fx, target_sigma, g1=g1, g2=g2)

    p_rot_t = None
    if fixnoise:
        if var_arr is None:
            raise ValueError("var must be provided when fixnoise=True")
        if rng is None:
            rng = np.random.default_rng()
        sig_pix = np.where(good, np.sqrt(np.where(good, var_arr, 1.0)), 0.0)
        raw_n = rng.standard_normal((ny, nx)) * sig_pix
        # Co-moving exact 90-degree-rotated fixnoise: warp by the SAME +g so
        # fixnoise realization noise cancels across 1p/1m everywhere on large
        # patches while retaining the exact 90-degree-rotated power spectrum.
        psf_fix = _rot90_psf_for_comoving_fixnoise(psf, g1, g2)
        p_rot_t = _transfer_rfft(psf_fix, fy, fx, target_sigma, g1=g1, g2=g2)
        out = _apply_deconv_and_shear(
            clean_im, t_hat, fy, fx, g1, g2, pad, noise_arr=raw_n, t_hat_n=p_rot_t
        )
    else:
        out = _apply_deconv_and_shear(clean_im, t_hat, fy, fx, g1, g2, pad)

    fn_mult = 2.0 if fixnoise else 1.0

    def noise_factor(kernel):
        k_arr = np.asarray(kernel, dtype=np.float64)
        k_arr = k_arr / float(k_arr.sum())
        k_hat = rfft2(_embed_centered(k_arr, fy, fx))
        p1 = _rfft_parseval_mean(np.abs(k_hat * t_hat) ** 2, fx)
        if fixnoise:
            if p_rot_t is not None:
                p2 = _rfft_parseval_mean(np.abs(k_hat * p_rot_t) ** 2, fx)
                return math.sqrt(max(p1 + p2, 0.0))
            return math.sqrt(max(2.0 * p1, 0.0))
        return math.sqrt(max(p1, 0.0))

    reconv_size = max(15, int(2 * math.ceil(4.5 * target_sigma) + 1))
    if reconv_size % 2 == 0:
        reconv_size += 1
    info = dict(
        target_sigma=target_sigma,
        reconv_psf=_gauss_stamp(reconv_size, target_sigma),
        fy=fy,
        fx=fx,
        fixnoise=bool(fixnoise),
        noise_factor=noise_factor,
        pixel_noise_factor=math.sqrt(
            fn_mult * _rfft_parseval_mean(np.abs(t_hat) ** 2, fx)
        ),
    )
    return out, info


def homogenize_psf(
    image,
    psf,
    var=None,
    *,
    target_fwhm=None,
    fixnoise=True,
    rng=None,
    pad=32,
):
    """Single-image isotropic PSF homogenization with optional isotropic ``fixnoise``.

    Deconvolves ``psf`` and reconvolves with a round Gaussian of FWHM
    ``target_fwhm`` (default ``2.3548 * 1.15 * sigma_major(psf)``), removing
    PSF-ellipticity-induced selection alignment in a single detection pass.
    """
    if target_fwhm is not None:
        target_sigma = float(target_fwhm) / 2.3548200450309493
    else:
        target_sigma = default_target_sigma(psf, dilation=1.15)
    return metacal_shear(
        image,
        psf,
        var=var,
        g1=0.0,
        g2=0.0,
        target_sigma=target_sigma,
        fixnoise=fixnoise,
        rng=rng,
        pad=pad,
    )


def _eval_psf_at(psf_or_grid, y, x):
    """Evaluate a 2D PSF stamp or bilinearly interpolate a ``coadd_psf_grid`` at ``(y, x)``."""
    if not isinstance(psf_or_grid, dict):
        return np.asarray(psf_or_grid, dtype=np.float64)
    grid = psf_or_grid
    xs = np.unique(grid["x"])
    ys = np.unique(grid["y"])
    psf_arr = np.asarray(grid["psf"], dtype=np.float64)
    ok = grid["n_exp"] > 0
    if not np.any(ok):
        raise ValueError("no accepted PSF model covers the tile")
    mean_p = np.nanmean(psf_arr[ok], axis=0)
    full = np.where(ok[:, None, None], psf_arr, mean_p[None, :, :])
    cube = np.empty((len(ys), len(xs), full.shape[1], full.shape[2]), dtype=np.float64)
    cube[np.searchsorted(ys, grid["y"]), np.searchsorted(xs, grid["x"])] = full
    # Bilinear interpolation weights
    def _wt(nodes, val):
        if len(nodes) == 1 or val <= nodes[0]:
            return [(0, 1.0)]
        if val >= nodes[-1]:
            return [(len(nodes) - 1, 1.0)]
        hi = int(np.searchsorted(nodes, val))
        lo = hi - 1
        t = (val - nodes[lo]) / (nodes[hi] - nodes[lo])
        return [(lo, 1.0 - t), (hi, t)]
    out = np.zeros_like(mean_p)
    for j, wy in _wt(ys, y):
        for i, wx in _wt(xs, x):
            out += (wy * wx) * cube[j, i]
    return out / float(out.sum())


def _detect_single_metacal_patch(
    im_sub,
    var,
    psf,
    kernel,
    *,
    g1,
    g2,
    target_sigma,
    nsigma,
    filtered_nsigma,
    minarea,
    depth,
    min_contrast,
    fixnoise,
    seed,
    rise_nsigma,
    rise_ring,
    gain,
    saturation,
):
    """Run one metacal arm on a sky-subtracted patch and return measured dict."""
    rng = np.random.default_rng(seed)
    m_im, info = metacal_shear(
        im_sub,
        psf,
        var=var,
        g1=g1,
        g2=g2,
        target_sigma=target_sigma,
        fixnoise=fixnoise,
        rng=rng,
    )
    # Warp pixel variance map with the same shear whenever masked or spatially varying
    good_v = np.isfinite(var) & (var > 0)
    needs_warp = False
    if g1 != 0.0 or g2 != 0.0:
        if not np.all(good_v):
            needs_warp = True
        elif np.any(good_v):
            v_min = float(var.min())
            v_max = float(var.max())
            needs_warp = (v_max - v_min) > 1e-5 * v_max
    if needs_warp:
        good_in = good_v.astype(np.float32)
        ny_p, nx_p = var.shape
        norm = 1.0 / math.sqrt(max(1.0 - g1 * g1 - g2 * g2, 1e-12))
        m_yx = np.array([[1.0 + g1, -g2], [-g2, 1.0 - g1]], dtype=np.float64) * norm
        center = np.array([(ny_p - 1) / 2.0, (nx_p - 1) / 2.0], dtype=np.float64)
        offset = center - m_yx @ center
        g_warp = ndimage.affine_transform(good_in, m_yx, offset=offset, order=1, mode="constant", cval=0.0)
        med_v = float(np.median(var[good_v])) if np.any(good_v) else 1.0
        v_safe = np.where(good_v, var, med_v).astype(np.float32)
        v_warp = ndimage.affine_transform(v_safe, m_yx, offset=offset, order=1, mode="nearest")
        var_use = np.where(g_warp > 0.99, np.maximum(v_warp, np.float32(1e-30)), np.float32(np.inf)).astype(np.float32)
    else:
        var_use = var

    k_out = np.asarray(kernel, dtype=np.float32)
    k_out = k_out / float(k_out.sum())
    f_out, n_out_w = detection.smooth(m_im, var_use, k_out)
    white_out = math.sqrt(float(np.sum(k_out.astype(np.float64) ** 2)))
    corr_out = info["noise_factor"](k_out) / max(white_out, 1e-12)
    n_out = (n_out_w * np.float32(corr_out)).astype(np.float32)

    two_filter = filtered_nsigma is not None
    labels, _, under = detection.detect(
        f_out,
        n_out,
        nsigma,
        depth=depth,
        minarea=minarea,
        min_contrast=min_contrast,
        rise_nsigma=None if two_filter else rise_nsigma,
        rise_ring=rise_ring,
    )
    status = None
    if two_filter:
        k_ex = info["reconv_psf"]
        ex_sz = min(k_ex.shape[0], 19)
        if ex_sz % 2 == 0:
            ex_sz -= 1
        c, h = k_ex.shape[0] // 2, ex_sz // 2
        k_ex = k_ex[c - h : c + h + 1, c - h : c + h + 1].copy()
        k_ex /= float(k_ex.sum())
        f_ex, n_ex_w = detection.smooth(m_im, var_use, k_ex)
        white_ex = math.sqrt(float(np.sum(k_ex.astype(np.float64) ** 2)))
        corr_ex = info["noise_factor"](k_ex) / max(white_ex, 1e-12)
        n_ex = (n_ex_w * np.float32(corr_ex)).astype(np.float32)
        found, _, _ = detection.detect(
            f_ex, n_ex, filtered_nsigma, depth=depth, minarea=minarea
        )
        labels, under, status = choice.choose(labels, under, found > 0, f_ex)
        labels, under, status = detection._filter_by_rise(
            labels, under, status, f_ex, n_ex, m_im, rise_nsigma, rise_ring
        )

    # Measure shapes & fluxes on the metacalibrated image m_im.
    # For aperture/windowed flux errors on correlated metacalibrated pixels,
    # the low-k transfer |G_rec(0)/P(0)|^2 == 1, so the effective white-equivalent
    # variance for integrated fluxes is (1 + fixnoise) * var_use.
    good = np.isfinite(var_use) & (var_use > 0)
    eff_scale = np.float32(2.0 if fixnoise else 1.0)
    m_var = np.where(good, var_use * eff_scale, np.float32(np.inf)).astype(np.float32)
    med_sig = float(np.median(np.sqrt(m_var[good]))) if np.any(good) else 1.0
    light = np.maximum(f_out, np.float32(1e-6 * med_sig))
    cat = detection.measure(
        m_im, m_var, labels, under, light, gain=gain, saturation=saturation
    )
    if status is not None:
        cat["PSF_DET"] = status
    # Add windowed ellipticities (distortion-style e1, e2 and reduced-shear g1, g2)
    xx = cat["X2WIN_IMAGE"]
    yy = cat["Y2WIN_IMAGE"]
    xy = cat["XYWIN_IMAGE"]
    t_size = xx + yy
    det_m = np.maximum(xx * yy - xy * xy, 0.0)
    denom_g = np.where(t_size > 0, t_size + 2.0 * np.sqrt(det_m), np.inf)
    denom_e = np.where(t_size > 0, t_size, np.inf)
    cat["T_WIN"] = t_size
    cat["E1_WIN"] = (xx - yy) / denom_e
    cat["E2_WIN"] = (2.0 * xy) / denom_e
    cat["G1_WIN"] = (xx - yy) / denom_g
    cat["G2_WIN"] = (2.0 * xy) / denom_g
    return cat


def metadetect(
    image,
    weight,
    header,
    psf,
    kernel=None,
    *,
    step=0.01,
    nsigma=4.5,
    filtered_nsigma=4.0,
    minarea=3,
    mesh=64,
    mesh_filter=3,
    target_fwhm=None,
    fixnoise=True,
    seed=0,
    rise_nsigma=None,
    rise_ring=None,
    depth=detection.DEPTH,
    min_contrast=0.0,
    patch_size=None,
    buffer=48,
    zero_point=30.0,
):
    """Run paired-shear metadetection across ``(noshear, 1p, 1m, 2p, 2m)``.

    Every arm applies Fourier-space PSF deconvolution, area-preserving shear
    ``(±step, 0)`` / ``(0, ±step)``, isotropic Gaussian reconvolution, and
    90-degree-rotated noise symmetrization, then runs independent detection,
    deblending, and windowed-moment measurement. When ``patch_size`` is set
    (or ``psf`` is a spatially varying ``psf_grid``), the image is partitioned
    into sky cells in unsheared coordinates so all five arms cover the exact
    same sky without boundary bias.

    Parameters
    ----------
    image, weight : numpy.ndarray
        2D image and inverse-variance weight map.
    header : astropy.io.fits.Header
        FITS header (WCS, ``GAIN``, ``SATURATE``).
    psf : numpy.ndarray or dict
        2D centered PSF stamp, or spatially varying ``psf_grid`` from
        :func:`~sourcier.psf_filter.coadd_psf_grid`.
    kernel : numpy.ndarray, optional
        Outline detection kernel (default 3-pixel FWHM round Gaussian).
    step : float, optional
        Metacalibration shear step ``dg`` (default 0.01).
    nsigma : float, optional
        Outline detection threshold in calibrated sigma (default 4.5).
    filtered_nsigma : float or None, optional
        Existence threshold on the isotropic-PSF-filtered image (default 4.0;
        pass ``None`` for single-filter detection).
    minarea : int, optional
        Minimum footprint area [pixels] (default 3).
    mesh, mesh_filter : int, optional
        Sky estimation mesh size [pixels] and median filter width [meshes].
    target_fwhm : float, optional
        Common isotropic reconvolution PSF FWHM [pixels]. When omitted, chosen
        globally across all patches as ``2.3548 * 1.20 * max_sigma_major``.
    fixnoise : bool, optional
        Add co-moving 90-degree-rotated metacalibrated noise (default True).
    seed : int, optional
        Base RNG seed (each arm/patch gets a deterministic independent seed).
    rise_nsigma : float, optional
        Optional halo-contrast cut applied identically on every arm.
    rise_ring : tuple of (float, float), optional
        Inner and outer ring radii [pixels] for ``rise_nsigma``.
    depth : float, optional
        Saddle persistence depth in sigma (default :data:`~sourcier.core.DEPTH`).
    min_contrast : float, optional
        Minimum fractional prominence ``(peak - saddle) / saddle`` required to
        keep a blended peak split (default 0.0).
    patch_size : int, optional
        Cell side [pixels] for patch tiling. Automatically enabled when
        ``psf`` is a ``psf_grid`` dict or image side exceeds 1024.
    buffer : int, optional
        Overlap buffer [pixels] around each cell (default 48).
    zero_point : float, optional
        Photometric zero point (default 30.0).

    Returns
    -------
    dict
        Keys ``"noshear"``, ``"1p"``, ``"1m"``, ``"2p"``, ``"2m"`` (each a
        catalogue dict of 1D arrays) plus ``"meta"`` (``step``,
        ``target_sigma``, ``target_fwhm``).
    """
    if kernel is None:
        kernel = _DEFAULT_KERNEL
    ring = detection.RING if rise_ring is None else rise_ring
    im = np.asarray(image, dtype=np.float32)
    wt = np.asarray(weight, dtype=np.float32)
    ny, nx = im.shape
    level, _, scale = detection.sky(im, wt, mesh, mesh_filter)
    im_sub = im - level
    good = (wt > 0) & np.isfinite(im_sub)
    var = np.where(
        good,
        np.float32(scale) / np.where(good, wt, np.float32(1.0)),
        np.float32(np.inf),
    )
    gain = float(header.get("GAIN", 0.0))
    saturation = float(header.get("SATURATE", np.inf)) - float(np.median(level))

    use_patches = (
        patch_size is not None
        or isinstance(psf, dict)
        or max(ny, nx) > 1024
    )
    if use_patches:
        ps = int(patch_size) if patch_size is not None else 512
        y_edges = list(range(0, ny, ps))
        if y_edges[-1] < ny:
            y_edges.append(ny)
        x_edges = list(range(0, nx, ps))
        if x_edges[-1] < nx:
            x_edges.append(nx)
        cells = [
            (y_edges[j], y_edges[j + 1], x_edges[i], x_edges[i + 1])
            for j in range(len(y_edges) - 1)
            for i in range(len(x_edges) - 1)
        ]
    else:
        cells = [(0, ny, 0, nx)]

    # Determine one common target_sigma across all cells so reconvolution PSF is uniform
    cell_psfs = [
        _eval_psf_at(psf, 0.5 * (y0 + y1), 0.5 * (x0 + x1))
        for y0, y1, x0, x1 in cells
    ]
    if target_fwhm is not None:
        target_sigma = float(target_fwhm) / 2.3548200450309493
    else:
        target_sigma = max(default_target_sigma(p, dilation=1.20) for p in cell_psfs)

    arm_chunks = {name: [] for name, _, _ in ARMS}
    for c_idx, ((y0, y1, x0, x1), p_loc) in enumerate(zip(cells, cell_psfs)):
        if use_patches:
            py0, py1 = max(0, y0 - buffer), min(ny, y1 + buffer)
            px0, px1 = max(0, x0 - buffer), min(nx, x1 + buffer)
        else:
            py0, py1, px0, px1 = 0, ny, 0, nx
        sub_im = im_sub[py0:py1, px0:px1]
        sub_var = var[py0:py1, px0:px1]
        pny, pnx = sub_im.shape
        cy_p, cx_p = (pny - 1) / 2.0, (pnx - 1) / 2.0

        for a_idx, (arm_name, sg1, sg2) in enumerate(ARMS):
            g1, g2 = float(step * sg1), float(step * sg2)
            # Use the same fixnoise realization across the 5 arms on each patch
            # to cancel noise variance in the finite-difference response R.
            arm_seed = int(seed) * 100003 + c_idx * 97 + 17
            cat_p = _detect_single_metacal_patch(
                sub_im,
                sub_var,
                p_loc,
                kernel,
                g1=g1,
                g2=g2,
                target_sigma=target_sigma,
                nsigma=nsigma,
                filtered_nsigma=filtered_nsigma,
                minarea=minarea,
                depth=depth,
                min_contrast=min_contrast,
                fixnoise=fixnoise,
                seed=arm_seed,
                rise_nsigma=rise_nsigma,
                rise_ring=ring,
                gain=gain,
                saturation=saturation,
            )
            if len(cat_p["NUMBER"]) == 0:
                continue
            # Unshear centroids back to sky cell coordinates for unbiased tiling
            xw_p = cat_p["XWIN_IMAGE"] - 1.0
            yw_p = cat_p["YWIN_IMAGE"] - 1.0
            a_inv = _shear_matrix_xy(-g1, -g2)
            dx = xw_p - cx_p
            dy = yw_p - cy_p
            ux = px0 + cx_p + a_inv[0, 0] * dx + a_inv[0, 1] * dy
            uy = py0 + cy_p + a_inv[1, 0] * dx + a_inv[1, 1] * dy
            if use_patches:
                in_cell = (ux >= x0) & (ux < x1) & (uy >= y0) & (uy < y1)
                if not np.any(in_cell):
                    continue
                cat_p = {k: v[in_cell] for k, v in cat_p.items()}
                ux, uy = ux[in_cell], uy[in_cell]
            # Convert coordinates to global 1-based tile coordinates
            cat_p["X_IMAGE"] = cat_p["X_IMAGE"] + px0
            cat_p["Y_IMAGE"] = cat_p["Y_IMAGE"] + py0
            cat_p["XWIN_IMAGE"] = cat_p["XWIN_IMAGE"] + px0
            cat_p["YWIN_IMAGE"] = cat_p["YWIN_IMAGE"] + py0
            cat_p["X_UNSHEARED"] = ux + 1.0
            cat_p["Y_UNSHEARED"] = uy + 1.0
            arm_chunks[arm_name].append(cat_p)

    wcs = WCS(header)
    out = {}
    for arm_name, _, _ in ARMS:
        chunks = arm_chunks[arm_name]
        if chunks:
            keys = list(chunks[0].keys())
            cat = {k: np.concatenate([c[k] for c in chunks]) for k in keys}
            cat["NUMBER"] = np.arange(1, len(cat["NUMBER"]) + 1, dtype=np.int32)
        else:
            cat = {
                k: np.empty(0, dtype=np.float64)
                for k in (
                    "NUMBER", "X_IMAGE", "Y_IMAGE", "XWIN_IMAGE", "YWIN_IMAGE",
                    "X2WIN_IMAGE", "Y2WIN_IMAGE", "XYWIN_IMAGE",
                    "FLUX_WIN", "FLUXERR_WIN", "SNR_WIN",
                    "FLUX_AUTO", "FLUXERR_AUTO", "FLUX_RADIUS", "FWHM_IMAGE",
                    "FLAGS", "FLAGS_WIN", "T_WIN", "E1_WIN", "E2_WIN",
                    "G1_WIN", "G2_WIN", "X_UNSHEARED", "Y_UNSHEARED",
                )
            }
            cat["NUMBER"] = cat["NUMBER"].astype(np.int32)
            cat["FLAGS"] = cat["FLAGS"].astype(np.int32)
            cat["FLAGS_WIN"] = cat["FLAGS_WIN"].astype(np.int32)
        cat["MAG_AUTO"], cat["MAGERR_AUTO"] = image_mod.magnitudes(
            cat["FLUX_AUTO"], cat["FLUXERR_AUTO"], zero_point
        )
        cat["MAG_WIN"], cat["MAGERR_WIN"] = image_mod.magnitudes(
            cat["FLUX_WIN"], cat["FLUXERR_WIN"], zero_point
        )
        cat["XWIN_WORLD"], cat["YWIN_WORLD"] = wcs.all_pix2world(
            cat["XWIN_IMAGE"], cat["YWIN_IMAGE"], 1
        )
        out[arm_name] = cat

    out["meta"] = dict(
        step=float(step),
        target_sigma=float(target_sigma),
        target_fwhm=float(target_sigma * 2.3548200450309493),
        n_cells=len(cells),
    )
    return out


def shear_response(
    cats,
    *,
    e1_key="G1_WIN",
    e2_key="G2_WIN",
    mask_fn=None,
    weight_fn=None,
):
    """Estimate mean shear and 2x2 metadetection response matrix from ``metadetect`` output.

    Applies ``mask_fn(cat)`` and ``weight_fn(cat)`` independently to each of
    the five arms so both detection and selection responses enter ``R``
    automatically.
    """
    step = float(cats["meta"]["step"])
    means = {}
    counts = {}
    for arm_name, _, _ in ARMS:
        c = cats[arm_name]
        n = len(c[e1_key])
        if n == 0:
            means[arm_name] = (np.nan, np.nan)
            counts[arm_name] = 0
            continue
        m = np.isfinite(c[e1_key]) & np.isfinite(c[e2_key])
        if mask_fn is not None:
            m &= np.asarray(mask_fn(c), dtype=bool)
        if not np.any(m):
            means[arm_name] = (np.nan, np.nan)
            counts[arm_name] = 0
            continue
        w = np.ones(int(m.sum()), dtype=np.float64) if weight_fn is None else np.asarray(weight_fn(c), dtype=np.float64)[m]
        wsum = float(np.sum(w))
        means[arm_name] = (
            float(np.sum(w * c[e1_key][m]) / wsum),
            float(np.sum(w * c[e2_key][m]) / wsum),
        )
        counts[arm_name] = int(m.sum())

    r11 = (means["1p"][0] - means["1m"][0]) / (2.0 * step)
    r21 = (means["1p"][1] - means["1m"][1]) / (2.0 * step)
    r12 = (means["2p"][0] - means["2m"][0]) / (2.0 * step)
    r22 = (means["2p"][1] - means["2m"][1]) / (2.0 * step)
    rmat = np.array([[r11, r12], [r21, r22]], dtype=np.float64)
    e0 = np.array(means["noshear"], dtype=np.float64)
    if np.all(np.isfinite(rmat)) and abs(np.linalg.det(rmat)) > 1e-12:
        g_est = np.linalg.solve(rmat, e0)
    else:
        g_est = np.array([np.nan, np.nan], dtype=np.float64)
    return dict(
        g1=float(g_est[0]),
        g2=float(g_est[1]),
        e1=float(e0[0]),
        e2=float(e0[1]),
        R=rmat,
        R11=float(r11),
        R22=float(r22),
        R12=float(r12),
        R21=float(r21),
        counts=counts,
    )
