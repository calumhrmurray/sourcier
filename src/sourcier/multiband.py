"""Multi-band source detection on co-registered images.

Combines arbitrary bands with spatially varying masks and noise into a single
calibrated detection map — either an optimal inverse-variance linear stack
(Neyman-Pearson optimal for a target SED and safe inside metadetection) or a
Szalay et al. (1999) chi-squared map mapped to exact Gaussian-equivalent
significance so the false-positive rate stays uniform wherever band coverage
changes.
"""

import math

import numpy as np
from astropy.wcs import WCS
from numba import njit, prange
from scipy import special, stats

from . import choice
from . import core as detection
from . import image as image_mod
from . import psf_filter

# Upper bound in u = sqrt(q) for the fast chi-squared -> Gaussian-equivalent
# lookup table (q <= 400, ~20 sigma). Rare brighter pixels use exact evaluation.
_LUT_UMAX = 20.0
_LUT_N = 4096
_LUT_CACHE = {}


def _chi2_single_logsf(q, df):
    """Exact log P(chi^2_df > q) without underflow for arbitrarily large q."""
    q = np.asarray(q, dtype=np.float64)
    out = np.empty_like(q)
    # Below q = 500, scipy.stats.chi2.logsf is exact (no float64 underflow);
    # for q >= 500, Temme/A&S asymptotic expansion is exact to < 1e-8 and never underflows.
    small = q < 500.0
    if np.any(small):
        out[small] = stats.chi2.logsf(q[small], df=df)
    if np.any(~small):
        qs = q[~small]
        h = 0.5 * df
        corr = 1.0 + (df - 2.0) / qs + (df - 2.0) * (df - 4.0) / (qs * qs)
        out[~small] = (
            -0.5 * qs
            + (h - 1.0) * np.log(0.5 * qs)
            - math.lgamma(h)
            + np.log(np.maximum(corr, 1e-300))
        )
    return out


def _chi2_logsf(q, k, positive):
    """Exact log survival probability log P(Q > q | k) for k independent N(0,1) bands."""
    q = np.asarray(q, dtype=np.float64)
    if not positive:
        return _chi2_single_logsf(q, df=k)
    # Positive-clipped Q+ = sum_{b=1}^k max(Z_b, 0)^2 has exact chi-bar-squared
    # survival probability: P(Q+ > q) = 2^{-k} sum_{j=1}^k C(k, j) P(chi^2_j > q).
    terms = np.empty((k,) + q.shape, dtype=np.float64)
    log_norm = -k * math.log(2.0)
    for j in range(1, k + 1):
        log_w = log_norm + math.lgamma(k + 1) - math.lgamma(j + 1) - math.lgamma(k - j + 1)
        terms[j - 1] = log_w + _chi2_single_logsf(q, df=j)
    return special.logsumexp(terms, axis=0)


def _chi2_to_z_exact(q, k, positive):
    """Map chi-squared statistic q (with k covering bands) to Gaussian-equivalent sigma."""
    log_p = _chi2_logsf(q, k, positive)
    out = np.empty_like(log_p, dtype=np.float64)
    # scipy.special.ndtri_exp is exact down to extreme negative log_p; guard <-1e12 analytically.
    moderate = log_p > -1e10
    if np.any(moderate):
        out[moderate] = -special.ndtri_exp(log_p[moderate])
    if np.any(~moderate):
        lp = -log_p[~moderate]
        out[~moderate] = np.sqrt(2.0 * lp - np.log(4.0 * math.pi * lp))
    return out


def _get_chi2_lut(k, positive):
    """Cached 1D lookup table of Gaussian-equivalent sigma on u = sqrt(q) in [0, _LUT_UMAX]."""
    key = (int(k), bool(positive))
    lut = _LUT_CACHE.get(key)
    if lut is None:
        u = np.linspace(0.0, _LUT_UMAX, _LUT_N, dtype=np.float64)
        q = u * u
        vals = np.empty(_LUT_N, dtype=np.float64)
        # Value at q == 0: midpoint quantile of the point mass at 0 for positive-clipped
        # (mass 2^{-k}, midpoint 2^{-(k+1)}), or smooth limit for two-sided.
        if positive:
            vals[0] = float(special.ndtri(2.0 ** (-(k + 1))))
        else:
            vals[0] = -8.0
        vals[1:] = _chi2_to_z_exact(q[1:], k, positive)
        lut = vals
        _LUT_CACHE[key] = lut
    return lut


@njit(cache=True, parallel=True)
def _combine_linear_nb(filtered, noise, weights):
    """Pixel-wise optimal inverse-variance linear stack across bands."""
    nb, ny, nx = filtered.shape
    out = np.zeros((ny, nx), dtype=np.float32)
    out_noise = np.zeros((ny, nx), dtype=np.float32)
    for y in prange(ny):
        for x in range(nx):
            num = 0.0
            den = 0.0
            for b in range(nb):
                s = float(noise[b, y, x])
                v = float(filtered[b, y, x])
                if s > 0.0 and np.isfinite(s) and np.isfinite(v):
                    w = weights[b]
                    inv_var = 1.0 / (s * s)
                    num += w * v * inv_var
                    den += w * w * inv_var
            if den > 0.0:
                out[y, x] = np.float32(num / den)
                out_noise[y, x] = np.float32(1.0 / math.sqrt(den))
    return out, out_noise


@njit(cache=True, parallel=True)
def _accumulate_chi2_nb(filtered, noise, positive):
    """Per-pixel Q statistic, band coverage count, and single-band signed S/N."""
    nb, ny, nx = filtered.shape
    q_arr = np.zeros((ny, nx), dtype=np.float64)
    k_arr = np.zeros((ny, nx), dtype=np.int16)
    z1_arr = np.zeros((ny, nx), dtype=np.float32)
    for y in prange(ny):
        for x in range(nx):
            q = 0.0
            k = 0
            z_last = 0.0
            for b in range(nb):
                s = float(noise[b, y, x])
                v = float(filtered[b, y, x])
                if s > 0.0 and np.isfinite(s) and np.isfinite(v):
                    z = v / s
                    z_last = z
                    k += 1
                    if positive:
                        if z > 0.0:
                            q += z * z
                    else:
                        q += z * z
            q_arr[y, x] = q
            k_arr[y, x] = k
            if k == 1:
                z1_arr[y, x] = np.float32(z_last)
    return q_arr, k_arr, z1_arr


@njit(cache=True, parallel=True)
def _apply_chi2_luts_nb(q_arr, k_arr, z1_arr, luts, u_max, positive):
    """Interpolate Gaussian-equivalent sigma from per-k lookup tables."""
    ny, nx = q_arr.shape
    n_lut = luts.shape[1]
    scale = (n_lut - 1) / u_max
    out = np.zeros((ny, nx), dtype=np.float32)
    out_noise = np.zeros((ny, nx), dtype=np.float32)
    n_overflow = 0
    for y in prange(ny):
        for x in range(nx):
            k = k_arr[y, x]
            if k <= 0:
                continue
            out_noise[y, x] = np.float32(1.0)
            if k == 1 and positive:
                out[y, x] = z1_arr[y, x]
                continue
            q = q_arr[y, x]
            if q <= 0.0:
                out[y, x] = np.float32(luts[k, 0])
                continue
            u = math.sqrt(q)
            if u < u_max:
                pos = u * scale
                idx = int(pos)
                frac = pos - idx
                lo = luts[k, idx]
                hi = luts[k, idx + 1] if idx + 1 < n_lut else lo
                out[y, x] = np.float32(lo + frac * (hi - lo))
            else:
                out[y, x] = np.float32(np.nan)
                n_overflow += 1
    return out, out_noise, n_overflow


def combine_bands(filtered, noise, *, mode="chi2", weights=None, positive=True):
    """Combine filtered images and noise maps from multiple co-registered bands.

    Parameters
    ----------
    filtered : sequence of numpy.ndarray
        Sky-subtracted filtered image of each band, all of identical shape ``(ny, nx)``.
    noise : sequence of numpy.ndarray
        Per-pixel noise map of each filtered band; ``<= 0`` or non-finite marks
        masked or uncovered pixels.
    mode : {"chi2", "linear"}, optional
        ``"linear"`` forms the inverse-variance optimal linear stack
        ``sum(c_b S_b / sigma_b^2) / sum(c_b^2 / sigma_b^2)`` with exact
        combined noise ``1 / sqrt(sum(c_b^2 / sigma_b^2))``.
        ``"chi2"`` forms the Szalay et al. (1999) chi-squared combination
        mapped to exact Gaussian-equivalent significance ``z_eq`` for each
        pixel's active band count ``k``, with unit noise wherever ``k > 0``
        (default ``"chi2"``).
    weights : sequence of float, optional
        Expected flux ratio ``c_b`` per band for ``mode="linear"`` (default
        all ``1.0``). Not allowed with ``mode="chi2"``.
    positive : bool, optional
        For ``mode="chi2"``, sum ``max(S_b / sigma_b, 0)^2`` using the exact
        chi-bar-squared survival distribution (default ``True``). When
        ``False``, sum two-sided ``(S_b / sigma_b)^2``.

    Returns
    -------
    combined, combined_noise : numpy.ndarray
        Float32 combined detection image and its calibrated noise map (both 0
        where no band covers a pixel), ready to pass to :func:`sourcier.detect`.
    """
    if len(filtered) == 0 or len(filtered) != len(noise):
        raise ValueError("filtered and noise must be non-empty sequences of equal length")
    if mode not in ("chi2", "linear"):
        raise ValueError(f"mode must be 'chi2' or 'linear'; got {mode!r}")
    if mode == "chi2" and weights is not None:
        raise ValueError("weights is only valid for mode='linear'")

    nb = len(filtered)
    shape = np.asarray(filtered[0]).shape
    if len(shape) != 2:
        raise ValueError(f"expected 2D images, got shape {shape}")
    for b in range(nb):
        if np.asarray(filtered[b]).shape != shape or np.asarray(noise[b]).shape != shape:
            raise ValueError("all band images and noise maps must share the same 2D shape")

    f_stack = np.ascontiguousarray(
        np.stack([np.asarray(a, dtype=np.float32) for a in filtered], axis=0)
    )
    n_stack = np.ascontiguousarray(
        np.stack([np.asarray(a, dtype=np.float32) for a in noise], axis=0)
    )

    if mode == "linear":
        if weights is None:
            w_arr = np.ones(nb, dtype=np.float64)
        else:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != (nb,) or not np.all(np.isfinite(w_arr)) or np.all(w_arr == 0):
                raise ValueError("weights must be a finite sequence matching the number of bands")
        return _combine_linear_nb(f_stack, n_stack, w_arr)

    q_arr, k_arr, z1_arr = _accumulate_chi2_nb(f_stack, n_stack, bool(positive))
    luts = np.zeros((nb + 1, _LUT_N), dtype=np.float64)
    for k in range(1, nb + 1):
        if k == 1 and positive:
            continue
        luts[k] = _get_chi2_lut(k, bool(positive))
    out, out_noise, n_overflow = _apply_chi2_luts_nb(
        q_arr, k_arr, z1_arr, luts, _LUT_UMAX, bool(positive)
    )
    if n_overflow > 0:
        hi = np.isnan(out)
        for k in range(1, nb + 1):
            mk = hi & (k_arr == k)
            if np.any(mk):
                out[mk] = _chi2_to_z_exact(q_arr[mk], k, bool(positive)).astype(np.float32)
    return out, out_noise


def _uniform_psf_grid(shape, psf):
    """Wrap a single 2D PSF stamp into a minimal uniform grid for psf_filtered."""
    ny, nx = shape
    p = np.asarray(psf, dtype=np.float32)
    p = p / float(p.sum())
    xs = np.array([0.5 * nx], dtype=np.float64)
    ys = np.array([0.5 * ny], dtype=np.float64)
    return dict(x=xs, y=ys, psf=p[None, :, :], n_exp=np.array([1], dtype=int))


def _calibrate_filtered_noise(filt, noise):
    """Scale ``noise`` by the empirical sky-background dispersion of ``filt / noise``.

    Corrects the global noise correlation factor of resampled coadds (where
    adjacent pixels are positively correlated, making white-noise filtered
    variance underestimate the true sky RMS) while preserving exact spatial
    mask and weight-step structure. Returns ``noise`` unchanged on white noise.
    """
    stride = max(1, min(filt.shape) // 512)
    f_s = filt[::stride, ::stride]
    n_s = noise[::stride, ::stride]
    ok = np.isfinite(f_s) & np.isfinite(n_s) & (n_s > 0)
    if int(ok.sum()) < 256:
        return noise
    snr = (f_s[ok] / n_s[ok]).astype(np.float64)
    _, sig = detection._mode(snr)
    if np.isfinite(sig) and sig > 1.02:
        return (noise * np.float32(sig)).astype(np.float32)
    return noise


def detect_multiband(
    bands,
    header,
    kernel,
    *,
    nsigma,
    minarea=3,
    mesh=64,
    mesh_filter=3,
    mode="chi2",
    weights=None,
    positive=True,
    filtered_nsigma=None,
    psf_size=15,
    calibrate_noise=True,
    rise_nsigma=None,
    rise_ring=None,
    measure_band=0,
    flags=None,
    stamp=0,
    zero_point=30.0,
    depth=detection.DEPTH,
    min_contrast=0.0,
):
    """Detect sources simultaneously across multiple co-registered bands.

    Parameters
    ----------
    bands : sequence of dict
        Each dict provides ``"image"`` and ``"weight"`` (2D arrays on a shared
        pixel grid), plus optional ``"psf_grid"`` (from
        :func:`~sourcier.psf_filter.coadd_psf_grid`), ``"psf"`` (2D stamp),
        ``"filtered"`` / ``"filtered_noise"`` (pre-filtered existence maps),
        and ``"zero_point"`` (for rescaling fluxes to ``zero_point`` in
        ``mode="linear"``).
    header : astropy.io.fits.Header
        Header of the measurement band (WCS, ``GAIN``, ``SATURATE``).
    kernel : numpy.ndarray
        Outline detection kernel.
    nsigma : float
        Threshold on the combined outline map, in units of its calibrated noise.
    minarea : int, optional
        Minimum footprint area in pixels (default 3).
    mesh, mesh_filter : int, optional
        Sky mesh size [pixels] and median filter width [meshes].
    mode : {"chi2", "linear"}, optional
        Band-combination rule passed to :func:`combine_bands`.
    weights : sequence of float, optional
        Expected per-band flux ratios for ``mode="linear"``.
    positive : bool, optional
        Use positive-clipped chi-squared when ``mode="chi2"`` (default True).
    filtered_nsigma : float, optional
        Existence threshold on the combined PSF-filtered map when bands supply
        PSFs or pre-filtered maps.
    psf_size : int, optional
        Odd PSF kernel side [pixels] (default 15).
    calibrate_noise : bool, optional
        Rescale each band's filtered noise map by its empirical sky-background
        dispersion (via :func:`~sourcier.core._mode`) so resampled coadds with
        correlated pixel noise match unit S/N variance before band combination
        (default True).
    rise_nsigma : float, optional
        Require each detection's centroid to stand at least ``rise_nsigma``
        above its opposite-pair ring median.
    rise_ring : tuple of (float, float), optional
        Inner and outer radii [pixels] for ``rise_nsigma``.
    measure_band : int, optional
        Index into ``bands`` whose sky-subtracted image is measured for
        photometry (default 0).
    flags : numpy.ndarray, optional
        Optional flag image OR'ed over each footprint as ``IMAFLAGS_ISO``.
    stamp : int, optional
        Side of ``VIGNET`` cutouts (default 0, omitted).
    zero_point : float, optional
        Photometric zero point of ``measure_band`` (default 30.0).
    depth : float, optional
        Saddle persistence threshold in sigma for deblending (default
        :data:`~sourcier.core.DEPTH`).
    min_contrast : float, optional
        Minimum fractional prominence ``(peak - saddle) / saddle`` required to
        keep a blended peak split (default 0.0).

    Returns
    -------
    columns : dict
        Measured catalogue columns on ``measure_band``.
    labels : numpy.ndarray
        Combined segmentation labels (1..n, 0 for sky, ``NO_ROW`` for dropped).
    comb_filt, comb_noise : numpy.ndarray
        Combined detection image (existence map if two-filter, else outline
        map) and its calibrated noise map.
    """
    if len(bands) == 0:
        raise ValueError("bands must be non-empty")
    if not (0 <= measure_band < len(bands)):
        raise ValueError(f"measure_band={measure_band} out of range for {len(bands)} bands")

    ring = detection.RING if rise_ring is None else rise_ring
    out_filts, out_noises = [], []
    ex_filts, ex_noises = [], []
    has_ex = any(
        ("psf_grid" in b or "psf" in b or "filtered" in b) for b in bands
    )
    if has_ex and filtered_nsigma is None:
        raise ValueError("filtered_nsigma is required when bands provide PSFs or filtered maps")

    meas_im = meas_var = meas_level = meas_sky_noise = None
    for idx, b in enumerate(bands):
        im = np.asarray(b["image"], dtype=np.float32)
        wt = np.asarray(b["weight"], dtype=np.float32)
        level, sky_noise, scale = detection.sky(im, wt, mesh, mesh_filter)
        im_sub = im - level
        good = (wt > 0) & np.isfinite(im_sub)
        var = np.where(
            good,
            np.float32(scale) / np.where(good, wt, np.float32(1.0)),
            np.float32(np.inf),
        )
        # Optional flux zero-point rescaling to common units for linear stack
        flux_scale = 1.0
        if "zero_point" in b and b["zero_point"] is not None:
            flux_scale = float(10.0 ** (-0.4 * (float(b["zero_point"]) - float(zero_point))))
        if idx == measure_band:
            meas_im = im_sub
            meas_var = var
            meas_level = level
            meas_sky_noise = sky_noise

        im_work = im_sub * np.float32(flux_scale)
        var_work = var * np.float32(flux_scale * flux_scale)
        ivar_work = np.where(
            good,
            np.float32(1.0) / np.where(good, var_work, np.float32(1.0)),
            np.float32(0.0),
        )

        f_out_b, n_out_b = detection.smooth(im_work, var_work, kernel)
        if calibrate_noise:
            n_out_b = _calibrate_filtered_noise(f_out_b, n_out_b)
        out_filts.append(f_out_b)
        out_noises.append(n_out_b)

        if has_ex:
            if "psf_grid" in b and b["psf_grid"] is not None:
                f_ex_b, n_ex_b = psf_filter.psf_filtered(
                    im_work, ivar_work, b["psf_grid"], size=psf_size, return_noise=True
                )
            elif "psf" in b and b["psf"] is not None:
                g_u = _uniform_psf_grid(im_work.shape, b["psf"])
                f_ex_b, n_ex_b = psf_filter.psf_filtered(
                    im_work, ivar_work, g_u, size=min(psf_size, b["psf"].shape[0]), return_noise=True
                )
            elif "filtered" in b and b["filtered"] is not None:
                f_ex_b = np.asarray(b["filtered"], dtype=np.float32) * np.float32(flux_scale)
                if "filtered_noise" in b and b["filtered_noise"] is not None:
                    n_ex_b = np.asarray(b["filtered_noise"], dtype=np.float32) * np.float32(flux_scale)
                else:
                    lvl_f, nf_b, _ = detection.sky(f_ex_b, wt, mesh, mesh_filter)
                    f_ex_b = f_ex_b - lvl_f
                    with np.errstate(divide="ignore", invalid="ignore"):
                        n_ex_b = (nf_b / sky_noise * np.sqrt(var)).astype(np.float32)
            else:
                # Band lacks PSF info: fall back to its outline filter
                f_ex_b, n_ex_b = f_out_b, n_out_b
            if calibrate_noise:
                n_ex_b = _calibrate_filtered_noise(f_ex_b, n_ex_b)
            ex_filts.append(f_ex_b)
            ex_noises.append(n_ex_b)

    comb_out, comb_out_noise = combine_bands(
        out_filts, out_noises, mode=mode, weights=weights, positive=positive
    )
    labels, _, under = detection.detect(
        comb_out,
        comb_out_noise,
        nsigma,
        depth=depth,
        minarea=minarea,
        min_contrast=min_contrast,
        rise_nsigma=None if has_ex else rise_nsigma,
        rise_ring=ring,
    )
    status = None
    if has_ex:
        comb_ex, comb_ex_noise = combine_bands(
            ex_filts, ex_noises, mode=mode, weights=weights, positive=positive
        )
        found, _, _ = detection.detect(
            comb_ex, comb_ex_noise, filtered_nsigma, depth=depth, minarea=minarea
        )
        labels, under, status = choice.choose(labels, under, found > 0, comb_ex)
        labels, under, status = detection._filter_by_rise(
            labels, under, status, comb_ex, comb_ex_noise, comb_ex, rise_nsigma, ring
        )
        ret_filt, ret_noise = comb_ex, comb_ex_noise
    else:
        ret_filt, ret_noise = comb_out, comb_out_noise

    # Photometry on measure_band using combined segmentation footprints
    # Note: for multi-band linear/chi2 footprints, under from combined map is in
    # combined units, so measure with zero halo pedestal on measure_band (or its own).
    meas_filt, _ = detection.smooth(meas_im, meas_var, kernel)
    light = np.maximum(meas_filt, 1e-6 * float(np.median(meas_sky_noise)))
    n_det = int(labels.max()) if labels.size else 0
    zero_under = np.zeros(n_det, dtype=np.float64)
    cat = detection.measure(
        meas_im,
        meas_var,
        labels,
        zero_under,
        light,
        gain=float(header.get("GAIN", 0)),
        saturation=float(header.get("SATURATE", np.inf)) - float(np.median(meas_level)),
    )
    n = len(cat["NUMBER"])
    if status is not None:
        cat["PSF_DET"] = status
    cat["MAG_AUTO"], cat["MAGERR_AUTO"] = image_mod.magnitudes(
        cat["FLUX_AUTO"], cat["FLUXERR_AUTO"], zero_point
    )
    cat["MAG_WIN"], cat["MAGERR_WIN"] = image_mod.magnitudes(
        cat["FLUX_WIN"], cat["FLUXERR_WIN"], zero_point
    )
    wcs = WCS(header)
    for win in ("", "WIN"):
        cat[f"X{win}_WORLD"], cat[f"Y{win}_WORLD"] = wcs.all_pix2world(
            cat[f"X{win}_IMAGE"], cat[f"Y{win}_IMAGE"], 1
        )
    cat["FWHM_WORLD"] = cat["FWHM_IMAGE"] * np.sqrt(
        abs(np.linalg.det(wcs.pixel_scale_matrix))
    )
    if flags is not None:
        cat["IMAFLAGS_ISO"] = image_mod.flags_under(labels, flags.astype(np.int32), n)
    if stamp:
        cat["VIGNET"] = image_mod.stamps(
            meas_im, meas_var, labels, cat["X_IMAGE"], cat["Y_IMAGE"], stamp
        )
    return cat, labels, ret_filt, ret_noise
