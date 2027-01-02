"""Regression tests for numerical stability, edge cases, and input validation across sourcier."""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from sourcier import choice as ch
from sourcier import core as det
from sourcier import geometry as geom
from sourcier import image as img_mod
from sourcier import psf_filter as pf

GAUSS7 = np.exp(
    -0.5 * np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 1.3**2
)


def _header(side=128):
    return fits.Header(
        dict(
            CTYPE1="RA---TAN",
            CTYPE2="DEC--TAN",
            CRVAL1=180.0,
            CRVAL2=40.0,
            CRPIX1=side / 2,
            CRPIX2=side / 2,
            CD1_1=-5.2e-5,
            CD2_2=5.2e-5,
            CD1_2=0.0,
            CD2_1=0.0,
            GAIN=1.6,
            SATURATE=60000.0,
        )
    )


def _make_wcs(crval=(180.0, 30.0), scale_arcsec=0.187, rot_deg=0.0, flip_x=False):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(crval)
    w.wcs.crpix = [500.0, 500.0]
    s = scale_arcsec / 3600.0
    th = np.deg2rad(rot_deg)
    c, sn = np.cos(th), np.sin(th)
    sx = -s if flip_x else s
    w.wcs.cd = np.array([[sx * c, -s * sn], [sx * sn, s * c]])
    return w


# --------------------------------------------------------------------------- #
# 1. Read-only site-packages Numba caching crash
# --------------------------------------------------------------------------- #


def test_import_succeeds_from_readonly_package_without_numba_cache_dir(tmp_path):
    """Importing sourcier from a read-only directory without NUMBA_CACHE_DIR must not crash."""
    src_pkg = Path(det.__file__).resolve().parent
    ro_root = tmp_path / "ro_site"
    ro_pkg = ro_root / "sourcier"
    shutil.copytree(src_pkg, ro_pkg, ignore=shutil.ignore_patterns("__pycache__"))
    ro_home = tmp_path / "ro_home"
    ro_home.mkdir()
    # Make both package tree and cache/home unwritable so no Numba cache locator exists.
    for p in sorted(ro_pkg.rglob("*"), reverse=True):
        p.chmod(stat.S_IRUSR | stat.S_IXUSR if p.is_dir() else stat.S_IRUSR)
    ro_pkg.chmod(stat.S_IRUSR | stat.S_IXUSR)
    ro_root.chmod(stat.S_IRUSR | stat.S_IXUSR)
    ro_home.chmod(stat.S_IRUSR | stat.S_IXUSR)

    env = os.environ.copy()
    env.pop("NUMBA_CACHE_DIR", None)
    env["PYTHONPATH"] = str(ro_root)
    env["HOME"] = str(ro_home)
    env["XDG_CACHE_HOME"] = str(ro_home / "cache")
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sourcier, numpy as np; "
                "assert sourcier.core._mode(np.arange(20.0))[1] > 0; "
                "print('OK')",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert "OK" in proc.stdout
    finally:
        ro_home.chmod(stat.S_IRWXU)
        ro_root.chmod(stat.S_IRWXU)
        ro_pkg.chmod(stat.S_IRWXU)
        for p in ro_pkg.rglob("*"):
            p.chmod(stat.S_IRWXU)


# --------------------------------------------------------------------------- #
# 2. core._mode and core.sky
# --------------------------------------------------------------------------- #


def test_mode_no_catastrophic_cancellation_from_negative_outlier():
    """A single large negative outlier must not wipe out sigma via prefix-sum cancellation."""
    rng = np.random.default_rng(42)
    vals = np.concatenate([[-1e9], rng.normal(10.0, 2.0, 4095)])
    level, sigma = det._mode(vals)
    assert level == pytest.approx(10.0, abs=0.2)
    assert sigma == pytest.approx(2.0, rel=0.1)


def test_sky_noise_never_overshoots_negative_at_sharp_steps():
    """Sharp noise/weight steps (interior or edge) must never produce negative sky noise."""
    rng = np.random.default_rng(7)
    # Case A: interior 20x noise jump across 6 meshes (unchanged by width=3 median filter)
    img_int = np.empty((192, 384), dtype=np.float32)
    img_int[:, :192] = rng.normal(0.0, 1.0, (192, 192))
    img_int[:, 192:] = rng.normal(0.0, 20.0, (192, 192))
    wt_int = np.ones_like(img_int)
    _, noise_int, _ = det.sky(img_int, wt_int, size=64, width=3)
    assert np.isfinite(noise_int).all()
    assert noise_int.min() > 0.5, f"interior noise undershot to {noise_int.min()}"

    # Case B: edge 4x noise jump across 2 meshes (linear natural-spline extrapolation)
    img_edge = np.empty((64, 128), dtype=np.float32)
    img_edge[:, :64] = rng.normal(0.0, 1.0, (64, 64))
    img_edge[:, 64:] = rng.normal(0.0, 4.0, (64, 64))
    wt_edge = np.ones_like(img_edge)
    _, noise_edge, _ = det.sky(img_edge, wt_edge, size=64, width=1)
    assert np.isfinite(noise_edge).all()
    assert noise_edge.min() > 0.5, f"edge noise undershot to {noise_edge.min()}"


# --------------------------------------------------------------------------- #
# 3. core.smooth
# --------------------------------------------------------------------------- #


def test_smooth_ignores_nan_pixels_even_with_finite_var():
    """A NaN in image must be treated as missing data rather than poisoning the strip."""
    rng = np.random.default_rng(3)
    image = rng.normal(0.0, 1.0, (64, 64)).astype(np.float32)
    var = np.ones_like(image)
    image[32, 32] = np.nan
    filt, noise = det.smooth(image, var, GAUSS7)
    assert np.isfinite(filt).all()
    assert np.isfinite(noise).all()


def test_smooth_rejects_invalid_kernels():
    """Even-sided or zero-sum kernels must raise ValueError cleanly."""
    img = np.zeros((16, 16), np.float32)
    var = np.ones_like(img)
    with pytest.raises(ValueError):
        det.smooth(img, var, np.ones((4, 4), np.float32))
    with pytest.raises(ValueError):
        det.smooth(img, var, np.zeros((3, 3), np.float32))


# --------------------------------------------------------------------------- #
# 4. core._flood & core.segment
# --------------------------------------------------------------------------- #


def test_segment_host_never_negative_when_brightest_peak_below_minarea():
    """If the brightest peak in a connected group has area < minarea, kept peaks must
    point to the brightest KEPT object in that group (not -1), so _under still works."""
    # Peak A at (20, 20): bright 1-pixel spike touching a 1-pixel bridge at (20, 21)
    # -> total area=2 < minarea=5, height=50
    # Peak B at (20, 25): big bright blob (area>=10), height=30
    # Peak C at (20, 35): fainter blob connected to B via halo=10, height=15
    filt = np.zeros((50, 60), np.float32)
    noise = np.ones_like(filt)
    # Broad plateau of height 10 connecting B and C, plus 1-pixel bridge to A
    filt[18:23, 22:40] = 10.0
    yy, xx = np.mgrid[:50, :60]
    mound_b = 20.0 * np.exp(-0.5 * ((yy - 20) ** 2 + (xx - 25) ** 2) / 1.5**2)
    mound_c = 5.0 * np.exp(-0.5 * ((yy - 20) ** 2 + (xx - 35) ** 2) / 1.5**2)
    filt = np.where(filt > 0, 10.0 + mound_b + mound_c, 0.0).astype(np.float32)
    filt[20, 20] = 50.0
    filt[20, 21] = 10.0

    labels, peaks, host = det.segment(filt, noise, nsigma=5.0, depth=2.0, minarea=5)
    assert len(peaks) == 2, f"Expected 2 kept objects (B and C), got {len(peaks)}"
    assert (host >= 0).all(), f"host contained negative index: {host}"
    # Brighter kept object (B) is its own host; fainter kept object (C) has B as host.
    heights = filt[tuple(peaks.T)]
    b_idx = int(np.argmax(heights))
    c_idx = 1 - b_idx
    assert host[b_idx] == b_idx
    assert host[c_idx] == b_idx


def test_segment_flat_plateau_is_flip_and_rotation_equivariant():
    """Flat ridges and plateaus (saturated cores, quantized images) must preserve
    symmetry under flips and 90-degree rotations."""
    # Ridge with two peaks of different heights on a flat plateau of value 10.
    ridge = np.zeros((15, 31), np.float32)
    ridge[7, 5:26] = 10.0
    ridge[7, 8] = 20.0
    ridge[7, 22] = 13.0
    noise = np.ones_like(ridge)

    lab0, peaks0, host0 = det.segment(ridge, noise, 5.0, depth=2.5, minarea=3)
    for turn in (np.fliplr, np.flipud, np.transpose, np.rot90):
        lab_t, peaks_t, host_t = det.segment(
            turn(ridge), turn(noise), 5.0, depth=2.5, minarea=3
        )
        assert len(peaks_t) == len(peaks0) == 2
        pairs = np.unique(
            np.column_stack([turn(lab0).ravel(), lab_t.ravel()]), axis=0
        )
        assert len(pairs) == len(np.unique(lab0)) == len(np.unique(lab_t)), (
            f"Plateau symmetry broken under {turn.__name__}: pairs={pairs}"
        )


def test_segment_saturated_plateau_peak_is_rotation_invariant():
    """A saturated flat-top star must place its peak at the plateau center, not top-left."""
    img = np.zeros((21, 21), np.float32)
    yy, xx = np.mgrid[:21, :21]
    img[:] = np.minimum(100.0 * np.exp(-0.5 * ((yy - 10) ** 2 + (xx - 10) ** 2) / 3.0**2), 50.0)
    noise = np.ones_like(img)
    _, peaks, _ = det.segment(img, noise, 5.0, minarea=3)
    assert len(peaks) == 1
    np.testing.assert_array_equal(peaks[0], [10, 10])


def test_segment_empty_array_and_unsigned_int_input():
    """Empty images must not warn on divmod; uint16 inputs must sort brightest-first."""
    empty = np.zeros((0, 0), np.float32)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels, peaks, host = det.segment(empty, empty, 3.0)
    assert labels.shape == (0, 0) and peaks.shape == (0, 2) and host.shape == (0,)

    # uint16 image: negating uint16 wraps 0 to 0 (before 50!) if not cast to float!
    u16 = np.zeros((15, 15), np.uint16)
    u16[5:10, 5:10] = 10
    u16[7, 7] = 50
    labels, peaks, _ = det.segment(u16, np.ones((15, 15), np.float32), 5.0, minarea=3)
    assert len(peaks) == 1
    np.testing.assert_array_equal(peaks[0], [7, 7])
    # With nsigma=-1.0, 0-valued pixels enter `above`; `-uint16(0) == 0` sorts before `-uint16(50)`.
    _, peaks_zero, _ = det.segment(u16, np.ones((15, 15), np.float32), -1.0, minarea=3)
    assert len(peaks_zero) == 1
    np.testing.assert_array_equal(peaks_zero[0], [7, 7])


# --------------------------------------------------------------------------- #
# 5. core._under & core.detect
# --------------------------------------------------------------------------- #


def test_under_on_tiny_image_where_ring_has_no_pixels():
    """A tiny image (7x7) where RING=(7,11) contains 0 pixels must not return NaN/crash."""
    filt = np.zeros((7, 7), np.float32)
    noise = np.ones_like(filt)
    filt[1:6, 1:6] = 6.0
    filt[1, 1] = 20.0
    filt[1, 2] = filt[2, 1] = 12.0
    filt[4, 4] = 14.0
    filt[4, 5] = filt[5, 4] = 10.0
    # Max squared distance from (4, 4) to any pixel in 7x7 is 4^2+4^2 = 32 < 7^2 = 49.
    labels, peaks, level = det.detect(filt, noise, nsigma=3.0, depth=2.0, minarea=3)
    assert np.isfinite(level).all()
    assert len(peaks) == 2


def test_under_ignores_masked_zero_noise_and_nan_pixels_in_ring():
    """Masked void pixels (noise=0) or NaNs in RING must not corrupt _under."""
    filt = np.full((40, 40), 10.0, np.float32)
    noise = np.ones((40, 40), np.float32)
    # Bright host at (20, 10), fainter bump at (20, 22) standing on halo=10
    filt[20, 10] = 200.0
    filt[19:22, 9:12] = np.maximum(filt[19:22, 9:12], 150.0)
    filt[20, 22] = 12.0  # only 2 sigma above halo=10 -> should be dropped at nsigma=4!
    filt[19:22, 21:24] = np.maximum(filt[19:22, 21:24], 11.0)
    # Mask >60% of the ring around (20, 22) with noise=0, filt=0 (as smooth() outputs)
    filt[:, 26:] = 0.0
    noise[:, 26:] = 0.0
    filt[:14, :] = 0.0
    noise[:14, :] = 0.0
    # Wait: the bump at (20, 22) has height=12, true unmasked ring halo=10, threshold=4
    # Without ignoring noise==0 pixels, median(ring) drops to 0 and keeps the false bump!
    _, peaks, _ = det.detect(filt, noise, nsigma=4.0, depth=0.5, minarea=3)
    assert len(peaks) == 1, f"Masked pixels biased ring median and kept spurious peak: {peaks}"


# --------------------------------------------------------------------------- #
# 6. core._moments, core._fwhm, core._measure, image._detect_image
# --------------------------------------------------------------------------- #


def test_measure_handles_empty_label_and_zero_weight_footprint():
    """Empty label or zero-weight footprint must not produce NaNs or ZeroDivisionError."""
    image = np.ones((30, 30), np.float32) * 10.0
    var = np.ones_like(image)
    labels = np.zeros((30, 30), np.int32)
    labels[10:15, 10:15] = 1  # label 1 present; label 2 empty!
    filt = np.zeros_like(image)  # all-zero weight on label 1!
    cat = det.measure(image, var, labels, np.zeros(2), filt)
    for name, vals in cat.items():
        assert np.isfinite(vals).all(), f"Non-finite values in {name}: {vals}"
    # Label 1 centroid should fall back to unweighted center (12, 12) -> 1-indexed 13.0
    assert cat["X_IMAGE"][0] == pytest.approx(13.0)
    assert cat["Y_IMAGE"][0] == pytest.approx(13.0)


def test_detect_image_mostly_masked_with_det_new_does_not_nan():
    """When >50% of noise is 0 and a DET_NEW disc sits on negative/zero filt, no NaNs."""
    side = 128
    rng = np.random.default_rng(19)
    # Create an image where 65% has weight=0, plus a faint source detected only by filtered.
    image = np.zeros((side, side), np.float32)
    weight = np.zeros((side, side), np.float32)
    # Only a small 40x40 patch has real noisy data
    image[44:84, 44:84] = rng.normal(0.0, 1.0, (40, 40)).astype(np.float32)
    weight[44:84, 44:84] = 1.0
    # Put a negative dip in image right where filtered detects a DET_NEW object
    image[62:67, 62:67] = -2.0
    filtered = rng.normal(0.0, 0.5, (side, side)).astype(np.float32)
    filtered[62:67, 62:67] = 20.0  # strong PSF-only detection

    cat, labels, _, _ = img_mod.detect_image(
        image,
        weight,
        _header(side),
        GAUSS7,
        nsigma=6.0,
        minarea=3,
        mesh=32,
        mesh_filter=3,
        filtered=filtered,
        filtered_nsigma=5.0,
        stamp=15,
    )
    assert len(cat["NUMBER"]) >= 1
    for name, vals in cat.items():
        if vals.dtype.kind == "f":
            assert np.isfinite(vals).all(), f"Non-finite in {name}: {vals}"


def test_fwhm_never_negative_and_widest_zero_safe():
    """Undersampled sharp spikes must not return negative FWHM; widest=0 must not crash."""
    image = np.zeros((25, 25), np.float32)
    # Steep narrow peak where fitted Gaussian slope is large -> raw fwhm < 0.5
    image[12, 12] = 1000.0
    image[12, 13] = 210.0  # just above bottom = 200, at r^2 ~ 0.65 -> slope ~ 2.4
    # Even tighter: place centroid offset so r^2 difference is small and value drops steeply
    var = np.ones_like(image)
    labels = np.zeros((25, 25), np.int32)
    labels[11:14, 11:14] = 1
    box = np.array([11, 13, 11, 13], dtype=np.int64)
    # Direct test with cy=12.45, cx=12.45: (12,12) r2=0.405 val=1000; (12,13) r2=0.505 val=220
    # slope = log(1000/220) / (0.505 - 0.405) ~ 15.1 -> fwhm = 2*sqrt(ln2/15.1) = 0.428 < 0.5!
    fwhm_val = det._fwhm(image, 0.0, var, labels, 1, box, 12.45, 12.45, 200.0, 1e9, 1.0)
    assert np.isfinite(fwhm_val) and fwhm_val >= 0.0, f"Negative FWHM: {fwhm_val}"

    # widest == 0 must not raise ZeroDivisionError or return inf/nan
    fwhm_zero = det._fwhm(image, 0.0, var, labels, 1, box, 12.0, 12.0, 200.0, 1e9, 0.0)
    assert np.isfinite(fwhm_zero) and fwhm_zero >= 0.0


def test_box_handles_huge_or_nan_coordinates_without_int64_overflow():
    """_box must not overflow int64 if _windowed jumps to extreme coordinates."""
    y0, y1, x0, x1, cut = det._box(1e25, 10.0, 5.0, 5.0, (100, 100))
    assert y0 == y1 and cut is True
    y0, y1, x0, x1, cut = det._box(-1e25, 10.0, 5.0, 5.0, (100, 100))
    assert y0 == y1 and cut is True
    y0, y1, x0, x1, cut = det._box(np.nan, 10.0, 5.0, 5.0, (100, 100))
    assert y0 == y1 and cut is True


# --------------------------------------------------------------------------- #
# 7. image.cut and image.detect_image
# --------------------------------------------------------------------------- #


def test_cut_negative_coordinate_rounding_and_off_image_bounds():
    """cut() must floor (not truncate toward zero) for x < 0.5 and handle off-image stamps."""
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    # 1-indexed x=0.4 is 0.6 px left of pixel 0 -> center pixel should be -1 (not 0!),
    # so pixel 0 appears at stamp col size//2 + 1 = 3, NOT at center col 2!
    stamp = img_mod.cut(arr, np.array([0.4]), np.array([5.0]), size=5, fill=-1.0)
    assert stamp[0, 2, 2] == -1.0, "x=0.4 truncated toward 0 instead of flooring to -1"
    assert stamp[0, 2, 3] == arr[4, 0]

    # Completely off-image coordinates (both beyond top/right and before bottom/left)
    off = img_mod.cut(
        arr,
        np.array([15.0, -5.0, 5.0, 5.0]),
        np.array([5.0, 5.0, 15.0, -5.0]),
        size=5,
        fill=-99.0,
    )
    assert off.shape == (4, 5, 5)
    assert (off == -99.0).all()


def test_detect_image_requires_filtered_nsigma_when_filtered_given():
    img = np.zeros((32, 32), np.float32)
    with pytest.raises(ValueError, match="filtered_nsigma"):
        img_mod.detect_image(
            img,
            np.ones_like(img),
            _header(32),
            GAUSS7,
            nsigma=4.0,
            minarea=3,
            mesh=16,
            mesh_filter=3,
            filtered=img,
        )


# --------------------------------------------------------------------------- #
# 8. choice.py
# --------------------------------------------------------------------------- #


def test_draw_discs_equidistant_integer_peaks_order_independent():
    """Integer peaks from island_peaks with equidistant pixels must not depend on order."""
    peaks = np.array([[10.0, 10.0], [14.0, 10.0]])  # (12, 10) is r=2 from both!
    fwd = np.zeros((25, 25), np.int32)
    rev = np.zeros((25, 25), np.int32)
    ch.draw_discs(fwd, peaks, 1)
    ch.draw_discs(rev, peaks[::-1], 1)
    # Remap reversed labels (1 <-> 2) and compare pixel-for-pixel
    np.testing.assert_array_equal(np.where(rev > 0, 3 - rev, 0), fwd)

    # Also accepts Python list of coordinates without crashing
    as_list = np.zeros((25, 25), np.int32)
    ch.draw_discs(as_list, [[10.0, 10.0], [14.0, 10.0]], 1)
    np.testing.assert_array_equal(as_list, fwd)


def test_choose_all_no_row_and_empty_array():
    """choose() must preserve NO_ROW when labels contains only NO_ROW, and handle (0,0)."""
    only_no_row = np.full((10, 10), det.NO_ROW, np.int32)
    labels, level, status = ch.choose(
        only_no_row,
        np.zeros(0),
        np.zeros((10, 10), bool),
        np.zeros((10, 10), np.float32),
    )
    assert (labels == det.NO_ROW).all(), f"NO_ROW corrupted to {np.unique(labels)}"
    assert len(level) == 0 and len(status) == 0

    empty = np.zeros((0, 0), np.int32)
    labels_e, level_e, status_e = ch.choose(
        empty, np.zeros(0), np.zeros((0, 0), bool), np.zeros((0, 0), np.float32)
    )
    assert labels_e.shape == (0, 0) and len(level_e) == 0 and len(status_e) == 0


def test_island_peaks_ignores_nan_pixels():
    """A NaN pixel inside an island must not be picked as the island peak."""
    img = np.zeros((10, 10), np.float32)
    img[4:7, 4:7] = 5.0
    img[5, 6] = 10.0
    img[4, 4] = np.nan
    islands = np.zeros((10, 10), np.int32)
    islands[4:7, 4:7] = 1
    peaks = ch.island_peaks(img, islands, np.array([1]))
    np.testing.assert_array_equal(peaks, [[6, 5]])


# --------------------------------------------------------------------------- #
# 9. psf_filter.py
# --------------------------------------------------------------------------- #


def test_psf_filtered_validates_size_and_uncovered_grid():
    """psf_filtered must reject size > psf side, even/nonpositive size, and all-uncovered grids."""
    img = np.zeros((32, 32), np.float32)
    wt = np.ones_like(img)
    xs = np.array([8.0, 24.0, 8.0, 24.0])
    ys = np.array([8.0, 8.0, 24.0, 24.0])
    psf15 = np.zeros((4, 15, 15), np.float32)
    psf15[:, 7, 7] = 1.0
    grid = dict(x=xs, y=ys, psf=psf15, n_exp=np.ones(4, int))

    with pytest.raises(ValueError):
        pf.psf_filtered(img, wt, grid, size=17)  # > psf.shape[1] -> negative slice bug!
    with pytest.raises(ValueError):
        pf.psf_filtered(img, wt, grid, size=14)  # even size
    with pytest.raises(ValueError):
        pf.psf_filtered(img, wt, grid, size=0)

    grid_empty = dict(x=xs, y=ys, psf=np.full_like(psf15, np.nan), n_exp=np.zeros(4, int))
    with pytest.raises(ValueError, match="no accepted PSF"):
        pf.psf_filtered(img, wt, grid_empty, size=15)


def test_coadd_r_psfs_rejects_even_size():
    w = _make_wcs()
    ccds = [dict(exp="e0", ccd=0, wcs=w, shape=(100, 100), psf_path="x", fscale=1.0)]
    with pytest.raises(ValueError, match="odd"):
        pf.coadd_r_psfs(
            w,
            (100, 100),
            None,
            ccds,
            np.array([50.0]),
            np.array([50.0]),
            size=40,
            wing=False,
            eval_psf=lambda *a, **k: np.ones((1, 15, 15)),
        )


def test_coadd_psf_grid_handles_overlapping_same_exp_ccds():
    """Two CCDs sharing an exp id covering the same grid point must not double-sum PSF."""
    w = _make_wcs()
    stamp = np.zeros((15, 15), np.float64)
    stamp[7, 7] = 1.0
    ccds = [
        dict(exp="e0", ccd=0, wcs=w, shape=(1000, 1000), psf_path="a"),
        dict(exp="e0", ccd=1, wcs=w, shape=(1000, 1000), psf_path="b"),
    ]
    grid = pf.coadd_psf_grid(
        w,
        (1000, 1000),
        ccds,
        n_grid=2,
        size=15,
        eval_psf=lambda path, pos, **kw: np.repeat(stamp[None], len(pos), axis=0),
    )
    assert (grid["n_exp"] == 1).all()
    np.testing.assert_allclose(grid["psf"].sum(axis=(1, 2)), 1.0, atol=1e-6)


# --------------------------------------------------------------------------- #
# 10. geometry.py
# --------------------------------------------------------------------------- #


def test_ccd_candidate_mask_large_margin_and_tiny_scale():
    """margin_frac pushing radius*(1+margin_frac) >= pi must select the whole sky with _trig;
    very tiny pixel scales must not collapse to all-False due to arccos precision loss."""
    w = _make_wcs(crval=(180.0, 0.0), scale_arcsec=360.0)  # 0.1 deg/px -> ~70 deg radius
    ra = np.array([180.0, 0.0, 90.0, 270.0])
    dec = np.array([0.0, 0.0, 45.0, -45.0])
    trig = (np.radians(ra), np.sin(np.radians(dec)), np.cos(np.radians(dec)))
    # radius ~ 70 deg ~ 1.22 rad; margin_frac=3.0 -> thresh ~ 4.9 rad > pi!
    m_plain = geom.ccd_candidate_mask(w, ra, dec, [0, 1000, 0, 1000], margin_frac=3.0)
    m_trig = geom.ccd_candidate_mask(
        w, ra, dec, [0, 1000, 0, 1000], margin_frac=3.0, _trig=trig
    )
    assert m_plain.all()
    assert m_trig.all(), f"_trig failed when thresh >= pi: {m_trig}"

    # Tiny CCD (1e-6 arcsec/px, 10x10 px -> radius ~ 3e-11 rad): arccos(1) loses all digits!
    w_tiny = _make_wcs(crval=(180.0, 20.0), scale_arcsec=1e-6)
    c_ra, c_dec = w_tiny.all_pix2world([5.0], [5.0], 0)
    trig_tiny = (np.radians(c_ra), np.sin(np.radians(c_dec)), np.cos(np.radians(c_dec)))
    assert geom.ccd_candidate_mask(w_tiny, c_ra, c_dec, [0, 10, 0, 10], _trig=trig_tiny).all()
    assert geom.ccd_candidate_mask(w_tiny, c_ra, c_dec, [0, 10, 0, 10]).all()
