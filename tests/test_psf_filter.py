"""Unit tests for sourcier.psf_filter."""

import math

import galsim
import numpy as np
import pytest
from astropy.wcs import WCS
from scipy import ndimage

from sourcier import psf_filter as pf


def _mock_eval_psf(psf_spec, pos, *, star_thresh=22, chi2_thresh=2.0, reserve_verdict=True):
    """Minimal PSF evaluator for standalone psf_filter tests (no PSFEx/ShapePipe)."""
    if psf_spec.get("n_acc", 40) < star_thresh:
        return "NOT_ENOUGH_STARS"
    if psf_spec.get("chi2", 1.0) > chi2_thresh:
        return "BAD_CHI2"
    if reserve_verdict and psf_spec.get("rsv_ok") is False:
        return "BAD_RESERVE"
    return np.repeat(psf_spec["stamp"][None, ...], len(pos), axis=0)


def _mock_wing(stamps, wing_size=101):
    """Simple symmetric power-law wing extension for standalone coadd_r_psfs test."""
    n, s, _ = stamps.shape
    pad = (wing_size - s) // 2
    out = np.zeros((n, wing_size, wing_size), dtype=np.float64)
    out[:, pad : pad + s, pad : pad + s] = stamps
    half = wing_size // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    rr = np.hypot(xx, yy)
    ring = rr > (s // 2)
    tail = np.where(ring, 1.0 / np.maximum(rr, 1.0) ** 3, 0.0)
    tail /= tail.sum()
    # Add 5% flux in the wings so wing_scale > 1.005
    out = 0.95 * out + 0.05 * tail[None, ...]
    out /= out.sum(axis=(1, 2), keepdims=True)
    return out


def _moments(img):
    """HSM adaptive moments (g1, g2, sigma) for verifying test PSF stamps."""
    m = galsim.hsm.FindAdaptiveMom(
        galsim.Image(np.ascontiguousarray(img), scale=1.0),
        strict=True,
    )
    return m.observed_shape.g1, m.observed_shape.g2, m.moments_sigma


def _gauss_stamp(size, sigma=1.8, g1=0.0, g2=0.0, sampling=1.0):
    obj = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)
    img = obj.drawImage(nx=size, ny=size, scale=sampling, method="sb").array
    return (img / img.sum()).astype(np.float64)


def _make_wcs(crval=(180.0, 30.0), scale_arcsec=0.187, rot_deg=0.0, flip_x=False):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(crval)
    w.wcs.crpix = [500.0, 500.0]
    s = scale_arcsec / 3600.0
    th = math.radians(rot_deg)
    c, sn = math.cos(th), math.sin(th)
    sx = -s if flip_x else s
    w.wcs.cd = np.array([[sx * c, -s * sn], [sx * sn, s * c]])
    return w


def test_to_tile_grid_handles_wcs_rotation_and_flip():
    stamp = _gauss_stamp(31, sigma=2.0, g1=0.10, g2=0.0)
    w_tile = _make_wcs(rot_deg=0.0, flip_x=False)
    # CCD rotated 45 deg: CCD +x aligns with tile +45 deg, so g1 -> g2
    w_ccd = _make_wcs(rot_deg=45.0, flip_x=False)
    jt = pf.jacobians_batch(w_tile, [500.0], [500.0])[0]
    jc = pf.jacobians_batch(w_ccd, [500.0], [500.0])[0]
    res = pf.to_tile_grid(stamp, jc, jt, 25)
    assert res.sum() == pytest.approx(1.0)
    g1, g2, _ = _moments(res)
    assert g1 == pytest.approx(0.0, abs=3e-3)
    assert g2 == pytest.approx(0.10, abs=3e-3)

    # CCD rotated 180 deg preserves (g1, g2)
    w_rot180 = _make_wcs(rot_deg=180.0, flip_x=False)
    jr = pf.jacobians_batch(w_rot180, [500.0], [500.0])[0]
    res_r = pf.to_tile_grid(stamp, jr, jt, 25)
    g1r, g2r, _ = _moments(res_r)
    assert g1r == pytest.approx(0.10, abs=3e-3)
    assert g2r == pytest.approx(0.0, abs=3e-3)

    # Genuine mirror reflection (flip_x=True) preserves g1 and negates g2
    stamp_oblique = _gauss_stamp(31, sigma=2.0, g1=0.06, g2=0.08)
    w_mirror = _make_wcs(rot_deg=0.0, flip_x=True)
    jm = pf.jacobians_batch(w_mirror, [500.0], [500.0])[0]
    res_m = pf.to_tile_grid(stamp_oblique, jm, jt, 25)
    g1m, g2m, _ = _moments(res_m)
    assert g1m == pytest.approx(0.06, abs=3e-3)
    assert g2m == pytest.approx(-0.08, abs=3e-3)


def test_psf_filtered_uniform_matches_correlate_and_tracks_local_psf():
    ny, nx = 128, 128
    xs = (np.arange(4) + 0.5) * nx / 4
    ys = (np.arange(4) + 0.5) * ny / 4
    X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]

    # 1. Uniform PSF grid matches scipy.ndimage.correlate to float32 precision
    ker25 = _gauss_stamp(25, sigma=1.9, g1=0.07, g2=-0.04)
    grid_u = dict(
        x=X,
        y=Y,
        psf=np.repeat(ker25[None, ...], len(X), axis=0),
        n_exp=np.full(len(X), 3, dtype=int),
    )
    rng = np.random.default_rng(123)
    img = rng.normal(size=(ny, nx))
    wt = np.ones((ny, nx), dtype=np.float32)
    det = pf.psf_filtered(img, wt, grid_u, size=15)
    assert det.dtype == np.float32
    ker15 = ker25[5:20, 5:20]
    ker15 = ker15 / ker15.sum()
    ref = ndimage.correlate(img, ker15, mode="constant", cval=0.0)
    np.testing.assert_allclose(det, ref, atol=1e-5)

    # 2. Zero-weight pixel is masked before cross-correlation
    img_bad = img.copy()
    wt_bad = wt.copy()
    img_bad[64, 64] = 1e9
    wt_bad[64, 64] = 0.0
    det_masked = pf.psf_filtered(img_bad, wt_bad, grid_u, size=15)
    assert np.isfinite(det_masked).all()
    assert abs(det_masked[64, 64]) < 10.0

    # 3. Spatially varying grid: left side g1=+0.12, right side g1=-0.12
    psfs = np.array(
        [_gauss_stamp(25, sigma=2.0, g1=0.12 if x < nx / 2 else -0.12) for x in X]
    )
    # Also verify an uncovered grid point (n_exp=0) falls back to tile mean cleanly
    n_exp = np.full(len(X), 2, dtype=int)
    psfs[0] = np.nan
    n_exp[0] = 0
    grid_v = dict(x=X, y=Y, psf=psfs, n_exp=n_exp)
    pt = np.zeros((ny, nx), dtype=np.float64)
    pt[64, 16] = 100.0
    pt[64, 112] = 100.0
    det_v = pf.psf_filtered(pt, wt, grid_v, size=15)
    assert np.isfinite(det_v).all()
    g1_left, _, _ = _moments(det_v[56:73, 8:25])
    g1_right, _, _ = _moments(det_v[56:73, 104:121])
    assert g1_left > 0.08
    assert g1_right < -0.08


def test_grid_averages_accepted_models():
    w = _make_wcs()
    stamp = _gauss_stamp(25, sigma=1.8, g1=0.04, g2=0.06)
    ccds = []
    for k, gate in enumerate(({}, {"n_acc": 5}, {"chi2": 5.0})):
        ccds.append(dict(
            exp=f"236522{k}", ccd=0, wcs=w, shape=(1000, 1000),
            psf_path=dict(stamp=stamp, **gate),
        ))
    grid = pf.coadd_psf_grid(
        w, (1000, 1000), ccds, n_grid=4, size=25, eval_psf=_mock_eval_psf
    )
    assert (grid["n_exp"] == 1).all()
    assert grid["n_ccd_models"] == 1
    image = np.zeros((1000, 1000), np.float32)
    filtered, mean = pf.tile_filtered(
        image, image + 1, w, ccds, eval_psf=_mock_eval_psf
    )
    assert filtered.shape == image.shape
    assert _moments(mean)[:2] == pytest.approx((0.04, 0.06), abs=5e-3)
    with pytest.raises(ValueError, match="no accepted PSF"):
        pf.tile_filtered(image, image + 1, w, ccds[1:], eval_psf=_mock_eval_psf)
    with pytest.raises(ValueError, match="eval_psf"):
        pf.coadd_psf_grid(w, (1000, 1000), ccds)
    with pytest.raises(ValueError, match="eval_psf"):
        pf.coadd_r_psfs(w, (1000, 1000), None, ccds, [500.0], [500.0], wing=False)


def _moffat_stamp(size, fwhm=3.6, beta=2.5):
    obj = galsim.Moffat(beta=beta, fwhm=fwhm)
    img = obj.drawImage(nx=size, ny=size, scale=1.0, method="sb").array
    return (img / img.sum()).astype(np.float64)


def test_solve_coadd_exposure_weights_recovers_swarp_weights():
    w_tile = _make_wcs()
    ny, nx = 400, 400
    # Three exposures covering overlapping sub-rectangles with unequal weights
    # that intentionally disagree with 1/FSCALE^2.
    rects = [
        ("exp0", (0, 260, 0, 400), 0.05, 0.50),
        ("exp1", (140, 400, 0, 400), 0.15, 0.80),
        ("exp2", (0, 400, 180, 400), 0.08, 0.40),
    ]
    tile_wt = np.zeros((ny, nx), dtype=np.float32)
    ccds = []
    for exp, (x0, x1, y0, y1), wt, fsc in rects:
        tile_wt[y0:y1, x0:x1] += wt
        w_c = w_tile.deepcopy()
        w_c.wcs.crpix = [w_tile.wcs.crpix[0] - x0, w_tile.wcs.crpix[1] - y0]
        ccds.append(
            dict(
                exp=exp,
                ccd=0,
                wcs=w_c,
                shape=(y1 - y0, x1 - x0),
                psf_path="",
                fscale=fsc,
            )
        )
    # Add 5% cosmic-ray / bad-pixel weight drops to verify median robustness.
    rng = np.random.default_rng(11)
    tile_wt[rng.random((ny, nx)) < 0.05] *= 0.2

    solved, info = pf.solve_coadd_exposure_weights(w_tile, tile_wt, ccds, n_grid=64)
    assert info["rank"] == 3
    assert info["rel_resid"] < 0.01
    for exp, _, wt, _ in rects:
        assert solved[exp] == pytest.approx(wt, rel=0.01)

    # Weightless fallback uses 1 / FSCALE.
    fb, fb_info = pf.solve_coadd_exposure_weights(w_tile, None, ccds)
    assert fb_info["n_regions"] == 0
    assert fb["exp0"] / fb["exp1"] == pytest.approx(0.80 / 0.50, rel=1e-6)


def test_solve_coadd_exposure_weights_excludes_ccd_edges_and_outliers():
    w_tile = _make_wcs()
    ny, nx = 400, 400
    # exp0 covers the whole tile; exp1 covers the left half (x < 200); exp2 covers
    # the bottom half (y < 200). On the strip x in [185, 200) inside exp1's CCD
    # border, exp1 is still present in tile_wt; excluding near_edge points avoids
    # mislabeling that strip as {exp0} or {exp0, exp2}.
    rects = [
        ("exp0", (0, 400, 0, 400), 0.10),
        ("exp1", (0, 200, 0, 400), 0.25),
        ("exp2", (0, 400, 0, 200), 0.07),
    ]
    tile_wt = np.zeros((ny, nx), dtype=np.float32)
    ccds = []
    for exp, (x0, x1, y0, y1), wt in rects:
        tile_wt[y0:y1, x0:x1] += wt
        w_c = w_tile.deepcopy()
        w_c.wcs.crpix = [w_tile.wcs.crpix[0] - x0, w_tile.wcs.crpix[1] - y0]
        ccds.append(
            dict(
                exp=exp,
                ccd=0,
                wcs=w_c,
                shape=(y1 - y0, x1 - x0),
                psf_path="",
                fscale=1.0,
            )
        )
    # Add a 4th exposure that only overlaps exp0 in the top-right corner, with a
    # corrupted weight pocket covering a sub-region to exercise Cauchy IRLS.
    w_c3 = w_tile.deepcopy()
    w_c3.wcs.crpix = [w_tile.wcs.crpix[0] - 260, w_tile.wcs.crpix[1] - 260]
    ccds.append(
        dict(exp="exp3", ccd=0, wcs=w_c3, shape=(140, 140), psf_path="", fscale=1.0)
    )
    tile_wt[260:400, 260:400] += 0.18
    # Corrupt a small corner where exp1+exp2+exp0 overlap (does not match additive sum)
    tile_wt[20:60, 20:60] *= 0.4

    solved, info = pf.solve_coadd_exposure_weights(w_tile, tile_wt, ccds, n_grid=80)
    assert info["rank"] == 4
    assert info["rel_resid"] < 0.01
    for exp, _, wt in rects:
        assert solved[exp] == pytest.approx(wt, rel=0.01)
    assert solved["exp3"] == pytest.approx(0.18, rel=0.01)


def test_coadd_r_psfs_weights_wing_and_medoid():
    w_tile = _make_wcs()
    ny, nx = 400, 400
    p_sharp = _moffat_stamp(51, fwhm=2.8, beta=2.5)
    p_broad = _moffat_stamp(51, fwhm=5.2, beta=2.5)

    w0_l = w_tile.deepcopy()
    w0_r = w_tile.deepcopy()
    w0_r.wcs.crpix = [w_tile.wcs.crpix[0] - 210.0, w_tile.wcs.crpix[1]]

    tile_wt = np.full((ny, nx), 1.0, dtype=np.float32)  # exp1 weight = 1.0
    tile_wt[:, :190] += 3.0                              # exp0 weight = 3.0
    tile_wt[:, 210:] += 3.0
    ccds = [
        dict(exp="exp0", ccd=0, wcs=w0_l, shape=(ny, 190), psf_path=dict(stamp=p_sharp), fscale=1.0),
        dict(exp="exp0", ccd=1, wcs=w0_r, shape=(ny, 190), psf_path=dict(stamp=p_sharp), fscale=1.0),
        dict(exp="exp1", ccd=0, wcs=w_tile, shape=(ny, nx), psf_path=dict(stamp=p_broad), fscale=1.0),
    ]

    x_pix = np.array([100.0, 300.0, 120.0, 280.0, 200.0, 200.0])
    y_pix = np.array([200.0, 200.0, 200.0, 200.0, 150.0, 250.0])
    res = pf.coadd_r_psfs(
        w_tile, (ny, nx), tile_wt, ccds, x_pix, y_pix,
        size=41, n_cell=1, wing=True,
        eval_psf=_mock_eval_psf, wing_fn=_mock_wing,
    )
    assert res is not None
    assert res["n_groups"] == 2  # {exp0, exp1} and {exp1}

    w_sharp = _mock_wing(p_sharp[None])[0]
    w_broad = _mock_wing(p_broad[None])[0]
    c = w_sharp.shape[0] // 2
    yy, xx = np.mgrid[-20:21, -20:21]
    in41 = np.hypot(xx, yy) < 20.5

    ref_both = 0.75 * w_sharp[c - 20 : c + 21, c - 20 : c + 21] + 0.25 * w_broad[c - 20 : c + 21, c - 20 : c + 21]
    ref_both = np.where(in41, ref_both, 0.0)
    ref_fin_both = float(ref_both.sum())
    ref_both /= ref_fin_both

    ref_gap = np.where(in41, w_broad[c - 20 : c + 21, c - 20 : c + 21], 0.0)
    ref_fin_gap = float(ref_gap.sum())
    ref_gap /= ref_fin_gap

    g_both = res["index"][0]
    g_gap = res["index"][4]
    assert g_both != g_gap
    assert np.all(res["index"][:4] == g_both)
    assert np.all(res["index"][4:] == g_gap)
    np.testing.assert_allclose(res["psf"][g_both], ref_both, atol=2e-4)
    np.testing.assert_allclose(res["psf"][g_gap], ref_gap, atol=2e-4)
    assert res["wing_scale"][g_both] == pytest.approx(1.0 / ref_fin_both, rel=5e-4)
    assert res["wing_scale"][g_gap] == pytest.approx(1.0 / ref_fin_gap, rel=5e-4)
    assert res["wing_scale"][g_gap] > 1.005 and res["wing_scale"][g_both] > 1.005


def test_ccd_candidate_mask_trig_parity_and_large_margin():
    from sourcier.geometry import ccd_candidate_mask

    w = _make_wcs()
    ra = np.array([180.0, 180.05, 185.0, 0.0])
    dec = np.array([30.0, 30.02, 35.0, -60.0])
    trig = (np.radians(ra), np.sin(np.radians(dec)), np.cos(np.radians(dec)))
    m_direct = ccd_candidate_mask(w, ra, dec, [0, 1000, 0, 1000])
    m_trig = ccd_candidate_mask(w, ra, dec, [0, 1000, 0, 1000], _trig=trig)
    np.testing.assert_array_equal(m_direct, m_trig)
    assert m_direct[0] and not m_direct[-1]
    assert ccd_candidate_mask(w, ra, dec, [0, 1000, 0, 1000], margin_frac=1e4).all()


def test_public_api_is_clean_and_galsim_free():
    import subprocess
    import sys

    import sourcier

    assert sourcier.__all__ == sorted(sourcier.__all__)
    assert "smooth" in sourcier.__all__
    assert not hasattr(sourcier, "moments")
    for name in sourcier.__all__:
        assert hasattr(sourcier, name)
    res = subprocess.run(
        [sys.executable, "-c", "import sys, sourcier; assert 'galsim' not in sys.modules"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
