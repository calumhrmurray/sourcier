"""Unit and statistical calibration tests for sourcier.multiband."""

import numpy as np
import pytest
from astropy.io import fits
from scipy import stats

from sourcier import multiband as mb

GAUSS7 = np.exp(
    -0.5 * np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 1.3**2
).astype(np.float32)
GAUSS7 /= GAUSS7.sum()


def _header(side):
    hdr = fits.Header()
    hdr.update(
        CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=180.0, CRVAL2=40.0,
        CRPIX1=side / 2, CRPIX2=side / 2, CD1_1=-5.2e-5, CD2_2=5.2e-5,
        CD1_2=0.0, CD2_1=0.0, GAIN=2.0, SATURATE=60000.0,
    )
    return hdr


def test_combine_bands_linear_exact_calibration_and_partial_masks():
    """Optimal inverse-variance linear stack gives exact N(0,1) S/N and unbiased flux across varying masks."""
    rng = np.random.default_rng(11)
    ny, nx = 256, 256
    sigmas = [1.0, 2.5, 0.5, 4.0]
    weights = [1.0, 1.8, 0.6, 2.2]
    filts, noises = [], []
    for b, s in enumerate(sigmas):
        n_b = np.full((ny, nx), s, dtype=np.float32)
        # Distinct mask geometry per band so coverage ranges from k=0..4,
        # with all 4 bands masked on [:32, :32].
        n_b[:32, :32] = 0.0
        if b == 0:
            n_b[:64, :] = 0.0
        elif b == 1:
            n_b[:, :64] = np.nan
        elif b == 2:
            n_b[128:, 128:] = 0.0
        good = np.isfinite(n_b) & (n_b > 0)
        f_b = np.where(good, rng.normal(0.0, s, (ny, nx)), 1e9).astype(np.float32)
        filts.append(f_b)
        noises.append(n_b)

    comb, comb_n = mb.combine_bands(filts, noises, mode="linear", weights=weights)
    assert np.isfinite(comb).all() and np.isfinite(comb_n).all()
    # Region where all 4 bands are masked must be exactly 0
    assert (comb[:32, :32] == 0).all() and (comb_n[:32, :32] == 0).all()
    valid = comb_n > 0
    snr = comb[valid] / comb_n[valid]
    assert abs(snr.mean()) < 0.02
    assert snr.std() == pytest.approx(1.0, abs=0.02)

    # Inject a source with exact SED S_b = 100 * weights[b]: recovered flux == 100, optimal SNR
    for b, w in enumerate(weights):
        filts[b][100, 100] = 100.0 * w
    comb2, comb_n2 = mb.combine_bands(filts, noises, mode="linear", weights=weights)
    assert comb2[100, 100] == pytest.approx(100.0, rel=1e-5)
    expected_snr = 100.0 * np.sqrt(sum((w / s) ** 2 for w, s in zip(weights, sigmas)))
    assert comb2[100, 100] / comb_n2[100, 100] == pytest.approx(expected_snr, rel=1e-5)


@pytest.mark.parametrize("positive", [True, False])
def test_combine_bands_chi2_uniform_fpr_across_band_coverages(positive):
    """Chi-squared Gaussian-equivalent significance gives identical false-positive rate for k=1..5 bands."""
    rng = np.random.default_rng(23 if positive else 29)
    ny, nx = 500, 500
    nb = 5
    # Create 5 horizontal strips of 100 rows each with exact coverage k = 1, 2, 3, 4, 5
    filts, noises = [], []
    for b in range(nb):
        n_b = np.zeros((ny, nx), dtype=np.float32)
        n_b[b * 100 :, :] = 1.5 + 0.5 * b
        f_b = rng.normal(0.0, 1.5 + 0.5 * b, (ny, nx)).astype(np.float32)
        filts.append(f_b)
        noises.append(n_b)

    z_eq, c_noise = mb.combine_bands(filts, noises, mode="chi2", positive=positive)
    assert np.isfinite(z_eq).all()
    assert (c_noise == 1.0).all()

    # Check exact single-band identity when positive=True
    if positive:
        np.testing.assert_allclose(z_eq[:100], filts[0][:100] / noises[0][:100], atol=1e-5)

    # Check tail probabilities P(z_eq > t) match exact Normal survival sf(t) for every k = 1..5!
    for thresh in (1.5, 2.5, 3.0):
        expected_p = float(stats.norm.sf(thresh))
        for k in range(1, nb + 1):
            strip = z_eq[(k - 1) * 100 : k * 100]
            emp_p = float((strip > thresh).mean())
            se = np.sqrt(expected_p * (1.0 - expected_p) / strip.size)
            assert abs(emp_p - expected_p) < max(4.0 * se, 2e-3), f"k={k}, thresh={thresh}: emp={emp_p}, exp={expected_p}"

    # Verify extreme high-S/N overflow tail (SNR = 1000 per band) stays finite and exact
    for b in range(nb):
        filts[b][450, 250] = 1000.0 * noises[b][450, 250]
    z_hi, _ = mb.combine_bands(filts, noises, mode="chi2", positive=positive)
    assert np.isfinite(z_hi[450, 250])
    # For 5 bands each at 1000 sigma, Q = 5e6, so z_eq ~ sqrt(5e6) = 2236
    assert z_hi[450, 250] == pytest.approx(np.sqrt(5.0) * 1000.0, rel=1e-2)

    # Verify negative artifact is rejected when positive=True and detected when positive=False
    for b in range(nb):
        filts[b][450, 100] = -20.0 * noises[b][450, 100]
    z_neg, _ = mb.combine_bands(filts, noises, mode="chi2", positive=positive)
    if positive:
        assert z_neg[450, 100] < 0.0
    else:
        assert z_neg[450, 100] > 40.0


def test_detect_multiband_recovers_dropouts_and_faint_multi_band_sources():
    """detect_multiband(mode='chi2') recovers red/blue single-band dropouts AND faint flat-SED sources."""
    rng = np.random.default_rng(77)
    side = 256
    y, x = np.mgrid[:side, :side].astype(np.float32)
    psf = np.exp(-0.5 * np.add.outer(np.arange(-7, 8) ** 2, np.arange(-7, 8) ** 2) / 1.6**2).astype(np.float32)
    psf /= psf.sum()

    im_g = rng.normal(0.0, 1.0, (side, side)).astype(np.float32)
    im_r = rng.normal(0.0, 1.0, (side, side)).astype(np.float32)
    im_z = rng.normal(0.0, 1.0, (side, side)).astype(np.float32)
    wt = np.ones((side, side), dtype=np.float32)

    def add_src(im, sy, sx, amp):
        im += (amp * np.exp(-0.5 * ((y - sy) ** 2 + (x - sx) ** 2) / 1.6**2)).astype(np.float32)

    # 1. Blue dropout (visible only in g, invisible in r/z) at (64, 64)
    add_src(im_g, 64.0, 64.0, 4.5)
    # 2. Red dropout (visible only in z, invisible in g/r) at (64, 192)
    add_src(im_z, 64.0, 192.0, 4.5)
    # 3. Faint flat-SED source (~3.2 sigma per band -> >5 sigma combined!) at (192, 128)
    for im in (im_g, im_r, im_z):
        add_src(im, 192.0, 128.0, 1.6)

    bands = [
        dict(image=im_r, weight=wt, psf=psf),
        dict(image=im_g, weight=wt, psf=psf),
        dict(image=im_z, weight=wt, psf=psf),
    ]
    cat_chi2, _, _, _ = mb.detect_multiband(
        bands, _header(side), GAUSS7, nsigma=4.0, filtered_nsigma=4.5, mode="chi2", minarea=3
    )
    det_yx = np.column_stack([cat_chi2["YWIN_IMAGE"] - 1.0, cat_chi2["XWIN_IMAGE"] - 1.0])
    for sy, sx in ((64.0, 64.0), (64.0, 192.0), (192.0, 128.0)):
        d = np.hypot(det_yx[:, 0] - sy, det_yx[:, 1] - sx)
        assert d.min() < 2.0

    # Also test linear mode recovers the flat-SED source cleanly
    cat_lin, _, _, _ = mb.detect_multiband(
        bands, _header(side), GAUSS7, nsigma=4.0, filtered_nsigma=4.5, mode="linear", minarea=3
    )
    det_lin = np.column_stack([cat_lin["YWIN_IMAGE"] - 1.0, cat_lin["XWIN_IMAGE"] - 1.0])
    assert np.hypot(det_lin[:, 0] - 192.0, det_lin[:, 1] - 128.0).min() < 2.0


def test_calibrate_filtered_noise_fixes_correlated_resampled_coadds():
    """Empirical sky-dispersion scaling corrects positively correlated coadd noise without altering white noise."""
    from scipy import ndimage
    from sourcier import core

    rng = np.random.default_rng(101)
    side = 512
    white = rng.normal(0.0, 2.0, (side, side)).astype(np.float32)
    var = np.full((side, side), 4.0, dtype=np.float32)
    f_w, n_w = core.smooth(white, var, GAUSS7)
    n_w_cal = mb._calibrate_filtered_noise(f_w, n_w)
    # White noise stays effectively unchanged (ratio == 1.0 within sampling)
    assert np.median(n_w_cal / n_w) == pytest.approx(1.0, abs=0.03)

    # Upsampled/correlated coadd noise (like Pan-STARRS i resampled to 0.186"/px)
    corr = ndimage.gaussian_filter(white, sigma=0.9)
    corr *= float(2.0 / np.std(corr))
    f_c, n_c = core.smooth(corr.astype(np.float32), var, GAUSS7)
    raw_std = float((f_c / n_c).std())
    assert raw_std > 1.5
    n_c_cal = mb._calibrate_filtered_noise(f_c, n_c)
    assert float((f_c / n_c_cal).std()) == pytest.approx(1.0, abs=0.04)
