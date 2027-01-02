"""Tests for isotropic PSF homogenization and paired-shear metadetection."""

import galsim
import numpy as np
import pytest
from astropy.io import fits

from sourcier import core, psf_filter as pf, shear as md

GAUSS7 = np.exp(
    -0.5 * np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) / 1.3**2
).astype(np.float32)
GAUSS7 /= GAUSS7.sum()


def _header(side):
    hdr = fits.Header()
    hdr.update(
        CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=180.0, CRVAL2=40.0,
        CRPIX1=side / 2, CRPIX2=side / 2, CD1_1=-5.2e-5, CD2_2=5.2e-5,
        CD1_2=0.0, CD2_1=0.0, GAIN=0.0, SATURATE=1e9,
    )
    return hdr


def _psf_stamp(size=31, fwhm=3.6, beta=3.0, g1=0.08, g2=-0.05):
    obj = galsim.Moffat(beta=beta, fwhm=fwhm).shear(g1=g1, g2=g2)
    arr = obj.drawImage(nx=size, ny=size, scale=1.0, method="sb").array
    return (arr / arr.sum()).astype(np.float64)


def test_homogenize_psf_makes_anisotropic_star_round_and_noise_isotropic():
    """homogenize_psf turns a strongly sheared Moffat star into a round Gaussian and calibrates correlated noise."""
    psf = _psf_stamp(31, fwhm=3.8, beta=3.0, g1=0.12, g2=-0.08)
    side = 128
    # Draw a star in the center with the exact anisotropic PSF
    star = np.zeros((side, side), dtype=np.float64)
    c = side // 2
    h = psf.shape[0] // 2
    star[c - h : c + h + 1, c - h : c + h + 1] = 1e4 * psf

    iso, info = md.homogenize_psf(star, psf, var=1.0, fixnoise=False)
    g1_out, g2_out, sig_out = pf.moments(iso[c - 15 : c + 16, c - 15 : c + 16])
    assert abs(g1_out) < 2e-3
    assert abs(g2_out) < 2e-3
    assert sig_out == pytest.approx(info["target_sigma"], rel=5e-3)

    # Pure white noise + fixnoise=True: exact filtered noise calibration & isotropic autocorrelation
    rng = np.random.default_rng(17)
    n_side = 512
    noise_in = rng.normal(0.0, 2.0, (n_side, n_side)).astype(np.float32)
    iso_n, info_n = md.homogenize_psf(
        noise_in, psf, var=4.0, fixnoise=True, rng=np.random.default_rng(18)
    )
    # Check exact Parseval noise factor after smoothing with GAUSS7
    filt_n, sig_w = core.smooth(iso_n, np.full_like(iso_n, 4.0), GAUSS7)
    white_k = np.sqrt(np.sum(GAUSS7.astype(np.float64) ** 2))
    sig_exact = sig_w * (info_n["noise_factor"](GAUSS7) / white_k)
    interior = slice(32, -32)
    assert (filt_n[interior, interior] / sig_exact[interior, interior]).std() == pytest.approx(1.0, abs=0.03)

    # Check 1-px lag autocorrelation anisotropy (g1 and g2) is cancelled by fixnoise
    # both at zero shear and under nonzero metacal shear (co-moving fixnoise).
    for g1_t, g2_t in ((0.0, 0.0), (0.04, -0.03)):
        iso_t, _ = md.metacal_shear(
            noise_in, psf, var=4.0, g1=g1_t, g2=g2_t, fixnoise=True, rng=np.random.default_rng(18)
        )
        sub = iso_t[32:-32, 32:-32].astype(np.float64)
        c_x = np.mean(sub[:, :-1] * sub[:, 1:])
        c_y = np.mean(sub[:-1, :] * sub[1:, :])
        c_d1 = np.mean(sub[:-1, :-1] * sub[1:, 1:])
        c_d2 = np.mean(sub[:-1, 1:] * sub[1:, :-1])
        var0 = np.mean(sub * sub)
        assert abs(c_x - c_y) / var0 < 0.015
        assert abs(c_d1 - c_d2) / var0 < 0.015


def test_metacal_shear_recovers_exact_shear_on_noiseless_galaxies():
    """metacal_shear produces a round reconvolution PSF and exact shear calibration on GalSim galaxies."""
    psf_obj = galsim.Moffat(beta=3.0, fwhm=3.6).shear(g1=0.07, g2=-0.04)
    psf = psf_obj.drawImage(nx=31, ny=31, scale=1.0, method="sb").array
    psf = (psf / psf.sum()).astype(np.float64)

    # Draw a sheared galaxy (true g1=+0.025, g2=-0.015) convolved with anisotropic PSF
    true_g1, true_g2 = 0.025, -0.015
    gal_obj = galsim.Exponential(half_light_radius=2.5).shear(g1=true_g1, g2=true_g2)
    obs = galsim.Convolve(gal_obj, psf_obj).withFlux(1e5)
    side = 128
    img = obs.drawImage(nx=side, ny=side, scale=1.0, method="sb").array.astype(np.float64)

    # Also verify a star stays round under EVERY shear arm!
    star = psf_obj.withFlux(1e5).drawImage(nx=side, ny=side, scale=1.0, method="sb").array
    tsig = md.default_target_sigma(psf, dilation=1.25)
    for g1_s, g2_s in ((0.0, 0.0), (0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)):
        st_m, _ = md.metacal_shear(star, psf, g1=g1_s, g2=g2_s, target_sigma=tsig, fixnoise=False)
        sg1, sg2, _ = pf.moments(st_m[40:88, 40:88])
        assert abs(sg1) < 2e-3 and abs(sg2) < 2e-3

    # Run metadetect noiseless (tiny noise) and check shear_response recovers (true_g1, true_g2) to < 2e-3!
    wt = np.full((side, side), 1e4, dtype=np.float32)  # sigma_pix = 0.01 (SNR ~ 1e6)
    cats = md.metadetect(
        img.astype(np.float32), wt, _header(side), psf,
        step=0.01, nsigma=5.0, filtered_nsigma=5.0, fixnoise=False,
    )
    resp = md.shear_response(cats, e1_key="G1_WIN", e2_key="G2_WIN")
    assert resp["counts"]["noshear"] == 1
    assert resp["g1"] == pytest.approx(true_g1, abs=1.5e-3)
    assert resp["g2"] == pytest.approx(true_g2, abs=1.5e-3)


def test_metadetect_recovers_exact_shear_on_noisy_isolated_and_blended_pairs():
    """metadetect recovers exact shear on noisy isolated galaxies and captures close-pair detection response."""
    from scipy.spatial import cKDTree

    psf_obj = galsim.Moffat(beta=3.5, fwhm=3.5).shear(g1=0.06, g2=0.03)
    # Pixel-integrated PSF matches galaxy images drawn with method="auto" (as PSFEx/empirical stars measure).
    psf = psf_obj.drawImage(nx=31, ny=31, scale=1.0, method="auto").array
    psf = (psf / psf.sum()).astype(np.float64)

    def draw_at(canvas, x, y, profile):
        n = profile.getGoodImageSize(1.0)
        st = profile.drawImage(nx=n, ny=n, scale=1.0, center=galsim.PositionD(x + 1, y + 1))
        b = st.bounds & galsim.ImageD(canvas, xmin=1, ymin=1).bounds
        galsim.ImageD(canvas, xmin=1, ymin=1)[b] += st[b]

    def build_pair_scene(n_grid, sep_range, true_g1=0.025, seed=42):
        side = n_grid * 64
        rng = np.random.default_rng(seed)
        img_p = np.zeros((side, side), dtype=np.float64)
        img_m = np.zeros((side, side), dtype=np.float64)
        grid_c = np.arange(32, side, 64)[:n_grid]
        n_pairs = (n_grid * n_grid) // 2
        seps = np.linspace(sep_range[0], sep_range[1], n_pairs)
        e_ints = rng.uniform(0.0, 0.25, n_pairs)
        phis = rng.uniform(0.0, np.pi, n_pairs)
        idx = 0
        for yc in grid_c:
            for xc in grid_c:
                k = idx // 2
                rot90 = idx % 2
                half_sep = 0.5 * seps[k]
                theta = phis[k] + (0.5 * np.pi if rot90 else 0.0)
                e_mag = e_ints[k]
                e1_0 = e_mag * np.cos(2.0 * theta)
                e2_0 = e_mag * np.sin(2.0 * theta)
                dx0, dy0 = half_sep * np.cos(theta), half_sep * np.sin(theta)
                idx += 1
                for sign, canvas in ((+1.0, img_p), (-1.0, img_m)):
                    g1 = sign * true_g1
                    norm = 1.0 / np.sqrt(1.0 - g1 * g1)
                    for sgn_p in (-1.0, 1.0):
                        px = xc + sgn_p * dx0 * (1.0 + g1) * norm
                        py = yc + sgn_p * dy0 * (1.0 - g1) * norm
                        g_obj = galsim.Exponential(half_light_radius=1.8).shear(g1=e1_0, g2=e2_0).shear(g1=g1, g2=0.0)
                        prof = galsim.Convolve(g_obj, psf_obj).withFlux(8000.0)
                        draw_at(canvas, px, py, prof)
        noise = rng.normal(0.0, 2.0, (side, side))
        wt = np.full((side, side), 0.25, dtype=np.float32)
        return (img_p + noise).astype(np.float32), (img_m + noise).astype(np.float32), wt, side

    true_g1 = 0.025
    sel = lambda c: (c["SNR_WIN"] > 10.0) & (c["FLAGS_WIN"] == 0)

    # 1. Noisy isolated galaxies with anisotropic PSF + co-moving fixnoise + multi-cell tiling: |m| < 0.015
    ip_iso, im_iso, wt_iso, side_iso = build_pair_scene(10, (26.0, 28.0), true_g1=true_g1)
    cp_iso = md.metadetect(
        ip_iso, wt_iso, _header(side_iso), psf,
        step=0.01, nsigma=4.0, filtered_nsigma=4.0, fixnoise=True, seed=5, patch_size=320,
    )
    cm_iso = md.metadetect(
        im_iso, wt_iso, _header(side_iso), psf,
        step=0.01, nsigma=4.0, filtered_nsigma=4.0, fixnoise=True, seed=5, patch_size=320,
    )
    rp_iso = md.shear_response(cp_iso, mask_fn=sel)
    rm_iso = md.shear_response(cm_iso, mask_fn=sel)
    r11_iso = 0.5 * (rp_iso["R11"] + rm_iso["R11"])
    m_iso = (0.5 * (rp_iso["e1"] - rm_iso["e1"]) / r11_iso) / true_g1 - 1.0
    assert abs(m_iso) < 0.015, f"Expected |m| < 0.015 on noisy isolated galaxies, got m={m_iso:+.4f}"

    # 2. Close pairs spanning the merge/split transition (3.5..8.5 px): metadetect captures the
    # negative blending/detection response (R_meta < R_nodet) and recovers |m| < 0.06.
    ip_bl, im_bl, wt_bl, side_bl = build_pair_scene(16, (3.5, 8.5), true_g1=true_g1)
    cp_bl = md.metadetect(
        ip_bl, wt_bl, _header(side_bl), psf,
        step=0.01, nsigma=4.0, filtered_nsigma=4.0, fixnoise=True, seed=5, patch_size=512,
    )
    cm_bl = md.metadetect(
        im_bl, wt_bl, _header(side_bl), psf,
        step=0.01, nsigma=4.0, filtered_nsigma=4.0, fixnoise=True, seed=5, patch_size=512,
    )
    rp_bl = md.shear_response(cp_bl, mask_fn=sel)
    rm_bl = md.shear_response(cm_bl, mask_fn=sel)
    r11_bl = 0.5 * (rp_bl["R11"] + rm_bl["R11"])
    de1_bl = 0.5 * (rp_bl["e1"] - rm_bl["e1"])
    m_bl = (de1_bl / r11_bl) / true_g1 - 1.0
    assert abs(m_bl) < 0.06, f"Expected |m| < 0.06 on close pairs, got m={m_bl:+.4f} (R11={r11_bl:.4f})"

    # Verify fixed-detection response R_nodet misses the negative detection/blending response
    r_nds = []
    for cats in (cp_bl, cm_bl):
        c0 = cats["noshear"]
        m0 = sel(c0)
        u0 = np.column_stack([c0["X_UNSHEARED"][m0], c0["Y_UNSHEARED"][m0]])
        means = {}
        for arm in ("1p", "1m"):
            ca = cats[arm]
            ua = np.column_stack([ca["X_UNSHEARED"], ca["Y_UNSHEARED"]])
            da, ia = cKDTree(ua).query(u0)
            ok = (da < 2.0) & np.isfinite(ca["G1_WIN"][ia])
            means[arm] = float(np.mean(ca["G1_WIN"][ia[ok]]))
        r_nds.append((means["1p"] - means["1m"]) / 0.02)
    assert r11_bl < float(np.mean(r_nds))
