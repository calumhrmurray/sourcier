"""Generate the ``sourcier`` README banner from a rich simulated galaxy field.

Left side: two slightly offset cards from a real simulated image run through
``sourcier.detect_image`` — the PSF-matched filter card (top-left, marking found
locations with ``+``) and the compact-filter separation card (bottom-right,
showing separated footprints/ellipses across big galaxies, edge-on discs,
spirals, companions in halos, close pairs, and faint sources).
Right side: serif wordmark and subtitle on warm paper (no rainbow bar).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, FancyBboxPatch
from scipy.signal import fftconvolve

import sourcier

# Standard 7x7 round Gaussian outline kernel (FWHM = 3.0 px)
ROUND_KERNEL = np.array(
    [
        [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
        [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
        [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
        [0.068707, 0.296069, 0.710525, 0.951108, 0.710525, 0.296069, 0.068707],
        [0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328],
        [0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388],
        [0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963],
    ],
    dtype=np.float64,
)


def moffat_psf(size=25, fwhm=3.6, beta=3.5, axis_ratio=0.62):
    half = size // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    r2 = (xx / (alpha / np.sqrt(axis_ratio))) ** 2 + (
        yy / (alpha * np.sqrt(axis_ratio))
    ) ** 2
    s = (1.0 + r2) ** (-beta)
    return s / s.sum()


def sersic_stamp(size, reff, n, axis_ratio, angle_deg, spiral_amp=0.0):
    """2D Sersic profile (optional smooth logarithmic spiral arms), unit sum."""
    half = size // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    th = np.deg2rad(angle_deg)
    u = xx * np.cos(th) + yy * np.sin(th)
    v = -xx * np.sin(th) + yy * np.cos(th)
    r = np.hypot(u, v / max(axis_ratio, 0.15))
    bn = 1.9992 * n - 0.3271
    prof = np.exp(-bn * ((np.maximum(r, 0.15) / reff) ** (1.0 / n) - 1.0))
    if spiral_amp > 0.0:
        phi = np.arctan2(v / max(axis_ratio, 0.15), u)
        arm = np.cos(2.0 * phi - 3.6 * np.log(np.maximum(r / (0.35 * reff), 0.2)))
        # Smooth modulation peaking in the disc, fading at centre and outskirts
        env = np.exp(-0.5 * ((r / reff - 1.0) / 0.7) ** 2)
        prof *= 1.0 + spiral_amp * env * arm
    prof = np.clip(prof, 0.0, None)
    return prof / prof.sum()


def add_stamp(img, stamp, x0, y0, flux):
    ny, nx = img.shape
    h = stamp.shape[0] // 2
    y_lo, y_hi = max(y0 - h, 0), min(y0 + h + 1, ny)
    x_lo, x_hi = max(x0 - h, 0), min(x0 + h + 1, nx)
    sy_lo, sx_lo = y_lo - (y0 - h), x_lo - (x0 - h)
    sy_hi, sx_hi = sy_lo + (y_hi - y_lo), sx_lo + (x_hi - x_lo)
    img[y_lo:y_hi, x_lo:x_hi] += flux * stamp[sy_lo:sy_hi, sx_lo:sx_hi]


def simulate_field(seed=23, side=260):
    rng = np.random.default_rng(seed)
    psf = moffat_psf(size=25, fwhm=3.6, beta=3.5, axis_ratio=0.62)
    scene = np.zeros((side, side), dtype=np.float64)

    # 1. Big galaxies with diverse morphologies (extended elliptical, big inclined
    #    spiral with arms, big edge-on disc, big bulge+disc with a close companion)
    big_galaxies = [
        # (name, x, y, flux, reff, n, q, angle, spiral_amp)
        ("big_elliptical", 44, 198, 7500.0, 10.5, 3.0, 0.78, 25.0, 0.0),
        ("big_spiral", 196, 178, 6800.0, 11.5, 1.1, 0.68, -28.0, 0.28),
        ("big_edgeon", 86, 48, 4200.0, 11.0, 1.0, 0.22, 66.0, 0.0),
        ("big_host_centre", 128, 134, 6200.0, 9.5, 2.2, 0.85, 12.0, 0.0),
        ("big_inclined_disc", 212, 224, 3800.0, 9.5, 1.0, 0.30, 18.0, 0.15),
    ]
    for _, x0, y0, flux, reff, n, q, ang, sp in big_galaxies:
        st = sersic_stamp(91, reff, n, q, ang, spiral_amp=sp)
        add_stamp(scene, st, x0, y0, flux)

    # Companion sitting right inside big_host_centre's halo (tests deblending)
    add_stamp(scene, sersic_stamp(41, 2.2, 1.2, 0.85, 0.0), 119, 141, 950.0)

    # 2. Blended close pairs of medium galaxies
    pairs = [
        (82, 102, 1400.0, 3.2, 1.2, 0.80, 15.0),
        (89, 109, 950.0, 2.6, 1.0, 0.75, -10.0),
        (170, 102, 1300.0, 3.4, 1.4, 0.70, 40.0),
        (172, 92, 1100.0, 3.0, 1.0, 0.65, -20.0),
        (124, 66, 1050.0, 2.8, 1.0, 0.55, 35.0),
        (132, 74, 850.0, 2.4, 1.2, 0.75, -15.0),
    ]
    for x0, y0, flux, reff, n, q, ang in pairs:
        add_stamp(scene, sersic_stamp(45, reff, n, q, ang), x0, y0, flux)

    # 3. Medium & small field galaxies with varied inclinations + faint sources
    extra = [
        (146, 190, 2400.0, 6.2, 1.6, 0.62, -42.0),
        (228, 126, 2600.0, 5.8, 1.8, 0.74, -50.0),
        (232, 174, 1700.0, 6.0, 1.0, 0.26, 72.0),
        (18, 86, 2500.0, 6.5, 1.2, 0.42, -22.0),
        (168, 44, 1800.0, 5.5, 1.0, 0.30, -14.0),
        (28, 240, 1100.0, 4.0, 1.0, 0.48, -18.0),
        (56, 224, 1300.0, 4.4, 1.1, 0.38, -28.0),
        (174, 240, 1400.0, 4.2, 1.5, 0.75, 10.0),
        (36, 146, 800.0, 2.6, 1.0, 0.85, 0.0),
        (60, 172, 650.0, 2.4, 1.0, 0.72, 30.0),
        (106, 166, 700.0, 2.2, 1.2, 0.82, 0.0),
        (156, 152, 620.0, 2.4, 1.0, 0.68, -35.0),
        (198, 76, 540.0, 2.2, 1.0, 0.80, 20.0),
        (236, 62, 680.0, 2.6, 1.2, 0.70, -45.0),
        (220, 32, 520.0, 2.5, 1.0, 0.42, 48.0),
        (30, 38, 600.0, 2.2, 1.0, 0.85, 0.0),
        (54, 116, 480.0, 2.0, 1.0, 0.75, 10.0),
        (110, 198, 420.0, 2.0, 1.0, 0.85, 0.0),
        (150, 226, 550.0, 2.4, 1.0, 0.70, -20.0),
        (188, 212, 440.0, 2.1, 1.0, 0.82, 0.0),
        (102, 24, 580.0, 2.5, 1.1, 0.78, 15.0),
        (144, 18, 460.0, 2.0, 1.0, 0.65, -25.0),
        # Faint point-like sources
        (186, 138, 150.0, 0.9, 1.0, 0.95, 0.0),
        (76, 152, 140.0, 0.9, 1.0, 0.95, 0.0),
        (140, 104, 160.0, 0.9, 1.0, 0.95, 0.0),
        (214, 96, 145.0, 0.9, 1.0, 0.95, 0.0),
        (50, 74, 155.0, 0.9, 1.0, 0.95, 0.0),
    ]
    for x0, y0, flux, reff, n, q, ang in extra:
        add_stamp(scene, sersic_stamp(51, reff, n, q, ang), x0, y0, flux)

    # Convolve entire scene with the elliptical PSF and add white noise
    img = fftconvolve(scene, psf, mode="same") + rng.normal(0.0, 1.0, size=(side, side))
    img = img.astype(np.float32)

    ker_match = psf[5:20, 5:20].copy()
    ker_match /= ker_match.sum()
    filtered = fftconvolve(img, ker_match[::-1, ::-1], mode="same").astype(np.float32)

    header = fits.Header(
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
            GAIN=1e6,
            SATURATE=1e9,
        )
    )
    eff_pix = 1.0 / np.sqrt(np.sum((ROUND_KERNEL / ROUND_KERNEL.sum()) ** 2))
    cat, seg, _, _ = sourcier.detect_image(
        img,
        np.ones((side, side), np.float32),
        header,
        ROUND_KERNEL,
        nsigma=1.5 * eff_pix,
        minarea=3,
        mesh=130,
        mesh_filter=3,
        filtered=filtered,
        filtered_nsigma=4.0,
    )
    return img, filtered, cat, seg, big_galaxies


def main():
    img, filtered, cat, seg, big_galaxies = simulate_field()
    side = img.shape[0]

    # Print diagnostic on big galaxies
    print(f"Total detected objects: {len(cat['NUMBER'])}")
    for name, x0, y0, *_ in big_galaxies:
        d = np.hypot(cat["X_IMAGE"] - 1 - x0, cat["Y_IMAGE"] - 1 - y0)
        near = np.flatnonzero(d < 15.0)
        rows = [
            f"#{int(cat['NUMBER'][i])} (d={d[i]:.1f}px, r50={cat['FLUX_RADIUS'][i]:.1f}px, "
            f"area={(seg == int(cat['NUMBER'][i])).sum()}px, PSF_DET={int(cat['PSF_DET'][i])}, FLAGS={int(cat['FLAGS'][i])})"
            for i in near
        ]
        print(f"  {name:18s}: " + "; ".join(rows))

    # Warm amber-gold-on-deep-sepia colormap inspired by cover.png
    amber_cmap = LinearSegmentedColormap.from_list(
        "sourcier_amber",
        ["#0c0805", "#2d1607", "#7c3810", "#d47926", "#f8c96b", "#fff9ea"],
    )
    psf_cmap = LinearSegmentedColormap.from_list(
        "sourcier_psf",
        ["#101522", "#1e2a42", "#3a5578", "#7aa0b8", "#d7e3ea", "#fbfaf7"],
    )

    fig = plt.figure(figsize=(13.5, 5.4), dpi=180, facecolor="#f6f4ef")

    # Subtle warm paper texture
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    rng_bg = np.random.default_rng(3)
    grain = rng_bg.normal(0.0, 0.008, (180, 450))
    bg_ax.imshow(grain, cmap="gray", vmin=-0.12, vmax=0.12, alpha=0.06, aspect="auto")
    bg_ax.axis("off")

    # --- Card 1 (back, top-left): PSF-matched filter with '+' at found locations ---
    ax1 = fig.add_axes([0.045, 0.25, 0.265, 0.65], zorder=2)
    ax1.imshow(
        np.arcsinh(filtered / 2.2),
        origin="lower",
        cmap=psf_cmap,
        vmin=-0.35,
        vmax=3.8,
    )
    ax1.scatter(
        cat["X_IMAGE"] - 1,
        cat["Y_IMAGE"] - 1,
        marker="+",
        s=34,
        c="#f6c667",
        linewidths=0.95,
        zorder=4,
    )
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#2c384b")
        sp.set_linewidth(1.1)
    ax1.set_title(
        "PSF matched filter  (+ found)",
        loc="left",
        fontsize=9.2,
        fontfamily="serif",
        style="italic",
        color="#2a3548",
        pad=6,
    )

    # --- Card 2 (front, shifted right & down): Compact filter showing separated shapes ---
    ax2 = fig.add_axes([0.195, 0.08, 0.265, 0.65], zorder=3)
    ax2.imshow(
        np.arcsinh(np.clip(img, -1.0, None) / 2.8),
        origin="lower",
        cmap=amber_cmap,
        vmin=-0.15,
        vmax=3.2,
    )
    # Draw separated footprints using their actual segmentation-footprint moments
    # so big galaxies get big ellipses and blended pairs get dashed ellipses!
    for num, x, y, code, flags in zip(
        cat["NUMBER"],
        cat["X_IMAGE"],
        cat["Y_IMAGE"],
        cat["PSF_DET"],
        cat["FLAGS"],
    ):
        ys, xs = np.nonzero(seg == int(num))
        if len(xs) >= 4:
            dx = xs - (x - 1)
            dy = ys - (y - 1)
            cxx = np.mean(dx * dx) + 1.0 / 12.0
            cyy = np.mean(dy * dy) + 1.0 / 12.0
            cxy = np.mean(dx * dy)
            tr = 0.5 * (cxx + cyy)
            diff = np.hypot(0.5 * (cxx - cyy), cxy)
            a = np.sqrt(max(tr + diff, 1.0))
            b = np.sqrt(max(tr - diff, 1.0))
            th = 0.5 * np.degrees(np.arctan2(2.0 * cxy, cxx - cyy))
            w_ell, h_ell = max(4.2 * a, 8.0), max(4.2 * b, 8.0)
        else:
            w_ell, h_ell, th = 8.0, 8.0, 0.0
        is_split = (int(code) == sourcier.DET_SHARED) or bool(int(flags) & 2)
        ell = Ellipse(
            (x - 1, y - 1),
            width=w_ell,
            height=h_ell,
            angle=th,
            fill=False,
            edgecolor="#e8a14c" if not is_split else "#ffd990",
            linewidth=1.05 if not is_split else 1.2,
            linestyle="-" if not is_split else (0, (3, 2)),
        )
        ax2.add_patch(ell)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#f6f4ef")
        sp.set_linewidth(3.0)
    ax2.add_patch(
        FancyBboxPatch(
            (0.5, 0.5),
            side - 1.0,
            side - 1.0,
            boxstyle="square,pad=0",
            fill=False,
            edgecolor="#3a281c",
            linewidth=1.0,
            zorder=5,
        )
    )
    ax2.set_xlabel(
        "compact filter  (shape separation)",
        fontsize=9.2,
        fontfamily="serif",
        style="italic",
        color="#2a3548",
        labelpad=6,
    )

    # --- Right side: crisp serif wordmark + italic subtitle (NO rainbow bar) ---
    fig.text(
        0.525,
        0.56,
        "sourcier",
        fontsize=58,
        fontfamily="serif",
        color="#2d3b54",
        va="center",
        ha="left",
    )
    fig.text(
        0.528,
        0.39,
        "PSF-matched source detection and deblending",
        fontsize=16.5,
        fontfamily="serif",
        style="italic",
        color="#3d4045",
        va="center",
        ha="left",
    )

    out_path = Path(__file__).resolve().parents[1] / "assets" / "sourcier_banner.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor="#f6f4ef")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
