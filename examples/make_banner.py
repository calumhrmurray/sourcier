"""Generate the ``sourcier`` README banner from actual simulated ``sourcier`` outputs.

Left side: two slightly offset cards from a real simulated image run through
``sourcier.detect_image`` — the PSF-matched filter card (top-left, marking found
locations with ``+``) and the compact-filter separation card (bottom-right,
showing the deblended footprints/ellipses).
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
        [0.004963, 0.021388, 0.051328, 0.068707, 0.530797, 0.021388, 0.004963],
    ],
    dtype=np.float64,
)
ROUND_KERNEL[6, 4] = 0.051328  # exact symmetry


def moffat_stamp(size=29, fwhm=3.8, beta=3.5, axis_ratio=0.60, angle_deg=0.0):
    half = size // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    th = np.deg2rad(angle_deg)
    u = xx * np.cos(th) + yy * np.sin(th)
    v = -xx * np.sin(th) + yy * np.cos(th)
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    r2 = (u / (alpha / np.sqrt(axis_ratio))) ** 2 + (
        v / (alpha * np.sqrt(axis_ratio))
    ) ** 2
    s = (1.0 + r2) ** (-beta)
    return s / s.sum()


def simulate_field(seed=19, side=220):
    rng = np.random.default_rng(seed)
    psf = moffat_stamp(size=29, fwhm=3.8, beta=3.5, axis_ratio=0.58)
    img = rng.normal(0.0, 1.0, size=(side, side)).astype(np.float64)

    # Rich galaxy & star field including 3 close blended pairs and faint point sources
    sources = [
        (36, 42, 260, 0.65, 25),
        (170, 48, 320, 0.50, -35),
        (110, 38, 190, 0.78, 10),
        (42, 165, 240, 0.55, 55),
        (178, 170, 290, 0.62, -20),
        (108, 182, 180, 0.75, 0),
        # Close pairs (blended in PSF-matched image, cleanly split by compact filter)
        (96, 112, 280, 0.60, 0),
        (105, 112, 240, 0.60, 0),
        (152, 122, 210, 0.65, 15),
        (160, 125, 195, 0.65, 15),
        (60, 96, 220, 0.68, -10),
        (68, 94, 185, 0.68, -10),
        # Faint point-like sources
        (134, 72, 95, 0.58, 0),
        (64, 146, 90, 0.58, 0),
        (146, 158, 105, 0.58, 0),
    ]
    h = 14
    for x0, y0, flux, ar, ang in sources:
        st = moffat_stamp(size=29, fwhm=4.2, beta=3.2, axis_ratio=ar, angle_deg=ang)
        img[y0 - h : y0 + h + 1, x0 - h : x0 + h + 1] += flux * st

    ker_match = psf[7:22, 7:22].copy()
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
        img.astype(np.float32),
        np.ones((side, side), np.float32),
        header,
        ROUND_KERNEL,
        nsigma=1.5 * eff_pix,
        minarea=3,
        mesh=110,
        mesh_filter=3,
        filtered=filtered,
        filtered_nsigma=4.0,
    )
    return img.astype(np.float32), filtered, cat, seg


def main():
    img, filtered, cat, seg = simulate_field()
    side = img.shape[0]

    # Warm amber-gold-on-deep-sepia colormap inspired by cover.png
    amber_cmap = LinearSegmentedColormap.from_list(
        "sourcier_amber",
        ["#0c0805", "#2d1607", "#7c3810", "#d47926", "#f8c96b", "#fff9ea"],
    )
    # Soft slate-indigo colormap for the PSF-matched filter card
    psf_cmap = LinearSegmentedColormap.from_list(
        "sourcier_psf",
        ["#101522", "#1e2a42", "#3a5578", "#7aa0b8", "#d7e3ea", "#fbfaf7"],
    )

    fig = plt.figure(figsize=(13.5, 5.4), dpi=180, facecolor="#f6f4ef")

    # Subtle paper grain across full figure background
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    rng_bg = np.random.default_rng(3)
    grain = rng_bg.normal(0.0, 0.008, (180, 450))
    bg_ax.imshow(grain, cmap="gray", vmin=-0.12, vmax=0.12, alpha=0.06, aspect="auto")
    bg_ax.axis("off")

    # --- Card 1 (back, top-left): PSF-matched filter with '+' at found locations ---
    ax1 = fig.add_axes([0.045, 0.25, 0.265, 0.65], zorder=2)
    ax1.imshow(
        np.arcsinh(filtered / 1.8),
        origin="lower",
        cmap=psf_cmap,
        vmin=-0.4,
        vmax=3.4,
    )
    ax1.scatter(
        cat["X_IMAGE"] - 1,
        cat["Y_IMAGE"] - 1,
        marker="+",
        s=46,
        c="#f6c667",
        linewidths=1.15,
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
        np.arcsinh(np.clip(img, -1.0, None) / 3.0),
        origin="lower",
        cmap=amber_cmap,
        vmin=-0.15,
        vmax=2.7,
    )
    # Draw separated footprints as crisp ellipses (solid for isolated, dashed for split pairs)
    for num, x, y, x2, y2, xy, code in zip(
        cat["NUMBER"],
        cat["X_IMAGE"],
        cat["Y_IMAGE"],
        cat["X2WIN_IMAGE"],
        cat["Y2WIN_IMAGE"],
        cat["XYWIN_IMAGE"],
        cat["PSF_DET"],
    ):
        tr = 0.5 * (x2 + y2)
        diff = np.hypot(0.5 * (x2 - y2), xy)
        a = np.sqrt(max(tr + diff, 0.5))
        b = np.sqrt(max(tr - diff, 0.5))
        th = 0.5 * np.degrees(np.arctan2(2.0 * xy, x2 - y2))
        is_split = int(code) == sourcier.DET_SHARED
        ell = Ellipse(
            (x - 1, y - 1),
            width=max(5.5 * a, 9.0),
            height=max(5.5 * b, 9.0),
            angle=th,
            fill=False,
            edgecolor="#f2b25c" if not is_split else "#ffd990",
            linewidth=1.15 if not is_split else 1.25,
            linestyle="-" if not is_split else (0, (3, 2)),
        )
        ax2.add_patch(ell)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#f6f4ef")
        sp.set_linewidth(3.0)
    # Inner crisp dark border inside the white matte frame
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
    print(f"Saved {out_path} ({len(cat['NUMBER'])} detected objects)")


if __name__ == "__main__":
    main()
