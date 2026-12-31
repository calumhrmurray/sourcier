"""Simulated-image demonstration of ``sourcier``: PSF-matched detection with compact-filter separation.

Generates a synthetic astronomical image with an elliptical PSF, isolated
sources, a close pair aligned along the PSF major axis, and a faint point
source. Runs ``sourcier.detect_image`` and saves a step-by-step figure to
``assets/sourcier_demo.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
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


def moffat_psf(size=25, fwhm=4.0, beta=3.5, axis_ratio=0.58):
    """Elliptical Moffat PSF elongated along the x-axis (unit sum)."""
    half = size // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    r2 = (xx / (alpha / np.sqrt(axis_ratio))) ** 2 + (
        yy / (alpha * np.sqrt(axis_ratio))
    ) ** 2
    stamp = (1.0 + r2) ** (-beta)
    return stamp / stamp.sum()


def inject(image, stamp, x0, y0, flux):
    """Add ``flux * stamp`` centred on integer pixel ``(x0, y0)``."""
    h = stamp.shape[0] // 2
    image[y0 - h : y0 + h + 1, x0 - h : x0 + h + 1] += flux * stamp


def make_scene(seed=11, side=360):
    """Build simulated image, PSF-matched image, and truth positions."""
    rng = np.random.default_rng(seed)
    psf = moffat_psf(size=31, fwhm=4.0, beta=3.5, axis_ratio=0.56)
    image = rng.normal(0.0, 1.0, size=(side, side)).astype(np.float64)

    isolated = [
        (65, 70, 160.0),
        (165, 65, 220.0),
        (285, 80, 140.0),
        (70, 185, 190.0),
        (295, 190, 260.0),
        (75, 290, 150.0),
        (280, 295, 180.0),
    ]
    for x, y, flux in isolated:
        inject(image, psf, x, y, flux)

    # Close pair aligned along the PSF major (x) axis: merged by PSF filter,
    # split cleanly by the compact round outline filter.
    pair = [(175, 180), (183, 180)]
    for x, y in pair:
        inject(image, psf, x, y, 220.0)

    # Faint point source placed at ~5.5 sigma in the PSF-matched image, below
    # the compact round filter's detection threshold.
    faint = (180, 285)
    ker_match = psf[8:23, 8:23].copy()
    ker_match /= ker_match.sum()
    sig_match = np.sqrt(np.sum(ker_match**2))
    box = np.s_[faint[1] - 15 : faint[1] + 16, faint[0] - 15 : faint[0] + 16]
    image[box] *= 0.25  # quiet local noise so the demo S/N is deterministic
    peak_resp = fftconvolve(psf, ker_match[::-1, ::-1], mode="same").max()
    faint_flux = 5.4 * sig_match / peak_resp
    inject(image, psf, faint[0], faint[1], faint_flux)

    image = image.astype(np.float32)
    filtered = fftconvolve(image, ker_match[::-1, ::-1], mode="same").astype(np.float32)
    return image, filtered, psf, sig_match, isolated, pair, faint


def main():
    image, filtered, psf, sig_match, isolated, pair, faint = make_scene()
    side = image.shape[0]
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
    weight = np.ones_like(image)
    eff_pix = 1.0 / np.sqrt(np.sum((ROUND_KERNEL / ROUND_KERNEL.sum()) ** 2))

    # 1. Compact round filter alone (for comparison)
    cat_round, seg_round, _, _ = sourcier.detect_image(
        image,
        weight,
        header,
        ROUND_KERNEL,
        nsigma=1.5 * eff_pix,
        minarea=3,
        mesh=180,
        mesh_filter=3,
    )

    # 2. Full sourcier two-filter detection (PSF-matched existence + round outlines)
    cat, seg, _, _ = sourcier.detect_image(
        image,
        weight,
        header,
        ROUND_KERNEL,
        nsigma=1.5 * eff_pix,
        minarea=3,
        mesh=180,
        mesh_filter=3,
        filtered=filtered,
        filtered_nsigma=4.0,
    )

    print(
        f"Round filter alone: {len(cat_round['NUMBER'])} objects | "
        f"sourcier two-filter: {len(cat['NUMBER'])} objects"
    )
    for num, x, y, code in zip(
        cat["NUMBER"], cat["X_IMAGE"], cat["Y_IMAGE"], cat["PSF_DET"]
    ):
        label = {
            sourcier.DET_OWN: "DET_OWN",
            sourcier.DET_SHARED: "DET_SHARED (split pair)",
            sourcier.DET_NEAR: "DET_NEAR",
            sourcier.DET_NEW: "DET_NEW (faint rescue)",
        }.get(int(code), str(code))
        print(f"  #{int(num):2d}  x={x:6.2f}, y={y:6.2f}  {label}")

    # Build status map for colouring footprints by sourcier class
    status_map = np.zeros_like(seg, dtype=np.int32)
    for num, code in zip(cat["NUMBER"], cat["PSF_DET"]):
        status_map[seg == int(num)] = int(code)

    # Plot 2-row figure: top = full-field 3 stages, bottom = zoomed close pair & faint source
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.edgecolor": "#444",
            "axes.linewidth": 0.7,
        }
    )
    fig = plt.figure(figsize=(12.6, 7.6), dpi=170, facecolor="#fbfaf7")
    gs = fig.add_gridspec(2, 6, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.45)

    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4])
    ax3 = fig.add_subplot(gs[0, 4:6])
    az1 = fig.add_subplot(gs[1, 0:1])
    az2 = fig.add_subplot(gs[1, 1:2])
    az3 = fig.add_subplot(gs[1, 2:3])
    az4 = fig.add_subplot(gs[1, 3:4])
    az_psf = fig.add_subplot(gs[1, 4:6])

    # Panel 1: Raw simulated image
    ax1.imshow(image, origin="lower", cmap="gray_r", vmin=-1.5, vmax=5.5)
    ax1.set_title("1. Simulated sky (elliptical PSF)", loc="left", fontweight="bold", fontsize=9.5)
    for (cx, cy), col, txt in [
        ((179, 180), "#8b4a2a", "close pair"),
        (faint, "#1f6f78", "faint source"),
    ]:
        ax1.add_patch(
            Rectangle((cx - 22, cy - 22), 44, 44, fill=False, ec=col, lw=1.2, ls="--")
        )
        ax1.text(cx, cy + 26, txt, color=col, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: PSF-matched filtered image + 4-sigma contour
    snr_psf = filtered / sig_match
    ax2.imshow(snr_psf, origin="lower", cmap="gray_r", vmin=-1.0, vmax=8.0)
    ax2.contour(snr_psf, levels=[4.0], colors=["#8b4a2a"], linewidths=1.1)
    ax2.set_title("2. PSF-matched filter (4σ islands)", loc="left", fontweight="bold", fontsize=9.5)

    # Panel 3: Compact-filter footprints coloured by sourcier status
    cmap_st = ListedColormap(["#f6f4ee", "#355c7d", "#c05621", "#6c7a89", "#1f7a7a"])
    # Map codes: 0->0, DET_OWN(1)->1, DET_SHARED(2)->2, DET_NEAR(3)->3, DET_NEW(4)->4
    ax3.imshow(status_map, origin="lower", cmap=cmap_st, vmin=0, vmax=4, interpolation="nearest")
    ax3.scatter(
        cat["X_IMAGE"] - 1, cat["Y_IMAGE"] - 1, s=14, c="#111", marker="+", linewidths=0.8
    )
    ax3.set_title("3. Compact filter + sourcier labels", loc="left", fontweight="bold", fontsize=9.5)

    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("x [px]")
    ax1.set_ylabel("y [px]")
    ax2.set_yticklabels([])
    ax3.set_yticklabels([])

    # Zoom A: Close pair (179, 180)
    px0, py0, r = 179, 180, 18
    sl_pair = (slice(py0 - r, py0 + r + 1), slice(px0 - r, px0 + r + 1))
    az1.imshow(snr_psf[sl_pair], origin="lower", cmap="gray_r", vmin=-1, vmax=12)
    az1.contour(snr_psf[sl_pair], levels=[4.0], colors=["#8b4a2a"], linewidths=1.3)
    az1.set_title("Pair: PSF filter\n(1 merged island)", fontsize=8.5, fontweight="bold")

    pair_seg = seg[sl_pair]
    uniq = [u for u in np.unique(pair_seg) if u > 0]
    disp = np.zeros_like(pair_seg)
    for k, u in enumerate(uniq, 1):
        disp[pair_seg == u] = k
    az2.imshow(disp, origin="lower", cmap=ListedColormap(["#f6f4ee", "#c05621", "#e09f3e"]), vmin=0, vmax=2, interpolation="nearest")
    for x, y in pair:
        az2.plot(x - (px0 - r), y - (py0 - r), "k+", ms=6, mew=1.2)
    az2.set_title("Pair: sourcier\n(2 split footprints)", fontsize=8.5, fontweight="bold")

    # Zoom B: Faint source (180, 285)
    fx0, fy0 = faint
    sl_faint = (slice(fy0 - r, fy0 + r + 1), slice(fx0 - r, fx0 + r + 1))
    az3.imshow(seg_round[sl_faint] > 0, origin="lower", cmap=ListedColormap(["#f6f4ee", "#355c7d"]), vmin=0, vmax=1, interpolation="nearest")
    az3.plot(r, r, "+", color="#888", ms=6, mew=1.0)
    az3.set_title("Faint: round only\n(missed)", fontsize=8.5, fontweight="bold")

    az4.imshow(seg[sl_faint] > 0, origin="lower", cmap=ListedColormap(["#f6f4ee", "#1f7a7a"]), vmin=0, vmax=1, interpolation="nearest")
    az4.plot(r, r, "k+", ms=6, mew=1.2)
    az4.set_title("Faint: sourcier\n(DET_NEW disc)", fontsize=8.5, fontweight="bold")

    for ax in (az1, az2, az3, az4):
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom right: the two filters side by side (elliptical PSF vs compact round kernel)
    pad_k = np.zeros((15, 15))
    pad_k[4:11, 4:11] = ROUND_KERNEL / ROUND_KERNEL.sum()
    psf_15 = psf[8:23, 8:23]
    psf_15 = psf_15 / psf_15.sum()
    both = np.hstack([psf_15 / psf_15.max(), np.full((15, 2), np.nan), pad_k / pad_k.max()])
    az_psf.imshow(both, origin="lower", cmap="magma", vmin=0, vmax=1)
    az_psf.text(7, 13.6, "PSF filter\n(finds objects)", color="white", ha="center", va="top", fontsize=8.5, fontweight="bold")
    az_psf.text(24, 13.6, "Compact filter\n(separates them)", color="white", ha="center", va="top", fontsize=8.5, fontweight="bold")
    az_psf.set_title("The two filters (15×15 px)", loc="left", fontsize=9, fontweight="bold")
    az_psf.set_xticks([])
    az_psf.set_yticks([])

    out_path = Path(__file__).resolve().parents[1] / "assets" / "sourcier_demo.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
