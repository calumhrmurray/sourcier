"""Minimal standalone example: two-filter PSF-matched source detection on simulated data."""

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve

import sourcier


def main():
    rng = np.random.default_rng(42)
    ny, nx = 256, 256

    # Build an elliptical Gaussian PSF (e1 > 0) and a round 3-px outline filter
    yy, xx = np.mgrid[-7:8, -7:8]
    psf = np.exp(-0.5 * ((xx / 2.2) ** 2 + (yy / 1.5) ** 2))
    psf /= psf.sum()
    round_kernel = np.exp(-0.5 * (xx**2 + yy**2) / 1.3**2)
    round_kernel /= round_kernel.sum()

    # Inject 6 point sources (4 isolated + 1 close pair along the PSF major axis) + white noise
    image = rng.normal(0.0, 1.0, size=(ny, nx)).astype(np.float32)
    truth = [(40, 40), (90, 60), (140, 120), (200, 180), (120, 200), (127, 200)]
    for x0, y0 in truth:
        image[y0 - 7 : y0 + 8, x0 - 7 : x0 + 8] += 120.0 * psf

    # Matched-filter image with the local PSF
    filtered = fftconvolve(image, psf[::-1, ::-1], mode="same").astype(np.float32)

    header = fits.Header(
        dict(
            CTYPE1="RA---TAN",
            CTYPE2="DEC--TAN",
            CRVAL1=180.0,
            CRVAL2=40.0,
            CRPIX1=nx / 2,
            CRPIX2=ny / 2,
            CD1_1=-5.2e-5,
            CD2_2=5.2e-5,
            CD1_2=0.0,
            CD2_1=0.0,
            GAIN=1e6,
            SATURATE=1e9,
        )
    )

    cat, labels, sky_level, sky_noise = sourcier.detect_image(
        image,
        np.ones_like(image),
        header,
        round_kernel,
        nsigma=1.5 / np.sqrt(np.sum(round_kernel**2)),
        minarea=3,
        mesh=128,
        mesh_filter=3,
        filtered=filtered,
        filtered_nsigma=5.0,
    )
    print(f"Injected {len(truth)} sources, detected {len(cat)} objects:")
    for x, y, flag in zip(cat["X_IMAGE"], cat["Y_IMAGE"], cat["PSF_DET"]):
        print(f"  x={x:6.2f}, y={y:6.2f}, PSF_DET={flag}")


if __name__ == "__main__":
    main()
