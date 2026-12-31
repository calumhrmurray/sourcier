![sourcier — PSF-matched source detection and deblending](assets/sourcier_banner.png)

Written by Calum Murray and Cail Daley.

`sourcier` is a PSF matched filter for finding astronomical objects, with a compact filter for separating them. It supports both deep coadd detection and metadetection's per-image detection, drawing footprints, splitting blended neighbours, and measuring SExtractor-compatible positions, fluxes, and sizes without running SExtractor.

Matched filtering with the PSF is standard for faint point-like source detection. `sourcier` separates two steps:

1. **Finding objects (`psf_filter.py`, `choice.py`)**: cross-correlates the image with its local PSF and thresholds on the local filtered noise to decide which sources exist.
2. **Separating them (`core.py`, `image.py`)**: uses a compact round Gaussian filter and single-pass flood-fill segmentation (`segment`) to draw footprints and deblend neighbours by saddle depth.

## Installation

```bash
pip install .
# With GalSim (optional, for `sourcier.moments()`):
pip install ".[psf]"
```

## Acknowledgments

We couldn't have written `sourcier` without the scientists and developers whose packages we build on, benchmark against, and take inspiration from — in particular `sep` / SExtractor, ShapePipe, NumPy, SciPy, Numba, Astropy, and GalSim.

License: MIT.
