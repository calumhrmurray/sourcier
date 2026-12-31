# sourcier

A PSF matched filter for finding astronomical objects, with a compact filter for separating them.

Extracted from [ShapePipe](https://github.com/CosmoStat/shapepipe) (`utilities/detection.py` and `modules/detection_package/`) with full git history preserved. Written by **Cail Daley** (current detector and two-filter implementation) and **Calum Murray** (PSF-filtered detection).

## What it does

`sourcier` finds objects on deep coadds and on individual or sheared images (supporting both coadd source lists and metadetection's per-image detection), draws their footprints, splits blended neighbours, and measures SExtractor-compatible positions, fluxes, and sizes without running SExtractor.

Matched filtering with the PSF is a standard technique for faint point-like source detection. `sourcier` pairs it with a compact round filter in two steps:

1. **Finding objects (`psf_filter.py`, `choice.py`)**: cross-correlates the image with its local PSF and thresholds on the local filtered noise to decide which sources exist.
2. **Separating them (`core.py`, `image.py`)**: uses a compact round Gaussian filter and single-pass flood-fill segmentation (`segment`) to draw footprints and deblend neighbours by saddle depth, avoiding elongated PSF-axis merges.

## Installation

```bash
pip install .
# With GalSim (optional, for `sourcier.moments()`):
pip install ".[psf]"
```

## Example on a simulated image

Run [`examples/simulated_detection.py`](examples/simulated_detection.py) to generate a simulated astronomical image with an elliptical Moffat PSF, isolated sources, a close pair aligned along the PSF major axis, and a faint point source:

![sourcier simulated-image demo](assets/sourcier_demo.png)

```python
import sourcier

cat, labels, sky_level, sky_noise = sourcier.detect_image(
    image, weight, header, round_kernel,
    nsigma=4.0, minarea=5, mesh=128, mesh_filter=3,
    filtered=psf_matched_image, filtered_nsigma=4.0,
)
```

## Acknowledgments

We couldn't have written `sourcier` without the scientists and developers whose packages we build on, benchmark against, and take inspiration from — in particular `sep` / SExtractor, ShapePipe, NumPy, SciPy, Numba, Astropy, and GalSim.

License: MIT.
