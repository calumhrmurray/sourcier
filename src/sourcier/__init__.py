"""PSF-filtered astronomical source detection and deblending.

Extracted from ShapePipe (https://github.com/CosmoStat/shapepipe).
"""

from .choice import (
    DET_NEAR,
    DET_NEW,
    DET_OWN,
    DET_SHARED,
    assign_islands,
    choose,
    draw_discs,
    island_peaks,
)
from .geometry import active_ccd_bounds, ccd_candidate_mask
from .image import (
    MASKED,
    cut,
    detect_exposure,
    detect_image,
    flags_under,
    ldac,
    magnitudes,
    read_kernel,
    stamps,
)
from .psf_filter import (
    coadd_psf_grid,
    coadd_r_psfs,
    jacobians_batch,
    moments,
    psf_filtered,
    solve_coadd_exposure_weights,
    tile_filtered,
    to_tile_grid,
)
from .core import (
    NO_ROW,
    detect,
    measure,
    segment,
    sky,
    smooth,
)

__all__ = [
    "DET_NEAR",
    "DET_NEW",
    "DET_OWN",
    "DET_SHARED",
    "MASKED",
    "NO_ROW",
    "active_ccd_bounds",
    "assign_islands",
    "ccd_candidate_mask",
    "choose",
    "coadd_psf_grid",
    "coadd_r_psfs",
    "cut",
    "detect",
    "detect_exposure",
    "detect_image",
    "draw_discs",
    "flags_under",
    "island_peaks",
    "jacobians_batch",
    "ldac",
    "magnitudes",
    "measure",
    "moments",
    "psf_filtered",
    "read_kernel",
    "segment",
    "sky",
    "solve_coadd_exposure_weights",
    "stamps",
    "tile_filtered",
    "to_tile_grid",
]
