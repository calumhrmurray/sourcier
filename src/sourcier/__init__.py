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
    footprint_centres,
    measure,
    rise,
    segment,
    sky,
    smooth,
)
from .shear import (
    homogenize_psf,
    metacal_shear,
    metadetect,
    shear_response,
)
from .multiband import (
    combine_bands,
    detect_multiband,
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
    "combine_bands",
    "cut",
    "detect",
    "detect_exposure",
    "detect_image",
    "detect_multiband",
    "draw_discs",
    "flags_under",
    "footprint_centres",
    "homogenize_psf",
    "island_peaks",
    "jacobians_batch",
    "ldac",
    "magnitudes",
    "measure",
    "metacal_shear",
    "metadetect",
    "moments",
    "psf_filtered",
    "read_kernel",
    "rise",
    "segment",
    "shear_response",
    "sky",
    "smooth",
    "solve_coadd_exposure_weights",
    "stamps",
    "tile_filtered",
    "to_tile_grid",
]
