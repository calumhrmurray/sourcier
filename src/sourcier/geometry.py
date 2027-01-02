"""CCD sky-footprint geometry helpers."""

import numpy as np


def ccd_candidate_mask(
    w, ra, dec, ccd_size, margin_frac=0.5, *, _trig=None
):
    """Flag catalogue positions that lie near a CCD's sky footprint.

    Forward-projects the CCD centre and corners to sky coordinates and selects
    positions within the corner radius plus ``margin_frac``, prefiltering
    before inverse WCS projection so divergent off-CCD inversions are skipped
    while keeping every position inside ``ccd_size``.

    Parameters
    ----------
    w : astropy.wcs.WCS
        Single-CCD WCS
    ra, dec : numpy.ndarray
        Right ascension and declination in degrees
    ccd_size : sequence of 4 numbers
        CCD pixel bounds ``[xmin, xmax, ymin, ymax]``
    margin_frac : float, optional
        Fractional margin added to the footprint radius (default ``0.5``)

    Returns
    -------
    numpy.ndarray
        Boolean mask over the input positions
    """
    xmin, xmax, ymin, ymax = (int(v) for v in ccd_size)
    corners_x = [xmin, xmin, xmax, xmax, (xmin + xmax) / 2.0]
    corners_y = [ymin, ymax, ymin, ymax, (ymin + ymax) / 2.0]
    c_ra, c_dec = w.all_pix2world(corners_x, corners_y, 0)

    ra0, dec0 = np.radians(c_ra[-1]), np.radians(c_dec[-1])
    sin_d0, cos_d0 = np.sin(dec0), np.cos(dec0)
    c_ra_r, c_dec_r = np.radians(c_ra[:4]), np.radians(c_dec[:4])
    cos_corners = np.clip(
        sin_d0 * np.sin(c_dec_r) + cos_d0 * np.cos(c_dec_r) * np.cos(c_ra_r - ra0),
        -1.0,
        1.0,
    )
    thresh = float(np.max(np.arccos(cos_corners))) * (1.0 + margin_frac)

    if _trig is not None:
        ra_r, sin_dec, cos_dec = _trig
    else:
        ra_r, dec_r = np.radians(ra), np.radians(dec)
        sin_dec, cos_dec = np.sin(dec_r), np.cos(dec_r)
    if thresh >= np.pi:
        return np.ones(np.shape(ra_r), dtype=bool)
    cos_sep = sin_d0 * sin_dec + cos_d0 * cos_dec * np.cos(ra_r - ra0)
    return cos_sep > np.cos(thresh)


def active_ccd_bounds(shape_xy, ccd_size):
    """Return ``(xlo, xhi, ylo, yhi)`` in 0-based CCD pixels for a CCD of shape ``(nx, ny)``.

    Untrimmed MegaCam CCDs ``(2112, 4644)`` use ``ccd_size`` (default DATASEC
    ``33, 2080, 1, 4612``). When a trimmed CCD has ``nx <= xhi`` or ``ny <= yhi``
    (e.g. ``(2048, 4612)``), fall back to its full active frame
    ``(0, nx - 1, 0, ny - 1)``.
    """
    xlo, xhi, ylo, yhi = (int(v) for v in ccd_size)
    if shape_xy is not None and len(shape_xy) == 2:
        nx, ny = int(shape_xy[0]), int(shape_xy[1])
        if nx > 0 and ny > 0 and (xhi >= nx or yhi >= ny):
            return 0, nx - 1, 0, ny - 1
    return xlo, xhi, ylo, yhi
