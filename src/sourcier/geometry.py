"""CCD sky-footprint geometry helpers."""

import numpy as np


def ccd_candidate_mask(
    w, ra, dec, ccd_size, margin_frac=0.5, *, _trig=None, _xyz=None
):
    """CCD Candidate Mask.

    Flag catalogue positions that lie near a CCD's sky footprint.

    @sc [decision:detection.epoch_membership_ccd_bounds,label:invariant] tile-candidate-mask-is-superset
    The mask only prefilters the strict CCD_SIZE test in
    :func:`epochs`; it must keep every position that test could
    accept. Tightening it (margin, radius) silently drops epochs and lowers
    N_EPOCH instead of just skipping divergent WCS inversions.

    The footprint is obtained by forward-projecting (pixel to world) the
    CCD centre and corners, which is always well defined.  The returned
    mask selects positions within the corner radius plus a fractional
    margin; only those need the (iterative, and potentially divergent)
    inverse projection in :func:`epochs`.

    Parameters
    ----------
    w : astropy.wcs.WCS
        Single-CCD WCS
    ra : numpy.ndarray
        Right ascension values in degrees
    dec : numpy.ndarray
        Declination values in degrees
    ccd_size : list
        CCD pixel bounds ``[xmin, xmax, ymin, ymax]``
    margin_frac : float, optional
        Fractional margin added to the footprint radius; default is
        ``0.5``

    Returns
    -------
    numpy.ndarray
        Boolean mask over the input positions

    """
    xmin, xmax = int(ccd_size[0]), int(ccd_size[1])
    ymin, ymax = int(ccd_size[2]), int(ccd_size[3])
    corners_x = [xmin, xmin, xmax, xmax, (xmin + xmax) / 2.0]
    corners_y = [ymin, ymax, ymin, ymax, (ymin + ymax) / 2.0]
    c_ra, c_dec = w.all_pix2world(corners_x, corners_y, 0)

    ra0, dec0 = np.radians(c_ra[-1]), np.radians(c_dec[-1])
    sin_d0, cos_d0 = np.sin(dec0), np.cos(dec0)

    def _sep(ra_a, dec_a):
        return np.arccos(np.clip(
            sin_d0 * np.sin(dec_a)
            + cos_d0 * np.cos(dec_a) * np.cos(ra_a - ra0),
            -1.0,
            1.0,
        ))

    radius = max(
        _sep(np.radians(c_ra[idx]), np.radians(c_dec[idx]))
        for idx in range(4)
    )
    cos_thresh = np.cos(radius * (1.0 + margin_frac))

    if _xyz is not None:
        ux, uy, uz = _xyz
        u0x = cos_d0 * np.cos(ra0)
        u0y = cos_d0 * np.sin(ra0)
        return (u0x * ux + u0y * uy + sin_d0 * uz) > cos_thresh

    if _trig is not None:
        ra_r, sin_dec, cos_dec = _trig
        cos_sep = sin_d0 * sin_dec + cos_d0 * cos_dec * np.cos(ra_r - ra0)
        return cos_sep > cos_thresh

    ra_r, dec_r = np.radians(ra), np.radians(dec)
    return _sep(ra_r, dec_r) < radius * (1.0 + margin_frac)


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
