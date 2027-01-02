"""Image-level detection and FITS_LDAC catalogue assembly."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numba import njit

from . import choice
from . import core as detection

# VIGNET where a pixel has no data or belongs to another object.
MASKED = -1e30


def read_kernel(path):
    """The filter of a SExtractor ``.conv`` file."""
    with open(path) as f:
        rows = [line.split() for line in f if line.strip() and line[0] not in "#C"]
    return np.array(rows, float)


@njit(cache=True)
def flags_under(labels, flags, n):
    """Flags of the pixels of each footprint, OR'ed."""
    out = np.zeros(n + 1, np.int32)
    for y in range(labels.shape[0]):
        for x in range(labels.shape[1]):
            if labels[y, x] > 0:
                out[labels[y, x]] |= flags[y, x]
    return out[1:]


def cut(array, x, y, size, fill):
    """A stamp of ``size`` pixels per object, whose pixel ``size // 2`` is the
    one that holds the object's centre ``(x, y)``, counted from 1; ``fill`` off
    the array."""
    ny, nx = array.shape
    out = np.full((len(x), size, size), fill, array.dtype)
    for k in range(len(x)):
        x0 = int(x[k] - 1 + 0.49999) - size // 2
        y0 = int(y[k] - 1 + 0.49999) - size // 2
        rows = slice(max(y0, 0), min(y0 + size, ny))
        cols = slice(max(x0, 0), min(x0 + size, nx))
        out[k, rows.start - y0:rows.stop - y0, cols.start - x0:cols.stop - x0] = (
            array[rows, cols]
        )
    return out


def stamps(image, var, labels, x, y, size):
    """``VIGNET``: a stamp per object (:func:`cut`), :data:`MASKED` off the
    image, where there are no data and on other objects."""
    label = cut(labels, x, y, size, detection.NO_ROW)
    own = np.arange(1, len(x) + 1)[:, None, None]
    good = ((label == 0) | (label == own)) & cut(np.isfinite(var), x, y, size, False)
    return np.where(good, cut(image, x, y, size, 0), np.float32(MASKED))


def magnitudes(flux, error, zero_point):
    """Magnitudes and their errors; 99 where the flux is not positive."""
    good = flux > 0
    safe = np.where(good, flux, 1)
    return (
        np.where(good, zero_point - 2.5 * np.log10(safe), 99.0),
        np.where(good, 2.5 / np.log(10) * error / safe, 99.0),
    )


def _detect_image(
    image, weight, header, kernel, *, nsigma, minarea, mesh, mesh_filter,
    filtered=None, filtered_nsigma=None, flags=None, stamp=0, zero_point=30.0,
    faint_nsigma=None,
):
    """Shared implementation for :func:`detect_image` and :func:`detect_exposure`."""
    image = image.astype(np.float32, copy=False)
    weight = weight.astype(np.float32, copy=False)
    level, noise, scale = detection.sky(image, weight, mesh, mesh_filter)
    image = image - level
    good = (weight > 0) & np.isfinite(image)
    var = np.where(good, np.float32(scale) / np.where(good, weight, 1), np.inf)
    filt, filt_noise = detection.smooth(image, var, kernel)
    labels, _, under = detection.detect(filt, filt_noise, nsigma, minarea=minarea)
    status = None
    if filtered is not None:
        filtered = filtered.astype(np.float32)
        level_f, noise_f, _ = detection.sky(filtered, weight, mesh, mesh_filter)
        filtered = filtered - level_f
        # The filter follows the PSF, so the noise it leaves changes over the
        # tile: measured in each mesh, with the weight's steps inside it.
        with np.errstate(divide="ignore", invalid="ignore"):  # no data
            noise_f = noise_f / noise * np.sqrt(var)
        found, _, _ = detection.detect(filtered, noise_f, filtered_nsigma, minarea=minarea)
        labels, under, status = choice.choose(labels, under, found > 0, filtered)
    faint_xy = None
    if faint_nsigma is not None:
        lab_faint, _, _ = detection.detect(
            filt, filt_noise, faint_nsigma, minarea=3
        )
        n_faint = int(lab_faint.max())
        if n_faint > 0:
            faint_xy = _label_centroids(lab_faint, n_faint)
    del filt_noise
    # A new object's disc may hold no light above the sky: equal weights then.
    light = np.maximum(filt, 1e-6 * np.median(noise))
    cat = detection.measure(
        image, var, labels, under, light,
        gain=float(header.get("GAIN", 0)),
        saturation=float(header.get("SATURATE", np.inf)) - np.median(level),
    )
    n = len(cat["NUMBER"])
    if status is not None:
        cat["PSF_DET"] = status
    cat["MAG_AUTO"], cat["MAGERR_AUTO"] = magnitudes(
        cat["FLUX_AUTO"], cat["FLUXERR_AUTO"], zero_point
    )
    cat["MAG_WIN"], cat["MAGERR_WIN"] = magnitudes(
        cat["FLUX_WIN"], cat["FLUXERR_WIN"], zero_point
    )
    wcs = WCS(header)
    for win in ("", "WIN"):
        cat[f"X{win}_WORLD"], cat[f"Y{win}_WORLD"] = wcs.all_pix2world(
            cat[f"X{win}_IMAGE"], cat[f"Y{win}_IMAGE"], 1
        )
    cat["FWHM_WORLD"] = cat["FWHM_IMAGE"] * np.sqrt(
        abs(np.linalg.det(wcs.pixel_scale_matrix))
    )
    if flags is not None:
        cat["IMAFLAGS_ISO"] = flags_under(labels, flags.astype(np.int32), n)
    if stamp:
        cat["VIGNET"] = stamps(
            image, var, labels, cat["X_IMAGE"], cat["Y_IMAGE"], stamp
        )
    return cat, labels, level, noise, faint_xy


def detect_image(
    image, weight, header, kernel, *, nsigma, minarea, mesh, mesh_filter,
    filtered=None, filtered_nsigma=None, flags=None, stamp=0, zero_point=30.0,
):
    """Detect and measure objects in an astronomical image.

    Parameters
    ----------
    image, weight : numpy.ndarray
        Image and its inverse variance up to a constant factor.
    header : astropy.io.fits.Header
        FITS header carrying WCS, ``GAIN``, and ``SATURATE``.
    kernel : numpy.ndarray
        Compact round detection filter.
    nsigma : float
        Detection threshold in sigma of the filtered noise.
    minarea : int
        Fewest pixels of a footprint.
    mesh, mesh_filter : int
        Sky mesh size [pixels] and median filter width [meshes].
    filtered : numpy.ndarray, optional
        PSF-filtered image that decides which objects are kept or added
        (:func:`~sourcier.choice.choose`).
    filtered_nsigma : float, optional
        Threshold on ``filtered``, in sigma of its local noise.
    flags : numpy.ndarray, optional
        Flag image, OR'ed over each footprint as ``IMAFLAGS_ISO``.
    stamp : int, optional
        Side of ``VIGNET`` stamps; 0 omits ``VIGNET``.
    zero_point : float, optional
        Magnitude zero point (default 30.0).

    Returns
    -------
    columns : dict
        SExtractor-compatible catalogue columns.
    labels, level, noise : numpy.ndarray
        Footprints (``NUMBER``, 0 for sky, ``NO_ROW`` for unowned light),
        sky level, and sky noise per pixel.
    """
    return _detect_image(
        image, weight, header, kernel, nsigma=nsigma, minarea=minarea,
        mesh=mesh, mesh_filter=mesh_filter, filtered=filtered,
        filtered_nsigma=filtered_nsigma, flags=flags, stamp=stamp,
        zero_point=zero_point,
    )[:4]


def detect_exposure(*args, faint_nsigma=3.0, **kwargs):
    """Like :func:`detect_image`, also returning ``faint_xy`` centroids of
    faint detections for exposure sky masking."""
    return _detect_image(*args, faint_nsigma=faint_nsigma, **kwargs)


def _label_centroids(labels, n):
    """Unweighted pixel centroids ``(x, y)`` of positive label footprints."""
    ys, xs = np.nonzero(labels > 0)
    k = labels[ys, xs] - 1
    cnt = np.bincount(k, minlength=n)
    keep = cnt > 0
    return (
        np.bincount(k, weights=xs, minlength=n)[keep] / cnt[keep],
        np.bincount(k, weights=ys, minlength=n)[keep] / cnt[keep],
    )


def ldac(columns, header):
    """HDUs of a FITS_LDAC catalogue: the image's header, then the objects.
    Positions stay in double precision."""
    cards = header.tostring(sep="", endcard=True, padding=False)
    table = []
    for name, value in columns.items():
        value = np.asarray(value)
        if value.dtype.kind == "f":
            kind = "D" if name[0] in "XY" and name[1:2] != "2" else "E"
        else:
            kind = {"b1": "L", "i8": "K"}.get(value.dtype.str[1:], "J")
        size = int(np.prod(value.shape[1:]))
        dim = None if value.ndim == 1 else str(value.shape[:0:-1]).replace(" ", "")
        table.append(fits.Column(name, f"{size}{kind}", dim=dim, array=value))
    return fits.HDUList([
        fits.PrimaryHDU(),
        fits.BinTableHDU.from_columns(
            [fits.Column(
                "Field Header Card", f"{len(cards)}A",
                dim=f"(80,{len(cards) // 80})",
                array=np.array([cards[i:i + 80] for i in range(0, len(cards), 80)],
                               "S80")[None],
            )],
            name="LDAC_IMHEAD",
        ),
        fits.BinTableHDU.from_columns(table, name="LDAC_OBJECTS"),
    ])
