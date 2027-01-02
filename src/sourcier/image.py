"""Image-level detection and FITS_LDAC catalogue assembly."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numba import get_num_threads, njit, prange

from . import choice
from . import core as detection

# VIGNET where a pixel has no data or belongs to another object.
MASKED = -1e30


def read_kernel(path):
    """The filter of a SExtractor ``.conv`` file."""
    with open(path) as f:
        rows = [line.split() for line in f if line.strip() and line[0] not in "#C"]
    return np.array(rows, float)


@njit(cache=True, parallel=True)
def _flags_under_par(labels, flags, n, n_threads):
    ny, nx = labels.shape
    if n == 0:
        return np.zeros(0, np.int32)
    P = min(n_threads, max(ny // 64, 1)) if (ny * nx >= 262144 and n_threads > 1) else 1
    out_t = np.zeros((P, n + 1), np.int32)
    for t in prange(P):
        y0 = (ny * t) // P
        y1 = (ny * (t + 1)) // P
        for y in range(y0, y1):
            for x in range(nx):
                lab = labels[y, x]
                if lab > 0:
                    out_t[t, lab] |= flags[y, x]
    out = np.zeros(n, np.int32)
    for k in prange(n):
        acc = np.int32(0)
        for t in range(P):
            acc |= out_t[t, k + 1]
        out[k] = acc
    return out


def flags_under(labels, flags, n):
    """Flags of the pixels of each footprint, OR'ed."""
    n_threads = max(int(get_num_threads()), 1)
    return _flags_under_par(labels, flags, int(n), n_threads)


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


@njit(cache=True, parallel=True)
def _stamps_kernel(image, var, labels, x, y, size, masked):
    ny, nx = image.shape
    n = len(x)
    out = np.empty((n, size, size), np.float32)
    half = size // 2
    for k in prange(n):
        own = k + 1
        x0 = int(x[k] - 1.0 + 0.49999) - half
        y0 = int(y[k] - 1.0 + 0.49999) - half
        for sy in range(size):
            iy = y0 + sy
            if 0 <= iy < ny:
                for sx in range(size):
                    ix = x0 + sx
                    if 0 <= ix < nx:
                        lab = labels[iy, ix]
                        if (lab == 0 or lab == own) and np.isfinite(var[iy, ix]):
                            out[k, sy, sx] = np.float32(image[iy, ix])
                        else:
                            out[k, sy, sx] = masked
                    else:
                        out[k, sy, sx] = masked
            else:
                for sx in range(size):
                    out[k, sy, sx] = masked
    return out


def stamps(image, var, labels, x, y, size):
    """``VIGNET``: a stamp per object (:func:`cut`), :data:`MASKED` off the
    image, where there are no data and on other objects."""
    return _stamps_kernel(
        image, var, labels, np.asarray(x, np.float64), np.asarray(y, np.float64),
        int(size), np.float32(MASKED),
    )


def magnitudes(flux, error, zero_point):
    """Magnitudes and their errors; 99 where the flux is not positive."""
    good = flux > 0
    safe = np.where(good, flux, 1)
    return (
        np.where(good, zero_point - 2.5 * np.log10(safe), 99.0),
        np.where(good, 2.5 / np.log(10) * error / safe, 99.0),
    )


@njit(cache=True, parallel=True)
def _stamps_kernel_weight(image, weight, labels, x, y, size, masked):
    ny, nx = image.shape
    n = len(x)
    out = np.empty((n, size, size), np.float32)
    half = size // 2
    f0 = np.float32(0.0)
    for k in prange(n):
        own = k + 1
        x0 = int(x[k] - 1.0 + 0.49999) - half
        y0 = int(y[k] - 1.0 + 0.49999) - half
        for sy in range(size):
            iy = y0 + sy
            if 0 <= iy < ny:
                for sx in range(size):
                    ix = x0 + sx
                    if 0 <= ix < nx:
                        lab = labels[iy, ix]
                        if (lab == 0 or lab == own) and weight[iy, ix] > f0:
                            iv = image[iy, ix]
                            if np.isfinite(iv):
                                out[k, sy, sx] = np.float32(iv)
                            else:
                                out[k, sy, sx] = masked
                        else:
                            out[k, sy, sx] = masked
                    else:
                        out[k, sy, sx] = masked
            else:
                for sx in range(size):
                    out[k, sy, sx] = masked
    return out


@njit(cache=True, parallel=True)
def _sub_into_second_f32(src, dst):
    """Compute ``dst = src - dst`` in place (float32)."""
    ny, nx = src.shape
    for y in prange(ny):
        for x in range(nx):
            dst[y, x] = src[y, x] - dst[y, x]


@njit(cache=True, parallel=True)
def _build_var_f32(image_sub, weight, scale_f32):
    """Variance map: ``scale / weight`` where ``weight > 0`` and ``image_sub`` is finite, else ``inf``."""
    ny, nx = image_sub.shape
    var = np.empty((ny, nx), np.float32)
    f0 = np.float32(0.0)
    f_inf = np.float32(np.inf)
    for y in prange(ny):
        for x in range(nx):
            w = weight[y, x]
            if w > f0 and np.isfinite(image_sub[y, x]):
                var[y, x] = scale_f32 / w
            else:
                var[y, x] = f_inf
    return var


@njit(cache=True, parallel=True)
def _clamp_floor_inplace(arr, floor_val):
    ny, nx = arr.shape
    for y in prange(ny):
        for x in range(nx):
            if arr[y, x] < floor_val:
                arr[y, x] = floor_val


def _detect_image(
    image, weight, header, kernel, *, nsigma, minarea, mesh, mesh_filter,
    filtered=None, filtered_nsigma=None, flags=None, stamp=0, zero_point=30.0,
    faint_nsigma=None,
):
    """Objects of an image.

    @sc [decision:detection.tile_detection]
    @sc [decision:detection.saturation_level]

    Parameters
    ----------
    image, weight : numpy.ndarray
        Image, and its inverse variance up to a constant factor.
    header : astropy.io.fits.Header
        Its header: WCS, ``GAIN`` and ``SATURATE``.
    kernel : numpy.ndarray
        Detection filter.
    nsigma : float
        Threshold, in sigma of the filtered noise.
    minarea : int
        Fewest pixels of a footprint.
    mesh, mesh_filter : int
        Sky mesh [pixels] and its median filter [meshes].
    filtered : numpy.ndarray, optional
        The image filtered by its PSF, which decides which objects are kept or
        added (:func:`~sourcier.choice.choose`).
    filtered_nsigma : float
        Its threshold, in sigma of its own noise there.
    flags : numpy.ndarray, optional
        Flag image, OR'ed over each footprint as ``IMAFLAGS_ISO``.
    stamp : int, optional
        Side of ``VIGNET``; without it there is none.
    zero_point : float
        Magnitude of a flux of 1.

    Returns
    -------
    columns : dict
    labels, level, noise : numpy.ndarray
        Footprints (``NUMBER``, 0 for sky, -1 for one without a row), sky
        level and noise per pixel.
    """
    image_in = image.astype(np.float32, copy=False)
    weight_in = weight.astype(np.float32, copy=False)
    shape = image_in.shape

    # Sky meshes first so full-tile level/noise maps are only materialized when live.
    lvl_raw, noi_raw, typ_raw = detection._meshes(
        image_in, weight_in, mesh, need_scale=True
    )
    ratio = noi_raw ** 2 * typ_raw
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    scale = float(np.median(ratio)) if ratio.size else 1.0
    lvl_mesh = detection._prepare_mesh(lvl_raw, mesh_filter)
    noi_mesh = detection._prepare_mesh(noi_raw, mesh_filter)

    # Evaluate level to get its exact median, then reuse its buffer for image_sub.
    level_buf = detection._eval_smooth_mesh(lvl_mesh, mesh, shape)
    med_level = detection._exact_median_f32(level_buf)
    _sub_into_second_f32(image_in, level_buf)
    image_sub = level_buf
    del level_buf

    var = _build_var_f32(image_sub, weight_in, np.float32(scale))
    filt, filt_noise = detection.smooth(image_sub, var, kernel)
    # Free image_sub and var during detection/choice; they are cheap to rebuild
    # after choice and releasing them halves peak RSS on large tiles.
    del image_sub, var

    labels, _, under = detection.detect(filt, filt_noise, nsigma, minarea=minarea)
    faint_xy = None
    if faint_nsigma is not None:
        lab_faint, _, _ = detection.detect(
            filt, filt_noise, faint_nsigma, minarea=3
        )
        n_faint = int(lab_faint.max())
        if n_faint > 0:
            faint_xy = _label_centroids(lab_faint, n_faint)
        del lab_faint
    del filt_noise

    status = None
    if filtered is not None:
        filtered_in = filtered.astype(np.float32, copy=False)
        lvl_f_raw, noi_f_raw, _ = detection._meshes(
            filtered_in, weight_in, mesh, need_scale=False
        )
        lvl_f_mesh = detection._prepare_mesh(lvl_f_raw, mesh_filter)
        noi_f_mesh = detection._prepare_mesh(noi_f_raw, mesh_filter)
        filtered_sub = detection._eval_sub_smooth_mesh(filtered_in, lvl_f_mesh, mesh)
        # The filter follows the PSF, so the noise it leaves changes over the
        # tile: measured in each mesh, with the weight's steps inside it.
        noise_f = detection._eval_noise_f_from_meshes(
            noi_f_mesh, noi_mesh, mesh, image_in, weight_in, scale
        )
        found, _, _ = detection.detect(
            filtered_sub, noise_f, filtered_nsigma, minarea=minarea
        )
        del noise_f
        # Reuse `found` as the 8-CCL island buffer and relabel `labels` in place.
        labels, under, status = choice._choose_impl(
            labels, under, found, filtered_sub, inplace=True, islands_buf=found
        )
        del found, filtered_sub

    noise = detection._eval_smooth_mesh(noi_mesh, mesh, shape)
    med_noise = detection._exact_median_f32(noise)
    # A new object's disc may hold no light above the sky: equal weights then.
    _clamp_floor_inplace(filt, np.float32(1e-6 * med_noise))
    n = len(under)
    moments = detection._moments(labels, filt, n)
    box, touches = detection._boxes(labels, n)
    del filt

    image_sub = detection._eval_sub_smooth_mesh(image_in, lvl_mesh, mesh)
    var = _build_var_f32(image_sub, weight_in, np.float32(scale))
    cat = detection._measure_from_moments(
        image_sub, var, labels, under, moments, box, touches,
        gain=float(header.get("GAIN", 0)),
        saturation=float(header.get("SATURATE", np.inf)) - med_level,
    )
    del var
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
        cat["VIGNET"] = _stamps_kernel_weight(
            image_sub, weight_in, labels,
            np.asarray(cat["X_IMAGE"], np.float64),
            np.asarray(cat["Y_IMAGE"], np.float64),
            int(stamp), np.float32(MASKED),
        )
    del image_sub
    level = detection._eval_smooth_mesh(lvl_mesh, mesh, shape)
    return cat, labels, level, noise, faint_xy


def detect_image(
    image, weight, header, kernel, *, nsigma, minarea, mesh, mesh_filter,
    filtered=None, filtered_nsigma=None, flags=None, stamp=0, zero_point=30.0,
):
    """Objects of an image.

    @sc [decision:detection.tile_detection]
    @sc [decision:detection.saturation_level]
    """
    cat, labels, level, noise, _ = _detect_image(
        image, weight, header, kernel, nsigma=nsigma, minarea=minarea,
        mesh=mesh, mesh_filter=mesh_filter, filtered=filtered,
        filtered_nsigma=filtered_nsigma, flags=flags, stamp=stamp,
        zero_point=zero_point,
    )
    return cat, labels, level, noise


def detect_exposure(
    image, weight, header, kernel, *, nsigma, minarea, mesh, mesh_filter,
    flags=None, stamp=0, zero_point=30.0, faint_nsigma=3.0,
):
    """Objects of a single-exposure CCD, plus centroids of faint detections
    used to mask undetected galaxies from the shape-fit sky map."""
    return _detect_image(
        image, weight, header, kernel, nsigma=nsigma, minarea=minarea,
        mesh=mesh, mesh_filter=mesh_filter, flags=flags, stamp=stamp,
        zero_point=zero_point, faint_nsigma=faint_nsigma,
    )


@njit(cache=True)
def _label_centroids(labels, n):
    """Unweighted pixel centroids ``(x, y)`` of positive label footprints."""
    sx = np.zeros(n, np.float64)
    sy = np.zeros(n, np.float64)
    cnt = np.zeros(n, np.int64)
    ny, nx = labels.shape
    for y in range(ny):
        for x in range(nx):
            k = labels[y, x]
            if k > 0:
                sx[k - 1] += x
                sy[k - 1] += y
                cnt[k - 1] += 1
    out_x = np.empty(n, np.float64)
    out_y = np.empty(n, np.float64)
    m = 0
    for i in range(n):
        if cnt[i] > 0:
            out_x[m] = sx[i] / cnt[i]
            out_y[m] = sy[i] / cnt[i]
            m += 1
    return out_x[:m], out_y[:m]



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
