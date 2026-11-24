"""
Image stacking and coaddition.
"""

import os

import numpy as np

try:
    import sep_x as sep
except ImportError:
    import sep
import astroscrappy
import reproject
import astroalign

from astropy.wcs import WCS
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from astropy import units as u

from stdpipe.utils import get_obs_time

from django.conf import settings

from .inspect import mask_cosmics
from .constants import *
from .utils import *


def validate_under_data_path(filenames):
    """Ensure every stacking input path stays under DATA_PATH.

    Guards against path traversal in user-supplied stack_filenames (which may
    also arrive via the API, bypassing the upload view sanitization).

    Uses a lexical (``..``-collapsing) check rather than resolving symlinks, so
    that symlinked external folders placed under DATA_PATH remain usable, as
    they are in the file browser.
    """
    datapath = os.path.abspath(settings.DATA_PATH)

    for filename in filenames:
        path = os.path.abspath(filename)
        if path != datapath and not path.startswith(datapath + os.sep):
            raise RuntimeError(f"Stacking input path is outside of DATA_PATH: {filename}")


def get_time_range(header):
    """Get the start and end times of a frame exposure from its header.

    The exposure is centered on DATE-AVG when present, otherwise starts at
    the time from the usual keywords. Its duration is taken from EXPTIME or
    EXPOSURE, and is assumed to be zero if not known.

    Returns (start, end) tuple of Time objects, or None if no time is found.
    """
    exptime = 0
    for key in ['EXPTIME', 'EXPOSURE']:
        try:
            exptime = float(header[key])
            break
        except Exception:
            pass

    if header.get('DATE-AVG'):
        try:
            mid = Time(header['DATE-AVG'])
            return mid - 0.5*exptime*u.s, mid + 0.5*exptime*u.s
        except Exception:
            pass

    start = get_obs_time(header=header, verbose=False)

    if start is not None:
        return start, start + exptime*u.s

    return None


def find_sources(image, thresh=5.0, minarea=5):
    """Detect sources in the image the same way astroalign does.

    Returns (N, 2) array of their (x, y) positions sorted by decreasing flux,
    suitable for passing to astroalign.find_transform().
    """
    try:
        image = np.ascontiguousarray(image, dtype=np.double)
        mask = ~np.isfinite(image)
        bg = sep.Background(image, mask=mask)
        image = image - bg.back()
        image[mask] = 0
        # Absolute threshold as in astroalign - sep_x interprets err differently
        obj = sep.extract(image, thresh*bg.globalrms, minarea=minarea)
        obj = obj[np.argsort(-obj['flux'])]
        return np.array([obj['x'], obj['y']]).T
    except Exception:
        return np.zeros((0, 2))


def stack_images(filenames, outname, config, verbose=True, max_ref_candidates=5):
    # Simple wrapper around print for logging in verbose mode only
    log = (verbose if callable(verbose) else print) if verbose else lambda *args,**kwargs: None

    # Safeguard: refuse to read inputs from outside the allowed data directory
    validate_under_data_path(filenames)

    if len(filenames) < 2:
        raise RuntimeError(f"Stacking requires at least 2 images, got {len(filenames)}")

    basepath = os.path.dirname(outname)

    cleanup_paths(cleanup_inspect, basepath=basepath)

    images = []
    times = []

    if config.get('stack_mask_cosmics', False):
        log('Will mask cosmics in individual images while stacking')
    if config.get('stack_subtract_bg', True):
        log('Will subtract the background from individual images while stacking')

    # First pass: load and pre-process all frames, so that the reference may
    # be chosen among them
    frames = []

    for i,filename in enumerate(filenames):
        image,header = fits.getdata(filename, header=True)

        mask = ~np.isfinite(image)

        time_range = get_time_range(header)
        if time_range is None:
            log(f"({i+1}/{len(filenames)}) {filename} has no usable observation time")

        # Cosmics
        if config.get('stack_mask_cosmics', False):
            cmask, image = mask_cosmics(
                image, mask,
                gain=config.get('gain', 1),
                satlevel=0.05*np.nanmedian(image) + 0.95*np.nanmax(image), # med + 0.95(max-med),
                cleantype='medmask',
                get_clean=True
            )

        if config.get('stack_subtract_bg', True):
            bg = sep.Background(image.astype(np.double), mask=mask, bh=256, bw=256)
            image = 1.0*image - bg.back()

        wcs = WCS(header)
        usable_wcs = is_wcs_usable(wcs)

        # A formally-celestial but broken WCS (e.g. all-zero CRVAL/CRPIX/CD)
        # is rejected by is_wcs_usable; fall back to astroalign for it.
        if wcs is not None and wcs.is_celestial and not usable_wcs:
            log(f"({i+1}/{len(filenames)}) {filename} has a broken WCS "
                "(pixel scale too large), ignoring it")

        frames.append(dict(filename=filename, image=image, header=header,
                           wcs=wcs if usable_wcs else None, time_range=time_range))

    # Choose the reference frame. If any frame has a usable WCS, use the first
    # such one so that the rest may be re-projected, and align only frames
    # without WCS onto it. Otherwise everything is aligned with astroalign, and
    # we try the frames with most detected sources as a reference, keeping the
    # one onto which most other frames align - matching onto a poor (e.g.
    # cloudy) frame easily fails.
    has_wcs = [frame['wcs'] is not None for frame in frames]
    to_align = [i for i in range(len(frames)) if not has_wcs[i]]

    if any(has_wcs):
        candidates = [has_wcs.index(True)]
    else:
        candidates = []

    transforms = {}

    if to_align:
        sources = {i: find_sources(frames[i]['image']) for i in set(to_align + candidates)}

        if not candidates:
            log(f"Detected sources per frame: {[len(sources[i]) for i in to_align]}")
            candidates = sorted(to_align, key=lambda i: -len(sources[i]))[:max_ref_candidates]

        best = None
        for iref in candidates:
            result = {}
            for i in to_align:
                if i != iref:
                    try:
                        result[i] = astroalign.find_transform(sources[i], sources[iref])[0]
                    except Exception as e:
                        result[i] = e

            naligned = sum(not isinstance(_, Exception) for _ in result.values())
            if best is None or naligned > best[0]:
                best = (naligned, iref, result)

            if naligned == len(result):
                break

        _, iref, transforms = best
    else:
        iref = candidates[0]

    ref = frames[iref]
    header0 = ref['header']
    wcs0 = ref['wcs']

    if wcs0 is not None:
        log(f"Using ({iref+1}/{len(filenames)}) {ref['filename']} as a reference pixel grid")
    else:
        log(f"Using ({iref+1}/{len(filenames)}) {ref['filename']} as a reference pixel grid "
            "(no usable WCS, will align the rest with astroalign)")

    # Second pass: bring all frames onto the reference pixel grid
    for i,frame in enumerate(frames):
        filename = frame['filename']
        image = frame['image']

        if i == iref:
            # Reference image should not be re-projected, we will keep it as-is
            image1 = image

        elif wcs0 is not None and frame['wcs'] is not None:
            log(f"Re-projecting ({i+1}/{len(filenames)}) {filename} onto the grid")

            image1,fp = reproject.reproject_adaptive((image, frame['wcs']), wcs0, ref['image'].shape, conserve_flux=True, parallel=True)
            image1[fp<0.5] = np.nan # Mask parts of the image not completely covered

        else:
            # Fallback for missing WCS: register onto the reference image pixel
            # grid using source-matching (astroalign) instead of reprojection
            log(f"Aligning ({i+1}/{len(filenames)}) {filename} onto the grid with astroalign")

            if isinstance(transforms[i], Exception):
                # Do not fail the whole stack because of a single bad frame
                log(f"Warning: cannot align {filename} with astroalign, skipping it: {transforms[i]}")
                continue

            image1,fp = astroalign.apply_transform(transforms[i], image.astype(np.double), ref['image'].astype(np.double))

            image1[fp] = np.nan # Mask parts of the image not covered by the source

        images.append(image1)

        if frame['time_range'] is not None:
            times.extend(frame['time_range'])

    if len(images) < 2:
        raise RuntimeError(f"Only {len(images)} of {len(filenames)} images could be aligned, "
                           "at least 2 are needed for stacking")

    if len(images) < len(filenames):
        log(f"Skipped {len(filenames) - len(images)} of {len(filenames)} images that could not be aligned")

    stack_method = config.get('stack_method', 'sum')

    if stack_method == 'sum':
        log(f"Computing the stack as a plain sum of {len(images)} images")
        # Plain sum: NaN propagates so only fully-covered pixels survive. This
        # is intentional - partially-covered regions would have an inconsistent
        # flux level, causing photometric problems later. Use median or
        # clipped_mean when full coverage of incomplete regions is wanted.
        coadd = np.sum(images, axis=0)

        for key in ['SATURATE', 'DATAMAX']:
            if key in header0:
                log(f"Adjusting {key} header keyword")
                header0[key] = float(header0[key]) * len(images)
    elif stack_method == 'clipped_mean':
        log(f"Computing the stack as a sigma clipped mean of {len(images)} images")
        coadd = sigma_clipped_stats(images, axis=0)[0]

    elif stack_method == 'median':
        log(f"Computing the stack as a median of {len(images)} images")
        coadd = np.nanmedian(images, axis=0)

    else:
        raise RuntimeError('Unsupported stacking method: ' + stack_method)

    # Mid-point of the stack time span, replacing the one inherited from the first frame
    if times:
        times = Time(times)
        header0['DATE-AVG'] = ((times.min() + 0.5*(times.max() - times.min())).isot,
                               'Mid-point of stacked frames')
        log(f"Mid-point of {len(times)//2} frames is {header0['DATE-AVG']}")

    fits.writeto(outname, coadd, header0, overwrite=True)

    log(f"Stacked image written to {outname}")
