"""
Tests for the synthetic band template built as a linear combination of the templates in
two bracketing filters.
"""

import shutil
import sys

import numpy as np
import pytest

from astropy.table import Table

from stdweb.processing.subtraction import (
    combine_templates,
    fit_mixing_coefficient,
    max_mixing_coeff,
    measure_template_fwhm,
)


def _render(shape, xs, ys, fluxes, fwhm, noise=1.0, seed=0):
    """Image of Gaussian stars plus white noise."""
    rng = np.random.default_rng(seed)
    sigma = fwhm/2.355
    image = np.zeros(shape)

    r = int(np.ceil(5*sigma))
    for x0,y0,flux in zip(xs, ys, fluxes):
        ix,iy = int(round(x0)), int(round(y0))
        x1,x2 = max(ix - r, 0), min(ix + r + 1, shape[1])
        y1,y2 = max(iy - r, 0), min(iy + r + 1, shape[0])
        yy,xx = np.mgrid[y1:y2, x1:x2]
        image[y1:y2, x1:x2] += flux/(2*np.pi*sigma**2)*np.exp(
            -((xx - x0)**2 + (yy - y0)**2)/(2*sigma**2))

    return image + rng.normal(0, noise, shape)


def _make_field(shape=(300, 300), n=80, fwhm1=3.0, fwhm2=3.0, coeff=0.7, scale=3.0,
                origin=(0, 0), seed=1):
    """Two templates in the bracketing filters, and the image catalogue measured in the
    filter `F = scale*(F1 + coeff*F2)`.

    Star positions in `obj` are in the frame of the full image, the templates cover the
    sub-image starting at `origin`.
    """
    rng = np.random.default_rng(seed)

    xs = rng.uniform(15, shape[1] - 15, n)
    ys = rng.uniform(15, shape[0] - 15, n)
    f1 = 10**rng.uniform(4, 5, n)
    # g - r like color, positive for the stars brighter in the second (redder) filter
    color = rng.uniform(-0.3, 1.5, n)
    f2 = f1*10**(0.4*color)

    tmpl1 = _render(shape, xs, ys, f1, fwhm1, seed=seed + 1)
    tmpl2 = _render(shape, xs, ys, f2, fwhm2, seed=seed + 2)

    obj = Table({
        'x': xs + origin[0],
        'y': ys + origin[1],
        'flux': scale*(f1 + coeff*f2),
    })

    m = {
        'oidx': np.arange(n),
        'idx': np.ones(n, dtype=bool),
        'color': color,
    }

    tmask = np.zeros(shape, dtype=bool)

    return tmpl1, tmpl2, tmask, obj, m


# fit_mixing_coefficient

@pytest.mark.parametrize('coeff', [0.2, 0.7, 2.0])
def test_mixing_coefficient_recovered(coeff):
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=coeff)

    res = fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                 verbose=False)

    assert res == pytest.approx(coeff, rel=0.03)


def test_mixing_coefficient_without_color():
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7)
    m['color'] = None

    res = fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                 verbose=False)

    assert res == pytest.approx(0.7, rel=0.03)


def test_mixing_coefficient_independent_of_flux_scale():
    res = []
    for scale in [0.01, 1.0, 100.0]:
        tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7, scale=scale)
        res.append(fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0),
                                          tmpl1.shape, 3.0, verbose=False))

    assert np.allclose(res, res[0], rtol=1e-6)


def test_mixing_coefficient_nulls_color_term():
    # The image bandpass is slightly different from any combination of the two, so that
    # the residuals have a color trend no coefficient removes completely. The refinement
    # should still null it, rather than minimize the scatter
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7, n=120)
    color = m['color']
    obj['flux'] *= 1 + 0.03*(color - 0.6)**2

    res = fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                 verbose=False)
    assert res is not None

    # True fluxes in the two bands, to evaluate the residual trend without the noise
    f1 = obj['flux']/3.0/(1 + 0.03*(color - 0.6)**2)/(1 + 0.7*10**(0.4*color))
    f2 = f1*10**(0.4*color)

    def slope(c):
        ratio = (f1 + c*f2)/obj['flux']
        return np.polyfit(color, 1 - ratio/np.median(ratio), 1)[0]

    # The trend nulled to a small fraction of the one of a single band template
    assert abs(slope(res)) < 0.05*abs(slope(0))
    assert res == pytest.approx(0.7, rel=0.1)


def test_mixing_coefficient_sub_image_origin():
    origin = (500, 1200)
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7, origin=origin)

    res = fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, origin, tmpl1.shape, 3.0,
                                 verbose=False)
    assert res == pytest.approx(0.7, rel=0.03)

    # Wrong origin - all the stars fall outside of the sub-image
    assert fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                  verbose=False) is None


def test_mixing_coefficient_robust_to_outliers():
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7, n=100)
    # Variable stars, or wrong cross-matches
    obj['flux'][:8] *= np.array([3, 0.3, 2, 0.5, 4, 0.2, 2.5, 0.4])
    m['color'] = None # So that only the clipped least squares is tested

    res = fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                 verbose=False)

    assert res == pytest.approx(0.7, rel=0.05)


def test_mixing_coefficient_respects_calibration_subset():
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7, n=100)
    # Stars rejected by the calibration have garbage fluxes, and must not be used
    bad = np.arange(100) < 40
    obj['flux'][bad] *= 5
    m['idx'] = ~bad

    res = fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                 verbose=False)

    assert res == pytest.approx(0.7, rel=0.03)


def test_mixing_coefficient_too_few_stars():
    tmpl1, tmpl2, tmask, obj, m = _make_field(n=8)

    assert fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                  verbose=False) is None

    m['oidx'] = []
    assert fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                  verbose=False) is None


def test_mixing_coefficient_masked_templates():
    tmpl1, tmpl2, tmask, obj, m = _make_field(n=60)
    tmask[:] = True

    assert fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                  verbose=False) is None


@pytest.mark.parametrize('coeff', [-0.5, 2*max_mixing_coeff])
def test_mixing_coefficient_implausible(coeff):
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=coeff)
    m['color'] = None

    assert fit_mixing_coefficient([tmpl1, tmpl2], tmask, obj, m, (0, 0), tmpl1.shape, 3.0,
                                  verbose=False) is None


# combine_templates

@pytest.fixture
def fake_fwhm(monkeypatch):
    """Replace the SExtractor based FWHM measurement with the known values, keyed by the
    identity of the template array."""
    values = {}

    def fake(tmpl, *args, **kwargs):
        return values[id(tmpl)], None, None, None

    module = sys.modules[combine_templates.__module__]
    monkeypatch.setattr(module, 'measure_template_fwhm', fake)

    return values


def _second_moment_fwhm(image, x0, y0, r=12):
    """FWHM of an isolated Gaussian star from its second moments."""
    iy,ix = int(round(y0)), int(round(x0))
    stamp = image[iy - r:iy + r + 1, ix - r:ix + r + 1]
    yy,xx = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
    w = np.clip(stamp, 0, None)
    var = np.sum(w*((xx - x0)**2 + (yy - y0)**2))/np.sum(w)/2

    return 2.355*np.sqrt(var)


def _median_star_fwhm(image, obj, isolation=25, edge=20):
    """Median second-moment FWHM of the isolated stars of the field."""
    xs = np.asarray(obj['x'], dtype=float)
    ys = np.asarray(obj['y'], dtype=float)

    fwhms = []
    for x,y in zip(xs, ys):
        if (np.sum(np.hypot(xs - x, ys - y) < isolation) == 1 and
            edge < x < image.shape[1] - edge and edge < y < image.shape[0] - edge):
            fwhms.append(_second_moment_fwhm(image, x, y))

    assert len(fwhms) >= 3

    return np.median(fwhms)


def test_combine_templates_matches_psf_and_fits_coeff(fake_fwhm):
    tmpl1, tmpl2, tmask, obj, m = _make_field(fwhm1=3.0, fwhm2=5.0, coeff=0.7)
    fake_fwhm[id(tmpl1)] = 3.0
    fake_fwhm[id(tmpl2)] = 5.0

    tmask1 = tmask.copy()
    tmask2 = tmask.copy()
    tmask1[:5] = True
    tmask2[:, :5] = True

    res = combine_templates(tmpl1, tmask1, tmpl2, tmask2, obj, m, (0, 0), tmpl1.shape,
                            verbose=False)
    assert res is not None
    combined, cmask, coeff = res

    assert coeff == pytest.approx(0.7, rel=0.05)
    assert np.all(cmask == (tmask1 | tmask2))
    # Inputs are not modified in place
    assert np.all(np.isfinite(tmpl1))

    # Every star in the combination has the broader FWHM of the second template
    assert _median_star_fwhm(combined, obj) == pytest.approx(5.0, rel=0.1)


def test_combine_templates_blurs_only_sharper(fake_fwhm):
    tmpl1, tmpl2, tmask, obj, m = _make_field(fwhm1=5.0, fwhm2=3.0, coeff=0.7)
    fake_fwhm[id(tmpl1)] = 5.0
    fake_fwhm[id(tmpl2)] = 3.0

    combined, _, coeff = combine_templates(tmpl1, tmask, tmpl2, tmask, obj, m, (0, 0),
                                           tmpl1.shape, verbose=False)

    # The broader template enters the sum as is, so the rest is the blurred sharper one
    rest = (combined - tmpl1)/coeff
    assert _median_star_fwhm(tmpl2, obj) == pytest.approx(3.0, rel=0.1)
    assert _median_star_fwhm(rest, obj) == pytest.approx(5.0, rel=0.1)
    # Blurring preserves the flux
    assert np.sum(rest) == pytest.approx(np.sum(tmpl2), rel=0.01)
    # With equal PSFs after matching, the coefficient is still the true one
    assert coeff == pytest.approx(0.7, rel=0.05)


def test_combine_templates_equal_psf_is_plain_sum(fake_fwhm):
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7)
    fake_fwhm[id(tmpl1)] = 3.0
    fake_fwhm[id(tmpl2)] = 3.0

    combined, _, coeff = combine_templates(tmpl1, tmask, tmpl2, tmask, obj, m, (0, 0),
                                           tmpl1.shape, verbose=False)

    assert np.allclose(combined, tmpl1 + coeff*tmpl2)


def test_combine_templates_fallback_coeff(fake_fwhm):
    tmpl1, tmpl2, tmask, obj, m = _make_field(coeff=0.7)
    fake_fwhm[id(tmpl1)] = 3.0
    fake_fwhm[id(tmpl2)] = 3.0
    m['oidx'] = [] # Nothing to fit on

    combined, _, coeff = combine_templates(tmpl1, tmask, tmpl2, tmask, obj, m, (0, 0),
                                           tmpl1.shape, coeff=1.3, verbose=False)

    assert coeff == 1.3
    assert np.allclose(combined, tmpl1 + 1.3*tmpl2)

    # No fallback - nothing to combine
    assert combine_templates(tmpl1, tmask, tmpl2, tmask, obj, m, (0, 0), tmpl1.shape,
                             verbose=False) is None


def test_combine_templates_unknown_fwhm(fake_fwhm):
    tmpl1, tmpl2, tmask, obj, m = _make_field()
    fake_fwhm[id(tmpl1)] = np.nan
    fake_fwhm[id(tmpl2)] = 3.0

    assert combine_templates(tmpl1, tmask, tmpl2, tmask, obj, m, (0, 0), tmpl1.shape,
                             coeff=1.0, verbose=False) is None


@pytest.mark.skipif(not (shutil.which('sex') or shutil.which('source-extractor')),
                    reason='SExtractor is not installed')
def test_combine_templates_with_sextractor():
    # Full path, with the FWHM actually measured on the templates
    tmpl1, tmpl2, tmask, obj, m = _make_field(shape=(400, 400), n=150, fwhm1=3.0, fwhm2=4.5,
                                              coeff=0.7, seed=4)

    fwhm1 = measure_template_fwhm(tmpl1, mask=tmask, verbose=False)[0]
    fwhm2 = measure_template_fwhm(tmpl2, mask=tmask, verbose=False)[0]
    assert fwhm1 == pytest.approx(3.0, rel=0.15)
    assert fwhm2 == pytest.approx(4.5, rel=0.15)

    res = combine_templates(tmpl1, tmask, tmpl2, tmask, obj, m, (0, 0), tmpl1.shape,
                            verbose=False)
    assert res is not None
    assert res[2] == pytest.approx(0.7, rel=0.05)
