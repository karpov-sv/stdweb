"""
Tests for the reference catalogue blend merging and contamination filtering.
"""

import sys

import numpy as np
import pytest

from astropy import units as u
from astropy.table import Table, MaskedColumn

from scipy.cluster.hierarchy import fcluster, linkage

from stdpipe import astrometry

from stdweb.processing.catalogs import (
    COL_NBLEND,
    filter_catalogue_blends,
    filter_catalogue_contamination,
    group_catalogue_stars,
)


ARCSEC = 1/3600


def _make_cat(ra, dec, mag=None, magerr=None, extra_mag=None, masked_mag=None):
    """Catalogue with the default column names, magnitudes as masked columns with units."""
    cat = Table({'RAJ2000': np.asarray(ra, dtype=float), 'DEJ2000': np.asarray(dec, dtype=float)})

    def masked(values, mask=None):
        values = np.asarray(values, dtype=float)
        return MaskedColumn(values, mask=np.zeros(len(values), dtype=bool) if mask is None else mask,
                            unit=u.mag)

    if mag is not None:
        cat['Rmag'] = masked(mag, masked_mag)
    if magerr is not None:
        cat['e_Rmag'] = masked(magerr)
    if extra_mag is not None:
        cat['Bmag'] = masked(extra_mag)

    return cat


def _sep(cat, i, j):
    return astrometry.spherical_distance(cat['RAJ2000'][i], cat['DEJ2000'][i],
                                         cat['RAJ2000'][j], cat['DEJ2000'][j])


def _same_partition(a, b):
    """Whether the two label arrays define the same grouping, up to renumbering."""
    a = np.asarray(a)
    b = np.asarray(b)
    return (len(np.unique(a)) == len(np.unique(b)) ==
            np.unique(np.stack([a, b]), axis=1).shape[1])


def _random_field(n=400, size=60*ARCSEC, seed=1, ra0=100.0, dec0=30.0):
    rng = np.random.default_rng(seed)
    ra = ra0 + rng.uniform(-size, size, n)/np.cos(np.deg2rad(dec0))
    dec = dec0 + rng.uniform(-size, size, n)
    mag = rng.uniform(12, 18, n)
    return _make_cat(ra, dec, mag=mag, magerr=np.full(n, 0.05))


# group_catalogue_stars

def test_group_isolated_and_pair():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC], [0, 0, 0])

    labels = group_catalogue_stars(cat, sr)

    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
    # Labels are contiguous
    assert set(labels) == {0, 1}


def test_group_matches_single_linkage():
    # Connected components of the pair graph are exactly single-linkage clusters
    cat = _random_field()
    sr = 4*ARCSEC

    labels = group_catalogue_stars(cat, sr)

    xyz = np.array(astrometry.radectoxyz(cat['RAJ2000'], cat['DEJ2000'])).T
    ref = fcluster(linkage(xyz, method='single'), np.deg2rad(sr), criterion='distance')

    assert _same_partition(labels, ref)
    assert len(np.unique(labels)) < len(cat) # Something was actually grouped


def test_group_chain_is_split_by_sr_max():
    sr = 2*ARCSEC
    # Chain of five stars, each 1.5 arcsec from the previous one, 6 arcsec end to end
    cat = _make_cat(10.0 + 1.5*ARCSEC*np.arange(5), np.zeros(5))

    labels = group_catalogue_stars(cat, sr)
    assert len(np.unique(labels)) == 1 # Single linkage chains them all

    sr_max = 3.1*ARCSEC
    labels = group_catalogue_stars(cat, sr, sr_max=sr_max)

    assert len(np.unique(labels)) > 1
    assert set(labels) == set(range(len(np.unique(labels))))

    # No group is wider than sr_max
    for g in np.unique(labels):
        ids = np.where(labels == g)[0]
        for i in ids:
            for j in ids:
                assert _sep(cat, i, j) <= sr_max + 1e-10


def test_group_compact_group_not_split_by_sr_max():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC], [0, 0, 0])

    labels = group_catalogue_stars(cat, sr, sr_max=5*ARCSEC)

    assert labels[0] == labels[1] != labels[2]


def test_group_across_ra_wrap():
    sr = 2*ARCSEC
    cat = _make_cat([360 - 0.5*ARCSEC, 0.5*ARCSEC], [0, 0])

    labels = group_catalogue_stars(cat, sr)

    assert labels[0] == labels[1]


def test_group_unsplittable_groups_are_not_merged(monkeypatch):
    # Not `import stdweb.processing.catalogs` - the package re-exports stdpipe.catalogs
    # under the same name
    catalogs_mod = sys.modules[group_catalogue_stars.__module__]

    monkeypatch.setattr(catalogs_mod, 'MAX_SPLITTABLE_GROUP', 3)

    sr = 2*ARCSEC
    cat = _make_cat(10.0 + 1.5*ARCSEC*np.arange(5), np.zeros(5))

    labels = group_catalogue_stars(cat, sr, sr_max=3.1*ARCSEC)

    # The chain is too large to split, so its stars are left ungrouped
    assert len(np.unique(labels)) == 5


# filter_catalogue_blends

def test_blends_short_catalogue_returned_as_is():
    cat = _make_cat([10.0], [0.0], mag=[15.0])

    assert filter_catalogue_blends(cat, 2*ARCSEC, cat_col_mags=[('Rmag', None)]) is cat


def test_blends_equal_pair_merged():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC], [0, 0, 0],
                    mag=[15.0, 15.0, 16.0], magerr=[0.1, 0.1, 0.05])

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', 'e_Rmag')])

    assert len(res) == 2
    assert sorted(res[COL_NBLEND]) == [1, 2]

    merged = res[res[COL_NBLEND] == 2][0]
    single = res[res[COL_NBLEND] == 1][0]

    assert merged['Rmag'] == pytest.approx(15 - 2.5*np.log10(2), abs=1e-10)
    # Equal fluxes with equal errors - relative error drops by sqrt(2)
    assert merged['e_Rmag'] == pytest.approx(0.1/np.sqrt(2), rel=1e-6)
    # Equal fluxes - the midpoint
    assert merged['RAJ2000'] == pytest.approx(10.0 + 0.5*ARCSEC, abs=1e-3*ARCSEC)
    assert merged['DEJ2000'] == pytest.approx(0.0, abs=1e-3*ARCSEC)

    # The isolated star is not touched
    assert single['Rmag'] == 16.0
    assert single['e_Rmag'] == 0.05
    assert single['RAJ2000'] == 10.0 + 60*ARCSEC


def test_blends_flux_weighted_centroid():
    sr = 2*ARCSEC
    # Second star is 10 times fainter
    cat = _make_cat([10.0, 10.0 + 1.1*ARCSEC], [0, 0], mag=[15.0, 17.5])

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', None)])

    assert len(res) == 1
    assert res['RAJ2000'][0] == pytest.approx(10.0 + 0.1*ARCSEC, abs=1e-3*ARCSEC)
    assert res['Rmag'][0] == pytest.approx(-2.5*np.log10(10**(-6) + 10**(-7)), abs=1e-10)


def test_blends_conserve_total_flux():
    cat = _random_field(seed=5)

    res = filter_catalogue_blends(cat, 4*ARCSEC, cat_col_mags=[('Rmag', 'e_Rmag')])

    assert len(res) < len(cat)
    assert np.sum(res[COL_NBLEND]) == len(cat)
    assert np.sum(10**(-0.4*res['Rmag'])) == pytest.approx(np.sum(10**(-0.4*cat['Rmag'])),
                                                           rel=1e-10)


def test_blends_with_sr_max_conserve_members():
    cat = _random_field(seed=6)

    res = filter_catalogue_blends(cat, 4*ARCSEC, sr_max=5*ARCSEC,
                                  cat_col_mags=[('Rmag', 'e_Rmag')])

    assert np.sum(res[COL_NBLEND]) == len(cat)
    assert np.sum(10**(-0.4*res['Rmag'])) == pytest.approx(np.sum(10**(-0.4*cat['Rmag'])),
                                                           rel=1e-10)


def test_blends_missing_member_magnitude_masks_merged_value():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC], [0, 0, 0],
                    mag=[15.0, 15.0, 16.0], magerr=[0.1, 0.1, 0.1],
                    masked_mag=[False, True, False])

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', 'e_Rmag')])

    merged = res[COL_NBLEND] == 2
    assert np.all(res['Rmag'].mask[merged])
    assert np.all(res['e_Rmag'].mask[merged])
    assert not np.any(res['Rmag'].mask[~merged])


def test_blends_nan_magnitude_in_plain_column():
    sr = 2*ARCSEC
    cat = Table({
        'RAJ2000': [10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC],
        'DEJ2000': [0.0, 0.0, 0.0],
        'Rmag': [15.0, np.nan, 16.0],
    })

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', None)])

    merged = res[COL_NBLEND] == 2
    assert np.all(np.isnan(res['Rmag'][merged]))
    assert res['Rmag'][~merged][0] == 16.0


def test_blends_unmerged_magnitudes_are_masked():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC], [0, 0, 0],
                    mag=[15.0, 15.0, 16.0], extra_mag=[16.0, 16.0, 17.0])

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', None)])

    merged = res[COL_NBLEND] == 2
    # Bmag is not merged, so it would hold the value of a single member
    assert np.all(res['Bmag'].mask[merged])
    assert not np.any(res['Bmag'].mask[~merged])
    assert res['Bmag'][~merged][0] == 17.0


def test_blends_secondary_magnitudes_are_merged():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC], [0, 0], mag=[15.0, 15.0], extra_mag=[16.0, 17.0])

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', None), ('Bmag', None)])

    assert res['Bmag'][0] == pytest.approx(-2.5*np.log10(10**(-6.4) + 10**(-6.8)), abs=1e-10)
    assert not res['Bmag'].mask[0]


def test_blends_duplicate_magnitude_pairs_merged_once():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC], [0, 0], mag=[15.0, 15.0], magerr=[0.1, 0.1])

    res = filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', 'e_Rmag'), ('Rmag', 'e_Rmag')])

    assert res['Rmag'][0] == pytest.approx(15 - 2.5*np.log10(2), abs=1e-10)


def test_blends_without_magnitudes_are_rejected():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC], [0, 0, 0],
                    mag=[15.0, 15.0, 16.0])

    for mags in [None, [], [('missing', None)]]:
        res = filter_catalogue_blends(cat, sr, cat_col_mags=mags)

        assert len(res) == 1
        assert res['Rmag'][0] == 16.0
        assert res[COL_NBLEND][0] == 1


def test_blends_no_groups():
    cat = _make_cat([10.0, 10.0 + 60*ARCSEC], [0, 0], mag=[15.0, 16.0])

    res = filter_catalogue_blends(cat, 2*ARCSEC, cat_col_mags=[('Rmag', None)])

    assert len(res) == 2
    assert np.all(res[COL_NBLEND] == 1)
    assert list(res['Rmag']) == [15.0, 16.0]


def test_blends_input_not_modified():
    sr = 2*ARCSEC
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC], [0, 0], mag=[15.0, 15.0], extra_mag=[16.0, 16.0])
    orig = cat.copy()

    filter_catalogue_blends(cat, sr, cat_col_mags=[('Rmag', None)])

    for name in orig.colnames:
        assert np.all(cat[name] == orig[name])
    assert not np.any(cat['Bmag'].mask)
    assert COL_NBLEND not in cat.colnames


# filter_catalogue_contamination

def test_contamination_bright_kept_faint_rejected():
    sr = 3*ARCSEC
    # Neighbour is 5% of the bright star flux, the bright one is 20x the faint one
    dmag = -2.5*np.log10(0.05)
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC], [0, 0], mag=[15.0, 15.0 + dmag])

    res = filter_catalogue_contamination(cat, sr, cat_col_mag='Rmag', contamination=0.1)

    assert len(res) == 1
    assert res['Rmag'][0] == 15.0


def test_contamination_threshold():
    sr = 3*ARCSEC
    dmag = -2.5*np.log10(0.2)
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC], [0, 0], mag=[15.0, 15.0 + dmag])

    assert len(filter_catalogue_contamination(cat, sr, cat_col_mag='Rmag',
                                              contamination=0.1)) == 0
    assert len(filter_catalogue_contamination(cat, sr, cat_col_mag='Rmag',
                                              contamination=0.25)) == 1


def test_contamination_sums_all_neighbours():
    sr = 3*ARCSEC
    # Three neighbours of 4% each - 12% in total, while each alone is below 10%
    dmag = -2.5*np.log10(0.04)
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 - 1*ARCSEC, 10.0],
                    [0, 0, 0, 1*ARCSEC],
                    mag=[15.0] + [15.0 + dmag]*3)

    res = filter_catalogue_contamination(cat, sr, cat_col_mag='Rmag', contamination=0.1)
    assert 15.0 not in list(res['Rmag'])

    res = filter_catalogue_contamination(cat, sr, cat_col_mag='Rmag', contamination=0.15)
    assert list(res['Rmag']) == [15.0]


def test_contamination_outside_radius_ignored():
    cat = _make_cat([10.0, 10.0 + 10*ARCSEC], [0, 0], mag=[15.0, 15.0])

    res = filter_catalogue_contamination(cat, 3*ARCSEC, cat_col_mag='Rmag')

    assert len(res) == 2


def test_contamination_unknown_magnitudes():
    sr = 3*ARCSEC
    # Bright star next to the one with unknown flux, and an isolated one with unknown flux
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC, 10.0 + 60*ARCSEC, 10.0 + 120*ARCSEC], [0, 0, 0, 0],
                    mag=[12.0, 20.0, 15.0, 15.0],
                    masked_mag=[False, True, True, False])

    res = filter_catalogue_contamination(cat, sr, cat_col_mag='Rmag')

    # Only the isolated star with usable magnitude survives
    assert len(res) == 1
    assert res['RAJ2000'][0] == 10.0 + 120*ARCSEC


def test_contamination_noop_cases():
    cat = _make_cat([10.0, 10.0 + 1*ARCSEC], [0, 0], mag=[15.0, 15.0])

    assert filter_catalogue_contamination(cat, 3*ARCSEC, cat_col_mag=None) is cat
    assert filter_catalogue_contamination(cat, 3*ARCSEC, cat_col_mag='missing') is cat
    assert filter_catalogue_contamination(cat[:1], 3*ARCSEC, cat_col_mag='Rmag') is not None


def test_blends_then_contamination_recipe():
    # The recipe used in photometry_image: merge the close blends, then reject the
    # entries still contaminated by their neighbours
    cat = _random_field(n=600, seed=7)
    fwhm = 4*ARCSEC

    merged = filter_catalogue_blends(cat, 0.25*fwhm, sr_max=2*fwhm,
                                     cat_col_mags=[('Rmag', 'e_Rmag')])
    clean = filter_catalogue_contamination(merged, fwhm, cat_col_mag='Rmag', contamination=0.1)

    assert 0 < len(clean) < len(merged) <= len(cat)

    # Every surviving entry dominates its surroundings within one FWHM in the merged
    # catalogue
    flux = 10**(-0.4*np.asarray(merged['Rmag'], dtype=float))
    for row in clean:
        dist = astrometry.spherical_distance(row['RAJ2000'], row['DEJ2000'],
                                             merged['RAJ2000'], merged['DEJ2000'])
        near = (dist < fwhm) & (dist > 0)
        assert np.sum(flux[near]) <= 0.1*10**(-0.4*row['Rmag']) + 1e-20
