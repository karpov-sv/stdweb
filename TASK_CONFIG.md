# Task Configuration Parameters

This document describes all configuration parameters available in the task `config` dictionary. Parameters are organized by processing stage.

---

## Table of Contents

- [Image Inspection](#image-inspection)
- [Photometry](#photometry)
- [Simple Transient Detection](#simple-transient-detection)
- [Template Subtraction](#template-subtraction)
- [Image Stacking](#image-stacking)
- [Computed Output Parameters](#computed-output-parameters)

---

## Image Inspection

Parameters used during the initial image inspection stage (`inspect_image()`).

Values guessed automatically at inspection (`filter`, `saturation`, `gain`, `bg_size`, `bg_estimator`, `prefilter_detections`, `cat_name`, `template`, `time`) are also recorded in the `guessed` dictionary. When the image is modified (destriping, fringe removal, cropping, background removal, reset to original, re-stacking), the values still equal to their recorded guesses are dropped from the config, so that they are guessed anew from the modified image on next inspection, while the ones changed by the user are kept.

### Basic Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target` | str | None | Target name(s) or coordinates. Supports multiple newline-separated targets. Resolved via Sesame/Simbad. |
| `time` | str | Auto | Observation time in ISO format. Auto-detected from FITS header (`DATE-OBS`, `MJD-OBS`, etc.). |
| `gain` | float | Auto | Detector gain in e-/ADU. Auto-detected from FITS header (`GAIN`, `EGAIN`). For images with amplified photon noise (EMCCD) the effective gain, much smaller than 1, is estimated at inspection from the skewness of the sky noise, 1.5/(skewness * rms), and replaces the header one if it is more than 5 times smaller. |
| `saturation` | float | Auto | Saturation level in ADU. Estimated from image if not provided. |
| `filter` | str | Auto | Photometric filter name. Auto-detected and normalized to canonical names (U, B, V, R, I, u, g, r, i, z, etc.). |

### Cosmic Ray Masking

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mask_cosmics` | bool | True | Enable cosmic ray detection and masking using astroscrappy. |
| `cosmics_sigclip` | float | 4.5 | Detection threshold of astroscrappy cosmics masking, in sigma. |

### Catalog Selection

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cat_name` | str | Auto | Reference catalog name. Auto-suggested based on sky position and filter. Options: `ps1`, `gaiaedr3`, `gaiadr3syn`, `skymapper`, `sdss`, `atlas`, `ls`, `2mass`, `vhs`. |
| `cat_limit` | float | 20.0 | Magnitude limit for reference catalog query. |

### Template Selection

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `template` | str | Auto | Template image source. Auto-suggested based on sky position. Options: `ps1`, `ls`, `skymapper`, `des`, `decaps`, `ztf`, `2mass`, `custom`. |

---

## Photometry

Parameters used during photometric calibration (`photometry_image()`).

### Detection Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sn` | float | 5 | Signal-to-noise ratio threshold for object detection. |
| `initial_aper` | float | 3 | Initial aperture diameter for SExtractor (pixels). |
| `initial_r0` | float | 0 | Gaussian smoothing kernel radius for detection (pixels). 0 = no smoothing. |
| `minarea` | int | 5 | Minimum connected pixel area for detection. |
| `adaptive_detection` | bool | False | Re-run detection with smoothing kernel matched to the measured FWHM and threshold set to `sn` in units of filtered image noise. Improves detection of faint objects with wide PSF. The same detection parameters are used for transient detection in the difference image, as its pre-filtering classifier is trained on the photometry detections. |
| `bg_size` | int | Auto | Background mesh size for SExtractor (pixels). If not set, guessed at inspection as the largest mesh, doubling from 64 pixels up to quarter of the image size, that still follows the large-scale sky structure (vignetting etc), i.e. doubling it changes the background by less than max(1.25 x its noise, 0.03) of the sky rms, with the noise of the mesh measured from the differences of adjacent meshes, so that correlated noise is not mistaken for the structure. If the structure is dominated by extended emission already at 64 pixels, min(256, quarter of the image size) is used. |
| `fwhm_override` | float | None | Override auto-measured FWHM with fixed value (pixels). |
| `prefilter_detections` | bool | True | Apply isolation forest outlier detection to filter spurious detections. If not set, disabled at inspection together with guessing `mean` for `bg_estimator`, as the shapes of fainter stars are then biased by skewed sky noise and they would be rejected as outliers. |

### Object Photometry

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `rel_aper` | float | 1.0 | Photometry aperture radius in FWHM units. |
| `rel_bg1` | float | 5.0 | Inner background annulus radius in FWHM units. |
| `rel_bg2` | float | 7.0 | Outer background annulus radius in FWHM units. |
| `bg_estimator` | str | `mode` | Local background estimator in the annulus: `mode` is robust to contamination by neighbours, but biased low for skewed noise of low sky levels (up to half an electron per pixel, multiplied by the aperture area), making faint objects too bright. `mean` uses 5-sigma clipped mean that is unbiased for such noise, and is better suited for uncrowded low-flux images with large apertures. `median` is in between, with about three times smaller bias than `mode`. If not set, guessed at inspection: `mean` if the sky noise itself is skewed (its skewness decreases as 1/sqrt(n) when n pixels are binned, unlike the one of the sources) enough to bias 100-pixel aperture with `mode` by more than 0.5 sigma, `mode` otherwise. |
| `photometry_method` | str | `aperture` | Photometry method used for all measurements calibrated with the photometric solution - objects and targets in the image, and targets and candidates in the difference image: `aperture` for plain aperture sums, `optimal` for optimal (PSF-weighted) extraction with Gaussian PSF, improving S/N for faint sources, or `psf` for PSF fitting at fixed positions with the empirical PSF model built from the image stars. |
| `psf_degree` | int | None | Polynomial degree of the spatial variations of the PSF model for `psf` photometry method. 0 = constant PSF. None or `auto` = selected automatically, up to 3, by spatial cross-validation. Explicit value is reduced if there are fewer than 5 stars per polynomial coefficient. |
| `psf_fit_radius` | float | None | Radius, in FWHM units, of the region used for PSF fitting. None = same as `rel_aper`. |
| `psf_group_radius` | float | None | Radius, in FWHM units, within which the objects are fitted simultaneously with PSF photometry. None = twice the fit radius, 0 = no grouping. |
| `psf_max_stars` | int | None | Maximal number of stars, spread uniformly over the image, used to build the PSF model. None = up to 25 per cell of 6x6 grid. |
| `psf_fit_neighbors` | bool | False | Fit the detected objects around the targets simultaneously with them in `psf` photometry, so that their flux does not leak into the targets. The objects closer than half FWHM to the targets are considered to be the targets themselves. |
| `psf_size` | int | None | Size of the PSF model stamp in pixels. None = selected automatically from the extent of stellar profile, between max(15, 5*FWHM) and 10*FWHM. |
| `optimal_extraction` | bool | False | Deprecated, equivalent to `photometry_method` = `optimal` when the latter is not set. |

### Photometric Calibration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `spatial_order` | int | 2 | Polynomial order for zero point spatial variations. |
| `use_color` | bool | True | Enable color term in photometric calibration. |
| `force_color_term` | float | None | Force specific color term value instead of fitting. |
| `nonlin` | bool | False | Include detector nonlinearity term in photometric solution. |
| `bg_order` | int | None | Polynomial order for background spatial variations. None = disabled. |
| `filter_blends` | bool | True | Merge unresolved blends of catalog stars, and reject the ones contaminated by their neighbours. |
| `cat_blend_radius` | float | 0.25 | Radius, in FWHM units, within which catalog stars are merged into a single blended entry. Crowded fields may benefit from larger values. |
| `cat_contamination` | float | 0.1 | Maximum flux fraction a catalog star may receive from its neighbours inside the photometric aperture before being rejected. |
| `cat_mag_lower` | float | None | Bright limit: exclude catalog stars with primary magnitude below this value from calibration and WCS refinement. None = no limit. |
| `cat_mag_upper` | float | None | Faint limit: exclude catalog stars with primary magnitude above this value from calibration and WCS refinement. None = no limit. |
| `sr_override` | float | None | Override automatic matching radius (arcsec). |

### WCS Refinement

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `refine_wcs` | bool | True | Refine WCS astrometry using SCAMP with catalog matches. |
| `refine_order` | int | 3 | Polynomial order for WCS distortion correction. |

### Blind WCS Matching

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `blind_match_wcs` | bool | False | Enable blind WCS solving when initial WCS is missing or bad. |
| `blind_match_center` | str | None | Center position to constrain blind matching (RA Dec or object name). |
| `blind_match_sr0` | float | 2.0 | Search radius for blind matching (degrees). |
| `blind_match_ps_lo` | float | 0.2 | Lower limit for pixel scale guess (arcsec/pixel). |
| `blind_match_ps_up` | float | 4.0 | Upper limit for pixel scale guess (arcsec/pixel). |

### Target Handling

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `centroid_targets` | bool | False | Refine target positions via centroiding. |
| `cutout_size` | int | 30 | Size of cutout images around targets and candidates (pixels). |

### Diagnostics

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `diagnose_color` | bool | False | Run photometric diagnostics for all available filter combinations. |
| `inspect_bg` | bool | False | Write background and RMS maps to FITS files. |
| `inspect_profile` | bool | False | Plot mean radial profile of the stars, and unfiltered radial profiles of the targets, with FWHM, aperture and background annulus. Also plots the target in the difference image, and the subtraction residuals at stellar positions. |

---

## Simple Transient Detection

Parameters for catalog-based transient detection (`transients_simple_image()`).

### Search Region

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `simple_center` | str | None | Center position to restrict search region (RA Dec or object name). |
| `simple_sr0` | float | None | Search radius around center (degrees). None = entire field. |

### Candidate Filtering

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `simple_mag_diff` | float | 2.0 | Magnitude difference threshold for rejecting catalog matches. Objects within this many magnitudes of a catalog star are rejected. Set to 0 to reject all matches. |
| `simple_prefilter` | bool | True | Reject detections flagged by isolation forest pre-filter. |
| `simple_saturated` | bool | True | Keep saturated detections as transient candidates. They are real sources with unreliable (lower limit) photometry, and rejecting them loses the brightest transients. |
| `simple_color_term` | bool | True | Apply the photometric color term to catalog magnitudes before comparing them with the candidates, so that both are in the instrumental system. |
| `simple_blends` | bool | True | Reject detections near blended catalog stars. |
| `simple_skybot` | bool | True | Query SkyBoT to reject known solar system objects. |
| `simple_others` | str | '' | Space-separated task IDs to cross-check detections against. Detections present in other tasks are rejected. |

---

## Template Subtraction

Parameters for image subtraction and difference imaging (`subtract_image()`).

### Template Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `template` | str | 'ps1' | Template source: `ps1`, `ls` (Legacy Survey), `skymapper`, `des`, `decaps`, `ztf`, `custom`. |
| `template_combine` | bool | true | Synthesize the template band closer to the image filter by linearly combining two template filters. Applies to `V` (`g`+`r`), `R` (`r`+`i`) and `I` (`i`+`z`) images only, and doubles the template downloads. |
| `template_fwhm_override` | float | None | Override template FWHM measurement (pixels). |
| `custom_template_gain` | float | 10000 | Assumed gain for custom template images (e-/ADU). |
| `custom_template_saturation` | float | None | Saturation level for custom template (ADU). |

### Subtraction Method

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `subtraction_mode` | str | 'detection' | Mode: `detection` for transient search, `target` for forced photometry at known position. |
| `subtraction_method` | str | 'hotpants' | Algorithm: `hotpants` (Alard-Lupton) or `sfft` (Saccadic Fast Fourier Transform). |

### Image Splitting

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sub_size` | int | 1000 | Sub-image size for processing large images (pixels). |
| `sub_overlap` | int | 50 | Overlap between sub-images to avoid edge artifacts (pixels). |
| `sub_verbose` | bool | False | Enable verbose output during subtraction. |

### HOTPANTS Parameters

Used when `subtraction_method` is `hotpants`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hotpants_extra` | dict | `{'ko':0, 'bgo':0}` | Extra options passed straight through to the HOTPANTS command line (see below). |
| `hotpants_check_stamps` | bool | true | After the run, compare the kernel sum with the median image to template flux ratio of isolated stars, and if they disagree, mask the stamp biasing it (typically a star saturated or non-linear in the template, e.g. in Pan-STARRS) in the template and re-run HOTPANTS, up to 3 times. Masked regions are invalid in the difference image. |

`hotpants_extra` is a JSON object whose keys are HOTPANTS option names **without
the leading dash** and whose values are the option arguments; bare flags take the
value `true`. For example `{"ko": 1, "bgo": 1, "nsx": 15, "nsy": 15}` invokes
HOTPANTS with `-ko 1 -bgo 1 -nsx 15 -nsy 15`. These options are applied last, so
they override any default chosen automatically.

STDWeb (via STDPipe) already derives the following from your image, and you
normally should **not** set them yourself:

- Input/output files and masks (`-inim`, `-tmplim`, `-outim`, `-imi`, `-tmi`),
  noise maps (`-ini`, `-tni`), and substamp positions (`-ssf`, `-savexy`)
- Valid data ranges (`-il`/`-iu`, `-tl`/`-tu`/`-tuk`) from image statistics and the
  saturation level
- Gains (`-ig`, `-tg`)
- Convolution kernel half-width (`-r`), substamp half-width (`-rss`) and the
  Gaussian kernel composition (`-ng`), all derived from the image and template FWHM
- Subtraction mode: normalize to image (`-n i`), convolve the template (`-c t`),
  output all planes (`-allm`), kernel info in header (`-hki`)

The options most worth tuning for difficult subtractions:

| Option | Default | Description |
|--------|---------|-------------|
| `ko` | 0 | Spatial order of kernel variation within a region |
| `bgo` | 0 | Spatial order of background variation within a region |
| `nrx`, `nry` | 1 | Number of sub-regions in x / y |
| `nsx`, `nsy` | 10 | Number of stamps per region in x / y |
| `nss` | 3 | Number of substamp centroids per stamp |
| `rss` | from FWHM | Half-width of substamps extracted around each centroid |
| `kcs` | 2·r+1 | Step size for spatial convolution |
| `ft` | 20.0 | RMS threshold for a good centroid in the kernel fit |
| `nft` | 0.1 | Allowed fraction of unfilled stamps |
| `ssig` | 3.0 | Sigma-clipping threshold for statistics |
| `ks` | 2.0 | High-sigma rejection for bad stamps in the kernel fit |

For the complete option list, see the **HOTPANTS Options** reference (the full
`hotpants -h` output) or run `hotpants -h`.

### SFFT Parameters

Used when `subtraction_method` is `sfft`. Each controls the spatial polynomial order (0-4) of one component of the SFFT solution.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sfft_kernel_poly_order` | int | 0 | Spatial polynomial order of the matching kernel. |
| `sfft_bg_poly_order` | int | 0 | Spatial polynomial order of the differential background. |
| `sfft_flux_poly_order` | int | 0 | Spatial polynomial order of the photometric (flux) scaling. |

### Candidate Filtering

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `filter_center` | str | None | Center position to restrict candidate region (RA Dec or name). |
| `filter_sr0` | float | 1.0 | Search radius around center (degrees). |
| `filter_prefilter` | bool | True | Apply shape-based classifier to filter artifacts. |
| `filter_adjust` | bool | True | Apply sub-pixel adjustment to fix dipole artifacts. |
| `filter_vizier` | bool | False | Cross-match candidates against Vizier catalogs. |
| `filter_skybot` | bool | False | Query SkyBoT to reject known solar system objects. |

---

## Image Stacking

Parameters for co-adding multiple images (`stack_images()`).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `stack_method` | str | 'sum' | Combination method: `sum`, `clipped_mean`, or `median`. |
| `stack_subtract_bg` | bool | True | Subtract background from individual images before stacking. |
| `stack_mask_cosmics` | bool | False | Mask cosmic rays in individual images before stacking. |
| `stack_filenames` | list | [] | List of image filenames to include in stacking. |

---

## Computed Output Parameters

These parameters are computed during processing and stored in the config for use by subsequent stages or for reference.

### From Inspection

| Parameter | Type | Description |
|-----------|------|-------------|
| `target_ra` | float | Primary target RA (degrees), resolved from `target` name. |
| `target_dec` | float | Primary target Dec (degrees), resolved from `target` name. |
| `targets` | list | List of all resolved targets, each with `name`, `ra`, `dec` keys. |

### From Photometry

| Parameter | Type | Description |
|-----------|------|-------------|
| `fwhm` | float | Measured PSF FWHM (pixels). |
| `noise_excess` | float | Ratio of the actual noise of the photometry (measured in empty-sky apertures) to the one predicted from the background RMS, e.g. due to correlated noise of resampled images. Background noise of all photometry is scaled by it. Never below 0.9 (slightly below 1 is normal for aperture photometry). |
| `pixscale` | float | Pixel scale (degrees/pixel). |
| `field_ra` | float | Field center RA (degrees). |
| `field_dec` | float | Field center Dec (degrees). |
| `field_sr` | float | Field radius (degrees). |
| `mag_limit` | float | Detection magnitude limit at specified S/N. |
| `zp` | float | Photometric zero point (mag). |
| `zp_err` | float | Zero point uncertainty (mag). |
| `cat_col_mag` | str | Catalog column used for primary magnitude. |
| `cat_col_mag_err` | str | Catalog column for magnitude error. |
| `cat_col_color_mag1` | str | First magnitude column for color term. |
| `cat_col_color_mag2` | str | Second magnitude column for color term. |

---

## Parameter Types Reference

| Type | Examples | Notes |
|------|----------|-------|
| **bool** | `True`, `False` | Enable/disable flags |
| **int** | `5`, `1000` | Pixel counts, polynomial orders |
| **float** | `3.5`, `0.2` | Measurements, thresholds |
| **str** | `'ps1'`, `'R'` | Names, identifiers, coordinates |
| **list** | `['file1.fits']` | Collections |
| **dict** | `{'ko': 0}` | Complex parameter sets |

---

## Supported Values

### Filters (`filter`)

Standard photometric filters:
- Johnson-Cousins: `U`, `B`, `V`, `R`, `I`
- SDSS/Pan-STARRS: `u`, `g`, `r`, `i`, `z`, `y`
- Gaia: `G`, `BP`, `RP`
- 2MASS: `J`, `H`, `Ks`

Non-standard or unfiltered observations are calibrated by selecting the catalog
band that best matches the instrumental passband (smallest color term).

### Catalogs (`cat_name`)

| Catalog | Coverage | Filters | Notes |
|---------|----------|---------|-------|
| `ps1` | Dec > -30° | BVRI, grizy | Pan-STARRS DR1 |
| `gaiaedr3` | All-sky | G, BP, RP | Gaia eDR3 photometry |
| `gaiadr3syn` | All-sky | UBVRI, ugrizy | Gaia DR3 synthetic photometry |
| `skymapper` | Southern sky | BVRI, grizy | SkyMapper DR4 |
| `sdss` | Footprint-limited | ugriz | SDSS DR16 |
| `atlas` | All-sky | BVRI, griz | ATLAS-REFCAT2 |
| `ls` | Footprint-limited | BVRI, griz | Legacy Survey DR11 point sources, converted to Pan-STARRS system. Queried from Astro Data Lab, not Vizier |
| `2mass` | All-sky | J, H, Ks | 2MASS Point Source Catalogue |
| `vhs` | Southern sky | J, H, Ks | VISTA Hemisphere Survey DR5, augmented to 2MASS system |

### Templates (`template`)

| Template | Coverage | Filters | Resolution |
|----------|----------|---------|------------|
| `ps1` | Dec > -30° | grizy | 0.25"/pix |
| `ls` | Dec > -20° | grz | 0.26"/pix |
| `skymapper` | Dec < +5° | uvgriz | 0.5"/pix |
| `des` | Limited | grizY | 0.26"/pix |
| `decaps` | Galactic plane | grizY | 0.26"/pix |
| `ztf` | Dec > -30° | gri | 1.0"/pix |
| `2mass` | All-sky | JHKs | 1.0"/pix |
| `custom` | User-provided | Any | Any |

---

## Example Configurations

### Basic Photometry
```json
{
  "filter": "R",
  "cat_name": "ps1",
  "sn": 5,
  "use_color": true
}
```

### Blind WCS Solving
```json
{
  "blind_match_wcs": true,
  "blind_match_center": "M31",
  "blind_match_sr0": 5.0,
  "blind_match_ps_lo": 0.5,
  "blind_match_ps_up": 2.0
}
```

### Transient Detection
```json
{
  "filter": "r",
  "cat_name": "ps1",
  "simple_skybot": true,
  "simple_blends": true,
  "simple_mag_diff": 2.0
}
```

### Template Subtraction
```json
{
  "template": "ps1",
  "subtraction_method": "hotpants",
  "subtraction_mode": "detection",
  "filter_prefilter": true,
  "filter_skybot": true
}
```

### Forced Photometry at Target
```json
{
  "target": "AT2024abc",
  "subtraction_mode": "target",
  "centroid_targets": true
}
```
