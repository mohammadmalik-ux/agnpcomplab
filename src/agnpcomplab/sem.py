"""Automated FE-SEM morphometry of nanoparticle assemblies.

All processing parameters are given in nanometres and converted with the pixel
size, so the same settings apply to images of any resolution (512, 1024, 2048 px...).

1. Calibration: pixel size from the scale bar (longest bright run in a data-bar
   region) or from the field of view.
2. Assemblies: Gaussian smoothing -> Otsu -> opening/hole filling -> watershed on the
   smoothed distance transform -> equivalent-circle diameters (border objects excluded).
3. Subunits/grains: seeded watershed on the Sobel gradient inside an Otsu foreground.
4. Texture spacing: peak of the k^2-weighted radially averaged power spectrum.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation, measure, feature


def load_gray(path_or_array):
    if isinstance(path_or_array, np.ndarray):
        a = path_or_array
        return (a * 255 if a.max() <= 1.5 else a).astype(float)
    return np.array(Image.open(path_or_array).convert('L')).astype(float)


def calibrate_from_bar(img, bar_nm, region):
    """region = (row0, row1, col0, col1) of the data-bar area containing the ruler."""
    r0, r1, c0, c1 = region
    bar = img[r0:r1, c0:c1] > 200
    best = 0
    for row in bar:
        run = m = 0
        for v in row:
            run = run + 1 if v else 0; m = max(m, run)
        best = max(best, m)
    return bar_nm / best, best


def calibrate_from_fov(width_px, fov_um):
    return fov_um * 1000 / width_px


def _px(nm, nm_px, minimum=1.0):
    return max(nm / nm_px, minimum)


def assemblies(img, nm_px, min_d_nm=150, smooth_nm=17.7, open_nm=26.5, dist_smooth_nm=17.7, crop_rows=None):
    """Segment assemblies; returns dict with diameters (nm), circularity, label image."""
    im = img[:crop_rows].astype(float) if crop_rows else img.astype(float)
    sm = filters.gaussian(im, _px(smooth_nm, nm_px), preserve_range=True)
    mask = sm > filters.threshold_otsu(sm)
    mask = morphology.opening(mask, morphology.disk(int(round(_px(open_nm, nm_px)))))
    mask = ndi.binary_fill_holes(mask)
    dist = ndi.distance_transform_edt(mask)
    dist_s = filters.gaussian(dist, _px(dist_smooth_nm, nm_px))
    min_sep = int(round(_px(0.5 * min_d_nm, nm_px, 5)))
    peaks = feature.peak_local_max(dist_s, min_distance=min_sep, threshold_abs=min_d_nm / 2 / nm_px * 0.8,
                                   labels=measure.label(mask), exclude_border=False)
    markers = np.zeros(mask.shape, int)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    lab = segmentation.clear_border(segmentation.watershed(-dist_s, markers, mask=mask))
    props = [p for p in measure.regionprops(lab) if p.equivalent_diameter_area * nm_px >= min_d_nm]
    keep = np.zeros_like(lab)
    for k, p in enumerate(props, 1):
        keep[lab == p.label] = k
    d = np.array([p.equivalent_diameter_area * nm_px for p in props])
    circ = np.array([4 * np.pi * p.area / p.perimeter ** 2 for p in props if p.perimeter > 0])
    return {'diameters_nm': d, 'circularity': circ, 'area_fraction': float(mask.mean()), 'labels': keep, 'image': im}


def subunits(img, nm_px, min_d_nm=30, fine_nm=5.7, seed_nm=15.3, fg_nm=22.9, min_sep_nm=25, crop_rows=None):
    """Seeded gradient watershed of subunits/grains; returns dict with diameters (nm)."""
    im = img[:crop_rows].astype(float) if crop_rows else img.astype(float)
    sm = filters.gaussian(im, _px(fine_nm, nm_px, 0.5), preserve_range=True)
    fgs = filters.gaussian(im, _px(fg_nm, nm_px), preserve_range=True)
    fg = fgs > filters.threshold_otsu(fgs)
    smooth = filters.gaussian(im, _px(seed_nm, nm_px), preserve_range=True)
    pk = feature.peak_local_max(smooth, min_distance=int(round(_px(min_sep_nm, nm_px))), labels=fg.astype(int),
                                exclude_border=False)
    markers = np.zeros(im.shape, int)
    for i, (r, c) in enumerate(pk, 1):
        markers[r, c] = i
    lab = segmentation.clear_border(segmentation.watershed(filters.sobel(sm), markers, mask=fg))
    props = [p for p in measure.regionprops(lab) if p.equivalent_diameter_area * nm_px >= min_d_nm]
    keep = np.zeros_like(lab)
    for k, p in enumerate(props, 1):
        keep[lab == p.label] = k
    return {'diameters_nm': np.array([p.equivalent_diameter_area * nm_px for p in props]), 'labels': keep, 'image': im}


def texture_spacing(img, nm_px, highpass_nm=38, crop_rows=None):
    """Characteristic spacing (nm) from the k^2-weighted radially averaged power spectrum."""
    im = (img[:crop_rows] if crop_rows else img).astype(float)
    im = im / max(im.max(), 1)
    hp = im - filters.gaussian(im, _px(highpass_nm, nm_px))
    F = np.abs(np.fft.fftshift(np.fft.fft2(hp - hp.mean()))) ** 2
    cy, cx = np.array(F.shape) // 2
    y, x = np.indices(F.shape)
    r = np.hypot((y - cy) / F.shape[0], (x - cx) / F.shape[1])
    bins = np.linspace(0.01, 0.5, 120)
    idx = np.digitize(r.ravel(), bins)
    psd = np.array([F.ravel()[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))])
    fc = 0.5 * (bins[1:] + bins[:-1])
    return float(nm_px / fc[np.nanargmax(psd * fc ** 2)])


def summarize(d):
    d = np.asarray(d)
    if d.size == 0:
        return {'n': 0}
    return {'n': int(d.size), 'mean_nm': float(d.mean()), 'sd_nm': float(d.std(ddof=1)) if d.size > 1 else 0.0,
            'median_nm': float(np.median(d)), 'p10_nm': float(np.percentile(d, 10)), 'p90_nm': float(np.percentile(d, 90)),
            'iqr_nm': [float(np.percentile(d, 25)), float(np.percentile(d, 75))]}
