"""Robustness of size measurement to particle overlap and irregular shape
(reviewer comment 3). Synthetic SEM-like scenes of ellipsoidal particles
(aspect ratio 1-2, random orientation) placed with a controlled overlap
(centre distance >= (1 - ov) x contact distance). Truth = equivalent-circle
diameter sqrt(a*b)*2 of each particle. Compared: AgNP-CompLab (sem.subunits)
and the ImageJ-type Otsu + distance-watershed.
Usage: python scripts/overlap_irregular.py results/"""
import json, os, sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage import transform, filters, feature, measure, segmentation, morphology
from agnpcomplab import sem

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)


def scene(n_px, fov_nm, d_med, rng, ov, ar_max, render_px=2048, packing=0.5, noise=0.08, blur_nm=2.5):
    s = fov_nm / render_px
    canvas = np.zeros((render_px, render_px))
    yy, xx = np.indices((render_px, render_px))
    placed, filled, tries = [], 0.0, 0
    while filled < packing * render_px ** 2 and tries < 30000:
        tries += 1
        deq = d_med * np.exp(0.2 * rng.normal()) / s            # equivalent diameter (px)
        ar = rng.uniform(1, ar_max)
        a, b = deq / 2 * np.sqrt(ar), deq / 2 / np.sqrt(ar)     # semi-axes, a*b = (deq/2)^2
        th = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0, render_px, 2)
        ok = True
        for (px, py, pa, pb, _, _) in placed:                   # overlap control on bounding circles
            dmin = (1 - ov) * (np.sqrt(a * b) + np.sqrt(pa * pb))
            if (cx - px) ** 2 + (cy - py) ** 2 < dmin ** 2:
                ok = False; break
        if not ok:
            continue
        r = a + 2
        x0, x1 = int(max(cx - r, 0)), int(min(cx + r + 1, render_px))
        y0, y1 = int(max(cy - r, 0)), int(min(cy + r + 1, render_px))
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy
        u = (X * np.cos(th) + Y * np.sin(th)) / a; v = (-X * np.sin(th) + Y * np.cos(th)) / b
        rr = u ** 2 + v ** 2
        dz = np.sqrt(np.clip(1 - rr, 0, 1)); inside = rr < 1
        shade = 0.45 + 0.55 * dz + 0.25 * (1 - dz) ** 4
        sub = canvas[y0:y1, x0:x1]
        sub[inside] = np.maximum(sub[inside], shade[inside])     # overlapping region: brighter of the two
        placed.append((cx, cy, a, b, th, deq * s))
        filled += np.pi * a * b
    canvas = ndi.gaussian_filter(canvas, max(0.6, blur_nm / s)) * 200 + 25
    img = transform.resize(canvas, (n_px, n_px), anti_aliasing=True, preserve_range=True)
    img = np.clip(img + rng.normal(0, noise * 255, img.shape), 0, 255)
    true_d = np.array([d for (cx, cy, a, b, th, d) in placed if a < cx < render_px - a and a < cy < render_px - a])
    return img, true_d, fov_nm / n_px


def imagej_like(img, nm_px, min_d_nm):
    sm = filters.gaussian(img, 1, preserve_range=True)
    mask = sm > filters.threshold_otsu(sm)
    dist = ndi.distance_transform_edt(mask)
    peaks = feature.peak_local_max(dist, min_distance=1, threshold_abs=0.5, labels=measure.label(mask), exclude_border=False)
    mk = np.zeros(mask.shape, int)
    for i, (r, c) in enumerate(peaks, 1):
        mk[r, c] = i
    mk = measure.label(morphology.dilation(mk > 0, morphology.disk(1)))
    lab = segmentation.clear_border(segmentation.watershed(-dist, mk, mask=mask))
    d = np.array([p.equivalent_diameter_area * nm_px for p in measure.regionprops(lab)])
    return d[d >= min_d_nm]


rows = []
d_med, n_px, fov = 30.0, 1024, 1980.0          # ~15 px per particle: the well-resolved regime
for ar_max in (1.0, 2.0):
    for ov in (0.0, 0.1, 0.2, 0.3):
        errs = {'ours': [], 'imagej': []}; rec = {'ours': [], 'imagej': []}
        for seed in range(3):
            rng = np.random.default_rng(100 + seed)
            img, td, nm = scene(n_px, fov, d_med, rng, ov, ar_max)
            o = sem.subunits(img, nm, min_d_nm=0.35 * d_med, fine_nm=0.08 * d_med, seed_nm=0.2 * d_med,
                             fg_nm=0.15 * d_med, min_sep_nm=0.5 * d_med)['diameters_nm']
            j = imagej_like(img, nm, 0.35 * d_med)
            for k, dd in (('ours', o), ('imagej', j)):
                errs[k].append(100 * (np.median(dd) / np.median(td) - 1)); rec[k].append(100 * len(dd) / len(td))
        rows.append({'aspect_max': ar_max, 'overlap': ov,
                     **{f'{k}_err_pct': float(np.mean(errs[k])) for k in errs},
                     **{f'{k}_err_sd': float(np.std(errs[k], ddof=1)) for k in errs},
                     **{f'{k}_recovery_pct': float(np.mean(rec[k])) for k in rec}})
        print(rows[-1])
json.dump(rows, open(f'{OUT}/overlap_irregular.json', 'w'), indent=1)
