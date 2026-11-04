"""Comparison with widely used image-analysis approaches on synthetic ground truth,
plus precision statistics for the real SEM images.

Zones (same 60 plates as run_benchmark.py, same random seed):
  B1  threshold-area : Otsu threshold inside the dish; zone = dark connected region
                       containing the well; diameter = equivalent-circle diameter
                       (the usual ImageJ 'threshold + Analyze Particles' workflow).
  B2  Hough circle   : circular Hough transform on Canny edges around the well
                       (the approach used by many plate-reading apps).
  AgNP-CompLab radial profiles, with and without perspective correction.
  All methods receive the same detected well, so only the zone-measurement step differs.
SEM (synthetic particle scenes):
  S1  ImageJ-type    : Otsu + Euclidean-distance watershed (seeds = regional maxima of the
                       distance map, as in ImageJ 'Binary > Watershed') + equivalent diameters.
  S2  OpenCV Hough   : cv2.HoughCircles on the blurred image.
  AgNP-CompLab seeded gradient watershed (sem.subunits).
Usage: python scripts/benchmark_baselines.py results/"""
import json, os, sys, time
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import filters, feature, measure, segmentation, transform, morphology
from agnpcomplab import synth, zones, sem

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- zone baselines
def zone_threshold_area(gray, plate, well, px_mm):
    cx, cy, R = plate; wx, wy, wr = well
    yy, xx = np.indices(gray.shape)
    inside = np.hypot(xx - cx, yy - cy) < 0.95 * R
    sm = filters.gaussian(gray, 2)
    th = filters.threshold_otsu(sm[inside])
    dark = (sm < th) & inside
    dark |= np.hypot(xx - wx, yy - wy) < 1.3 * wr                    # include the well itself
    lab = measure.label(dark)
    l = lab[int(round(wy)), int(round(wx))]
    if l == 0:
        return np.nan
    area = (lab == l).sum()
    return 2 * np.sqrt(area / np.pi) / px_mm


def zone_hough(gray, plate, well, px_mm):
    """Circular Hough transform on zone-edge candidates. Radii are limited to the
    physically possible range (well radius .. half the dish radius), the accumulator is
    normalised by circumference (so large circles are not favoured), and only circles
    centred within 3 mm of the well are considered."""
    cx, cy, R = plate; wx, wy, wr = well
    sm = filters.gaussian(gray, 2)
    edges = feature.canny(sm, sigma=2.5, low_threshold=0.02, high_threshold=0.06)
    yy, xx = np.indices(gray.shape)
    rho = np.hypot(xx - wx, yy - wy)
    edges &= (rho > 1.4 * wr) & (rho < 0.5 * R) & (np.hypot(xx - cx, yy - cy) < 0.93 * R)
    radii = np.arange(int(1.5 * wr), int(0.5 * R), 1)
    h = transform.hough_circle(edges, radii, normalize=True)
    r0 = max(2, int(3 * px_mm))
    sub = h[:, max(0, int(wy) - r0):int(wy) + r0, max(0, int(wx) - r0):int(wx) + r0]
    k = np.unravel_index(np.argmax(sub), sub.shape)[0]
    return 2 * radii[k] / px_mm


rng = np.random.default_rng(2026)          # identical sequence to run_benchmark.py
rows = []
for i in range(60):
    d = rng.uniform(12, 40); tilt = rng.uniform(0, 25); az = rng.uniform(0, 180)
    edge = rng.uniform(0.3, 1.2); irr = rng.uniform(0, 0.04)
    img, gt = synth.synth_plate(d, rng, edge_mm=edge, irregularity=irr, tilt_deg=tilt, azimuth_deg=az)
    rgb, g = zones.load_image(img)
    plate = zones.find_plate(g)
    wells, px_mm = zones.find_wells(g, plate)
    tw = np.array(gt['test_well_xy'])
    if not wells:
        rows.append({'true': gt['zone_d_mm_effective'], 'tilt': tilt, 'B1': np.nan, 'B2': np.nan, 'ours_raw': np.nan, 'ours_corr': np.nan}); continue
    well = min(wells, key=lambda w: np.hypot(w[0] - tw[0], w[1] - tw[1]))
    rec = {'true': gt['zone_d_mm_effective'], 'tilt': tilt, 'well_found': bool(np.hypot(well[0] - tw[0], well[1] - tw[1]) < 3 * px_mm)}
    t = time.perf_counter(); rec['B1'] = float(zone_threshold_area(g, plate, well, px_mm)); rec['t_B1'] = time.perf_counter() - t
    t = time.perf_counter(); rec['B2'] = float(zone_hough(g, plate, well, px_mm)); rec['t_B2'] = time.perf_counter() - t
    t = time.perf_counter(); r, _, _, _, _ = zones.zone_radius(g, well, plate, px_mm); rec['ours_raw'] = float(2 * r / px_mm); rec['t_ours_raw'] = time.perf_counter() - t
    t = time.perf_counter(); pr, _, _ = zones.analyse_plate(img, seeds=[(well[0], well[1])], correct_perspective=True)
    rec['t_ours_corr'] = time.perf_counter() - t
    rec['ours_corr'] = float(pr.wells[0].zone_d_mm)
    # fully automatic run (own well detection) -> detection rate and control false positives
    t = time.perf_counter(); fa, _, _ = zones.analyse_plate(img, correct_perspective=True); rec['t_full_auto'] = time.perf_counter() - t
    zz = [w for w in fa.wells if w.status != 'no zone']
    rec['auto_detected'] = bool(zz); rec['auto_false_control'] = int(max(len(zz) - 1, 0))
    rows.append(rec)


def zstats(key):
    t = np.array([r['true'] for r in rows]); m = np.array([r.get(key, np.nan) for r in rows], float)
    ok = ~np.isnan(m); e = m[ok] - t[ok]
    return {'n': int(ok.sum()), 'MAE_mm': float(np.abs(e).mean()), 'bias_mm': float(e.mean()), 'RMSE_mm': float(np.sqrt((e ** 2).mean())),
            'within_2mm_pct': float(100 * (np.abs(e) <= 2).mean()), 'gross_errors_gt5mm': int((np.abs(e) > 5).sum())}


def zstats_sel(key, sel):
    t = np.array([r['true'] for r in rows])[sel]; m = np.array([r.get(key, np.nan) for r in rows], float)[sel]
    e = m - t
    return {'n': int(sel.sum()), 'MAE_mm': float(np.abs(e).mean()), 'bias_mm': float(e.mean()), 'within_2mm_pct': float(100 * (np.abs(e) <= 2).mean())}


zone_res = {k: zstats(k) for k in ('B1', 'B2', 'ours_raw', 'ours_corr')}
for k, tk in (('B1', 't_B1'), ('B2', 't_B2'), ('ours_raw', 't_ours_raw'), ('ours_corr', 't_ours_corr')):
    zone_res[k]['time_s'] = float(np.nanmean([r.get(tk, np.nan) for r in rows]))
tilts = np.array([r['tilt'] for r in rows])
zone_res['by_tilt'] = {k: {'le10': zstats_sel(k, tilts <= 10), 'gt10': zstats_sel(k, tilts > 10)} for k in ('B1', 'B2', 'ours_raw', 'ours_corr')}
zone_res['full_auto'] = {'detected': int(sum(r['auto_detected'] for r in rows)), 'of': len(rows),
                         'false_zone_controls': int(sum(r['auto_false_control'] for r in rows)),
                         'time_s': float(np.mean([r['t_full_auto'] for r in rows]))}

# ----------------------------------------------------------------- SEM baselines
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


def hough_cv(img, nm_px, d_nominal):
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (5, 5), 1.2)
    rp = d_nominal / 2 / nm_px
    c = cv2.HoughCircles(u8, cv2.HOUGH_GRADIENT, dp=1, minDist=max(2, 0.8 * 2 * rp), param1=60, param2=max(6, 0.6 * rp),
                         minRadius=max(1, int(0.5 * rp)), maxRadius=int(2.0 * rp) + 1)
    return np.array([]) if c is None else 2 * c[0, :, 2] * nm_px


sem_rows = []
for dmed in (15, 24, 40):
    for n in (512, 1024):
        r_ = np.random.default_rng(11)
        img, td, nmpx = synth.synth_sem(n, 1980, dmed, 0.2, r_, render_px=4096, noise=0.08, blur_nm=2.5)
        out = {'d_true': float(np.median(td)), 'n_px': n, 'n_true': int(len(td))}
        for name, fn in (('S1_imagej', lambda: imagej_like(img, nmpx, 0.35 * dmed)),
                         ('S2_hough', lambda: hough_cv(img, nmpx, dmed)),
                         ('ours', lambda: sem.subunits(img, nmpx, min_d_nm=0.35 * dmed, fine_nm=0.08 * dmed, seed_nm=0.2 * dmed,
                                                      fg_nm=0.15 * dmed, min_sep_nm=0.5 * dmed)['diameters_nm'])):
            t = time.perf_counter(); dd = fn(); dt = time.perf_counter() - t
            med = float(np.median(dd)) if len(dd) else np.nan
            out[name] = {'median_nm': med, 'error_pct': float(100 * (med / out['d_true'] - 1)), 'n_found': int(len(dd)),
                         'recovery_pct': float(100 * len(dd) / len(td)), 'time_s': dt}
        sem_rows.append(out)

# ----------------------------------------------------------------- SEM precision on the real images
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'data', 'sample_lemon')
prec = {}
brng = np.random.default_rng(1)
for f, bar, kind in (('sem_30kx.png', 1000, 'assemblies'), ('sem_70kx.png', 500, 'subunits')):
    g = sem.load_gray(os.path.join(D, f)); nm, _ = sem.calibrate_from_bar(g, bar, (512, 532, 240, 400))
    r = (sem.assemblies if kind == 'assemblies' else sem.subunits)(g, nm, crop_rows=512)
    d = r['diameters_nm']
    boots = [np.median(brng.choice(d, d.size)) for _ in range(5000)]
    props = measure.regionprops(r['labels'])
    q = {}
    for p, di in zip(props, d):
        y, x = p.centroid; key = ('top' if y < 256 else 'bottom') + '-' + ('left' if x < 256 else 'right')
        q.setdefault(key, []).append(di)
    qmed = {k: float(np.median(v)) for k, v in q.items()}
    qn = {k: len(v) for k, v in q.items()}
    prec[kind] = {'n': int(d.size), 'median_nm': float(np.median(d)), 'ci95_median_nm': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  'quadrant_median_nm': qmed, 'quadrant_n': qn,
                  'quadrant_cv_pct': float(100 * np.std(list(qmed.values()), ddof=1) / np.mean(list(qmed.values())))}
    # ImageJ-type result on the same real image for comparison
    if kind == 'assemblies':
        dj = imagej_like(r['image'], nm, 150)
        prec[kind]['imagej_like_median_nm'] = float(np.median(dj)) if len(dj) else None
        prec[kind]['imagej_like_n'] = int(len(dj))

res = {'zones': zone_res, 'zone_rows': rows, 'sem': sem_rows, 'sem_precision_real': prec}
json.dump(res, open(f'{OUT}/benchmark_baselines.json', 'w'), indent=1, default=float)
print(json.dumps(zone_res, indent=1))
for r in sem_rows:
    print(r['d_true'], r['n_px'], {k: (round(r[k]['error_pct'], 1), round(r[k]['recovery_pct']), round(r[k]['time_s'], 2)) for k in ('S1_imagej', 'S2_hough', 'ours')})
print(json.dumps(prec, indent=1))
