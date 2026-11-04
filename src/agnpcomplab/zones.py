"""Automated measurement of inhibition zones from agar-plate photographs.

Pipeline
1. Plate detection: Canny edges + circular Hough transform on a down-scaled image.
2. Perspective correction (optional, default on): the dish rim is refined as an
   ellipse (RANSAC fit to rim edge points); an affine map that turns the ellipse
   into a circle is applied, which removes the first-order (weak-perspective)
   distortion of a tilted camera. The rectified dish (90 mm) gives the mm/px scale.
3. Well detection: compact dark disks of the expected 6 mm size; ink strokes and
   labels are rejected by size, solidity, circularity and eccentricity.
4. Zone boundary: 360 radial intensity profiles per well; the edge on each ray is the
   steepest outward intensity rise. Robust median radius (MAD outlier rejection),
   IQR as uncertainty, and a lawn/zone contrast test that classifies each well as
   'zone', 'zone, low confidence' or 'no zone'.
"""
from dataclasses import dataclass, field, asdict
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import feature, transform, filters, color, measure

PLATE_MM, WELL_MM = 90.0, 6.0
CONTRAST_MIN = 0.03


@dataclass
class WellResult:
    status: str
    zone_d_mm: float
    zone_d_iqr_mm: tuple
    contrast: float
    well_xy: tuple
    well_d_mm: float
    rays_kept_frac: float
    r_px: float = field(repr=False, default=0.0)


@dataclass
class PlateResult:
    plate_px: tuple
    px_per_mm: float
    ellipse_axis_ratio: float
    rectified: bool
    wells: list

    def to_dict(self):
        d = asdict(self)
        for w in d['wells']:
            w.pop('r_px', None)
        return d


def load_image(path_or_array):
    if isinstance(path_or_array, np.ndarray):
        rgb = path_or_array.astype(float)
        rgb = rgb / 255 if rgb.max() > 1.5 else rgb
    else:
        rgb = np.array(Image.open(path_or_array).convert('RGB')).astype(float) / 255
    if rgb.ndim == 2:
        rgb = np.dstack([rgb] * 3)
    return rgb, color.rgb2gray(rgb)


def find_plate(gray, scale=None):
    scale = scale or min(1.0, 300 / max(gray.shape))
    sm = transform.rescale(gray, scale, anti_aliasing=True)
    edges = feature.canny(sm, sigma=2.5)
    rmin, rmax = int(min(sm.shape) * 0.30), int(min(sm.shape) * 0.52)
    radii = np.arange(rmin, rmax, 2)
    h = transform.hough_circle(edges, radii)
    _, cx, cy, r = transform.hough_circle_peaks(h, radii, total_num_peaks=1)
    return cx[0] / scale, cy[0] / scale, r[0] / scale


def fit_rim_ellipse(gray, plate, band=(0.85, 1.12), n_iter=4):
    """Robust ellipse fit to rim edge points near the Hough circle (direct
    least-squares fit, cv2.fitEllipse, with iterative outlier rejection).
    Returns (xc, yc, a, b, theta) with a, b semi-axes (px) and theta in rad, or None."""
    import cv2
    cx, cy, R = plate
    edges = feature.canny(filters.gaussian(gray, 1.5), sigma=2)
    yy, xx = np.nonzero(edges)
    rho = np.hypot(xx - cx, yy - cy)
    sel = (rho > band[0] * R) & (rho < band[1] * R)
    pts = np.c_[xx[sel], yy[sel]].astype(np.float32)
    if len(pts) < 50:
        return None
    for _ in range(n_iter):
        (ex, ey), (w, h), ang = cv2.fitEllipse(pts)
        a, b, th = w / 2, h / 2, np.deg2rad(ang)
        c, s_ = np.cos(th), np.sin(th)
        dx, dy = pts[:, 0] - ex, pts[:, 1] - ey
        xr, yr = c * dx + s_ * dy, -s_ * dx + c * dy
        dist = (np.sqrt((xr / a) ** 2 + (yr / b) ** 2) - 1) * (a + b) / 2
        keep = np.abs(dist) < max(2.0, 0.01 * R)
        if keep.sum() < 50 or keep.all():
            break
        pts = pts[keep]
    return float(ex), float(ey), float(a), float(b), float(th)


def rectify(rgb, ellipse):
    """Affine map ellipse -> circle of radius max(a, b); returns warped image and the
    3x3 forward transform (input -> output pixel coordinates)."""
    xc, yc, a, b, th = ellipse
    R = max(a, b)
    c, s = np.cos(th), np.sin(th)
    Rm = np.array([[c, s], [-s, c]])                       # rotate ellipse axes onto x, y
    S = np.diag([R / a, R / b])
    A = Rm.T @ S @ Rm
    H, W = rgb.shape[:2]
    out_c = np.array([W / 2, H / 2])
    t = out_c - A @ np.array([xc, yc])
    M = np.eye(3); M[:2, :2] = A; M[:2, 2] = t
    tf = transform.AffineTransform(matrix=M)
    warped = transform.warp(rgb, tf.inverse, output_shape=(H, W), order=1, mode='edge')
    return warped, M


def find_wells(gray, plate, n=2):
    cx, cy, R = plate
    px_mm = 2 * R / PLATE_MM
    rw = WELL_MM / 2 * px_mm
    sm = filters.gaussian(gray, 1.0)
    yy, xx = np.indices(gray.shape)
    inside = np.hypot(xx - cx, yy - cy) < 0.85 * R
    cands = []
    # two background scales: a broad one (wells on an open lawn) and a narrow one
    # (wells sitting inside a dark inhibition zone, which would otherwise merge with it)
    regions = []
    for k in (3.0, 1.5):
        local = filters.gaussian(gray, rw * k)
        dark = (sm < local - 0.08) & inside
        dark = ndi.binary_fill_holes(ndi.binary_closing(dark, iterations=2))
        regions += measure.regionprops(measure.label(dark))
    for p in regions:
        a0 = np.pi * rw ** 2
        if not (0.25 * a0 < p.area < 2.5 * a0):
            continue
        circ = 4 * np.pi * p.area / max(p.perimeter, 1) ** 2
        if p.solidity < 0.85 or circ < 0.6 or p.eccentricity > 0.8:
            continue
        cands.append((circ * p.solidity, p.centroid[1], p.centroid[0], np.sqrt(p.area / np.pi)))
    cands.sort(reverse=True)
    picked = []
    for c in cands:                      # merge duplicates found at both scales
        if all(np.hypot(c[1] - q[1], c[2] - q[2]) > 2 * rw for q in picked):
            picked.append(c)
    return [(c[1], c[2], max(c[3], rw * 0.8)) for c in picked[:n]], px_mm


def zone_radius(gray, well, plate, px_mm, n_rays=360, r_start_mm=None):
    wx, wy, wr = well
    cx, cy, R = plate
    sm = filters.gaussian(gray, 2)
    r0 = r_start_mm * px_mm if r_start_mm else wr * 1.3
    rs = np.arange(r0, 0.9 * R, 1.0)
    edges = []
    for th in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        x = wx + rs * np.cos(th); y = wy + rs * np.sin(th)
        ok = np.hypot(x - cx, y - cy) < 0.93 * R
        if ok.sum() < 20:
            edges.append(np.nan); continue
        prof = ndi.map_coordinates(sm, [y[ok], x[ok]], order=1)
        g = np.gradient(ndi.gaussian_filter1d(prof, 3))
        j = np.argmax(g)
        edges.append(rs[ok][j] if g[j] > 0.003 else np.nan)
    e = np.array(edges); v = e[~np.isnan(e)]
    if v.size < 10:
        return np.nan, (np.nan, np.nan), 0.0, False, 0.0
    med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826
    keep = np.abs(v - med) <= 2.5 * max(mad, 1)
    r_px = np.median(v[keep]); q1, q3 = np.percentile(v[keep], [25, 75])
    consistent = (q3 - q1) / r_px < 0.20 and keep.mean() > 0.6 and len(v) > 0.5 * n_rays
    yy, xx = np.indices(sm.shape)
    rho = np.hypot(xx - wx, yy - wy)
    inplate = np.hypot(xx - cx, yy - cy) < 0.93 * R
    inner = inplate & (rho > max(r0, wr * 1.3)) & (rho < 0.85 * r_px)
    outer = inplate & (rho > 1.15 * r_px) & (rho < 1.4 * r_px)
    contrast = float(np.median(sm[outer]) - np.median(sm[inner])) if inner.any() and outer.any() else 0.0
    return r_px, (q1, q3), float(keep.mean()), consistent, contrast


def analyse_plate(image, n_wells=2, seeds=None, r_start_mm=None, correct_perspective=True):
    """Measure all wells on one plate photograph.

    image : path or RGB array. seeds : optional list of (x, y) well centres in the
    ORIGINAL image (semi-automatic mode). Returns (PlateResult, rgb_used, plate_used).
    """
    rgb, g = load_image(image)
    plate = find_plate(g)
    ratio, rectified, M = 1.0, False, np.eye(3)
    if correct_perspective:
        ell = fit_rim_ellipse(g, plate)
        if ell is not None:
            ratio = min(ell[2], ell[3]) / max(ell[2], ell[3])
            if ratio < 0.995:                       # skip negligible corrections
                rgb, M = rectify(rgb, ell)
                g = color.rgb2gray(rgb)
                plate = (rgb.shape[1] / 2, rgb.shape[0] / 2, max(ell[2], ell[3]))
                rectified = True
            else:
                plate = (ell[0], ell[1], (ell[2] + ell[3]) / 2)
    if seeds:
        px_mm = 2 * plate[2] / PLATE_MM
        pts = [(M @ np.array([x, y, 1.0]))[:2] for x, y in seeds]
        wells = [(p[0], p[1], WELL_MM / 2 * px_mm) for p in pts]
    else:
        wells, px_mm = find_wells(g, plate, n_wells)
    out = []
    for w in wells:
        r, (q1, q3), frac, ok, con = zone_radius(g, w, plate, px_mm, r_start_mm=r_start_mm)
        status = 'no zone' if (con < CONTRAST_MIN or np.isnan(r)) else ('zone' if ok else 'zone, low confidence')
        out.append(WellResult(status, float(2 * r / px_mm), (float(2 * q1 / px_mm), float(2 * q3 / px_mm)), con,
                              (float(w[0]), float(w[1])), float(2 * w[2] / px_mm), frac, float(r)))
    return PlateResult(tuple(float(p) for p in plate), float(px_mm), float(ratio), rectified, out), rgb, plate


def draw(ax, rgb, plate, res, title=''):
    import matplotlib.pyplot as plt
    ax.imshow(rgb)
    ax.add_patch(plt.Circle(plate[:2], plate[2], fill=False, ec='lime', lw=0.8))
    for w in res.wells:
        ax.add_patch(plt.Circle(w.well_xy, w.well_d_mm / 2 * res.px_per_mm, fill=False, ec='yellow', lw=0.6))
        if w.status == 'no zone':
            ax.text(w.well_xy[0], w.well_xy[1] - 12, 'no zone', color='yellow', fontsize=6, ha='center')
        else:
            col = 'red' if w.status == 'zone' else 'orange'
            ax.add_patch(plt.Circle(w.well_xy, w.r_px, fill=False, ec=col, lw=0.8, ls='--'))
            tag = '' if w.status == 'zone' else ' (low conf.)'
            ax.text(w.well_xy[0], w.well_xy[1] - w.r_px - 10, f'{w.zone_d_mm:.1f} mm{tag}', color=col, fontsize=6, ha='center')
    ax.set_title(title, fontsize=8); ax.set_axis_off()
