"""Synthetic images with known ground truth, for validation and benchmarking.

synth_plate : agar-well plate photograph with zones of known diameter, soft and
              irregular edges, lawn texture, uneven lighting, ink labels, JPEG
              compression and an optional camera tilt (true perspective homography).
synth_sem   : SEM-like image of packed, shaded spherical particles of known size,
              rendered at high internal resolution and down-sampled to the requested
              pixel count (so the same scene can be "acquired" at 512, 1024, 2048 px).
"""
import io
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import transform

PLATE_MM, WELL_MM = 90.0, 6.0


def _jpeg(rgb, q=85):
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(buf, 'JPEG', quality=q)
    return np.array(Image.open(io.BytesIO(buf.getvalue()))).astype(float) / 255


def tilt_homography(size, tilt_deg, azimuth_deg, f_rel=1.6):
    """Perspective homography H = K R K^-1 of a camera rotated by tilt_deg about an
    in-plane axis (direction azimuth_deg), re-centred so the image centre stays fixed."""
    f = f_rel * size
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])
    t, a = np.deg2rad(tilt_deg), np.deg2rad(azimuth_deg)
    u = np.array([np.cos(a), np.sin(a), 0.0])
    Ux = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.cos(t) * np.eye(3) + np.sin(t) * Ux + (1 - np.cos(t)) * np.outer(u, u)
    H = K @ R @ np.linalg.inv(K)
    c = H @ np.array([size / 2, size / 2, 1.0]); c = c[:2] / c[2]
    T = np.array([[1, 0, size / 2 - c[0]], [0, 1, size / 2 - c[1]], [0, 0, 1.0]])
    H = T @ H
    return H / H[2, 2]


def synth_plate(zone_d_mm, rng, size=900, edge_mm=0.6, irregularity=0.02, tilt_deg=0.0, azimuth_deg=0.0,
                n_labels=3, control=True, jpeg_q=85):
    """Return (rgb image, ground_truth dict). zone_d_mm: true mean zone diameter (mm)."""
    R = 0.40 * size
    px_mm = 2 * R / PLATE_MM
    c = np.array([size / 2, size / 2])
    yy, xx = np.indices((size, size)).astype(float)
    rho = np.hypot(xx - c[0], yy - c[1])
    img = np.ones((size, size, 3)) * np.array([0.13, 0.13, 0.14])
    dish = rho < R
    lawn_col = np.array([0.86, 0.80, 0.52]) * rng.uniform(0.9, 1.05)
    tex = ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 1.2)
    tex = 0.035 * tex / tex.std()
    light = 1 + 0.12 * ((xx - c[0]) * np.cos(rng.uniform(0, 6.28)) + (yy - c[1]) * np.sin(rng.uniform(0, 6.28))) / R
    base = lawn_col[None, None, :] * (light * (1 + tex))[..., None]
    img[dish] = base[dish]
    rim = (rho > R - 3) & (rho < R + 2)
    img[rim] = 0.92
    # wells: test well at (-0.3R, 0), control at (+0.4R, 0) rotated randomly
    ang = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    w_test = c + rot @ np.array([-0.30 * R, 0.0])
    w_ctrl = c + rot @ np.array([0.45 * R, 0.0])
    # zone with irregular, soft edge
    th = np.arctan2(yy - w_test[1], xx - w_test[0])
    r_t = np.hypot(xx - w_test[0], yy - w_test[1])
    harm = sum(rng.normal(0, irregularity / k) * np.cos(k * th + rng.uniform(0, 6.28)) for k in range(2, 7))
    rz = zone_d_mm / 2 * px_mm * (1 + harm)
    w_edge = max(edge_mm * px_mm, 0.5)
    zone = 1 / (1 + np.exp((r_t - rz) / w_edge))
    zone_col = np.array([0.55, 0.58, 0.50])
    img = np.where(dish[..., None], img * (1 - zone[..., None] * 0.38) + zone[..., None] * zone_col * 0.38 * 0.6, img)
    for wc, show in ((w_test, True), (w_ctrl, control)):
        if not show:
            continue
        rw = np.hypot(xx - wc[0], yy - wc[1])
        img[rw < WELL_MM / 2 * px_mm] = np.array([0.22, 0.20, 0.17])
        ring = (rw > WELL_MM / 2 * px_mm - 1.5) & (rw < WELL_MM / 2 * px_mm + 1)
        img[ring] = 0.45
    # ink labels: smooth random strokes, kept away from the wells
    for _ in range(n_labels):
        p = c + rng.uniform(-0.7, 0.7, 2) * R
        if min(np.linalg.norm(p - w_test), np.linalg.norm(p - w_ctrl)) < WELL_MM * px_mm:
            continue
        v = rng.normal(0, 1, 2); v /= np.linalg.norm(v)
        for t in np.linspace(0, 1, 60):
            q = p + v * t * 0.18 * R + np.array([np.sin(9 * t), np.cos(7 * t)]) * 0.02 * R
            m = np.hypot(xx - q[0], yy - q[1]) < 2.2
            img[m & dish] = 0.08
    img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1)
    if tilt_deg > 0:
        H = tilt_homography(size, tilt_deg, azimuth_deg)
        img = transform.warp(img, transform.ProjectiveTransform(matrix=H).inverse, order=1, mode='constant', cval=0.13)
        wt = H @ np.r_[w_test, 1]; wt = wt[:2] / wt[2]
        wc_ = H @ np.r_[w_ctrl, 1]; wc_ = wc_[:2] / wc_[2]
    else:
        wt, wc_ = w_test, w_ctrl
    img = _jpeg(img, jpeg_q)
    true_mean_d = float(2 * np.mean(zone_d_mm / 2 * (1 + harm[np.abs(r_t - rz) < 1.0])) ) if np.any(np.abs(r_t - rz) < 1.0) else zone_d_mm
    return img, {'zone_d_mm': float(zone_d_mm), 'zone_d_mm_effective': true_mean_d, 'test_well_xy': wt.tolist(),
                 'control_well_xy': wc_.tolist(), 'tilt_deg': tilt_deg, 'px_per_mm_untilted': px_mm}


def synth_sem(n_px, fov_nm, d_median_nm, sigma_ln, rng, packing=0.55, render_px=None, noise=0.04, blur_nm=0.0):
    """Packed shaded spheres with log-normal diameters; returns (img uint8-like float 0-255,
    true diameters of particles fully inside the field, nm_per_px)."""
    render_px = render_px or max(2048, n_px)
    s = fov_nm / render_px
    canvas = np.zeros((render_px, render_px)); occ = np.zeros((render_px, render_px), bool)
    yy, xx = np.indices((render_px, render_px))
    area_target = packing * render_px ** 2
    placed, filled, tries = [], 0.0, 0
    while filled < area_target and tries < 20000:
        tries += 1
        d = d_median_nm * np.exp(sigma_ln * rng.normal()) / s
        r = d / 2
        cx, cy = rng.uniform(0, render_px, 2)
        x0, x1 = int(max(cx - r, 0)), int(min(cx + r + 1, render_px))
        y0, y1 = int(max(cy - r, 0)), int(min(cy + r + 1, render_px))
        if x1 <= x0 or y1 <= y0:
            continue
        sub = (xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2 < (r * 1.08) ** 2
        if np.any(occ[y0:y1, x0:x1] & sub):
            continue
        dz = np.sqrt(np.clip(1 - ((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / r ** 2, 0, 1))
        inside = dz > 0
        shade = 0.45 + 0.55 * dz + 0.25 * (1 - dz) ** 4      # SE edge brightening
        canvas[y0:y1, x0:x1][inside] = shade[inside]
        occ[y0:y1, x0:x1] |= sub
        placed.append((cx, cy, d * s))
        filled += np.pi * r ** 2
    canvas = ndi.gaussian_filter(canvas, max(0.6, blur_nm / s)) * 200 + 25   # probe blur
    img = transform.resize(canvas, (n_px, n_px), anti_aliasing=True, preserve_range=True)
    img = np.clip(img + rng.normal(0, noise * 255, img.shape), 0, 255)
    nm_px = fov_nm / n_px
    true_d = np.array([d for (cx, cy, d) in placed
                       if d / 2 / s < cx < render_px - d / 2 / s and d / 2 / s < cy < render_px - d / 2 / s])
    return img, true_d, nm_px
