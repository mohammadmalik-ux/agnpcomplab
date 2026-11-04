"""Run the full AgNP-CompLab analysis for one sample described by a JSON config.

Config keys (paths relative to the config file):
{
  "name": "lemon_AgNP",
  "uv_vis_csv": "uv_vis_measured.csv",                     # optional; columns wavelength_nm, absorbance
  "crystallite_nm": 24,                                    # optional; primary size for optical models
  "sem": [ {"file": "sem_30kx.png", "kind": "assemblies",
            "scale_bar_nm": 1000, "bar_region": [512, 532, 240, 400],   # or "fov_um": 4.61
            "crop_rows": 512, "params": {}} ],
  "plates": [ {"file": "plate_Ecoli.jpeg", "organism": "E. coli", "manual_mm": 30,
               "seeds": null, "r_start_mm": null, "correct_perspective": true} ]
}
"""
import json, os, time
import numpy as np
from . import optics, sem, zones


def spr_visibility(wl, a, peak_window=(380, 480), ref_nm=800, at_nm=None):
    """V = max extinction in peak_window / extinction at ref_nm. If at_nm is given, the
    extinction at that single wavelength is used instead of the window maximum (useful
    when a strong non-plasmonic band, e.g. from plant extract, rises into the window)."""
    wl, a = np.asarray(wl, float), np.asarray(a, float)
    if at_nm is not None:
        return float(np.interp(at_nm, wl, a) / np.interp(ref_nm, wl, a))
    m = (wl >= peak_window[0]) & (wl <= peak_window[1])
    return float(a[m].max() / np.interp(ref_nm, wl, a))


def optical_assessment(V_measured, crystallite_nm=24.0, f=0.5, n_med=1.33, eps_host=1.45 ** 2, model='jc'):
    """Compare a measured visibility with Maxwell-Garnett/Bruggeman assemblies (log-normal
    sigma 0.25) and return the smallest assembly diameter reproducing V within +-30 %."""
    z, w = np.polynomial.hermite_e.hermegauss(9); w = w / w.sum()
    lam = np.arange(350, 851, 5.0)
    out = {}
    for name, fn in (('maxwell_garnett', optics.maxwell_garnett), ('bruggeman', optics.bruggeman)):
        rows = []
        for D in (crystallite_nm, 50, 100, 150, 200, 300, 400, 600, 800, 1000):
            epsf = lambda L, fn=fn: fn(optics.eps_ag(L, crystallite_nm / 2, model=model), eps_host, f)
            q = sum(wi * optics.mie_sphere(lam, D * np.exp(0.25 * zi), epsf, n_med)[0] for zi, wi in zip(z, w))
            rows.append((float(D), spr_visibility(lam, q)))
        # an assembly must contain several crystallites: only D >= 3 x crystallite is admissible
        ok = [D for D, v in rows if D >= 3 * crystallite_nm and abs(np.log(v / V_measured)) < np.log(1.3)]
        out[name] = {'V_vs_D': rows, 'D_min_matching_nm': min(ok) if ok else None}
    return out


def run(config_path, out_dir=None, make_figures=True):
    cfg = json.load(open(config_path))
    base = os.path.dirname(os.path.abspath(config_path))
    P = lambda f: os.path.join(base, f)
    out_dir = out_dir or os.path.join(base, 'results_' + cfg.get('name', 'sample'))
    os.makedirs(out_dir, exist_ok=True)
    res = {'name': cfg.get('name'), 'timing_s': {}}

    if cfg.get('uv_vis_csv'):
        t0 = time.perf_counter()
        wl, a = np.loadtxt(P(cfg['uv_vis_csv']), delimiter=',', skiprows=1, unpack=True)
        Vw = spr_visibility(wl, a)                       # window maximum (upper bound)
        V420 = spr_visibility(wl, a, at_nm=420)         # single wavelength (lower bound)
        cn = cfg.get('crystallite_nm', 24.0)
        res['optics'] = {'V_window_max': Vw, 'V_420': V420,
                         'assessment_window_max': optical_assessment(Vw, cn),
                         'assessment_420': optical_assessment(V420, cn)}
        res['timing_s']['optics'] = time.perf_counter() - t0

    res['sem'] = []
    for s in cfg.get('sem', []):
        t0 = time.perf_counter()
        g = sem.load_gray(P(s['file']))
        if 'scale_bar_nm' in s:
            nm_px, _ = sem.calibrate_from_bar(g, s['scale_bar_nm'], tuple(s['bar_region']))
        else:
            nm_px = sem.calibrate_from_fov(g.shape[1], s['fov_um'])
        kw = dict(s.get('params', {})); kw['crop_rows'] = s.get('crop_rows')
        if s.get('kind', 'assemblies') == 'assemblies':
            r = sem.assemblies(g, nm_px, **kw)
            extra = {'circularity_median': float(np.median(r['circularity'])) if len(r['circularity']) else None,
                     'area_fraction': r['area_fraction']}
        else:
            r = sem.subunits(g, nm_px, **kw)
            extra = {'texture_spacing_nm': sem.texture_spacing(g, nm_px, crop_rows=s.get('crop_rows'))}
        entry = {'file': s['file'], 'kind': s.get('kind', 'assemblies'), 'nm_per_px': nm_px, **sem.summarize(r['diameters_nm']), **extra}
        if make_figures:
            import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
            from skimage import segmentation
            fig, ax = plt.subplots(figsize=(3.4, 3.4), dpi=250)
            ax.imshow(r['image'], cmap='gray')
            b = segmentation.find_boundaries(r['labels'], mode='inner'); ov = np.zeros((*b.shape, 4)); ov[b] = [1, 0.85, 0, 1]
            ax.imshow(ov); ax.set_axis_off(); fig.tight_layout(pad=0)
            fn = os.path.join(out_dir, 'seg_' + os.path.splitext(os.path.basename(s['file']))[0] + '.png')
            fig.savefig(fn); plt.close(fig); entry['figure'] = fn
        entry['time_s'] = time.perf_counter() - t0
        res['sem'].append(entry)

    res['plates'] = []
    for p in cfg.get('plates', []):
        t0 = time.perf_counter()
        r, rgb, plate = zones.analyse_plate(P(p['file']), seeds=p.get('seeds'), r_start_mm=p.get('r_start_mm'),
                                            correct_perspective=p.get('correct_perspective', True))
        entry = {'file': p['file'], 'organism': p.get('organism'), 'manual_mm': p.get('manual_mm'), **r.to_dict(),
                 'mode': 'semi-automatic' if p.get('seeds') else 'automatic'}
        if make_figures:
            import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(3, 3 * rgb.shape[0] / rgb.shape[1]), dpi=250)
            zones.draw(ax, rgb, plate, r, p.get('organism', ''))
            fig.tight_layout(pad=0.2)
            fn = os.path.join(out_dir, 'zone_' + os.path.splitext(os.path.basename(p['file']))[0] + '.png')
            fig.savefig(fn); plt.close(fig); entry['figure'] = fn
        entry['time_s'] = time.perf_counter() - t0
        res['plates'].append(entry)

    json.dump(res, open(os.path.join(out_dir, 'results.json'), 'w'), indent=1, default=float)
    return res
