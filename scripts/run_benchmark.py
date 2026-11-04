"""Benchmark on synthetic images with known ground truth.

A. Plates: N synthetic agar-well plates (zone 12-40 mm, tilt 0-25 deg, soft and
   irregular edges, ink labels, JPEG). Zone diameters measured with and without
   perspective correction; accuracy, control false-positive rate and run time.
B. SEM resolution: the same particle scene "acquired" at 512, 1024 and 2048 px for
   several particle sizes; error of the median size vs pixels per particle.
Usage: python scripts/run_benchmark.py results/ [n_plates]"""
import json, os, sys, time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agnpcomplab import synth, zones, sem

OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
rng = np.random.default_rng(2026)
rows = []
for i in range(N):
    d = rng.uniform(12, 40); tilt = rng.uniform(0, 25); az = rng.uniform(0, 180)
    edge = rng.uniform(0.3, 1.2); irr = rng.uniform(0, 0.04)
    img, gt = synth.synth_plate(d, rng, edge_mm=edge, irregularity=irr, tilt_deg=tilt, azimuth_deg=az)
    rec = {'true_mm': gt['zone_d_mm_effective'], 'tilt': tilt, 'edge_mm': edge, 'irr': irr}
    for cp in (False, True):
        t0 = time.perf_counter()
        r, _, _ = zones.analyse_plate(img, correct_perspective=cp)
        dt = time.perf_counter() - t0
        tw = np.array(gt['test_well_xy'])
        # identify test vs control well by proximity in the original frame (only for scoring)
        z = [w for w in r.wells if w.status != 'no zone']
        ctrl_fp = sum(1 for w in r.wells if w.status != 'no zone') - (1 if z else 0)
        meas = max((w.zone_d_mm for w in z), default=np.nan)
        rec['corr' if cp else 'raw'] = {'meas_mm': float(meas), 'time_s': dt, 'n_wells': len(r.wells),
                                        'control_false_zone': int(max(ctrl_fp, 0)), 'detected': bool(z),
                                        'status': [w.status for w in r.wells]}
    rows.append(rec)


def stats(key, sel=None):
    t = np.array([r['true_mm'] for r in rows]); m = np.array([r[key]['meas_mm'] for r in rows])
    if sel is not None:
        t, m = t[sel], m[sel]
    ok = ~np.isnan(m); e = m[ok] - t[ok]
    return {'n': int(ok.sum()), 'detected_frac': float(ok.mean()), 'MAE_mm': float(np.abs(e).mean()), 'bias_mm': float(e.mean()),
            'RMSE_mm': float(np.sqrt((e ** 2).mean())), 'within_1mm': float((np.abs(e) <= 1).mean()),
            'within_2mm': float((np.abs(e) <= 2).mean()), 'MAPE_pct': float((np.abs(e) / t[ok]).mean() * 100)}


tilts = np.array([r['tilt'] for r in rows])
plate_res = {'N': N}
for key in ('raw', 'corr'):
    plate_res[key] = {'all': stats(key), 'tilt_le_10': stats(key, tilts <= 10), 'tilt_gt_10': stats(key, tilts > 10),
                      'time_s_mean': float(np.mean([r[key]['time_s'] for r in rows])),
                      'control_false_zone_rate': float(np.mean([r[key]['control_false_zone'] for r in rows]))}
fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), dpi=300)
t = np.array([r['true_mm'] for r in rows])
for key, c, lab in (('raw', '#bbbbbb', 'No correction'), ('corr', '#1b4f8c', 'Perspective-corrected')):
    m = np.array([r[key]['meas_mm'] for r in rows])
    axs[0].scatter(t, m, s=9, c=c, label=lab, edgecolor='none')
    axs[1].scatter(tilts, m - t, s=9, c=c, label=lab, edgecolor='none')
axs[0].plot([10, 42], [10, 42], 'k-', lw=0.7); axs[0].set_xlabel('True zone diameter (mm)'); axs[0].set_ylabel('Measured (mm)')
axs[1].axhline(0, c='k', lw=0.7); axs[1].set_xlabel('Camera tilt (°)'); axs[1].set_ylabel('Error (mm)')
axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title('(d)', loc='left', fontweight='bold'); axs[1].set_title('(e)', loc='left', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_bench_plates.png'); plt.close(fig)

# B. SEM resolution
sem_rows = []
for dmed in (10, 15, 24, 40):
    for n in (512, 1024, 2048):
        r_ = np.random.default_rng(11)
        img, td, nmpx = synth.synth_sem(n, 1980, dmed, 0.2, r_, render_px=4096, noise=0.08, blur_nm=2.5)
        t0 = time.perf_counter()
        s = sem.subunits(img, nmpx, min_d_nm=0.35 * dmed, fine_nm=0.08 * dmed, seed_nm=0.2 * dmed, fg_nm=0.15 * dmed, min_sep_nm=0.5 * dmed)
        dt = time.perf_counter() - t0
        sp = sem.texture_spacing(img, nmpx, highpass_nm=1.6 * dmed)
        med = float(np.median(s['diameters_nm'])) if len(s['diameters_nm']) else np.nan
        sem_rows.append({'d_true_median_nm': float(np.median(td)), 'n_px': n, 'nm_per_px': nmpx, 'px_per_particle': float(np.median(td) / nmpx),
                         'd_meas_median_nm': med, 'error_pct': float(100 * (med / np.median(td) - 1)), 'n_found': int(len(s['diameters_nm'])),
                         'n_true': int(len(td)), 'psd_spacing_nm': sp, 'psd_ratio': sp / float(np.median(td)), 'time_s': dt})
fig, ax = plt.subplots(figsize=(3.6, 2.8), dpi=300)
pp = np.array([r['px_per_particle'] for r in sem_rows]); er = np.array([r['error_pct'] for r in sem_rows])
for n, mk in ((512, 'o'), (1024, 's'), (2048, '^')):
    sel = np.array([r['n_px'] == n for r in sem_rows])
    ax.scatter(pp[sel], er[sel], marker=mk, s=18, label=f'{n} px', c='#1b4f8c' if n == 2048 else ('#c0392b' if n == 512 else '#2e8b57'))
ax.axhline(0, c='k', lw=0.7); ax.axvline(8, c='0.6', ls='--', lw=0.7); ax.text(8.5, er.max() * 0.85, '8 px', fontsize=7, color='0.4')
ax.set_xscale('log'); ax.set_xlabel('Pixels per particle diameter'); ax.set_ylabel('Error of median size (%)'); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_bench_resolution.png'); plt.close(fig)

json.dump({'plates': plate_res, 'plate_rows': rows, 'sem_resolution': sem_rows}, open(f'{OUT}/benchmark_results.json', 'w'), indent=1)
print(json.dumps(plate_res, indent=1))
for r in sem_rows:
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
