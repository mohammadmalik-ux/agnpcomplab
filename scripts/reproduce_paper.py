"""Builds the paper figures from results/ (run run_optics.py and run_benchmark.py first).
Usage: python scripts/reproduce_paper.py results/ figures/"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from agnpcomplab import pipeline, optics as pl

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'sample_lemon')
plt.rcParams.update({'font.family': 'serif', 'font.size': 9})


def panel(ax, f, lab=''):
    ax.imshow(np.array(Image.open(f).convert('RGB'))); ax.set_axis_off()
    if lab:
        ax.set_title(lab, loc='left', fontsize=11, fontweight='bold', pad=2)


# sample analysis (writes segmentation and zone overlays)
res = pipeline.run(os.path.join(DATA, 'config.json'), os.path.join(R, 'sample_lemon'))

# Fig 1 workflow
fig, ax = plt.subplots(figsize=(7, 3.3), dpi=300); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.set_axis_off()
def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.12', fc=fc, ec='#444', lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.2)
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, lw=0.8, color='#444'))
rows = [('UV–Vis spectrum', 'optics: J&C permittivity · Mie · CDA\nMaxwell-Garnett / Bruggeman', 'SPR visibility V\nassembly-size bounds'),
        ('SEM images\n(any resolution)', 'sem: calibration · watershed\nassemblies & subunits (nm-based)', 'Size distributions\nstructural hierarchy'),
        ('Plate photographs', 'zones: perspective correction\nradial profiles · robust statistics', 'Zone diameter + IQR\nquality flag')]
for i, (a, b, c) in enumerate(rows):
    y = 3.35 - 1.4 * i
    box(0.1, y, 2.0, 0.85, a, '#eaf1fb'); box(2.95, y, 3.7, 0.85, b, '#fdf2e9'); box(7.45, y, 2.45, 0.85, c, '#e9f7ef')
    arrow(2.15, y + 0.42, 2.9, y + 0.42); arrow(6.7, y + 0.42, 7.4, y + 0.42)
ax.text(5.0, 4.45, 'One JSON config per sample · CLI · Streamlit GUI · synthetic ground-truth benchmark (synth)', ha='center', fontsize=7.5, style='italic')
fig.tight_layout(); fig.savefig(f'{OUT}/Fig1_workflow.png'); plt.close(fig)

# Fig 2 permittivity + isolated spheres; Fig 3 CDA (J&C) + geometries
fig = plt.figure(figsize=(7, 5.6), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
panel(fig.add_subplot(gs[0, :]), f'{R}/fig_permittivity.png')
panel(fig.add_subplot(gs[1, 0]), f'{R}/fig_validation_literature.png', '(c)')
ax = fig.add_subplot(gs[1, 1])
V = json.load(open(f'{R}/validation_literature.json'))
meas = np.array(V['measured'])
ax.bar(np.arange(len(meas)) - 0.2, np.array(V['bare_water']['resid']), 0.4, color='#c0392b', alpha=0.6, label='bare, n = 1.333')
ax.bar(np.arange(len(meas)) + 0.2, np.array(V['loocv']['resid']), 0.4, color='#1b4f8c', label='n$_{eff}$ (LOOCV)')
ax.axhline(0, c='k', lw=0.7); ax.set_xticks(np.arange(len(meas))); ax.set_xticklabels([f"{d:.0f}" for d in V['D_nm']], fontsize=6, rotation=90)
ax.set_xlabel('TEM diameter (nm)'); ax.set_ylabel('Predicted − measured (nm)'); ax.legend(frameon=False, fontsize=6.5)
ax.spines[['top', 'right']].set_visible(False); ax.set_title('(d)', loc='left', fontsize=11, fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/Fig2_permittivity.png'); plt.close(fig)
fig = plt.figure(figsize=(7, 5.0), dpi=300)
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 0.8])
panel(fig.add_subplot(gs[0, :]), f'{R}/fig_cda_jc.png', '(a)')
from agnpcomplab import optics
dense, _ = optics.dense_sphere(250, 24.0, np.random.default_rng(7), 0.33)
geo = [('Chain, N = 10', optics.chain(10, 24.0)), ('DLA, N = 200', optics.dla_cluster(200, 24.0, np.random.default_rng(7))),
       (f'Dense, N = {len(dense)}', dense)]
for k, (name, P) in enumerate(geo):
    a3 = fig.add_subplot(gs[1, k], projection='3d')
    a3.scatter(*P.T, s=5 if k else 25, c='#5d6d7e', depthshade=True); a3.set_axis_off()
    m = np.abs(P).max(); a3.set_xlim(-m, m); a3.set_ylim(-m, m); a3.set_zlim(-m, m)
    a3.set_title(('(b)  ' if k == 0 else '') + name, fontsize=8, loc='left' if k == 0 else 'center')
fig.tight_layout(); fig.savefig(f'{OUT}/Fig3_aggregates.png'); plt.close(fig)

# Fig 4 EMA visibility maps
os.replace(f'{R}/fig_ema.png', f'{OUT}/Fig4_ema.png') if os.path.exists(f'{R}/fig_ema.png') else None

# replot SEM resolution benchmark from JSON (clean log axis)
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
SR = json.load(open(f'{R}/benchmark_results.json'))['sem_resolution']
fig, ax = plt.subplots(figsize=(3.6, 2.8), dpi=300)
for n, mk, c in ((512, 'o', '#c0392b'), (1024, 's', '#2e8b57'), (2048, '^', '#1b4f8c')):
    rr = [r for r in SR if r['n_px'] == n]
    ax.scatter([r['px_per_particle'] for r in rr], [r['error_pct'] for r in rr], marker=mk, s=18, c=c, label=f'{n} px')
ax.axhline(0, c='k', lw=0.7); ax.axvline(8, c='0.6', ls='--', lw=0.7); ax.text(8.6, 48, '8 px', fontsize=7, color='0.4')
ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 40])); ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FixedFormatter(['3', '5', '10', '20', '40']))
ax.set_xlabel('Pixels per particle diameter'); ax.set_ylabel('Error of median size (%)'); ax.legend(frameon=False, fontsize=7)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{R}/fig_bench_resolution.png'); plt.close(fig)

# Fig 5 SEM (sample) + resolution benchmark
sem_files = [e['figure'] for e in res['sem']]
fig = plt.figure(figsize=(7, 5.2), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 0.9])
panel(fig.add_subplot(gs[0, 0]), sem_files[0], '(a)'); panel(fig.add_subplot(gs[0, 1]), sem_files[1], '(b)')
panel(fig.add_subplot(gs[1, 0]), f'{R}/fig_sem_hist_new.png' if os.path.exists(f'{R}/fig_sem_hist_new.png') else sem_files[0], '(c)')
panel(fig.add_subplot(gs[1, 1]), f'{R}/fig_bench_resolution.png', '(d)')
fig.tight_layout(); fig.savefig(f'{OUT}/Fig5_sem.png'); plt.close(fig)

# replot synthetic plate benchmark from JSON
B = json.load(open(f'{R}/benchmark_baselines.json'))['zone_rows']
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), dpi=300)
t = np.array([r['true'] for r in B]); tl = np.array([r['tilt'] for r in B])
for key, c, lab in (('ours_raw', '#bbbbbb', 'No correction'), ('ours_corr', '#1b4f8c', 'Perspective-corrected')):
    m = np.array([r[key] for r in B])
    axs[0].scatter(t, m, s=9, c=c, label=lab, edgecolor='none'); axs[1].scatter(tl, m - t, s=9, c=c, label=lab, edgecolor='none')
axs[0].plot([10, 42], [10, 42], 'k-', lw=0.7); axs[0].set_xlabel('True zone diameter (mm)'); axs[0].set_ylabel('Measured (mm)')
axs[1].axhline(0, c='k', lw=0.7); axs[1].set_xlabel('Camera tilt (°)'); axs[1].set_ylabel('Error (mm)'); axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title('(d)', loc='left', fontweight='bold'); axs[1].set_title('(e)', loc='left', fontweight='bold')
axs[1].set_ylim(-6, 6)
fig.tight_layout(); fig.savefig(f'{R}/fig_bench_plates.png'); plt.close(fig)
plt.rcParams.update({'axes.spines.top': True, 'axes.spines.right': True})

# Fig 6 plates (sample, perspective-corrected) + synthetic benchmark
zf = [e['figure'] for e in res['plates']]
fig = plt.figure(figsize=(7, 5.4), dpi=300)
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95])
for i, f in enumerate(zf):
    panel(fig.add_subplot(gs[0, i]), f, '(' + 'abc'[i] + ')')
panel(fig.add_subplot(gs[1, :]), f'{R}/fig_bench_plates.png')
fig.tight_layout(); fig.savefig(f'{OUT}/Fig6_zones.png'); plt.close(fig)
json.dump(res, open(f'{R}/sample_results.json', 'w'), indent=1, default=float)
print('figures written to', OUT)
