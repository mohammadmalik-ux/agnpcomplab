"""Optical study: Drude vs Johnson & Christy permittivity, explicit aggregates (CDA),
and porous assemblies with Maxwell-Garnett vs Bruggeman mixing.
Usage: python scripts/run_optics.py data/sample_lemon/uv_vis_measured.csv results/"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agnpcomplab import optics as pl

CSV, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
N_MED, D0, EPS_H = 1.33, 24.0, 1.45 ** 2
res = {}
wm, am = np.loadtxt(CSV, delimiter=',', skiprows=1, unpack=True)
res['measured_V'] = float(np.interp(420, wm, am) / np.interp(800, wm, am))


def V(l, s):
    m = (l >= 380) & (l <= 480)
    return float(s[m].max() / np.interp(800, l, s))


# 1. isolated spheres: Drude vs J&C
lam = np.arange(300, 901, 1.0)
res['isolated'] = {}
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), dpi=300)
for D, c in zip([10, 24, 50, 100], ['#1b4f8c', '#c0392b', '#2e8b57', '#7d3c98']):
    row = {}
    for model, ls in (('drude', '--'), ('jc', '-')):
        q = pl.mie_sphere(lam, D, lambda L, D=D, m=model: pl.eps_ag(L, D / 2, model=m), N_MED)[0] / (np.pi * D ** 2 / 4)
        row[model] = {'lambda_max': float(lam[np.argmax(q)]), 'Qext_max': float(q.max()), 'fwhm_nm': None}
        half = q >= q.max() / 2
        idx = np.where(half)[0]
        row[model]['fwhm_nm'] = float(lam[idx[-1]] - lam[idx[0]]) if D <= 50 else None
        ax[0].plot(lam, q / q.max(), c=c, ls=ls, lw=1.1, label=f'{D} nm ({"J&C" if model == "jc" else "Drude"})' if D in (24,) or model == 'jc' else None)
    row['shift_nm'] = row['jc']['lambda_max'] - row['drude']['lambda_max']
    res['isolated'][D] = row
ax[0].set_xlim(300, 700); ax[0].set_xlabel('Wavelength (nm)'); ax[0].set_ylabel('Normalized extinction')
ax[0].legend(frameon=False, fontsize=6.5); ax[0].set_title('(a)', loc='left', fontweight='bold')
E = np.linspace(1.4, 4.6, 300); L = pl.HC / E
ax[1].plot(L, pl.eps_ag_drude(L).real, 'k--', lw=1, label="Drude, Re ε")
ax[1].plot(L, pl.eps_ag_jc(L).real, 'k-', lw=1.2, label="J&C fit, Re ε")
ax[1].plot(L, pl.eps_ag_drude(L).imag, '--', c='#c0392b', lw=1, label="Drude, Im ε")
ax[1].plot(L, pl.eps_ag_jc(L).imag, '-', c='#c0392b', lw=1.2, label="J&C fit, Im ε")
ax[1].axhline(-2 * N_MED ** 2, c='0.6', lw=0.7, ls=':'); ax[1].text(720, -2 * N_MED ** 2 + 0.6, 'Fröhlich condition', fontsize=6.5, color='0.4')
ax[1].set_ylim(-25, 6); ax[1].set_xlim(280, 880); ax[1].set_xlabel('Wavelength (nm)'); ax[1].set_ylabel('ε of bulk Ag')
ax[1].legend(frameon=False, fontsize=6.5); ax[1].set_title('(b)', loc='left', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_permittivity.png'); plt.close(fig)

# 2. explicit aggregates with J&C
rng = np.random.default_rng(7)
eps24 = lambda L: pl.eps_ag(L, D0 / 2, model='jc')
lam_c = np.arange(320, 901, 10.0)
dense, _ = pl.dense_sphere(250, D0, rng, 0.33)
geoms = {'Isolated': np.zeros((1, 3)), 'Chain (N=10)': pl.chain(10, D0 * 1.001),
         'DLA cluster (N=200)': pl.dla_cluster(200, D0, np.random.default_rng(7)), f'Dense assembly (N={len(dense)})': dense}
res['aggregates_jc'] = {}
fig, ax = plt.subplots(figsize=(3.6, 2.8), dpi=300)
for (name, P), c in zip(geoms.items(), ['#555555', '#1b4f8c', '#c0392b', '#2e8b57']):
    s = pl.cda_extinction(P, lam_c, D0, eps24, N_MED) / len(P)
    ax.plot(lam_c, s / s.max(), c=c, lw=1.2, label=name)
    res['aggregates_jc'][name] = {'N': len(P), 'lambda_max': float(lam_c[np.argmax(s)]), 'V': V(lam_c, s)}
ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('Norm. extinction per particle'); ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_cda_jc.png'); plt.close(fig)

# 3. porous assemblies: MG vs Bruggeman, polydisperse (log-normal, sigma 0.25)
_z, _w = np.polynomial.hermite_e.hermegauss(9); _w = _w / _w.sum()
poly = lambda lv, Dm, epsf: sum(w * pl.mie_sphere(lv, Dm * np.exp(0.25 * z), epsf, N_MED)[0] for z, w in zip(_z, _w))
Ds = np.array([24, 50, 100, 150, 200, 300, 400, 600, 800, 1000])
fs = np.array([0.2, 0.3, 0.4, 0.5, 0.6])
lam_v = np.arange(350, 851, 5.0)
res['visibility'] = {'D_nm': Ds.tolist(), 'f': fs.tolist()}
fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), dpi=300, sharey=True)
for k, (ema, fn) in enumerate((('MG', pl.maxwell_garnett), ('Bruggeman', pl.bruggeman))):
    Vm = np.zeros((fs.size, Ds.size))
    for i, f in enumerate(fs):
        for j, D in enumerate(Ds):
            epsf = lambda L, f=f, fn=fn: fn(pl.eps_ag(L, D0 / 2, model='jc'), EPS_H, f)
            Vm[i, j] = V(lam_v, poly(lam_v, D, epsf))
        axs[k].plot(Ds, Vm[i], marker='o', ms=2.5, lw=1.1, label=f'f = {f}')
    res['visibility'][ema] = Vm.round(3).tolist()
    # smallest diameter at which V <= 1.5 for each f
    res['visibility'][ema + '_Dmin_V_le_1.5'] = [float(Ds[np.argmax(row <= 1.5)]) if np.any(row <= 1.5) else None for row in Vm]
    axs[k].axhline(res['measured_V'], c='k', ls='--', lw=0.8)
    axs[k].set_xscale('log'); axs[k].set_yscale('log'); axs[k].set_xlabel('Assembly diameter (nm)')
    axs[k].set_title(f'({"ab"[k]}) {ema}', loc='left', fontweight='bold', fontsize=9)
axs[0].set_ylabel('SPR visibility V'); axs[1].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_ema.png'); plt.close(fig)

json.dump(res, open(f'{OUT}/optics_results.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'visibility'}, indent=1))
print('Dmin MG', res['visibility']['MG_Dmin_V_le_1.5'], 'Bruggeman', res['visibility']['Bruggeman_Dmin_V_le_1.5'])
