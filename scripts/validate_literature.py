"""Independent validation of the optical module against measured SPR peaks of 13
citrate-capped AgNP batches with HR-TEM sizes (Paramelle et al., Analyst 2014, Table S2).
Bare spheres in water (n = 1.333) and an effective local index n_eff fitted with
leave-one-out cross-validation. Usage: python scripts/validate_literature.py results/"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agnpcomplab import optics as o

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
d = np.genfromtxt(os.path.join(HERE, '..', 'data', 'literature', 'paramelle2014_tableS2.csv'), delimiter=',', names=True, dtype=None, encoding=None)
lam = np.arange(360, 560, 0.5)
z, w = np.polynomial.hermite_e.hermegauss(9); w = w / w.sum()


def peak(D, sd, n, model='jc'):
    s = np.sqrt(np.log(1 + (sd / D) ** 2))
    q = sum(wi * o.mie_sphere(lam, D * np.exp(s * zi), lambda L, Dd=D * np.exp(s * zi): o.eps_ag(L, Dd / 2, model=model), n)[0]
            for zi, wi in zip(z, w))
    # dipolar resonance = the longest-wavelength local maximum
    loc = np.where((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]))[0] + 1
    loc = [i for i in loc if q[i] > 0.2 * q.max()]
    return float(lam[max(loc)])


D = d['tem_volume_weighted_nm']
SD = np.where(np.isnan(d['tem_sd_nm']), 0.1 * D, d['tem_sd_nm'])
meas = d['lambda_max_measured_nm'].astype(float)
ns = np.round(np.arange(1.333, 1.481, 0.005), 3)
table = np.array([[peak(Di, si, n) for Di, si in zip(D, SD)] for n in ns])   # (n, sample)
res = {'n_samples': int(len(D))}
bare = table[0]
res['bare_water'] = {'pred': bare.tolist(), 'resid': (bare - meas).tolist(), 'MAE_nm': float(np.abs(bare - meas).mean()),
                     'bias_nm': float((bare - meas).mean())}
drude = np.array([peak(Di, si, 1.333, 'drude') for Di, si in zip(D, SD)])
res['drude_water'] = {'MAE_nm': float(np.abs(drude - meas).mean()), 'bias_nm': float((drude - meas).mean())}
sse = ((table - meas) ** 2).sum(1)
res['n_eff_all'] = float(ns[np.argmin(sse)])
loo_pred, loo_n = [], []
for i in range(len(D)):
    m = np.ones(len(D), bool); m[i] = False
    k = np.argmin(((table[:, m] - meas[m]) ** 2).sum(1))
    loo_n.append(float(ns[k])); loo_pred.append(float(table[k, i]))
loo = np.array(loo_pred)
res['loocv'] = {'n_eff_range': [min(loo_n), max(loo_n)], 'pred': loo.tolist(), 'resid': (loo - meas).tolist(),
                'MAE_nm': float(np.abs(loo - meas).mean()), 'bias_nm': float((loo - meas).mean()),
                'max_abs_nm': float(np.abs(loo - meas).max()),
                'r': float(np.corrcoef(loo, meas)[0, 1])}
res['measured'] = meas.tolist(); res['D_nm'] = D.tolist()
fig, ax = plt.subplots(figsize=(3.6, 2.9), dpi=300)
ax.errorbar(D, meas, xerr=SD, fmt='o', ms=4, c='k', lw=0.7, label='Measured (Paramelle 2014)')
ax.plot(D, bare, 's', ms=4, mfc='none', c='#c0392b', label='Model, bare, n = 1.333')
ax.plot(D, loo, '^', ms=4, c='#1b4f8c', label=f'Model, n$_{{eff}}$ (LOOCV)')
ax.set_xlabel('TEM diameter (nm)'); ax.set_ylabel('SPR peak (nm)'); ax.legend(frameon=False, fontsize=6.5)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_validation_literature.png'); plt.close(fig)
json.dump(res, open(f'{OUT}/validation_literature.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('measured', 'D_nm')}, indent=1)[:2500])
