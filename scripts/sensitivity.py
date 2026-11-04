"""One-at-a-time sensitivity of the optical conclusions to the model parameters.
Outputs, for each setting: isolated 24 nm SPR peak, and the smallest porous-assembly
diameter giving V <= 1.5 (Maxwell-Garnett and Bruggeman, f = 0.3-0.6).
Usage: python scripts/sensitivity.py results/"""
import json, os, sys
import numpy as np
from agnpcomplab import optics as o

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
BASE = dict(n_med=1.333, n_host=1.45, A=1.0, sigma=0.25, D0=24.0)
Ds = np.array([50, 100, 150, 200, 300, 400, 600, 800, 1000.0])
fs = [0.3, 0.4, 0.5, 0.6]
lam = np.arange(350, 851, 5.0)
lam_p = np.arange(360, 460, 0.5)


def V(l, s):
    m = (l >= 380) & (l <= 480)
    return float(s[m].max() / np.interp(800, l, s))


def evaluate(p):
    z, w = np.polynomial.hermite_e.hermegauss(7); w = w / w.sum()
    eps_ag = lambda L: o.eps_ag(L, p['D0'] / 2, A=p['A'])
    q = o.mie_sphere(lam_p, p['D0'], eps_ag, p['n_med'])[0]
    out = {'lambda_max_isolated': float(lam_p[np.argmax(q)])}
    for name, fn in (('MG', o.maxwell_garnett), ('Bruggeman', o.bruggeman)):
        dmins = []
        for f in fs:
            epsf = lambda L, f=f, fn=fn: fn(eps_ag(L), p['n_host'] ** 2, f)
            vs = [V(lam, sum(wi * o.mie_sphere(lam, D * np.exp(p['sigma'] * zi), epsf, p['n_med'])[0] for zi, wi in zip(z, w))) for D in Ds]
            ok = [D for D, v in zip(Ds, vs) if v <= 1.5]
            dmins.append(float(min(ok)) if ok else None)
        out[name + '_Dmin_f0.3-0.6'] = dmins
    return out


grid = {'n_med': [1.333, 1.44], 'n_host': [1.40, 1.55, 1.60], 'A': [0.5, 1.5], 'sigma': [0.15, 0.35], 'D0': [21.0, 29.0]}
res = {'baseline': {**BASE, **evaluate(BASE)}, 'variations': []}
print('baseline', res['baseline'])
for k, vals in grid.items():
    for v in vals:
        if v == BASE[k]:
            continue
        p = dict(BASE); p[k] = v
        r = {**p, 'changed': k, **evaluate(p)}
        res['variations'].append(r); print(k, v, {a: b for a, b in r.items() if a.startswith(('lambda', 'MG', 'Brugg'))})
json.dump(res, open(f'{OUT}/sensitivity.json', 'w'), indent=1)
