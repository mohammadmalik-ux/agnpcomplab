"""Command-line interface:  agnpcomplab <command> ...

  agnpcomplab run CONFIG.json [-o OUT]           full analysis of one sample
  agnpcomplab plate IMAGE [--seeds x,y ...]      measure inhibition zones on one photo
  agnpcomplab sem IMAGE --fov-um F [--kind assemblies|subunits] [--min-d-nm N]
  agnpcomplab spectrum CSV [--crystallite-nm 24] SPR visibility and assembly-size assessment
  agnpcomplab benchmark [-n 20]                  quick synthetic accuracy check
"""
import argparse, json, sys
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog='agnpcomplab', description='AgNP-CompLab command-line tools')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('config'); r.add_argument('-o', '--out')
    p = sub.add_parser('plate'); p.add_argument('image'); p.add_argument('--seeds', nargs='*', default=None)
    p.add_argument('--r-start-mm', type=float); p.add_argument('--no-perspective', action='store_true')
    s = sub.add_parser('sem'); s.add_argument('image'); s.add_argument('--fov-um', type=float, required=True)
    s.add_argument('--kind', default='assemblies', choices=['assemblies', 'subunits']); s.add_argument('--min-d-nm', type=float)
    s.add_argument('--crop-rows', type=int)
    v = sub.add_parser('spectrum'); v.add_argument('csv'); v.add_argument('--crystallite-nm', type=float, default=24.0)
    b = sub.add_parser('benchmark'); b.add_argument('-n', type=int, default=20)
    a = ap.parse_args(argv)

    if a.cmd == 'run':
        from .pipeline import run
        res = run(a.config, a.out)
        print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float)[:4000])
    elif a.cmd == 'plate':
        from .zones import analyse_plate
        seeds = [tuple(map(float, s.split(','))) for s in a.seeds] if a.seeds else None
        res, _, _ = analyse_plate(a.image, seeds=seeds, r_start_mm=a.r_start_mm, correct_perspective=not a.no_perspective)
        print(json.dumps(res.to_dict(), indent=1))
    elif a.cmd == 'sem':
        from . import sem
        g = sem.load_gray(a.image); nm = sem.calibrate_from_fov(g.shape[1], a.fov_um)
        kw = {'crop_rows': a.crop_rows}
        if a.min_d_nm: kw['min_d_nm'] = a.min_d_nm
        out = sem.assemblies(g, nm, **kw) if a.kind == 'assemblies' else sem.subunits(g, nm, **kw)
        print(json.dumps({'nm_per_px': nm, **sem.summarize(out['diameters_nm'])}, indent=1))
    elif a.cmd == 'spectrum':
        from .pipeline import spr_visibility, optical_assessment
        wl, ab = np.loadtxt(a.csv, delimiter=',', skiprows=1, unpack=True)
        Vw, V4 = spr_visibility(wl, ab), spr_visibility(wl, ab, at_nm=420)
        print(json.dumps({'V_window_max': Vw, 'V_420': V4,
                          'assessment_window_max': optical_assessment(Vw, a.crystallite_nm),
                          'assessment_420': optical_assessment(V4, a.crystallite_nm)}, indent=1, default=float))
    elif a.cmd == 'benchmark':
        from . import synth, zones
        rng = np.random.default_rng(0); err = []
        for _ in range(a.n):
            d = rng.uniform(12, 40)
            img, gt = synth.synth_plate(d, rng, tilt_deg=rng.uniform(0, 20), azimuth_deg=rng.uniform(0, 180))
            res, _, _ = zones.analyse_plate(img)
            z = [w.zone_d_mm for w in res.wells if w.status != 'no zone']
            if z:
                err.append(max(z) - gt['zone_d_mm_effective'])
        e = np.array(err)
        print(json.dumps({'n': a.n, 'detected': len(e), 'MAE_mm': float(np.abs(e).mean()), 'bias_mm': float(e.mean())}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
