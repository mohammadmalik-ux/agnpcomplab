import numpy as np
from agnpcomplab import synth, zones, sem

def test_zone_on_synthetic_plate_frontal():
    rng = np.random.default_rng(3)
    img, gt = synth.synth_plate(26.0, rng)
    r, _, _ = zones.analyse_plate(img)
    z = [w for w in r.wells if w.status != 'no zone']
    assert len(z) == 1 and abs(z[0].zone_d_mm - gt['zone_d_mm_effective']) < 1.0
    assert any(w.status == 'no zone' for w in r.wells)        # control well

def test_perspective_correction_reduces_mean_error():
    errs = {False: [], True: []}
    for seed in range(4, 10):
        rng = np.random.default_rng(seed)
        img, gt = synth.synth_plate(30.0, rng, tilt_deg=22, azimuth_deg=40)
        for cp in (False, True):
            r, _, _ = zones.analyse_plate(img, correct_perspective=cp)
            errs[cp].append(abs(max(w.zone_d_mm for w in r.wells if w.status != 'no zone') - gt['zone_d_mm_effective']))
    assert np.mean(errs[True]) < 0.7 * np.mean(errs[False])


def test_sem_size_recovery():
    rng = np.random.default_rng(5)
    img, td, nm = synth.synth_sem(512, 1980, 40, 0.2, rng, render_px=2048)
    s = sem.subunits(img, nm, min_d_nm=14, fine_nm=3.2, seed_nm=8, fg_nm=6, min_sep_nm=20)
    assert abs(np.median(s['diameters_nm']) / np.median(td) - 1) < 0.08
