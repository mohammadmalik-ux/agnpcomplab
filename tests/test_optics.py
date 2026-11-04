import numpy as np
from agnpcomplab import optics as o

def test_mie_bohren_huffman_benchmark():
    q = o.mie_sphere(np.array([2 * np.pi]), 20, lambda L: 2.25 + 0j, 1.0)[0] / (np.pi * 100)
    assert abs(q[0] - 2.8819) < 2e-3

def test_cda_single_sphere_equals_mie_dipole():
    L = np.array([400., 450.]); d = 24
    c1 = o.cda_extinction(np.zeros((1, 3)), L, d, lambda l: o.eps_ag(l, 12), 1.33)
    k = 2 * np.pi * 1.33 / L
    a1 = np.array([o.mie_coeffs(np.sqrt(o.eps_ag(l, 12)) / 1.33, np.pi * 1.33 * d / l, 1)[0][0] for l in L])
    assert np.allclose(c1, 6 * np.pi / k ** 2 * np.real(a1), rtol=1e-8)

def test_jc_fit_matches_johnson_christy_table():
    # (energy eV, n, k) from Johnson & Christy (1972), Ag
    ref = [(1.51, 0.04, 5.727), (2.01, 0.06, 4.152), (2.50, 0.05, 3.093), (3.00, 0.05, 2.275), (3.50, 0.10, 1.419)]
    for E, n, k in ref:
        nk = np.sqrt(o.eps_ag_jc(o.HC / E))
        assert abs(nk.imag - k) / k < 0.02

def test_bruggeman_limits():
    ea, eb = -5 + 0.3j, 2.1 + 0j
    assert np.isclose(o.bruggeman(ea, eb, 0.0), eb)
    assert np.isclose(o.bruggeman(ea, eb, 1.0), ea)
    assert o.bruggeman(ea, eb, 0.4).imag >= 0
