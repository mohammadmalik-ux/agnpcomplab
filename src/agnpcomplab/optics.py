"""Plasmonic modelling of AgNPs and AgNP aggregates.

Components
----------
1. Ag permittivity: (a) measured-data model -- the analytic Drude-Lorentz fit of
   Sehmi, Langbein & Muljarov (Phys. Rev. B 95, 115444, 2017) to the Johnson &
   Christy (1972) data, valid 0.64-6.6 eV (188-1937 nm); (b) simple Drude model
   (kept for comparison). Both accept a surface-scattering (size) correction.
2. Mie theory for homogeneous spheres (Bohren & Huffman recursion).
3. Effective-medium models for porous Ag assemblies: Maxwell-Garnett and
   Bruggeman (symmetric, two-phase).
4. Coupled-dipole approximation (CDA) for explicit aggregates of primary
   particles, with orientation averaging.
5. Aggregate generators: linear chain, off-lattice diffusion-limited
   aggregation (DLA) and dense random packing in a sphere.

All lengths in nm, energies in eV.
"""
import numpy as np
from scipy.special import spherical_jn, spherical_yn

HC = 1239.841984          # eV nm
HBAR_VF = 0.915           # hbar * v_F for Ag (eV nm), v_F = 1.39e6 m/s

# Drude parameters for Ag in the visible (interband background eps_inf)
EPS_INF, WP, GAMMA_BULK = 3.7, 8.9, 0.021


def eps_ag_drude(lam_nm, radius_nm=None, A=1.0, eps_inf=EPS_INF, wp=WP, gamma=GAMMA_BULK):
    """Simple Drude permittivity of Ag; adds surface scattering A*vF/R if radius given."""
    w = HC / np.asarray(lam_nm, float)
    g = gamma + (A * HBAR_VF / radius_nm if radius_nm else 0.0)
    return eps_inf - wp ** 2 / (w ** 2 + 1j * g * w)


# Drude-Lorentz (pole-pair) fit to Johnson & Christy Ag data
# (Sehmi, Langbein, Muljarov, PRB 95, 115444 (2017), Table III, D=1, L=4).
JC_EPS_INF, JC_GAMMA, JC_SIGMA = 0.77259, 0.02228, 3751.4
JC_POLES = [  # (Omega' , Omega'', sigma', sigma'') in eV
    (3.9173, -0.06084, 0.09267, 0.01042),
    (3.988, -0.04605, -0.0015342, -0.062233),
    (4.0746, -0.63141, 1.4911, 0.40655),
    (4.6198, -2.8279, 4.2843, 4.2181),
]
JC_RANGE_NM = (188.0, 1937.0)


def eps_ag_jc(lam_nm, radius_nm=None, A=1.0):
    """Ag permittivity from the analytic fit to Johnson & Christy (exp(-i w t)).

    The size correction replaces the bulk Drude damping gamma by
    gamma + A*hbar*v_F/R while keeping the Drude weight omega_p^2 = gamma*sigma.
    """
    lam = np.asarray(lam_nm, float)
    if np.any((lam < JC_RANGE_NM[0]) | (lam > JC_RANGE_NM[1])):
        raise ValueError('wavelength outside the 188-1937 nm validity range of the J&C fit')
    E = HC / lam + 0j
    wp2 = JC_GAMMA * JC_SIGMA
    g = JC_GAMMA + (A * HBAR_VF / radius_nm if radius_nm else 0.0)
    e = JC_EPS_INF - wp2 / (E * (E + 1j * g))
    for Wr, Wi, sr, si in JC_POLES:
        W = Wr + 1j * Wi; s = sr + 1j * si
        e = e + 1j * s / (E - W) + 1j * np.conj(s) / (E + np.conj(W))
    return e


def eps_ag(lam_nm, radius_nm=None, A=1.0, model='jc'):
    """Ag permittivity; model = 'jc' (measured-data fit, default) or 'drude'."""
    if model == 'jc':
        return eps_ag_jc(lam_nm, radius_nm, A)
    if model == 'drude':
        return eps_ag_drude(lam_nm, radius_nm, A)
    raise ValueError(model)


# ----------------------------------------------------------------- Mie theory
def _psi_xi(n, x):
    jn = spherical_jn(n, x)
    yn = spherical_yn(n, x)
    jn1 = spherical_jn(n - 1, x)
    yn1 = spherical_yn(n - 1, x)
    psi = x * jn
    dpsi = x * jn1 - n * jn
    xi = x * (jn + 1j * yn)
    dxi = x * (jn1 + 1j * yn1) - n * (jn + 1j * yn)
    return psi, dpsi, xi, dxi


def mie_coeffs(m, x, nmax=None):
    """Mie coefficients a_n, b_n using logarithmic-derivative downward recursion."""
    if nmax is None:
        nmax = int(np.ceil(x + 4.05 * x ** (1 / 3) + 2))
    mx = m * x
    nmx = int(max(nmax, abs(mx))) + 16
    D = np.zeros(nmx + 1, complex)
    for k in range(nmx, 0, -1):
        D[k - 1] = k / mx - 1 / (D[k] + k / mx)
    n = np.arange(1, nmax + 1)
    psi, _, xi, _ = _psi_xi(n, x)
    # psi_{n-1}, xi_{n-1}
    jnm1 = spherical_jn(n - 1, x); ynm1 = spherical_yn(n - 1, x)
    psim1 = x * jnm1
    xim1 = x * (jnm1 + 1j * ynm1)
    Dn = D[1:nmax + 1]
    a = ((Dn / m + n / x) * psi - psim1) / ((Dn / m + n / x) * xi - xim1)
    b = ((Dn * m + n / x) * psi - psim1) / ((Dn * m + n / x) * xi - xim1)
    return a, b


def mie_sphere(lam_nm, d_nm, eps_fn, n_med=1.33):
    """Extinction, scattering, absorption cross sections (nm^2) of a sphere."""
    lam = np.atleast_1d(lam_nm).astype(float)
    out = np.zeros((3, lam.size))
    for i, L in enumerate(lam):
        k = 2 * np.pi * n_med / L
        x = k * d_nm / 2
        m = np.sqrt(eps_fn(L)) / n_med
        a, b = mie_coeffs(m, x)
        n = np.arange(1, a.size + 1)
        cext = 2 * np.pi / k ** 2 * np.sum((2 * n + 1) * np.real(a + b))
        csca = 2 * np.pi / k ** 2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2))
        out[:, i] = cext, csca, cext - csca
    return out


def bruggeman(eps_a, eps_b, f):
    """Symmetric two-phase Bruggeman effective permittivity (f = fraction of a).

    Solves f(ea-e)/(ea+2e) + (1-f)(eb-e)/(eb+2e) = 0 and returns the physical
    root (Im >= 0, continuous with eps_b as f -> 0).
    """
    ea, eb = np.asarray(eps_a, complex), np.asarray(eps_b, complex)
    b = (3 * f - 1) * ea + (2 - 3 * f) * eb
    root = np.sqrt(b * b + 8 * ea * eb)
    e1, e2 = (b + root) / 4, (b - root) / 4
    return np.where(np.imag(e1) >= np.imag(e2), e1, e2)


def maxwell_garnett(eps_incl, eps_host, f):
    """Maxwell-Garnett effective permittivity for spherical inclusions."""
    num = eps_incl + 2 * eps_host + 2 * f * (eps_incl - eps_host)
    den = eps_incl + 2 * eps_host - f * (eps_incl - eps_host)
    return eps_host * num / den


# ------------------------------------------------------- aggregate generators
def chain(N, d):
    return np.c_[np.arange(N) * d, np.zeros(N), np.zeros(N)].astype(float)


def dla_cluster(N, d, rng, stick_gap=1.001):
    """Off-lattice particle-cluster DLA of touching spheres of diameter d."""
    pos = np.zeros((1, 3))
    rmax = 0.0
    while len(pos) < N:
        r_launch = rmax + 5 * d
        v = rng.normal(size=3); p = v / np.linalg.norm(v) * r_launch
        while True:
            step = rng.normal(size=3); step *= 0.5 * d / np.linalg.norm(step)
            p = p + step
            r = np.linalg.norm(p)
            if r > 3 * r_launch:
                v = rng.normal(size=3); p = v / np.linalg.norm(v) * r_launch
                continue
            dist = np.linalg.norm(pos - p, axis=1)
            j = np.argmin(dist)
            if dist[j] <= d * stick_gap:
                # place exactly in contact with particle j
                u = (p - pos[j]) / max(dist[j], 1e-9)
                p = pos[j] + u * d * stick_gap
                if np.min(np.linalg.norm(pos - p, axis=1)) >= d * 0.999:
                    pos = np.vstack([pos, p])
                    rmax = max(rmax, np.linalg.norm(p))
                break
    return pos - pos.mean(0)


def dense_sphere(N, d, rng, phi_target=0.5):
    """Random sequential packing of N spheres inside a spherical envelope."""
    R = d / 2 * (N / phi_target) ** (1 / 3)
    pos = []
    tries = 0
    while len(pos) < N and tries < 400000:
        tries += 1
        p = rng.uniform(-R, R, 3)
        if np.linalg.norm(p) > R - d / 2:
            continue
        if pos and np.min(np.linalg.norm(np.array(pos) - p, axis=1)) < d * 1.001:
            continue
        pos.append(p)
    return np.array(pos), R


def fractal_dimension(pos, d):
    """Radius-of-gyration estimate of mass fractal dimension (log N vs log Rg)."""
    c = pos.mean(0)
    r = np.linalg.norm(pos - c, axis=1)
    order = np.argsort(r)
    Ns, Rg = [], []
    for k in np.unique(np.geomspace(10, len(pos), 12).astype(int)):
        sub = pos[order[:k]]
        Rg.append(np.sqrt(np.mean(np.sum((sub - sub.mean(0)) ** 2, 1)) + 3 / 5 * (d / 2) ** 2))
        Ns.append(k)
    slope = np.polyfit(np.log(Rg), np.log(Ns), 1)[0]
    return slope


# ----------------------------------------------------------- coupled dipoles
def dipole_polarizability(lam, d, eps_fn, n_med):
    """Polarizability from the Mie a1 coefficient (includes radiative damping)."""
    k = 2 * np.pi * n_med / lam
    x = k * d / 2
    m = np.sqrt(eps_fn(lam)) / n_med
    a, _ = mie_coeffs(m, x, nmax=1)
    return 1j * 3 * a[0] / (2 * k ** 3)          # in units where E_dip = k^2 G p


def cda_extinction(pos, lam_nm, d, eps_fn, n_med=1.33):
    """Orientation-averaged extinction cross section (nm^2) by CDA."""
    N = len(pos)
    lam = np.atleast_1d(lam_nm).astype(float)
    out = np.zeros(lam.size)
    R = pos[:, None, :] - pos[None, :, :]
    r = np.linalg.norm(R, axis=2)
    np.fill_diagonal(r, 1.0)
    rhat = R / r[..., None]
    I3 = np.eye(3)
    rr = rhat[..., :, None] * rhat[..., None, :]
    dirs = [(np.array([1, 0, 0.]), np.array([0, 0, 1.])), (np.array([0, 1, 0.]), np.array([0, 0, 1.])),
            (np.array([0, 1, 0.]), np.array([1, 0, 0.])), (np.array([0, 0, 1.]), np.array([1, 0, 0.])),
            (np.array([0, 0, 1.]), np.array([0, 1, 0.])), (np.array([1, 0, 0.]), np.array([0, 1, 0.]))]
    for i, L in enumerate(lam):
        k = 2 * np.pi * n_med / L
        alpha = dipole_polarizability(L, d, eps_fn, n_med)
        e = np.exp(1j * k * r) / r
        # Green tensor: G = e^{ikr}/r [ k^2 (I - rr) + (3rr - I)(1/r^2 - ik/r) ]
        G = e[..., None, None] * (k ** 2 * (I3 - rr) + (3 * rr - I3) * ((1 / r ** 2 - 1j * k / r)[..., None, None]))
        idx = np.arange(N)
        G[idx, idx] = 0
        M = np.eye(3 * N, dtype=complex) / alpha - G.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
        Minv = np.linalg.inv(M)
        cext = 0.0
        for e_pol, k_dir in dirs:
            phase = np.exp(1j * k * pos @ k_dir)
            E0 = (phase[:, None] * e_pol[None, :]).reshape(-1)
            P = Minv @ E0
            cext += 4 * np.pi * k * np.imag(np.vdot(E0, P))
        out[i] = cext / len(dirs)
    return out
