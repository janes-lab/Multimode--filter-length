"""
mmgate.py -- core model for the calibrated CZ gate through a multimode filter.

Contents
  System          Eq. (1) of the paper in the <=2-excitation basis (rotating frame at nu_F).
                  Because H conserves excitation number, this equals projecting the
                  full tensor Hamiltonian onto that subspace.
  Schedule        qubit-1 crossing-aware ramp (slow near each filter mode, soft start/stop)
                  and the qubit-2 raised-cosine excursion.
  Gate            noise-free gate matrix and noisy average CZ fidelity (Nielsen formula,
                  16 Pauli inputs), with T1/T2 of both transmons and optional internal
                  resonator loss kappa = 2*pi*nu_F/Q_int.
  phase_calibrated  tunes the plateau until the conditional phase equals pi.
  xi_static       residual ZZ rate xi (GHz) from the dressed eigenenergies.

Units: frequencies in GHz, times in ns, h = 1. The Schrodinger equation uses angular
frequencies 2*pi*nu (Gate(..., omega=2*np.pi), the default). omega=1.0 reproduces an
earlier version of this calculation that omitted the 2*pi; see check_units.py.
Needs numpy and scipy only.
"""
import itertools
import numpy as np
from scipy.integrate import solve_ivp

NU_F, G_F, G_Q1F, G_Q2F = 7.169, 0.118, 0.135, 0.144
COMP = [(0, 0), (1, 0), (0, 1), (1, 1)]  # gg, eg, ge, ee


def filter_modes(n, nu_F=NU_F, g_F=G_F):
    k = np.arange(1, n + 1)
    return nu_F + 2 * g_F * np.cos(k * np.pi / (n + 1))


# ---------------------------------------------------------------- basis / H
def enumerate_basis(ns, max_exc=2):
    cfg = [tuple([0] * ns)]
    for i in range(ns):
        c = [0] * ns; c[i] = 1; cfg.append(tuple(c))
    for i in range(ns):
        c = [0] * ns; c[i] = 2; cfg.append(tuple(c))
    for i in range(ns):
        for j in range(i + 1, ns):
            c = [0] * ns; c[i] = 1; c[j] = 1; cfg.append(tuple(c))
    return cfg


class System:
    """Static pieces in the <=2-excitation basis, rotating frame at NU_F."""

    def __init__(self, n, alpha=-0.200, g1=G_Q1F, g2=G_Q2F, g_F=G_F):
        self.n = n
        ns = n + 2
        self.basis = enumerate_basis(ns)
        self.dim = len(self.basis)
        self.idx = {s: i for i, s in enumerate(self.basis)}
        dim = self.dim

        def lower(site):
            M = np.zeros((dim, dim))
            for s in self.basis:
                k = s[site]
                if k:
                    t = list(s); t[site] -= 1
                    M[self.idx[tuple(t)], self.idx[s]] = np.sqrt(k)
            return M

        def hop(i, j):  # a_i^dag a_j, built directly (no truncated products)
            M = np.zeros((dim, dim))
            for s in self.basis:
                if s[j] == 0:
                    continue
                t = list(s); amp = np.sqrt(t[j]); t[j] -= 1
                amp *= np.sqrt(t[i] + 1); t[i] += 1
                t = tuple(t)
                if t in self.idx:
                    M[self.idx[t], self.idx[s]] += amp
            return M

        occ = np.array(self.basis, dtype=float)  # (dim, ns)
        self.b1 = lower(0)
        self.b2 = lower(ns - 1)
        self.a = [lower(1 + i) for i in range(n)]
        self.n1 = np.diag(occ[:, 0])
        self.n2 = np.diag(occ[:, -1])
        anh = 0.5 * alpha * (occ[:, 0] * (occ[:, 0] - 1) + occ[:, -1] * (occ[:, -1] - 1))
        H0 = np.diag(anh).astype(float)  # filter on-site energy 0 in rotating frame
        for i in range(n - 1):
            H0 += g_F * (hop(1 + i, 2 + i) + hop(2 + i, 1 + i))
        H0 += g1 * (hop(1, 0) + hop(0, 1))
        H0 += g2 * (hop(ns - 2, ns - 1) + hop(ns - 1, ns - 2))
        self.H0 = H0
        self.comp_idx = [self.idx[(q1,) + (0,) * n + (q2,)] for q1, q2 in COMP]


# ---------------------------------------------------------------- schedule
def raised_cos(x):
    x = np.clip(x, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def speed(nu, modes, depth=0.85, w_strong=0.094):
    slow = 1 - depth * max(np.exp(-0.5 * ((nu - m) / w_strong) ** 2) for m in modes)
    return max(slow, 0.05)


def ramp_profile(t_ramp, nu_a, nu_b, modes, n_steps=2000, depth=0.85, w_strong=0.094):
    def run(v0):
        dt, nu, out = t_ramp / n_steps, nu_a, [nu_a]
        f = lambda x: v0 * speed(x, modes, depth, w_strong)
        for _ in range(n_steps):
            k1 = f(nu); k2 = f(nu + .5 * dt * k1); k3 = f(nu + .5 * dt * k2); k4 = f(nu + dt * k3)
            nu += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out.append(nu)
        return np.array(out)
    lo, hi = 0.0, 50 * (nu_b - nu_a) / t_ramp
    for _ in range(50):
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if run(mid)[-1] < nu_b else (lo, mid)
    return np.linspace(0, t_ramp, n_steps + 1), run(.5 * (lo + hi))


_ramp_cache = {}


class Schedule:
    def __init__(self, n, t_ramp, t2r, t_plat, nu2_close, nu1_low, nu1_high, nu2_idle,
                 depth=0.85, w_strong=0.094):
        key = (n, t_ramp, nu1_low, nu1_high, depth, w_strong)
        if key not in _ramp_cache:
            modes = filter_modes(n)
            tu, vu = ramp_profile(t_ramp, nu1_low, nu1_high, modes, depth=depth, w_strong=w_strong)
            x = tu / t_ramp; f = 0.15
            env = np.where(x < f, 0.5 - 0.5 * np.cos(np.pi * x / f),
                           np.where(x > 1 - f, 0.5 - 0.5 * np.cos(np.pi * (1 - x) / f), 1.0))
            tau = np.concatenate([[0], np.cumsum(0.5 * (env[1:] + env[:-1]) * np.diff(x))])
            tau /= tau[-1]
            vu = np.interp(tau, x, vu)
            _ramp_cache[key] = (tu, vu)
        self.tu, self.vu = _ramp_cache[key]
        self.vd = self.vu[::-1]
        self.t_ramp, self.t2r, self.t_plat = t_ramp, t2r, t_plat
        self.nu2_close, self.nu1_high, self.nu2_idle = nu2_close, nu1_high, nu2_idle
        self.nu1_low = nu1_low
        self.t_int = 2 * t2r + t_plat
        self.T = 2 * t_ramp + self.t_int

    def nu1(self, t):
        if t < self.t_ramp:
            return np.interp(t, self.tu, self.vu)
        if t < self.t_ramp + self.t_int:
            return self.nu1_high
        return np.interp(t - self.t_ramp - self.t_int, self.tu, self.vd)

    def nu2(self, t):
        tau = t - self.t_ramp
        if tau <= 0 or tau >= self.t_int:
            return self.nu2_idle
        if tau < self.t2r:
            s = raised_cos(tau / self.t2r)
        elif tau < self.t2r + self.t_plat:
            s = 1.0
        else:
            s = raised_cos((self.t_int - tau) / self.t2r)
        return self.nu2_idle + (self.nu2_close - self.nu2_idle) * s


# ---------------------------------------------------------------- dynamics
class Gate:
    def __init__(self, n, omega=2 * np.pi, alpha=-0.200, nu1_low=None, nu2_idle=None,
                 nu1_high=None, rtol=1e-9, atol=1e-10):
        self.sys = System(n, alpha=alpha)
        self.n, self.omega, self.alpha = n, omega, alpha
        self.nu1_low = NU_F - 0.60 if nu1_low is None else nu1_low
        self.nu2_idle = NU_F - 0.65 if nu2_idle is None else nu2_idle
        self.nu1_high = NU_F + 0.40 if nu1_high is None else nu1_high
        self.rtol, self.atol = rtol, atol
        S = self.sys
        Hidle = S.H0 + (self.nu1_low - NU_F) * S.n1 + (self.nu2_idle - NU_F) * S.n2
        w, v = np.linalg.eigh(Hidle)
        states, used = [], set()
        for ci in S.comp_idx:
            order = np.argsort(np.abs(v[ci, :]) ** 2)[::-1]
            k = next(k for k in order if k not in used)
            used.add(k); states.append(v[:, k])
        self.D = np.array(states)  # (4, dim) real

    def sched(self, t_ramp, t2r, t_plat, nu2_close, **kw):
        return Schedule(self.n, t_ramp, t2r, t_plat, nu2_close, self.nu1_low,
                        self.nu1_high, self.nu2_idle, **kw)

    def H(self, sc, t):
        S = self.sys
        d1 = sc.nu1(t) - NU_F; d2 = sc.nu2(t) - NU_F
        H = S.H0.copy()
        H[np.diag_indices_from(H)] += d1 * np.diag(S.n1) + d2 * np.diag(S.n2)
        return self.omega * H

    def _segments(self, sc):
        # integrate piecewise so kinks in the schedule are step boundaries
        b = sorted({0.0, sc.t_ramp, sc.t_ramp + sc.t2r, sc.t_ramp + sc.t2r + sc.t_plat,
                    sc.t_ramp + sc.t_int, sc.T})
        return [(b[i], b[i + 1]) for i in range(len(b) - 1) if b[i + 1] > b[i]]

    def gate_matrix(self, sc):
        dim = self.sys.dim
        Psi = self.D.T.astype(complex)  # (dim, 4)
        f = lambda t, y: (-1j * self.H(sc, t) @ y.reshape(dim, 4)).ravel()
        y = Psi.ravel()
        for a, b in self._segments(sc):
            y = solve_ivp(f, (a, b), y, method="DOP853", rtol=self.rtol, atol=self.atol).y[:, -1]
        Psi = y.reshape(dim, 4)
        return self.D.conj() @ Psi

    def noisy_fidelity(self, sc, V, T1=50000.0, T2=50000.0, Q_res=None, T1_res=None):
        """Average CZ fidelity (Nielsen), same construction as cz_fidelity_noisy."""
        S, dim = self.sys, self.sys.dim
        T1a, T1b = (T1, T1) if np.isscalar(T1) else T1
        T2a, T2b = (T2, T2) if np.isscalar(T2) else T2
        L = [np.sqrt(1 / T1a) * S.b1, np.sqrt(1 / T1b) * S.b2]
        for T1x, T2x, nop in ((T1a, T2a, S.n1), (T1b, T2b, S.n2)):
            g = 1 / T2x - 1 / (2 * T1x)
            if g > 0:
                L.append(np.sqrt(g) * nop)
        if Q_res is not None:
            kappa = 2 * np.pi * NU_F / Q_res  # 1/ns
            L += [np.sqrt(kappa) * a for a in S.a]
        if T1_res is not None:
            L += [np.sqrt(1 / T1_res) * a for a in S.a]
        L = [l.astype(complex) for l in L]
        Ld = [l.conj().T for l in L]
        LdL = sum(ld @ l for ld, l in zip(Ld, L))
        Ps = paulis()
        D = self.D.astype(complex)
        rho0 = np.array([D.T @ P @ D.conj() for P in Ps])  # (16, dim, dim)

        def f(t, y):
            r = y.reshape(16, dim, dim)
            Heff = self.H(sc, t) - 0.5j * LdL
            out = -1j * (Heff @ r - r @ Heff.conj().T)
            for l, ld in zip(L, Ld):
                out += l @ r @ ld
            return out.ravel()

        y = rho0.ravel()
        for a, b in self._segments(sc):
            y = solve_ivp(f, (a, b), y, method="DOP853", rtol=1e-8, atol=1e-10).y[:, -1]
        R = y.reshape(16, dim, dim)
        total = 0.0
        for P, Rk in zip(Ps, R):
            EP = D.conj() @ Rk @ D.T
            total += np.trace(V @ P @ V.conj().T @ EP).real
        return (total + 16) / 80


def cz_target(U):
    a, b, c = np.angle(U[0, 0]), np.angle(U[1, 1]), np.angle(U[2, 2])
    return np.diag(np.exp(1j * np.array([a, b, c, b + c - a + np.pi])))


def diagnostics(U):
    leak = 1 - np.mean(np.sum(np.abs(U) ** 2, axis=0))
    d = np.angle(np.diag(U))
    cph = (d[3] + d[0] - d[1] - d[2]) % (2 * np.pi)
    M = cz_target(U).conj().T @ U
    F_coh = (np.trace(M @ M.conj().T).real + abs(np.trace(M)) ** 2) / 20
    return dict(leak=leak, cphase=cph, F_coh=F_coh)


def paulis():
    I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
    order = [0, 2, 1, 3]
    return [np.kron(a, b)[np.ix_(order, order)].astype(complex)
            for a, b in itertools.product([I, X, Y, Z], [I, X, Y, Z])]


def phase_calibrated(G, t_ramp, t2r, nu2_close, h=2.0, **kw):
    """Same secant calibration as tune_gate.phase_calibrated."""
    ph = lambda tp: diagnostics(G.gate_matrix(G.sched(t_ramp, t2r, tp, nu2_close, **kw)))["cphase"]
    p0, p1 = ph(0.0), ph(h)
    rate = ((p1 - p0 + np.pi) % (2 * np.pi) - np.pi) / h
    if abs(rate) < 1e-6:
        return None
    t_plat = ((np.pi - p0) / rate) % (2 * np.pi / abs(rate))
    t_prev = e_prev = None
    for _ in range(8):
        err = (ph(t_plat) - np.pi + np.pi) % (2 * np.pi) - np.pi
        if abs(err) < 0.003 * np.pi:
            break
        if t_prev is not None and abs(err - e_prev) > 1e-9:
            rate = (err - e_prev) / (t_plat - t_prev)
        t_prev, e_prev = t_plat, err
        t_plat = max(t_plat - err / rate, 0.0)
    sc = G.sched(t_ramp, t2r, t_plat, nu2_close, **kw)
    U = G.gate_matrix(sc)
    return dict(t_plat=t_plat, T=sc.T, U=U, sched=sc, **diagnostics(U))


def xi_static(n, alpha=-0.200, nu1=NU_F - 0.60, nu2=NU_F - 0.65):
    """Residual ZZ rate xi (GHz), same dressed-state assignment as module4_optimal_n."""
    S = System(n, alpha=alpha)
    H = S.H0 + (nu1 - NU_F) * S.n1 + (nu2 - NU_F) * S.n2
    w, v = np.linalg.eigh(H)
    E = {}
    for (q1, q2), ci in zip(COMP, S.comp_idx):
        E[(q1, q2)] = w[int(np.argmax(np.abs(v[ci, :]) ** 2))]
    return (E[(1, 1)] + E[(0, 0)] - E[(1, 0)] - E[(0, 1)]) / 4.0
