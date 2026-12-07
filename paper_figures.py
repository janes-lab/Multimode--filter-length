"""
paper_figures.py  --  recreate the graphs of Roy_manuscript_v3 in one script.

Needs only numpy, scipy and matplotlib (no QuTiP). Run in Jupyter with
    %run paper_figures.py
or from a terminal with
    python paper_figures.py
Each figure is shown and saved as a PDF and PNG in the figures/ folder.

What each part does
  Fig. 1(b)  normal-mode frequencies of the chain, n = 1..8      (exact formula)
  Fig. 2(a)  exchange rate J vs n, exact numerics vs Eq. (3)     (computed here, ~10 s)
  Fig. 2(b)  best CZ fidelity vs n for each resonator Q          (saved simulation results)
  Fig. 3     gate pulses and populations for n = 2 and 3         (gate simulated here, ~1 min)
  Fig. 4     optimal chain length vs idle time, with/without echo (error budget from saved results)

Fig. 1(a) is a circuit drawing, not a graph, so it is not produced here.
The saved numbers in the DATA section come from results/scan_n*.json
(gate simulations, scan_gates.py) and results/zz_sensitivity.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.integrate import solve_ivp

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 9, "legend.fontsize": 7})

# ============================================================ PARAMETERS
NU_F = 7.169      # bare filter resonator frequency (GHz)
G_F = 0.118       # resonator-resonator coupling (GHz)
G_Q1F = 0.135     # qubit 1 - resonator 1 coupling (GHz)
G_Q2F = 0.144     # qubit 2 - resonator n coupling (GHz)
ALPHA = -0.200    # transmon anharmonicity (GHz), assumed
COLS = ["#14213D", "#1F72B8", "#6FA6D6", "#B7D3EC"]   # dark -> light

# ============================================================ DATA (saved results)
# Residual ZZ rate xi(n) in GHz at the nominal parking point (Table II, |xi|)
XI = {1: 3.175e-3, 2: 7.2005e-05, 3: 8.68921e-07, 4: 2.66192e-08,
      5: 2.905e-09, 6: 1.704e-10}
# Best calibrated CZ gate error (1 - average fidelity), T1 = T2 = 50 us,
# for each resonator quality (ramp re-optimised for each Q), n = 2..5
GATE_ERR = {
    "lossless":                     {2: 0.006861, 3: 0.003242, 4: 0.004739, 5: 0.005487},
    r"$Q_\mathrm{int}=10^6$":         {2: 0.007804, 3: 0.005528, 4: 0.008703, 5: 0.010660},
    r"$Q_\mathrm{int}=3\times10^5$":  {2: 0.009998, 3: 0.010825, 4: 0.017842, 5: 0.022432},
    r"$Q_\mathrm{int}=10^5$":         {2: 0.016218, 3: 0.024171, 4: 0.039571, 5: 0.054696},
}
# Calibrated gates used for Fig. 3: ramp time and plateau time (ns)
PULSE = {2: dict(t_ramp=22.3, t_plat=15.632311764481308),
         3: dict(t_ramp=65.0, t_plat=29.10709704782947)}


FIGDIR = __import__("pathlib").Path(__file__).resolve().parent / "figures"


def save(fig, name):
    FIGDIR.mkdir(exist_ok=True)
    fig.savefig(FIGDIR / (name + ".pdf")); fig.savefig(FIGDIR / (name + ".png"), dpi=200)
    plt.show()


def filter_modes(n):
    """Eq. (2): nu_k = nu_F + 2 g_F cos(k pi / (n + 1))."""
    k = np.arange(1, n + 1)
    return NU_F + 2 * G_F * np.cos(k * np.pi / (n + 1))


# ============================================================ FIG. 1(b)
def fig1b():
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.axhspan(-2 * G_F, 2 * G_F, color="0.92", lw=0)
    for n in range(1, 9):
        for m in filter_modes(n) - NU_F:
            ax.plot([n - 0.3, n + 0.3], [m, m], color=COLS[1], lw=2)
    ax.axhline(0, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel("number of filter modes $n$")
    ax.set_ylabel(r"$\nu_k-\nu_F$ (GHz)")
    ax.set_xticks(range(1, 9))
    fig.tight_layout(); save(fig, "fig1b_modes")


# ============================================================ FIG. 2(a)
def h_one_excitation(n, nu1, nu2):
    """One-excitation Hamiltonian: [qubit1, res_1 .. res_n, qubit2]."""
    H = np.zeros((n + 2, n + 2))
    H[0, 0], H[-1, -1] = nu1, nu2
    for i in range(1, n + 1):
        H[i, i] = NU_F
    H[0, 1] = H[1, 0] = G_Q1F
    H[-1, -2] = H[-2, -1] = G_Q2F
    for i in range(1, n):
        H[i, i + 1] = H[i + 1, i] = G_F
    return H


def qubit_gap(n, nu1, nu2):
    """Splitting of the two qubit-like eigenstates (largest qubit weight)."""
    w, v = np.linalg.eigh(h_one_excitation(n, nu1, nu2))
    qw = v[0, :] ** 2 + v[-1, :] ** 2
    i, j = np.argsort(qw)[-2:]
    return abs(w[i] - w[j])


def exchange_J(n, nu_q):
    """J = half the minimum gap, minimising over nu_Q2 (unequal Lamb shifts)."""
    d = nu_q - NU_F
    window = max(abs((G_Q2F**2 - G_Q1F**2) / d) * 4, 0.02)
    r = minimize_scalar(lambda x: qubit_gap(n, nu_q, x),
                        bounds=(nu_q - window, nu_q + window), method="bounded",
                        options={"xatol": 1e-13})
    return r.fun / 2


def fig2a():
    ns = np.arange(1, 9)
    gq2 = G_Q1F * G_Q2F
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for D, c in zip((0.300, 0.450, 0.600, 0.800), COLS[::-1]):
        J = [exchange_J(n, NU_F - D) * 1e6 for n in ns]                  # kHz
        Ja = [gq2 / G_F * (G_F / D) ** n * 1e6 for n in ns]              # Eq. (3)
        ax.semilogy(ns, J, "o-", color=c, ms=4, lw=1.5, label=rf"$\Delta={D*1e3:.0f}$ MHz")
        ax.semilogy(ns, Ja, "--", color="0.6", lw=0.9)
    ax.set_xlabel("number of filter modes $n$")
    ax.set_ylabel("off-resonant $J$ (kHz)")
    ax.legend(frameon=False, loc="lower left")
    ax.text(0.97, 0.95, "solid: exact\ndashed: Eq. (3)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7)
    fig.tight_layout(); save(fig, "fig2a_J")


# ============================================================ FIG. 2(b)
def fig2b():
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for (lab, err), c in zip(GATE_ERR.items(), COLS):
        ns = sorted(err)
        ax.plot(ns, [100 * (1 - err[n]) for n in ns], "o-", color=c, lw=1.6, ms=5, label=lab)
    ax.set_xticks(range(2, 6))
    ax.set_xlabel("number of filter modes $n$")
    ax.set_ylabel(r"average CZ fidelity $\bar F$ (%)")
    ax.legend(frameon=False, loc="lower left"); ax.grid(alpha=.25, lw=.5)
    fig.tight_layout(); save(fig, "fig2b_fidelity")


# ============================================================ FIG. 3 (gate simulation)
def basis_le2(ns):
    """All occupation tuples of ns sites with total excitation <= 2."""
    cfg = [tuple([0] * ns)]
    for i in range(ns):
        c = [0] * ns; c[i] = 1; cfg.append(tuple(c))
    for i in range(ns):
        c = [0] * ns; c[i] = 2; cfg.append(tuple(c))
    for i in range(ns):
        for j in range(i + 1, ns):
            c = [0] * ns; c[i] = c[j] = 1; cfg.append(tuple(c))
    return cfg


def static_hamiltonian(n):
    """Eq. (1) in the <=2-excitation basis, rotating frame at NU_F (GHz)."""
    ns = n + 2
    B = basis_le2(ns); idx = {s: i for i, s in enumerate(B)}; dim = len(B)

    def hop(i, j):                     # a_i^dag a_j, built directly
        M = np.zeros((dim, dim))
        for s in B:
            if s[j]:
                t = list(s); amp = np.sqrt(t[j]); t[j] -= 1
                amp *= np.sqrt(t[i] + 1); t[i] += 1
                if tuple(t) in idx:
                    M[idx[tuple(t)], idx[s]] += amp
        return M

    occ = np.array(B, float)
    H0 = np.diag(0.5 * ALPHA * (occ[:, 0] * (occ[:, 0] - 1) + occ[:, -1] * (occ[:, -1] - 1)))
    for i in range(n - 1):
        H0 += G_F * (hop(1 + i, 2 + i) + hop(2 + i, 1 + i))
    H0 += G_Q1F * (hop(1, 0) + hop(0, 1)) + G_Q2F * (hop(ns - 2, ns - 1) + hop(ns - 1, ns - 2))
    comp = [idx[(q1,) + (0,) * n + (q2,)] for q1, q2 in ((0, 0), (1, 0), (0, 1), (1, 1))]
    return H0, occ, comp


def ramp_profile(t_ramp, nu_a, nu_b, modes, steps=2000, depth=0.85, w=0.094):
    """Crossing-aware ramp: slow near each filter mode, fast between them."""
    def speed(x):
        return max(1 - depth * max(np.exp(-0.5 * ((x - m) / w) ** 2) for m in modes), 0.05)

    def run(v0):
        dt, x, out = t_ramp / steps, nu_a, [nu_a]
        for _ in range(steps):
            k1 = v0 * speed(x); k2 = v0 * speed(x + .5 * dt * k1)
            k3 = v0 * speed(x + .5 * dt * k2); k4 = v0 * speed(x + dt * k3)
            x += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out.append(x)
        return np.array(out)

    lo, hi = 0.0, 50 * (nu_b - nu_a) / t_ramp
    for _ in range(50):
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if run(mid)[-1] < nu_b else (lo, mid)
    tu, vu = np.linspace(0, t_ramp, steps + 1), run(.5 * (lo + hi))
    x = tu / t_ramp; f = 0.15        # soft start and stop
    env = np.where(x < f, 0.5 - 0.5 * np.cos(np.pi * x / f),
                   np.where(x > 1 - f, 0.5 - 0.5 * np.cos(np.pi * (1 - x) / f), 1.0))
    tau = np.concatenate([[0], np.cumsum(0.5 * (env[1:] + env[:-1]) * np.diff(x))])
    return tu, np.interp(tau / tau[-1], x, vu)


def gate_schedule(n, t_ramp, t_plat, t2r=30 / (2 * np.pi), delta=0.30):
    nu1_lo, nu1_hi, nu2_idle = NU_F - 0.60, NU_F + 0.40, NU_F - 0.65
    nu2_close = min(filter_modes(n)) - delta
    tu, vu = ramp_profile(t_ramp, nu1_lo, nu1_hi, filter_modes(n))
    t_int = 2 * t2r + t_plat; T = 2 * t_ramp + t_int

    def nu1(t):
        if t < t_ramp: return np.interp(t, tu, vu)
        if t < t_ramp + t_int: return nu1_hi
        return np.interp(t - t_ramp - t_int, tu, vu[::-1])

    def nu2(t):
        tau = t - t_ramp
        if tau <= 0 or tau >= t_int: return nu2_idle
        if tau < t2r: s = 0.5 - 0.5 * np.cos(np.pi * tau / t2r)
        elif tau < t2r + t_plat: s = 1.0
        else: s = 0.5 - 0.5 * np.cos(np.pi * (t_int - tau) / t2r)
        return nu2_idle + (nu2_close - nu2_idle) * s

    bounds = sorted({0, t_ramp, t_ramp + t2r, t_ramp + t2r + t_plat, t_ramp + t_int, T})
    return nu1, nu2, T, bounds


def fig3():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.0), sharex="col",
                            gridspec_kw=dict(height_ratios=[1, 1.25]))
    for col, n in enumerate((2, 3)):
        H0, occ, comp = static_hamiltonian(n)
        nu1, nu2, T, bounds = gate_schedule(n, **PULSE[n])
        dim = H0.shape[0]
        n1, n2 = occ[:, 0], occ[:, -1]
        # dressed computational states at the idle point
        w, v = np.linalg.eigh(H0 + np.diag((nu1(0) - NU_F) * n1 + (nu2(0) - NU_F) * n2))
        D, used = [], set()
        for ci in comp:
            k = next(k for k in np.argsort(np.abs(v[ci]) ** 2)[::-1] if k not in used)
            used.add(k); D.append(v[:, k])
        D = np.array(D)
        # time evolution, angular frequencies 2*pi*nu (the corrected units)
        def rhs(t, y):
            H = H0 + np.diag((nu1(t) - NU_F) * n1 + (nu2(t) - NU_F) * n2)
            return (-1j * 2 * np.pi * H @ y.reshape(dim, 2)).ravel()
        tt = np.linspace(0, T, 1500); y = D[[1, 3]].T.astype(complex).ravel(); Ys = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            te = tt[(tt >= a) & (tt <= b)]
            s = solve_ivp(rhs, (a, b), y, method="DOP853", rtol=1e-9, atol=1e-10,
                          t_eval=te if len(te) else None)
            if len(te): Ys.append(s.y)
            y = s.y[:, -1]
        P = np.abs(np.concatenate(Ys, axis=1).reshape(dim, 2, -1)) ** 2
        tY = tt[:P.shape[2]]
        q1 = (n1[:, None, None] * P).sum(0)
        ph = (occ[:, 1:-1].sum(1)[:, None, None] * P).sum(0)
        q2 = (n2[:, None, None] * P).sum(0)

        ax = axs[0, col]
        ax.plot(tt, [nu1(t) - NU_F for t in tt], color="#1F72B8", lw=1.6, label=r"$\nu_{Q_1}-\nu_F$")
        ax.plot(tt, [nu2(t) - NU_F for t in tt], color="#C0392B", lw=1.6, label=r"$\nu_{Q_2}-\nu_F$")
        for m in filter_modes(n): ax.axhline(m - NU_F, color="0.6", ls=":", lw=0.8)
        ax.set_ylabel("frequency (GHz)"); ax.set_title(f"$n={n}$, $T_g={T:.0f}$ ns", fontsize=9)
        if col == 0: ax.legend(frameon=False, loc="upper right")
        ax = axs[1, col]
        ax.plot(tY, q1[0], color="#1F72B8", lw=1.5, label=r"$Q_1$ excitation")
        ax.plot(tY, ph[0], color="#2E8B57", lw=1.5, label="photons in filter")
        ax.plot(tY, q2[1], color="#C0392B", lw=1.2, ls="--", label=r"$Q_2$ excitation ($|ee\rangle$ input)")
        ax.set_xlabel("time (ns)"); ax.set_ylabel("population"); ax.set_ylim(-0.05, 1.1)
        if col == 0: ax.legend(frameon=False, loc="center right", fontsize=6.5)
    for ax, l in zip(axs.flat, "abcd"):
        ax.text(-0.16, 1.02, f"({l})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout(); save(fig, "fig3_pulses")


# ============================================================ FIG. 4 (error budget)
def idle_error(xi, t):
    """6(1 - cos phi)/20 with phi = min(2 pi 4 xi t, pi)  (Eq. 7, second term)."""
    return 6 * (1 - np.cos(np.minimum(2 * np.pi * 4 * xi * t, np.pi))) / 20


def best_n(err, t, eta, eps_pulse=1e-4):
    """Chain length with the lowest total error per cycle; the echo leaves eta of xi."""
    ns = sorted(err)
    tot = [err[n] + min(idle_error(XI[n], t), idle_error(eta * XI[n], t) + 2 * eps_pulse) for n in ns]
    return ns[int(np.argmin(tot))]


def fig4():
    tg = np.geomspace(10, 1e6, 3000)
    r, A, K = 0.0424, 1.881e-2, 9.6 * np.pi**2       # xi(n) = A r^n fit; small-angle idle-error factor
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    # (a) no echo: full model (staircases, circles at crossovers) vs closed-form law (dashed)
    ax = axs[0]; ax.axvspan(1e2, 1e4, color="0.93", lw=0, zorder=0)
    for (lab, err), c, off in zip(GATE_ERR.items(), COLS, (0.09, 0.03, -0.03, -0.09)):
        b = np.array([best_n(err, t, 1.0) for t in tg])
        ax.semilogx(tg, b + off, color=c, lw=1.0, drawstyle="steps-post")
        ch = np.where(np.diff(b))[0]
        ax.plot(tg[ch + 1], (b[ch] + b[ch + 1]) / 2, "o", ms=4.5, mfc="white", mec=c, mew=1.3, zorder=5)
        ns = np.array(sorted(err)); de = np.polyfit(ns, [err[n] for n in ns], 1)[0]   # gate-error cost per resonator
        if de > 0:
            t0 = np.sqrt(de / (2 * np.log(1 / r) * K * A**2))                       # Eq. (8)
            ax.semilogx(tg, np.log(tg / t0) / np.log(1 / r), color=c, lw=1.8, ls="--",
                        label=lab + f" ($t_0$={t0:.2g} ns)")
        else:
            ax.plot([], [], color=c, lw=1.0, label=lab + " (no law)")
    ax.set_ylim(1.6, 5.6); ax.set_xlim(10, 1e6); ax.set_yticks([2, 3, 4, 5])
    ax.legend(frameon=False, loc="upper left", fontsize=6.3)
    ax.text(0.97, 0.05, "no echo", transform=ax.transAxes, ha="right", fontsize=7.5)
    # (b) echo leaving 1% of ZZ
    ax = axs[1]; ax.axvspan(1e2, 1e4, color="0.93", lw=0, zorder=0)
    for (lab, err), c, off in zip(GATE_ERR.items(), COLS, (0.09, 0.03, -0.03, -0.09)):
        ax.semilogx(tg, [best_n(err, t, 0.01) + off for t in tg], color=c, lw=1.8,
                    drawstyle="steps-post", label=lab)
    ax.set_yticks([2, 3, 4, 5]); ax.set_ylim(1.7, 5.3); ax.set_xlim(10, 1e6)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.97, 0.05, "echo leaves 1% of ZZ", transform=ax.transAxes, ha="right", fontsize=7.5)
    for ax, l in zip(axs, "ab"):
        ax.set_xlabel("idle time per gate cycle (ns)"); ax.set_ylabel("optimal chain length $n^*$")
        ax.text(-0.13, 1.0, f"({l})", transform=ax.transAxes, fontweight="bold")
        ax.grid(alpha=.25, which="both", lw=.4)
    fig.tight_layout(); save(fig, "fig4_optimal_length")
    for lab, err in GATE_ERR.items():
        for eta in (1.0, 0.01):
            b = np.array([best_n(err, t, eta) for t in tg]); ch = np.where(np.diff(b))[0]
            print(f"{lab:32s} eta={eta:<5} starts at n={b[0]}, switches:",
                  [(f"{tg[i+1]:.0f} ns", int(b[i]), int(b[i + 1])) for i in ch])


# ============================================================ RUN
if __name__ == "__main__":
    fig1b()
    fig2a()
    fig2b()
    fig3()      # about a minute: simulates the n = 2 and n = 3 gates
    fig4()
