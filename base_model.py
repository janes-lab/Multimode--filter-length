"""
Multimode cavity QED: scaling the filter length
================================================

Numerical study extending the architecture of

    D. C. McKay, R. Naik, P. Reinhold, L. S. Bishop, D. I. Schuster,
    "High-Contrast Qubit Interactions Using Multimode Cavity QED",
    Phys. Rev. Lett. 114, 080501 (2015).

Two transmon qubits are coupled through a chain of n identical LC
resonators.  The paper builds and measures n = 3.  This script
generalises the Hamiltonian to arbitrary n, validates against the
published n = 3 numbers, and then asks what happens for longer chains.

Structure
---------
  Part 0  Parameters from the paper
  Part 1  Hamiltonians (full tensor space + single-excitation subspace)
  Part 2  VALIDATION against published n = 3 results
  Part 3  Scaling study: off-rate J and c-phase rate xi vs n
  Part 4  Cost side: photon-loading (Landau-Zener) time vs n
  Part 5  Contrast-vs-speed map -> the central result

Conventions
-----------
  h = 1 throughout, so all "energies" are frequencies in GHz.
  Time is in nanoseconds; note 1 GHz * 1 ns = 1 radian/(2*pi), so
  angular frequencies carry an explicit 2*pi in the dynamics section.

Author:  Janemaria Roy
"""

import numpy as np
import matplotlib.pyplot as plt
from qutip import Qobj, basis, destroy, qeye, tensor, sesolve

np.set_printoptions(precision=4, suppress=True)


# ----------------------------------------------------------------------
# PART 0 -- Device parameters (Table of fitted values, PRL 114, 080501)
# ----------------------------------------------------------------------

NU_F   = 7.169    # bare filter resonator frequency            [GHz]
G_F    = 0.118    # resonator-resonator coupling               [GHz]
G_Q1F  = 0.135    # qubit 1 -> resonator 1 coupling            [GHz]
G_Q2F  = 0.144    # qubit 2 -> resonator n coupling            [GHz]

T1_Q1  = 2360.0   # qubit 1 lifetime                            [ns]
T1_Q2  = 2140.0   # qubit 2 lifetime                            [ns]

N_PAPER = 3       # the chain length actually built in the paper


# ----------------------------------------------------------------------
# PART 1 -- Hamiltonians
# ----------------------------------------------------------------------

def filter_mode_frequencies(n, nu_F=NU_F, g_F=G_F):
    """
    Normal-mode frequencies of a chain of n identical resonators with
    nearest-neighbour coupling g_F.

    The chain Hamiltonian is a tridiagonal matrix whose eigenvalues are
    known in closed form:

        nu_k = nu_F + 2 g_F cos(k pi / (n + 1)),    k = 1 .. n

    For n = 3 this reduces to {nu_F - sqrt(2) g_F, nu_F, nu_F + sqrt(2) g_F},
    exactly the three "filter modes" quoted in the paper.
    """
    k = np.arange(1, n + 1)
    return nu_F + 2.0 * g_F * np.cos(k * np.pi / (n + 1))


def mode_participation(n):
    """
    Amplitude of each normal mode on the two *end* resonators of the chain.

    This is what decides whether a given filter mode couples to the qubits
    at all.  For the tridiagonal chain the eigenvectors are sine waves:

        v_k(j) = sqrt(2/(n+1)) sin(j k pi / (n+1)),   j = 1 .. n

    Returns (amp_first, amp_last), each of length n.  The paper's claim
    that "every filter mode has nonzero weight in the resonators at either
    end" is exactly the statement that these are all nonzero -- which this
    function lets you check for any n.
    """
    j = np.arange(1, n + 1)[:, None]      # resonator index
    k = np.arange(1, n + 1)[None, :]      # mode index
    V = np.sqrt(2.0 / (n + 1)) * np.sin(j * k * np.pi / (n + 1))
    return V[0, :], V[-1, :]              # first row, last row


def H_single_excitation(n, nu_Q1, nu_Q2,
                        nu_F=NU_F, g_F=G_F, g_Q1F=G_Q1F, g_Q2F=G_Q2F):
    """
    Hamiltonian restricted to the ONE-excitation subspace.

    Basis ordering:  [ qubit1 , resonator_1 , ... , resonator_n , qubit2 ]
    so the matrix is (n + 2) x (n + 2).

    The full Hamiltonian [Eq. (1) of the paper] conserves total excitation
    number, so for extracting the exchange rate J -- which is a one-excitation
    quantity -- this tiny matrix is exact, not an approximation.  It is also
    what makes large n cheap: n = 20 is a 22 x 22 matrix.
    """
    dim = n + 2
    H = np.zeros((dim, dim))

    H[0, 0] = nu_Q1                       # qubit 1
    H[-1, -1] = nu_Q2                     # qubit 2
    for i in range(1, n + 1):             # resonators
        H[i, i] = nu_F

    H[0, 1] = H[1, 0] = g_Q1F             # qubit 1 <-> resonator 1
    H[-1, -2] = H[-2, -1] = g_Q2F         # qubit 2 <-> resonator n

    for i in range(1, n):                 # resonator chain
        H[i, i + 1] = H[i + 1, i] = g_F

    return H


ALPHA = -0.200    # transmon anharmonicity (E_12 - E_01)            [GHz]


def H_full(n, nu_Q1, nu_Q2, n_photons=3, n_levels=3, alpha=ALPHA,
           nu_F=NU_F, g_F=G_F, g_Q1F=G_Q1F, g_Q2F=G_Q2F):
    """
    Full tensor-product Hamiltonian, Eqs. (1)-(4) of the paper, with the
    qubits treated as multi-level TRANSMONS rather than two-level systems.

    Hilbert space:  transmon1 (x) res_1 (x) ... (x) res_n (x) transmon2
    Dimension:      n_levels * n_photons^n * n_levels

    Why n_levels = 3 and not 2
    --------------------------
    A two-level model does produce a nonzero ZZ shift -- qubit saturation
    is itself a nonlinearity -- but it gets the MAGNITUDE wrong, by roughly
    a factor of 5 at n = 3 (see convergence_check()).  A real transmon has
    a second nonlinearity, the anharmonicity alpha, and the two contribute
    with opposite sign and partially cancel.  Dropping the |f> level keeps
    only one of them.  The paper points at this when it notes that "the
    full transmon-photon interaction exploited for this gate is discussed
    in Ref. [23]".

    So: 2 levels is fine for the one-excitation physics (J), where it is
    exact and fast, but xi needs at least 3 levels.  Convergence is reached
    at n_levels = 3, n_photons = 3 -- verified, not assumed.

    Transmon Hamiltonian:  nu b^dag b + (alpha/2) b^dag b^dag b b
    Coupling uses the full ladder operator b, so the |e>-|f> coupling is
    automatically sqrt(2) larger than |g>-|e>, as it should be.
    """
    dims = [n_levels] + [n_photons] * n + [n_levels]
    N = len(dims)

    def op(local, site):
        ops = [qeye(d) for d in dims]
        ops[site] = local
        return tensor(ops)

    b1 = op(destroy(n_levels), 0)         # transmon 1 lowering
    b2 = op(destroy(n_levels), N - 1)     # transmon 2 lowering
    a = [op(destroy(n_photons), 1 + i) for i in range(n)]

    # H_Q : Duffing oscillators
    H = nu_Q1 * b1.dag() * b1 + nu_Q2 * b2.dag() * b2
    if n_levels > 2:
        H += (alpha / 2.0) * (b1.dag() * b1.dag() * b1 * b1
                              + b2.dag() * b2.dag() * b2 * b2)

    # H_F : on-site energies + nearest-neighbour hopping
    for i in range(n):
        H += nu_F * a[i].dag() * a[i]
    for i in range(n - 1):
        H += g_F * (a[i].dag() * a[i + 1] + a[i + 1].dag() * a[i])

    # H_Q-F : transmons couple only to the two ends of the chain
    H += g_Q1F * (a[0].dag() * b1 + a[0] * b1.dag())
    H += g_Q2F * (a[-1].dag() * b2 + a[-1] * b2.dag())

    return H, b1, b2, a


# ----------------------------------------------------------------------
# PART 1b -- Extracting the two rates that matter
# ----------------------------------------------------------------------

def _qubit_like_gap(n, nu_Q1, nu_Q2, **kw):
    """Splitting between the two most qubit-like one-excitation eigenstates."""
    H = H_single_excitation(n, nu_Q1, nu_Q2, **kw)
    evals, evecs = np.linalg.eigh(H)
    qubit_weight = evecs[0, :] ** 2 + evecs[-1, :] ** 2
    idx = np.argsort(qubit_weight)[-2:]
    return abs(evals[idx[0]] - evals[idx[1]])


def exchange_rate_J(n, nu_Q, **kw):
    """
    Qubit-qubit exchange rate J, obtained the way the paper measures it:
    from the MINIMUM gap of the qubit-qubit avoided crossing [Fig. 1(d)],
    where the splitting equals 2J.

    Important subtlety
    ------------------
    It is tempting to just set nu_Q1 = nu_Q2 = nu_Q and halve the splitting.
    That is WRONG here, because the two qubits have different couplings to
    the filter (g_Q1F = 135 MHz, g_Q2F = 144 MHz).  Each qubit is pushed by
    its own Lamb shift ~ g_Q^2 / Delta, and those shifts differ by

        (g_Q2F^2 - g_Q1F^2) / Delta  ~  4 MHz at Delta = 600 MHz.

    So at equal BARE frequencies the qubits are still ~4 MHz apart in
    DRESSED frequency, and the measured gap saturates at that offset instead
    of falling exponentially -- which would completely mask the effect this
    whole study is about.

    The fix is to tune qubit 2 to the true crossing point, i.e. minimise the
    gap over nu_Q2.  That is also exactly what the experiment does: the flux
    is swept until the avoided crossing is centred.
    """
    from scipy.optimize import minimize_scalar

    # the Lamb-shift mismatch sets the scale of the search window
    g1 = kw.get("g_Q1F", G_Q1F)
    g2 = kw.get("g_Q2F", G_Q2F)
    Delta = nu_Q - kw.get("nu_F", NU_F)
    offset = (g2 ** 2 - g1 ** 2) / Delta
    window = max(abs(offset) * 4, 0.02)          # GHz

    res = minimize_scalar(
        lambda x: _qubit_like_gap(n, nu_Q, x, **kw),
        bounds=(nu_Q - window, nu_Q + window),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return res.fun / 2.0


def J_analytic(n, nu_Q, nu_F=NU_F, g_F=G_F, g_Q=None):
    """
    Perturbative prediction, Eq. (6) of the paper:

        J  ~  (g_Q^2 / g_F) (g_F / Delta)^n

    This is the exponential suppression the whole architecture rests on.
    Part 3 tests it against the exact numerics above.
    """
    if g_Q is None:
        g_Q = np.sqrt(G_Q1F * G_Q2F)             # symmetric-device stand-in
    Delta = nu_Q - nu_F
    return (g_Q ** 2 / g_F) * (g_F / Delta) ** n


def cphase_rate_xi(n, nu_Q1, nu_Q2, n_photons=3, n_levels=3, **kw):
    """
    Controlled-phase (ZZ) rate xi, defined through Eq. (5):

        H  ...  + h xi sigma_z1 (x) sigma_z2

    so that   E_ee + E_gg - E_eg - E_ge = 4 xi.

    Computed exactly by identifying the four dressed eigenstates with the
    largest overlap onto the bare |gg>, |eg>, |ge>, |ee> states.

    Requires n_levels >= 3; see the H_full docstring for why a two-level
    model returns identically zero.
    """
    H, b1, b2, a = H_full(n, nu_Q1, nu_Q2, n_photons=n_photons,
                          n_levels=n_levels, **kw)
    evals, evecs = H.eigenstates()

    def bare(q1, q2):
        kets = ([basis(n_levels, q1)] + [basis(n_photons, 0)] * n
                + [basis(n_levels, q2)])
        return tensor(kets)

    def dressed_energy(q1, q2):
        target = bare(q1, q2)
        overlaps = [abs(target.overlap(v)) ** 2 for v in evecs]
        return evals[int(np.argmax(overlaps))]

    E_gg = dressed_energy(0, 0)
    E_eg = dressed_energy(1, 0)
    E_ge = dressed_energy(0, 1)
    E_ee = dressed_energy(1, 1)

    return (E_ee + E_gg - E_eg - E_ge) / 4.0


# ----------------------------------------------------------------------
# PART 2 -- VALIDATION against the published n = 3 device
# ----------------------------------------------------------------------

def validate():
    """
    Before extrapolating anywhere, reproduce what the paper measured.
    Three independent checks, each against a number printed in the PRL.
    """
    print("=" * 68)
    print("PART 2  --  VALIDATION AGAINST PUBLISHED n = 3 RESULTS")
    print("=" * 68)

    # --- Check 1: filter mode frequencies -----------------------------
    modes = filter_mode_frequencies(N_PAPER)
    expected = np.array([NU_F - np.sqrt(2) * G_F, NU_F, NU_F + np.sqrt(2) * G_F])
    print("\n[1] Filter normal modes (GHz)")
    print(f"    computed : {np.sort(modes)}")
    print(f"    paper    : {np.sort(expected)}")
    print(f"    max error: {np.max(np.abs(np.sort(modes) - np.sort(expected))):.2e} GHz")

    split = modes.max() - modes.min()
    print(f"    total splitting 2*sqrt(2)*g_F = {split * 1000:.1f} MHz")
    print(f"    (paper quotes sqrt(2)*g_F = 167 MHz as the max Stark shift)")

    # --- Check 2: every mode reaches both ends ------------------------
    first, last = mode_participation(N_PAPER)
    print("\n[2] Mode amplitude on the end resonators")
    print(f"    on resonator 1 : {first}")
    print(f"    on resonator n : {last}")
    print("    all nonzero -> every filter mode couples to both qubits,")
    print("    which is the 'multimode strong coupling' claim of the paper.")

    # --- Check 3: off rates --------------------------------------------
    # NOTE ON READING THE PAPER: the "off rate less than 10 kHz" quoted in
    # the text is the C-PHASE rate xi (the red curve of Fig. 2), NOT the
    # exchange rate J (the green curve).  At the same qubit frequency J is
    # about two orders of magnitude larger, ~1 MHz.  Comparing J against
    # 10 kHz would look like a factor-100 disagreement when in fact the
    # model is fine -- an easy trap.
    nu_test = NU_F - 0.600
    J_num = exchange_rate_J(N_PAPER, nu_test)
    xi_num = cphase_rate_xi(N_PAPER, nu_test, nu_test - 0.050)
    print("\n[3] Off-resonant rates at 600 MHz detuning")
    print(f"    J  (exact)        = {J_num * 1000:.3f} MHz")
    print(f"    J  (Eq. 6)        = {abs(J_analytic(N_PAPER, nu_test)) * 1000:.3f} MHz")
    print(f"    xi (exact, 50 MHz qubit-qubit detuning) = {abs(xi_num)*1e6:.2f} kHz")
    print("    paper: J ~ 1 MHz (Fig. 2 green), xi < 10 kHz (Fig. 2 red).")

    # --- Check 4: Fig. 2 curve ----------------------------------------
    print("\n[4] Reproducing Fig. 2 (J vs qubit frequency)")
    nu_scan = np.linspace(6.5, 7.0, 60)
    J_scan = np.array([exchange_rate_J(N_PAPER, v) for v in nu_scan])
    for v in (6.5, 6.7, 6.9, 6.95):
        j = exchange_rate_J(N_PAPER, v)
        print(f"    nu_Q = {v:.2f} GHz  ->  J = {j*1000:7.3f} MHz")
    print("    Compare against the red/green curves of Fig. 2: J rises from")
    print("    ~1 MHz at 6.5 GHz to tens of MHz as the filter is approached.")

    return nu_scan, J_scan


# ----------------------------------------------------------------------
# PART 3 -- Scaling study: does the exponential hold beyond n = 3?
# ----------------------------------------------------------------------

def scaling_study(n_values=(1, 2, 3, 4, 5, 6, 7, 8),
                  detunings_MHz=(300, 450, 600, 800)):
    """
    The central question of the proposal.

    Eq. (6) predicts J ~ (g_F/Delta)^n -- each extra resonator should buy
    another factor of (g_F/Delta) of isolation.  Here we test that against
    exact diagonalisation for chains the paper never built.
    """
    print("\n" + "=" * 68)
    print("PART 3  --  SCALING OF THE OFF-RATE WITH CHAIN LENGTH n")
    print("=" * 68)

    results = {}
    for D_MHz in detunings_MHz:
        nu_Q = NU_F - D_MHz / 1000.0
        J_exact, J_pert = [], []
        for n in n_values:
            J_exact.append(exchange_rate_J(n, nu_Q))
            J_pert.append(abs(J_analytic(n, nu_Q)))
        results[D_MHz] = (np.array(J_exact), np.array(J_pert))

        print(f"\n  Detuning Delta = {D_MHz} MHz   (g_F/Delta = {G_F*1000/D_MHz:.3f})")
        print(f"  {'n':>3} {'J exact [kHz]':>16} {'J Eq.(6) [kHz]':>16} {'ratio':>8}")
        for n, je, jp in zip(n_values, *results[D_MHz]):
            print(f"  {n:>3} {je*1e6:>16.4g} {jp*1e6:>16.4g} {je/jp:>8.2f}")

    return results


def cphase_scaling(n_values=(2, 3, 4, 5, 6), qubit_detune_MHz=50,
                   Delta_MHz=600):
    """
    The c-phase rate xi, computed exactly in the two-excitation sector.

    Eq. (6) says xi ~ 4 n J^2 / Delta.  Since J itself falls exponentially,
    xi should fall roughly like the square of that -- i.e. even faster.
    This is the 'off' rate that actually limits gate contrast.
    """
    print("\n" + "=" * 68)
    print("PART 3b --  C-PHASE RATE xi vs n  (exact, two-excitation sector)")
    print("=" * 68)
    print(f"\n  qubit 1 at Delta = {Delta_MHz} MHz below filter,")
    print(f"  qubit 2 detuned {qubit_detune_MHz} MHz below qubit 1")
    print(f"\n  {'n':>3} {'xi exact [kHz]':>16} {'xi = 4nJ^2/D [kHz]':>20}")

    nu_Q1 = NU_F - Delta_MHz / 1000.0
    nu_Q2 = nu_Q1 - qubit_detune_MHz / 1000.0

    xi_exact, xi_pert = [], []
    for n in n_values:
        xi = cphase_rate_xi(n, nu_Q1, nu_Q2)
        J = exchange_rate_J(n, (nu_Q1 + nu_Q2) / 2)
        Delta = (nu_Q1 + nu_Q2) / 2 - NU_F
        xi_p = 4 * n * J ** 2 / Delta
        xi_exact.append(xi)
        xi_pert.append(xi_p)
        print(f"  {n:>3} {abs(xi)*1e6:>16.4g} {abs(xi_p)*1e6:>20.4g}")

    return n_values, np.array(xi_exact), np.array(xi_pert)


def convergence_check(n=3, Delta_MHz=600, qubit_detune_MHz=50):
    """
    Truncation convergence -- run this before trusting any xi number.

    Two knobs are being truncated: how many photons each resonator may hold
    (n_photons) and how many transmon levels are kept (n_levels).  Neither
    is physical; both are numerical cutoffs, and a result that still moves
    when you raise them is not a result.

    n_photons = 2 turns the resonators into hard-core bosons and gets xi
    wrong by roughly a factor of 5; n_photons = 3 is converged.  Likewise
    n_levels = 2 is wrong by a similar factor; n_levels = 3 is converged.
    """
    print("\n" + "=" * 68)
    print("CONVERGENCE CHECK  (do this before trusting any xi)")
    print("=" * 68)

    nu_Q1 = NU_F - Delta_MHz / 1000.0
    nu_Q2 = nu_Q1 - qubit_detune_MHz / 1000.0

    print(f"\n  n = {n}, sweeping the photon cutoff:")
    for npho in (2, 3, 4, 5):
        xi = abs(cphase_rate_xi(n, nu_Q1, nu_Q2, n_photons=npho))
        print(f"    n_photons = {npho}  ->  xi = {xi*1e6:.6f} kHz")

    print(f"\n  n = {n}, sweeping the transmon level cutoff:")
    for nl in (2, 3, 4):
        xi = abs(cphase_rate_xi(n, nu_Q1, nu_Q2, n_photons=4, n_levels=nl))
        print(f"    n_levels  = {nl}  ->  xi = {xi*1e6:.6f} kHz")
    print("\n  Note the n_levels = 2 row: it is NOT zero, but it is wrong")
    print("  by ~5x.  Truncating the transmon to two levels removes the")
    print("  anharmonicity contribution, which partly cancels the qubit-")
    print("  saturation one.  Keeping only half a cancellation is worse")
    print("  than it looks -- always converge, never assume.")


# ----------------------------------------------------------------------
# PART 4 -- The cost: photon loading gets slower as the chain grows
# ----------------------------------------------------------------------

def photon_loading(n, t_ramp, nu_start=None, nu_end=None, n_steps=800,
                   nu_F=NU_F, g_F=G_F, g_Q1F=G_Q1F):
    """
    One-way Landau-Zener photon loading, in the one-excitation subspace.

    Qubit 1 starts excited, well below the filter, and its frequency is
    ramped LINEARLY up through the filter modes over time t_ramp.  We return
    the population still on the qubit at the TOP of the ramp.

    Measure at the top, not after a round trip
    ------------------------------------------
    An earlier version of this function ramped up, held, ramped back down,
    and measured at the end.  That number is not the loading efficiency --
    it is an interference fringe (this is exactly why Fig. 3(a) of the paper
    oscillates).  A fast diabatic ramp can return the excitation to the qubit
    and look identical to a slow adiabatic one that never left.  Measuring
    at the top of the ramp answers the question we actually care about:
    did the excitation end up in the filter?

    Small return value = successfully loaded.
    """
    if nu_start is None:
        nu_start = nu_F - 0.800
    if nu_end is None:
        nu_end = nu_F + 0.400

    # one-excitation subspace, qubit 2 spectator: [qubit1, r_1 ... r_n]
    dim = n + 1
    H_static = np.zeros((dim, dim))
    for i in range(1, n + 1):
        H_static[i, i] = nu_F
    H_static[0, 1] = H_static[1, 0] = g_Q1F
    for i in range(1, n):
        H_static[i, i + 1] = H_static[i + 1, i] = g_F

    P_q = np.zeros((dim, dim))
    P_q[0, 0] = 1.0

    # 2*pi converts GHz -> rad/ns
    H0 = Qobj(2 * np.pi * H_static)
    H1 = Qobj(2 * np.pi * P_q)

    tlist = np.linspace(0, t_ramp, n_steps)
    slope = (nu_end - nu_start) / t_ramp

    def coeff(t, **kwargs):
        return nu_start + slope * t

    # projector onto the LOWEST normal mode of the bare resonator chain
    chain = H_static[1:, 1:]
    w, v = np.linalg.eigh(chain)
    lowest = v[:, 0]                       # lowest-frequency normal mode
    vec = np.zeros(dim)
    vec[1:] = lowest
    P_low = np.outer(vec, vec)

    psi0 = basis(dim, 0)
    res = sesolve([H0, [H1, coeff]], psi0, tlist,
                  e_ops=[Qobj(P_q), Qobj(P_low)])
    return res.expect[0][-1], res.expect[1][-1]


def loading_time_vs_n(n_values=(2, 3, 4, 5, 6),
                      ramps=np.geomspace(1.0, 200.0, 30),
                      threshold=0.10):
    """
    For each chain length, find the shortest ramp that still transfers the
    excitation out of the qubit and into the filter.

    Physical expectation: adding resonators packs the same total bandwidth
    (4 g_F) with more modes, so neighbouring modes crowd closer together.
    Adiabaticity with respect to the NEAREST avoided crossing therefore gets
    harder, and the loading ramp must lengthen.  That is the price paid for
    the exponential gain in isolation.
    """
    print("\n" + "=" * 68)
    print("PART 4  --  PHOTON-LOADING TIME vs n")
    print("=" * 68)
    print(f"\n  Shortest ramp putting > {1-threshold:.0%} of the excitation")
    print("  into the LOWEST filter mode specifically:")
    print(f"  {'n':>3} {'min mode gap [MHz]':>20} {'t_load [ns]':>14}")

    out = {}
    for n in n_values:
        modes = np.sort(filter_mode_frequencies(n))
        gap = np.min(np.diff(modes)) * 1000 if n > 1 else np.nan

        vals = [photon_loading(n, t) for t in ramps]
        curve = np.array([1.0 - p_low for (p_q, p_low) in vals])
        below = np.where(curve < threshold)[0]
        t_best = ramps[below[0]] if len(below) else np.nan

        out[n] = (ramps, curve, t_best)
        print(f"  {n:>3} {gap:>20.1f} {t_best:>14.1f}")

    print("\n  Paper's n = 3 device: the ramp is adiabatic with the lowest")
    print("  filter mode for times slower than ~25 ns.  Compare the n = 3 row.")
    return out


# ----------------------------------------------------------------------
# PART 5 -- The deliverable: contrast vs speed across n
# ----------------------------------------------------------------------

def contrast_map(n_values=(2, 3, 4, 5, 6), Delta_MHz=600,
                 qubit_detune_MHz=50, threshold=0.10):
    """
    Gate contrast = (on rate) / (off rate) -- the figure of merit the paper
    quotes as "greater than 1000" for its n = 3 device.

      off rate ~ xi, the residual ZZ while the qubits are parked
      on  rate ~ 1 / t_gate, and t_gate is dominated by the two photon
                 ramps plus the time to accumulate a pi conditional phase

    Contrast ~ 1 / (xi * t_gate).  Adding resonators shrinks xi
    exponentially but stretches t_gate.  Exponential beats linear, so the
    expectation is that contrast keeps improving -- but t_gate must stay
    well inside T1 (~2.2 us here) or the gate is useless in practice.
    That coherence budget, not the contrast, is what sets the ceiling.
    """
    print("\n" + "=" * 68)
    print("PART 5  --  CONTRAST vs SPEED  (the central result)")
    print("=" * 68)

    nu_Q1 = NU_F - Delta_MHz / 1000.0
    nu_Q2 = nu_Q1 - qubit_detune_MHz / 1000.0
    T1 = min(T1_Q1, T1_Q2)

    print(f"\n  qubits parked {Delta_MHz} MHz below the filter, "
          f"{qubit_detune_MHz} MHz apart")
    print(f"  {'n':>3} {'xi_off [kHz]':>14} {'t_load [ns]':>12} "
          f"{'t_gate [ns]':>12} {'contrast':>12} {'t_gate/T1':>11}")

    ramps = np.geomspace(2.0, 300.0, 40)
    rows = []
    for n in n_values:
        xi = abs(cphase_rate_xi(n, nu_Q1, nu_Q2))          # GHz

        curve = np.array([1.0 - photon_loading(n, t)[1] for t in ramps])
        below = np.where(curve < threshold)[0]
        t_load = ramps[below[0]] if len(below) else np.nan

        # time to accumulate a pi conditional phase at the on-resonance
        # Stark shift (the paper's sqrt(2) g_F ~ 167 MHz saturation value)
        stark_on = np.sqrt(2) * G_F                        # GHz
        t_interact = 0.5 / stark_on                        # ns

        t_gate = 2 * t_load + t_interact
        contrast = 1.0 / (xi * t_gate) if xi > 0 else np.inf

        rows.append((n, xi, t_load, t_gate, contrast))
        print(f"  {n:>3} {xi*1e6:>14.4g} {t_load:>12.1f} "
              f"{t_gate:>12.1f} {contrast:>12.4g} {t_gate/T1:>11.3f}")

    print("\n  Sanity check against the paper: at n = 3 it reports a 95 ns")
    print("  gate with contrast > 1000.  The trend across rows -- not the")
    print("  absolute numbers -- is what this proposal is after.")
    return rows


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------

def make_plots(nu_scan, J_scan, scaling_results, loading_results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) Fig. 2 reproduction
    ax = axes[0, 0]
    ax.semilogy(nu_scan, J_scan * 1000, lw=2)
    ax.axvline(NU_F, ls=":", c="k", lw=1)
    ax.set_xlabel(r"$\nu_Q$ (GHz)")
    ax.set_ylabel("J (MHz)")
    ax.set_title("(a) Validation: exchange rate vs qubit frequency\n"
                 "compare Fig. 2 of the paper", fontsize=10)
    ax.grid(alpha=0.3)

    # (b) exponential suppression with n
    ax = axes[0, 1]
    for D_MHz, (J_exact, J_pert) in scaling_results.items():
        n_vals = np.arange(1, len(J_exact) + 1)
        ax.semilogy(n_vals, J_exact * 1e6, "o-", label=f"$\\Delta$={D_MHz} MHz")
        ax.semilogy(n_vals, J_pert * 1e6, "--", c="gray", lw=1)
    ax.set_xlabel("number of filter modes n")
    ax.set_ylabel("off-resonant J (kHz)")
    ax.set_title("(b) Off-rate suppression vs chain length\n"
                 "solid = exact, dashed = Eq. (6)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (c) mode crowding
    ax = axes[1, 0]
    for n in range(2, 9):
        modes = filter_mode_frequencies(n)
        ax.plot([n] * n, modes, "_", ms=18, mew=2)
    ax.axhline(NU_F, ls=":", c="k", lw=1)
    ax.set_xlabel("number of filter modes n")
    ax.set_ylabel("mode frequency (GHz)")
    ax.set_title("(c) The cost: modes crowd as the chain grows", fontsize=10)
    ax.grid(alpha=0.3)

    # (d) loading curves
    ax = axes[1, 1]
    for n, (ramps, curve, t_best) in loading_results.items():
        ax.semilogx(ramps, 1.0 - curve, "-", label=f"n = {n}")
    ax.axhline(0.90, ls=":", c="k", lw=1)
    ax.axvline(25, ls="--", c="gray", lw=1)
    ax.set_xlabel("ramp time (ns)")
    ax.set_ylabel("population in lowest filter mode")
    ax.set_title("(d) Photon loading vs ramp time\n"
                 "dashed line = paper's 25 ns at n = 3", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/base_model_results.png", dpi=150)
    print("\n  -> plots written to multimode_results.png")


# ----------------------------------------------------------------------

if __name__ == "__main__":
    nu_scan, J_scan = validate()
    scaling_results = scaling_study()
    convergence_check()
    cphase_scaling()
    loading_results = loading_time_vs_n()
    contrast_map()
    make_plots(nu_scan, J_scan, scaling_results, loading_results)