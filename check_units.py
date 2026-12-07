"""
check_units.py -- why the gate model uses 2*pi (about 20 s).   Run:  python check_units.py

mmgate.Gate(n, omega=...) builds the calibrated CZ gate.
    omega = 2*np.pi  -> frequencies enter as angular frequencies 2*pi*nu (h = 1). Used in the paper.
    omega = 1.0      -> an earlier version of this calculation, which omitted the 2*pi.
With omega = 1.0 the same pulse runs 2*pi times too slowly while T1/T2 decay runs at the
correct rate. Check 1 reproduces that earlier result, check 2 shows it is the same gate
2*pi times slower, and check 3 compares the corrected model with the 2015 experiment.
"""
import numpy as np
import mmgate as m

T2R = 30.0                                  # qubit-2 edge time in omega = 1 units (ns)
nu2c = lambda n: min(m.filter_modes(n)) - 0.30   # Q2 goes 300 MHz below the lowest mode

def run(n, omega, t_ramp, t2r, t_plat, T1=50000.0, T2=50000.0):
    G = m.Gate(n, omega=omega)
    sc = G.sched(t_ramp, t2r, t_plat, nu2c(n))
    U = G.gate_matrix(sc)                   # noise-free 4x4 gate
    d = m.diagnostics(U)
    F = G.noisy_fidelity(sc, m.cz_target(U), T1=T1, T2=T2)
    return sc.T, d["leak"], d["cphase"] / np.pi, F

print("CHECK 1: earlier version (omega = 1, no 2*pi), n = 2 gate")
T, leak, cph, F = run(2, 1.0, 140, T2R, 97.0)
print(f"   gate time {T:.0f} ns, leakage {leak*100:.2f}%, phase {cph:.3f} pi, fidelity {F*100:.2f}%")
print("   expected: 437 ns and 98.93%, the earlier (omega = 1) result\n")

s = 2 * np.pi
print("CHECK 2: corrected code (with 2*pi), the SAME pulse with all times divided by 2*pi")
T, leak, cph, F = run(2, s, 140 / s, T2R / s, 97.0 / s)
print(f"   gate time {T:.0f} ns, leakage {leak*100:.2f}%, phase {cph:.3f} pi, fidelity {F*100:.2f}%")
print("   expected: same leakage and phase as CHECK 1, but 70 ns and about 99.4%")
print("   -> the old gate was the real gate run 2*pi times too slowly\n")

print("CHECK 3: corrected n = 3 gate with the 2015 device lifetimes (T1 = 2.36, 2.14 us)")
T, leak, cph, F = run(3, s, 65.0, T2R / s, 29.10709704782947,
                      T1=(2360.0, 2140.0), T2=(2360.0, 2140.0))
print(f"   gate time {T:.0f} ns, fidelity {F*100:.2f}%")
print("   expected: 169 ns and about 95.2%; McKay et al. measured 94.7% (the omega = 1 version gives 65-76%)")
