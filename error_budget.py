"""
error_budget.py -- optimal chain length from the total error per gate cycle, Eq. (7).

Reads results/scan_n*.json, picks the best calibrated gate per n for each resonator
quality, and prints the crossovers between chain lengths without echo and with echoes
that leave 10% and 1% of the residual ZZ.  Run:  python error_budget.py
"""
import json, glob
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder
XI = {1: 3.175e-3, 2: 7.2005e-05, 3: 8.68921e-07, 4: 2.66192e-08, 5: 2.905e-09, 6: 1.704e-10}  # |xi| GHz, Table II
EPS = 1e-4                      # error of one single-qubit pi pulse (an echo uses two)
KEYS = {"lossless": "F", "Q=1e6": "F_Q1e+06", "Q=3e5": "F_Q3e+05", "Q=1e5": "F_Q1e+05"}

def idle(x, t):
    """Average infidelity of an unwanted conditional phase phi = min(2 pi 4 xi t, pi)."""
    return 6 * (1 - np.cos(np.minimum(2 * np.pi * 4 * x * t, np.pi))) / 20

def load(nmax=5):
    S = {}
    for f in sorted(glob.glob(str(RESULTS / "scan_n*.json"))):
        n = int(Path(f).stem.split("_n")[1])
        if n <= nmax:
            S[n] = {k: v for k, v in json.load(open(f)).items() if v}
    return S

def best_gates(S, key):
    """Best gate per n: phase within 1% of pi, highest fidelity for this resonator quality."""
    out = {}
    for n, d in S.items():
        c = [v for v in d.values() if abs(v["cphase_pi"] - 1) < 0.01 and v.get(key) is not None]
        if c:
            b = max(c, key=lambda v: v[key])
            out[n] = dict(err=1 - b[key], T=b["T"], t_ramp=b["t_ramp"], leak=b["leak"], F=b[key])
    return out

def crossovers(gates, eta=1.0, xi=XI, tg=np.geomspace(1, 1e6, 6000)):
    ns = sorted(gates); best = []
    for t in tg:
        tot = [gates[n]["err"] + min(idle(xi[n], t), idle(eta * xi[n], t) + 2 * EPS) for n in ns]
        best.append(ns[int(np.argmin(tot))])
    best = np.array(best); ch = np.where(np.diff(best) != 0)[0]
    return [(float(tg[i + 1]), int(best[i]), int(best[i + 1])) for i in ch], int(best[0])

if __name__ == "__main__":
    S = load()
    for lab, key in KEYS.items():
        g = best_gates(S, key)
        print(f"\n[{lab}] " + "  ".join(f"n={n}: F={v['F']*100:.2f}% T={v['T']:.0f} ns" for n, v in sorted(g.items())))
        for eta in (1.0, 0.1, 0.01):
            c, b0 = crossovers(g, eta)
            print(f"  echo leaves {eta*100:g}% of ZZ: starts at n={b0}, switches",
                  [(f"{t:.0f} ns", a, b) for t, a, b in c])
