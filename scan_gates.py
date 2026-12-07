"""
scan_gates.py -- calibrate the CZ gate for one chain length over a grid of ramp times.

Usage:  python scan_gates.py N  r1,r2,...      e.g.  python scan_gates.py 3 40,51,65,80
For each ramp time: calibrate the plateau to a conditional phase of pi, then compute
leakage, coherent error and the noisy average fidelity at T1 = T2 = 50 us with lossless
resonators and with Q_int = 1e6, 3e5, 1e5. Results are added to results/scan_nN.json.
Run time: about 1-3 min per ramp time for n = 2-4, longer for n = 5-6.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import mmgate as m

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder

def main():
    n = int(sys.argv[1]); grid = [float(x) for x in sys.argv[2].split(",")]
    path = RESULTS / f"scan_n{n}.json"
    out = json.load(open(path)) if path.exists() else {}
    G = m.Gate(n)                                   # omega = 2*pi (default)
    t2r = 30.0 / (2 * np.pi)                        # qubit-2 edge time (ns)
    nu2c = min(m.filter_modes(n)) - 0.30            # 300 MHz below the lowest mode
    for tr in grid:
        k = f"{tr:g}"
        if k in out:
            continue
        t0 = time.time()
        r = m.phase_calibrated(G, tr, t2r, nu2c)
        if r is None:
            out[k] = None; continue
        rec = dict(t_ramp=tr, t_plat=r["t_plat"], T=r["T"], leak=r["leak"],
                   coh_err=1 - r["F_coh"], cphase_pi=r["cphase"] / np.pi)
        if rec["leak"] > 0.02 or rec["T"] > 1500:     # not competitive: skip noisy runs
            rec.update({"F": None, "F_Q1e+06": None, "F_Q3e+05": None, "F_Q1e+05": None})
        else:
            V = m.cz_target(r["U"]); sc = r["sched"]
            rec["F"] = G.noisy_fidelity(sc, V)
            for Q in (1e6, 3e5, 1e5):
                rec[f"F_Q{Q:.0e}"] = G.noisy_fidelity(sc, V, Q_res=Q)
        out[k] = rec; json.dump(out, open(path, "w"), indent=1)
        print(f"n={n} t_ramp={k} ns: T={rec['T']:.0f} ns leak={rec['leak']*100:.2f}% "
              f"F={rec['F']}  ({time.time()-t0:.0f} s)", flush=True)

if __name__ == "__main__":
    main()
