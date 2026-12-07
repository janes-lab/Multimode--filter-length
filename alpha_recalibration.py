"""
alpha_recalibration.py -- re-calibrate the n = 2-4 gates at another anharmonicity.
Usage:  python alpha_recalibration.py -0.15      (alpha in GHz)
Writes results/alpha_recal_<alpha in MHz>.json. Run time: about 20-30 min per alpha.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import mmgate as m

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder
GRIDS = {2: [16, 22.3, 30, 40], 3: [40, 51, 65, 80, 100], 4: [80, 100, 130]}

if __name__ == "__main__":
    alpha = float(sys.argv[1]); path = RESULTS / f"alpha_recal_{int(round(alpha*1e3))}.json"
    out = json.load(open(path)) if path.exists() else {}
    for n, grid in GRIDS.items():
        G = m.Gate(n, alpha=alpha); nu2c = min(m.filter_modes(n)) - 0.30
        for tr in grid:
            k = f"{n}:{tr:g}"
            if k in out: continue
            t0 = time.time(); r = m.phase_calibrated(G, tr, 30 / (2 * np.pi), nu2c)
            if r is None: out[k] = None; continue
            rec = dict(n=n, t_ramp=tr, T=r["T"], leak=r["leak"], cphase_pi=r["cphase"] / np.pi,
                       coh_err=1 - r["F_coh"], F=None, F_Q3e5=None)
            if rec["leak"] < 0.03:
                V = m.cz_target(r["U"]); rec["F"] = G.noisy_fidelity(r["sched"], V)
                rec["F_Q3e5"] = G.noisy_fidelity(r["sched"], V, Q_res=3e5)
            out[k] = rec; json.dump(out, open(path, "w"), indent=1)
            print(f"alpha={alpha*1e3:.0f} MHz n={n} t_ramp={tr:g}: T={rec['T']:.0f} ns leak={rec['leak']*100:.2f}% "
                  f"F={rec['F']} ({time.time()-t0:.0f} s)", flush=True)
