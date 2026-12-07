"""
zz_sensitivity.py -- residual ZZ xi(n), n = 1-6, for anharmonicity -150/-200/-250 MHz and
both parking frequencies shifted by -50/0/+50 MHz (Table IV). Fits xi = A r^n over n = 2-6.
Writes results/zz_sensitivity.json. Run time: seconds.   Run:  python zz_sensitivity.py
"""
import json
from pathlib import Path
import numpy as np
import mmgate as m

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder

if __name__ == "__main__":
    out = {}
    for alpha in (-0.150, -0.200, -0.250):
        for shift in (-0.050, 0.0, 0.050):
            nu1 = m.NU_F - 0.60 + shift; nu2 = nu1 - 0.05
            xi = [abs(m.xi_static(n, alpha=alpha, nu1=nu1, nu2=nu2)) for n in range(1, 7)]
            n = np.arange(2, 7); A = np.vstack([np.ones(5), n]).T
            c = np.linalg.lstsq(A, np.log(xi[1:]), rcond=None)[0]
            out[f"{alpha}:{shift}"] = dict(alpha=alpha, shift=shift, xi_GHz=xi, r=float(np.exp(c[1])), A=float(np.exp(c[0])))
            print(f"alpha={alpha*1e3:.0f} MHz, Q1 parked {600-shift*1e3:.0f} MHz below filter: r={np.exp(c[1]):.4f}  "
                  + "  ".join(f"{x*1e9:.4g}" for x in xi) + "  (Hz)")
    json.dump(out, open(RESULTS / "zz_sensitivity.json", "w"), indent=1)
