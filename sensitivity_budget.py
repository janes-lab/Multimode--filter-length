"""
sensitivity_budget.py -- crossovers for every anharmonicity/parking variant (Table IV),
beyond the RWA and with stray coupling (Table V), and with gates re-calibrated at other
anharmonicities. Reads results/*.json.   Run:  python sensitivity_budget.py
"""
import json
from pathlib import Path
import numpy as np
import error_budget as B

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder

def show(lab, gates, xi):
    for eta in (1.0, 0.01):
        c, b0 = B.crossovers(gates, eta, xi=xi)
        print(f"  {lab:40s} echo leaves {eta*100:g}%: starts at n={b0}, switches", [(f"{t:.0f} ns", a, b) for t, a, b in c])

if __name__ == "__main__":
    S = B.load(); sens = json.load(open(RESULTS / "zz_sensitivity.json")); nr = json.load(open(RESULTS / "zz_beyond_rwa.json"))
    for qlab, key in (("lossless", "F"), ("Q=3e5", "F_Q3e+05"), ("Q=1e5", "F_Q1e+05")):
        g = B.best_gates(S, key); print(f"\n[{qlab}]")
        for k, v in sens.items():
            show(f"alpha={v['alpha']*1e3:.0f} MHz, shift={v['shift']*1e3:+.0f} MHz (r={v['r']:.3f})", g,
                 dict(zip(range(1, 7), v["xi_GHz"])))
        base = dict(zip(range(1, 7), sens["-0.2:0.0"]["xi_GHz"]))
        show("beyond RWA", g, {**base, **{n: abs(nr[f"nonrwa_{n}"]) for n in range(1, 6)}})
        for gd in ("10", "100", "1000"):
            show(f"beyond RWA + g_d = {int(gd)/1000:g} MHz", g, {**base, **{n: abs(nr[f"gd{gd}kHz_{n}"]) for n in (2, 3, 4, 5)}})
    for a, akey in ((-150, "-0.15:0.0"), (-250, "-0.25:0.0")):
        d = json.load(open(RESULTS / f"alpha_recal_{a}.json")); xi = dict(zip(range(1, 7), sens[akey]["xi_GHz"]))
        for fk, qlab in (("F", "lossless"), ("F_Q3e5", "Q=3e5")):
            g = {}
            for v in d.values():
                if v and v.get(fk) and abs(v["cphase_pi"] - 1) < 0.01:
                    if v["n"] not in g or 1 - v[fk] < g[v["n"]]["err"]:
                        g[v["n"]] = dict(err=1 - v[fk])
            print(f"\nalpha={a} MHz, re-calibrated gates, {qlab}:", {n: f"{100*(1-x['err']):.2f}%" for n, x in sorted(g.items())})
            show("", g, xi)
