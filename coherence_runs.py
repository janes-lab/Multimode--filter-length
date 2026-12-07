"""
coherence_runs.py -- best lossless gates (n = 2-5) at other coherence times (Table III).
T1 = T2 = 50, 100, 300 us and the 2015 device lifetimes. Writes results/coherence.json.
Run time: a few minutes.   Run:  python coherence_runs.py
"""
import json
from pathlib import Path
import numpy as np
import mmgate as m
from error_budget import load, best_gates

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" if (HERE / "results").is_dir() else HERE   # saved results: results/ or this folder

if __name__ == "__main__":
    S = load(); g = best_gates(S, "F"); out = {}
    for n in sorted(g):
        d = S[n][f"{g[n]['t_ramp']:g}"]
        G = m.Gate(n); sc = G.sched(d["t_ramp"], 30 / (2 * np.pi), d["t_plat"], min(m.filter_modes(n)) - 0.3)
        V = m.cz_target(G.gate_matrix(sc)); r = {"T_ns": sc.T}
        for lab, T1 in (("F_50us", 5e4), ("F_100us", 1e5), ("F_300us", 3e5), ("F_2015", (2360., 2140.))):
            r[lab] = G.noisy_fidelity(sc, V, T1=T1, T2=T1)
        out[str(n)] = r; print(n, {k: round(v * 100, 2) if k != "T_ns" else round(v) for k, v in r.items()}, flush=True)
        json.dump(out, open(RESULTS / "coherence.json", "w"), indent=1)
