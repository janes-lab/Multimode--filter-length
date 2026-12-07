# Optimal length of multimode filters for high-contrast qubit interaction

Simulation code and data for the paper

> J. Roy and N. Kumar C. S., *Optimal length of multimode filters for high-contrast qubit interaction* (in preparation).

The paper extends the multimode-filter coupler of McKay *et al.*, Phys. Rev. Lett. **114**, 080501 (2015), in which two transmon qubits are coupled through a chain of *n* resonators. It asks how long that chain should be: each added resonator suppresses the residual *ZZ* coupling between idle qubits by about 24×, but makes the controlled-*Z* (CZ) gate longer and more exposed to loss. The code computes both sides of this trade-off and finds the optimal length as a function of the idle time between gates.

## Quick start

```bash
pip install -r requirements.txt      # numpy, scipy, matplotlib
python check_units.py                # ~20 s: checks the gate model against the 2015 experiment
python paper_figures.py              # ~1 min: recreates all graphs of the paper in figures/
python error_budget.py               # seconds: optimal chain length from the saved results
```

In Jupyter, use `%run paper_figures.py` from this folder. Everything except `base_model.py` needs only numpy, scipy and matplotlib.

## What is in this repository

| File | What it does | Paper | Run time |
|---|---|---|---|
| `mmgate.py` | Core model: Hamiltonian (Eq. 1) in the ≤2-excitation basis, crossing-aware gate pulse, phase calibration, noisy average CZ fidelity with T₁, T₂ and resonator loss, static residual *ZZ* | all | (library) |
| `paper_figures.py` | Recreates the graphs of the paper (Fig. 1(b), 2(a), 2(b), 3, 4) | Figs. 1–4 | ~1 min |
| `check_units.py` | Shows that the model reproduces the 2015 experiment (95.2% vs measured 94.7%) and why frequencies carry a factor 2π | §Gate | ~20 s |
| `scan_gates.py N r1,r2,…` | Calibrates the CZ gate for chain length N over a grid of ramp times; fidelity lossless and for Q_int = 10⁶, 3×10⁵, 10⁵ | Table III, Fig. 2(b) | 1–10 min per point |
| `coherence_runs.py` | Best gates at T₁ = T₂ = 50, 100, 300 µs and the 2015 lifetimes | Table III | few min |
| `error_budget.py` | Total error per gate cycle and optimal chain length, with and without echo | Fig. 4 | seconds |
| `zz_sensitivity.py` | Residual *ZZ* for other anharmonicities and parking points | Table IV | seconds |
| `alpha_recalibration.py ALPHA` | Re-calibrates the n = 2–4 gates at another anharmonicity | §Sensitivity | ~30 min |
| `zz_beyond_rwa.py` | Residual *ZZ* with counter-rotating terms and a stray qubit–qubit coupling | Table V | few min |
| `sensitivity_budget.py` | Optimal-length crossovers for all of the above variants | Tables IV, V | seconds |
| `base_model.py` | Base model (requires QuTiP): validation against the 2015 device, exchange-rate and *ZZ* scaling, convergence check, loading times | §Model, Table II | few min |

### Saved results (`*.json`)

The scripts look for these in a `results/` folder if there is one, otherwise in the main folder. Saved outputs, so that the figures and tables can be reproduced without rerunning the slow simulations.

| File | Contents |
|---|---|
| `scan_n2.json` … `scan_n6.json` | For each ramp time: plateau time, gate time, leakage, coherent error, conditional phase, and average fidelity (lossless and for three Q_int) |
| `coherence.json` | Best gates at different coherence times |
| `zz_sensitivity.json` | ξ(n) and the fitted r for each anharmonicity and parking point |
| `alpha_recal_-150.json`, `alpha_recal_-250.json` | Gates re-calibrated at α = −150 and −250 MHz |
| `zz_beyond_rwa.json` | ξ(n) beyond the RWA, with stray couplings g_d = 0.01, 0.1, 1 MHz |

## Model and conventions

* Frequencies in GHz, times in ns, h = 1; the Schrödinger equation uses angular frequencies 2π·ν.
* Device parameters (ν_F = 7.169 GHz, g_F = 118 MHz, g_Q1F = 135 MHz, g_Q2F = 144 MHz) are from McKay *et al.* (2015). The anharmonicity (−200 MHz), parking point (600 and 650 MHz below the filter) and T₁ = T₂ = 50 µs are assumptions, varied in the sensitivity analyses.
* Within the rotating-wave approximation the Hamiltonian conserves excitation number, so the ≤2-excitation subspace with three transmon levels is exact for every quantity computed.
* Residual *ZZ* convention: 4ξ = E_ee + E_gg − E_eg − E_ge (ζ = 4ξ in much of the recent literature).
* Average gate fidelity uses the Nielsen formula over the 16 two-qubit Pauli inputs, against a CZ target dressed by free single-qubit Z rotations; leaked population counts as error.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

MIT; see `LICENSE`.
