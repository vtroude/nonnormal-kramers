# Phase Transitions Without Instability from Non-Normal Dynamics — code

Simulation and analysis code reproducing the figures of

> V. Troude and D. Sornette, *Phase Transitions Without Instability from Non-Normal Dynamics*,
> Communications Physics (2026). arXiv:2510.07938.

All results come from direct numerical integration of overdamped Langevin dynamics; there are
no external datasets. Running the scripts regenerates the data and the figures.

## Requirements
Python 3.9+, see `requirements.txt`:
```
pip install -r requirements.txt
```
(`numpy`, `scipy`, `pandas`, `matplotlib`)

## Scripts → figures

| Script | Produces |
|---|---|
| `measure_escape.py` | helper: estimates escape rates from mean first-passage times (sign changes of the reaction variable). Imported by the others. |
| `escape_rate.py` | **Fig. 1** (escape rate Γ and standard deviation vs κ/κ_c) and **Fig. 3** (asymmetric DNA-methylation escape rates). Integrates the 2-D non-normal double-well system (Euler–Maruyama, Δt=0.1, T=1e5, 10 realizations) over a sweep of κ; uses `multiprocessing`. See `test_escape_rate()` / `test_escape_rate_dnmt()`. |
| `gen_time_series.py` | **Fig. 2** (time-series signatures of criticality vs pseudo-criticality): a time-dependent κ_c(t) / κ(t) crossing unity. |
| `dnmt.py` | DNA-methylation effective potential and characteristic times (Supplementary). |
| `dnmt_simulation.py` | stochastic simulation of the CpG-dyad methylation model (Supplementary). |
| `flow_dnmt.py` | phase-flow / vector field of the methylation model (Supplementary). |
| `first_exp.py` | exploratory non-normal escape in the (n, r) reduced system (Monte-Carlo vs theory). |

## Reproducing the main-text figures
```
python escape_rate.py        # Fig. 1 and Fig. 3 (long: stochastic sweep with multiprocessing)
python gen_time_series.py    # Fig. 2
```
Parameters used for Fig. 1: ω=1, δ=0.01, κ_c=β⁻¹=10, κ swept from κ_c/10 to 5κ_c (see the paper's
Methods / Numerical simulations). Because the dynamics are stochastic and the scripts do not fix a
random seed, regenerated figures reproduce the reported statistics up to sampling error.

## Citation
If you use this code, please cite the paper above.
