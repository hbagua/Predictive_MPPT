# Adaptive MPPT Benchmark: Online Estimation of an Effective Cell-Temperature Offset for Model-Based and Predictive Control

Python code for the simulation study *Online Estimation of an Effective Cell-Temperature Offset for Model-Based and Predictive MPPT of Boost-Converter Photovoltaic Systems*. It compares six maximum power point tracking (MPPT) controllers (`P&O`, `INC`, `MPC-INC`, `MPC-nom`, `Adapt-PI`, `AMPC`) and two constant-voltage baselines (`CV`, `CV-T`) on a single-diode PV module (Kyocera KC200GT) feeding an averaged boost converter, separating the effects of sensing, online adaptation, and receding-horizon optimization.

## Contents

| File | Purpose |
| --- | --- |
| `pv_adaptive_mpc.py` | Core library: single-diode model (SDM), averaged CCM boost converter, `ExtRLS` estimator ($\theta = [k_{ph}, \Delta T]^\top$), controllers (`P&O`, `INC`, PI cascade, `MPCCore`), simulator, and metrics |
| `osqp_admm_fallback.py` | Pure-NumPy ADMM substitute for OSQP. **Not used for reported results** (see *Solver settings*) |
| `run_experiments.py` | Tuning and Scenarios A–F, bus-limit scenario (`G` in the manuscript; currently labelled `H` in the legacy CLI), and ablation study |
| `run_upgraded_benchmarks.py` | Load-aware power-limiting reference governor and Riccati terminal-cost experiments |
| `prepare_dataset.py` | Builds the plane-of-array irradiance and cell-temperature table from the TMY3 file (`723170TYA.CSV`) shipped with `pvlib` |
| `selftest.py` | Verifies the PV model against `pvlib` (De Soto, Lambert-W, $dI/dV$, MPP) and the converter model against steady-state power balance and CCM ripple |
| `model_constants.py` | Computes model-derived constants quoted in the paper (MPP curvature, parameter sensitivities, linearized eigenvalues, forward-Euler stability) |
| `make_figures.py` | Generates publication figures from saved `results/` archives |
| `build_manuscript.py` | Populates `main_template.tex` directly from `results/*.csv`, `results/*.json`, and `results/selftest_output.txt` |
| `requirements.txt` | Pinned package versions for reproducible execution |
| `code_fixes.patch` | Patch documenting the corrections applied to the original release (see *Changes relative to the first version*) |

## Requirements

* Python 3.12
* `numpy`, `scipy`, `pandas`, `matplotlib`, `pvlib`, `osqp`
* A LaTeX installation is only needed to build the manuscript (`build_manuscript.py`), not to run the simulations.

Tested on Linux with a single CPU core. A full run of all scenarios takes roughly 30 min.

## Installation

```bash
git clone https://github.com/hbagua/Predictive_MPPT.git
cd Predictive_MPPT
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Only if starting from the unpatched original release:
# patch -p1 < code_fixes.patch
```

To record your environment before archiving:

```bash
pip freeze > requirements.txt
```

## Usage

```bash
mkdir -p results data/processed figures

# 1. Environmental input data (TMY3 723170TYA from the pvlib package; no download required)
python prepare_dataset.py --out data/processed

# 2. Verify the PV and converter models before running controllers
python selftest.py | tee results/selftest_output.txt
python model_constants.py

# 3. Run all scenarios and ablations
# Note: Scenario G (active DC-bus voltage limit) is invoked via the legacy key `H` in run_experiments.py
python run_experiments.py --out results --only A,B,C,D,E,F,H,abl
python run_upgraded_benchmarks.py

# 4. Generate figures from saved results
python make_figures.py --res results --out figures

# 5. (Optional) Populate the LaTeX manuscript tables and macros from results/
python build_manuscript.py --res results --template main_template.tex --out main.tex
```

Outputs are written as CSV files (`results/scenario_*.csv`, `results/ablation.csv`), trace archives (`results/traces_*.npz`), JSON summaries (`results/model_constants.json`, `results/scenario_F_days.json`), and figures (`figures/*.pdf`, `figures/*.png`). All random seeds are fixed (tuning: `11–14`; Scenarios D and G/`H`: `101–103`; Scenario E: `201–210`).

## Solver Settings

All reported results use **OSQP** with absolute and relative tolerances `eps_abs = eps_rel = 1e-6` and `max_iter = 4000`. Earlier runs using `1e-3` produced spurious oscillations at short prediction horizons ($N_p \le 5$) that disappear at `1e-6`. `run_upgraded_benchmarks.py` raises an error if `osqp` is missing; set `ALLOW_ADMM_FALLBACK=1` only for debugging, as the NumPy ADMM fallback produces different results.

## Changes Relative to the First Version

The updated scripts and `code_fixes.patch` incorporate the following corrections:

1. **Scenario limits propagated to controllers:** `simulate()` now assigns `ctrl.lim = ctrl.pi.lim = lim` (and `ctrl.mpc.lim = lim` when present) so actuator limits (e.g., $d_{\max} = 0.70$ in Scenario E) are enforced by the controllers as well as the metrics.
2. **Hill-climbing averaging window:** `RefHillClimb` caps `avg_n` at `min(avg_n, max(1, self.n_upd // 3))` to exclude post-perturbation voltage transients.
3. **Hill-climbing restart:** At low current ($I_{pv} < 0.02\,I_{sc}$), `RefHillClimb` restarts at `0.78 * self.spec.Voc` instead of `0.78 * V`.
4. **QP solver tolerance and default tuning:** `MPCCore` defaults updated to `eps=1e-6` and `Qf=0.0`; `ExtRLS` defaults updated to `lam=0.98` and `sigma=0.5` to match Table 2 of the manuscript.
5. **Riccati terminal cost:** `run_upgraded_benchmarks.py` subtracts `Q_aug` from `Pf` so the terminal stage is no longer double-counted.
6. **Code hygiene:** Removed duplicate assignments in `build_manuscript.py`, replaced undefined `\Tc` in the generated parameter table with `T_c`, and used context managers for file writes in `model_constants.py`.

## Known Limitations

* **Simulation only:** Averaged CCM boost-converter model, single PV module (Kyocera KC200GT), and one TMY3 site; no hardware-in-the-loop (HIL) or experimental validation.
* **Computational cost:** The Python/OSQP implementation takes \~0.7–0.9 ms per MPC step, exceeding the 500 µs (2 kHz) control period; embedded deployment requires a compiled, structure-exploiting solver.
* **Scenario G/H naming:** The manuscript refers to the DC-bus voltage-limit test as **Scenario G**, while `run_experiments.py` and `build_manuscript.py` retain the legacy file label `H` (`scenario_H.csv`, `traces_H.npz`).

## How to Cite

This code accompanies the manuscript:

> Bagua, H., Rachedi, M. Y., Rabehi, A., & Habib, M. *Online Estimation of an Effective Cell-Temperature Offset for Model-Based and Predictive MPPT of Boost-Converter Photovoltaic Systems*. (Under review; full citation will be added upon publication.)

## Contact

Hakim Bagua, Department of Electronics and Telecommunication, University of Ouargla, Ouargla, Algeria (`bagua.hakim@univ-ouargla.dz`).

## License

BSD-3-Clause (to be added as a `LICENSE` file before making the repository public).
