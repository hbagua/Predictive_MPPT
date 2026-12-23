# Adaptive MPPT Benchmark

This repository contains the simulation code for *Online Estimation of an Effective Cell-Temperature Offset for Model-Based and Predictive MPPT of Boost-Converter Photovoltaic Systems*.

It compares six MPPT controllers (`P&O`, `INC`, `MPC-INC`, `MPC-nom`, `Adapt-PI`, `AMPC`) and two constant-voltage baselines (`CV`, `CV-T`) using a single-diode model of the Kyocera KC200GT module connected to an averaged boost converter. The goal is to separate the effects of sensing, online adaptation, and receding-horizon optimization.

## Repository Contents

| File | Description |
| --- | --- |
| `pv_adaptive_mpc.py` | Core library: single-diode PV model, averaged CCM boost converter, `ExtRLS` estimator ($\theta = [k_{ph}, \Delta T]^\top$), controllers, simulator, and metrics |
| `osqp_admm_fallback.py` | Pure-NumPy ADMM substitute for OSQP (not used for reported results) |
| `run_experiments.py` | Tuning, Scenarios A–F, the bus-limit test (Scenario G in the paper, `H` in the CLI), and ablations |
| `run_upgraded_benchmarks.py` | Load-aware power-limiting governor and Riccati terminal-cost experiments |
| `prepare_dataset.py` | Generates plane-of-array irradiance and cell-temperature data from the bundled `pvlib` TMY3 file (`723170TYA.CSV`) |
| `selftest.py` | Verifies the PV model against `pvlib` and checks boost-converter steady-state balance and CCM ripple |
| `model_constants.py` | Computes MPP curvature, parameter sensitivities, linearized eigenvalues, and forward-Euler stability bounds |
| `make_figures.py` | Generates paper figures from saved `results/` archives |
| `build_manuscript.py` | Populates `main_template.tex` directly from `results/` CSV, JSON, and text outputs |
| `requirements.txt` | Core Python dependencies for reproducible runs |
| `code_fixes.patch` | Patch documenting fixes relative to the initial release |

## Requirements & Setup

You need **Python 3.12** and the packages listed in `requirements.txt` (`numpy`, `scipy`, `pandas`, `matplotlib`, `pvlib`, `osqp`). A LaTeX installation is only required if you compile the manuscript with `build_manuscript.py`.

```bash
git clone https://github.com/hbagua/Predictive_MPPT.git
cd Predictive_MPPT
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To lock the exact versions in your environment before archiving:

```bash
pip freeze > requirements.txt
```

## Running the Benchmark

A full run on a single CPU core (Linux) takes about 30 minutes. All random seeds are fixed (tuning: `11–14`; Scenarios D and G/`H`: `101–103`; Scenario E: `201–210`).

```bash
mkdir -p results data/processed figures

# 1. Prepare TMY3 weather input (uses local pvlib data, no download needed)
python prepare_dataset.py --out data/processed

# 2. Verify the PV and converter models
python selftest.py | tee results/selftest_output.txt
python model_constants.py

# 3. Run all scenarios and ablations
# Note: Scenario G (bus-voltage limit) uses the legacy CLI key `H`
python run_experiments.py --out results --only A,B,C,D,E,F,H,abl
python run_upgraded_benchmarks.py

# 4. Generate figures
python make_figures.py --res results --out figures

# 5. Optional: rebuild LaTeX tables and macros from results/
python build_manuscript.py --res results --template main_template.tex --out main.tex
```

Outputs are saved as CSV tables (`results/scenario_*.csv`, `results/ablation.csv`), NumPy trace archives (`results/traces_*.npz`), JSON summaries, and figures (`figures/*.pdf`, `figures/*.png`).

## Solver Settings

All reported results use **OSQP** with `eps_abs = eps_rel = 1e-6` and `max_iter = 4000`. Using `1e-3` introduces spurious oscillations at short prediction horizons ($N_p \le 5$) that vanish at `1e-6`. If OSQP is missing, `run_upgraded_benchmarks.py` exits with an error; set `ALLOW_ADMM_FALLBACK=1` only for debugging.

## Key Fixes Relative to the Initial Release

1. **Actuator limits propagated:** `simulate()` passes scenario limits (e.g., $d_{\max} = 0.70$ in Scenario E) to the controllers, not just the metrics.
2. **Hill-climbing averaging window:** `RefHillClimb` caps `avg_n` at `min(avg_n, max(1, self.n_upd // 3))` to exclude post-perturbation voltage transients.
3. **Low-current restart:** Restarts at `0.78 * self.spec.Voc` instead of `0.78 * V` when $I_{pv} < 0.02\,I_{sc}$.
4. **Aligned defaults:** `MPCCore` defaults to `eps=1e-6` and `Qf=0.0`; `ExtRLS` defaults to `lam=0.98` and `sigma=0.5`.
5. **Riccati terminal cost:** Fixed terminal-stage double counting in `run_upgraded_benchmarks.py`.
6. **Code hygiene:** Removed duplicate variables and replaced undefined `\Tc` with `T_c` in `build_manuscript.py`, and switched file writes in `model_constants.py` to context managers.

## Known Limitations

* **Simulation only:** Averaged CCM boost converter, single PV module, and one TMY3 site; no HIL or hardware validation.
* **Execution time:** Python/OSQP takes \~0.7–0.9 ms per MPC step, exceeding the 500 µs (2 kHz) control period. Embedded deployment would require a compiled solver.
* **Legacy naming:** The DC-bus limit test is **Scenario G** in the paper but uses `H` (`scenario_H.csv`, `traces_H.npz`) in `run_experiments.py` and `build_manuscript.py`.

## Citation & Contact

If you use this code, please cite the accompanying manuscript:

> Bagua, H., Rachedi, M. Y., Rabehi, A., & Habib, M. *Online Estimation of an Effective Cell-Temperature Offset for Model-Based and Predictive MPPT of Boost-Converter Photovoltaic Systems*. (Under review; full citation will be added upon publication.)

**Contact:** Hakim Bagua, University of Ouargla, Algeria (`bagua.hakim@univ-ouargla.dz`).

## License

BSD-3-Clause (add a `LICENSE` file before making the repository public).
