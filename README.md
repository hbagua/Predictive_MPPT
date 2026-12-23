# Adaptive MPPT benchmark: online cell-temperature estimation for model-based and predictive control

Python code for the simulation study *Online Cell-Temperature Estimation for Model-Based and Predictive MPPT of
Boost-Converter Photovoltaic Systems*. It compares six maximum power point tracking (MPPT) controllers and two
constant-voltage baselines on a single-diode PV module (Kyocera KC200GT) feeding an averaged boost converter, and
separates the effects of sensing, online adaptation and receding-horizon optimization.


## Contents

| File | Purpose |
|---|---|
| `pv_adaptive_mpc.py` | Core library: single-diode model, averaged boost converter, estimator, controllers (P&O, INC, PI cascade, MPC), simulator and metrics |
| `osqp_admm_fallback.py` | Pure-NumPy substitute for OSQP. **Not used for reported results** (see "Solver settings") |
| `run_experiments.py` | Tuning and Scenarios A-F, bus-limit scenario and the ablation |
| `run_upgraded_benchmarks.py` | Power-limiting reference and Riccati terminal-cost experiments |
| `prepare_dataset.py` | Builds the plane-of-array irradiance and cell-temperature table from the TMY3 file shipped with `pvlib` |
| `selftest.py` | Checks the PV model against `pvlib` and the converter model against its steady state |
| `model_constants.py` | Model-derived constants quoted in the paper (curvature, sensitivities, eigenvalues) |
| `figure_scripts/` | Constant-voltage baselines (`cvlib.py`), parameters used in the paper (`h.py`), table and figure generation (`gen.py`, `regen.py`, `regen2.py`, `plot_figs.py`) and the INC re-tuning (`tuneinc.py`) |
| `code_fixes.patch` | Corrections applied to the original package (see "Changes relative to the first version") |

## Requirements

- Python 3.12
- `numpy`, `scipy`, `pandas`, `matplotlib`, `pvlib`, `osqp`
- A LaTeX installation is only needed to build the manuscript, not to run the code.

Tested on Linux with a single CPU core. A full run of all scenarios takes roughly 30 min.

## Installation

    git clone https://github.com/<user>/<repository>.git
    cd <repository>
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install numpy scipy pandas matplotlib pvlib osqp
    patch -p1 < code_fixes.patch       # only if you start from the original package

Pin the versions you used in `requirements.txt` (`pip freeze > requirements.txt`) before archiving.

## Usage

    mkdir -p results data/processed

    # 1. Environmental input data (TMY3 723170TYA from the pvlib package, no download)
    python prepare_dataset.py --out data/processed

    # 2. Verify the models before trusting any controller result
    python selftest.py | tee results/selftest_output.txt
    python model_constants.py

    # 3. Scenarios (the tuned parameters are listed in figure_scripts/h.py)
    python run_experiments.py --out results --only A,B,C,D,E,F,H,abl
    python run_upgraded_benchmarks.py

    # 4. Constant-voltage baselines, tables and figures used in the paper
    cd figure_scripts
    python regen.py A            # also: C, Bm, E, G  (all eight controllers)
    python regen2.py F "clear_m7,variable_m1,variable_m4,variable_m7,variable_m10"
    python regen2.py ABL 1 && python regen2.py ABL 2
    python gen.py B "P&O,INC,MPC-INC,MPC-nom,Adapt-PI,AMPC,CV,CV-T"
    python plot_figs.py          # writes PDF (vector) and PNG (600 dpi) figures

Paths in `figure_scripts/` are set at the top of each script; adjust them to your checkout.
Outputs are CSV files (`results/scenario_*.csv`, `results/ablation.csv`), trace archives (`results/traces_*.npz`)
and the figures. All random seeds are fixed (tuning 11-14; Scenario D and G 101-103; Scenario E 201-210).

## Solver settings

All reported results use OSQP with an absolute and relative tolerance of `1e-6` and at most 4000 iterations.
A tolerance of `1e-3` produced spurious oscillation at short prediction horizons (`Np <= 5`) that disappears at `1e-6`.
`run_upgraded_benchmarks.py` stops with an error if OSQP is missing; set `ALLOW_ADMM_FALLBACK=1` only for debugging,
because the NumPy substitute gives different results.

## Changes relative to the first version

`code_fixes.patch` contains the corrections that changed reported results:

1. the scenario limits (for example the duty ceiling in Scenario E) now reach the controllers and not only the metrics;
2. the hill-climbing averaging window excludes the voltage-loop transient;
3. the restart of the hill climbers uses a fraction of the open-circuit voltage;
4. the default QP tolerance is `1e-6`;
5. the Riccati terminal cost no longer counts the last stage twice.

## Known limitations

- Simulation only: averaged converter model, one module, one TMY3 site; no hardware-in-the-loop validation.
- The Python/OSQP implementation takes about 0.7 ms per MPC step and cannot run at the 2 kHz control rate.
- The original tuning log (`tuning.json`) was not archived; the tuned values are in `figure_scripts/h.py`.

## How to cite

This code is used in a manuscript to be considered in Scientific Reports Journal, if you use this code, please cite the paper:
"a reference to be added after Editor's decision regarding the manuscript, please contact the author below for more information".
## Contact

Hakim Bagua, Department of Electronics and Telecommunication, University of Ouargla, Algeria
(bagua.hakim@univ-ouargla.dz).

## License

 BSD-3-Clause to be added as a license before making the repository public.
