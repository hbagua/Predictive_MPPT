#!/usr/bin/env python3
"""Generate all figures from saved results.  Usage: python make_figures.py --res results --out figures
Every curve is read from files written by run_experiments.py (or computed from the PV model
in fig1).  Widths follow the sn-jnl two-column layout: 76 mm (one column) or 160 mm (two columns).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pv_adaptive_mpc as pm

MM = 1 / 25.4
W1, W2 = 76 * MM, 160 * MM
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 0.9,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "figure.dpi": 150})
COL = {"P&O": "#7f7f7f", "INC": "#bcbd22", "MPC-INC": "#ff7f0e", "MPC-nom": "#1f77b4",
       "Adapt-PI": "#2ca02c", "AMPC": "#d62728", "ref": "k"}
NAMES = ["P&O", "INC", "MPC-INC", "MPC-nom", "Adapt-PI", "AMPC"]


def load(res, tag):
    z = np.load(os.path.join(res, f"traces_{tag}.npz"))
    return {k: z[k] for k in z.files}


def tr(z, name, key):
    return z[f"{name}__{key}"]


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig1(out):
    spec = pm.load_cec_module()
    fig, ax = plt.subplots(2, 2, figsize=(W2, 3.2 * 1.0))
    cm = plt.cm.viridis
    for j, (G, T) in enumerate([(g, 25) for g in (200, 400, 600, 800, 1000)]):
        p = pm.env_params(spec, G, T)
        V = np.linspace(0, pm.pv_voc(p) * 0.9999, 200)
        I = np.array([pm.pv_i(v, p) for v in V])
        c = cm(j / 4)
        ax[0, 0].plot(V, I, color=c, label=f"{G}")
        ax[1, 0].plot(V, V * I, color=c)
        vm, im, pmx = pm.pv_mpp(p)
        ax[0, 0].plot(vm, im, "o", color=c, ms=3)
        ax[1, 0].plot(vm, pmx, "o", color=c, ms=3)
    for j, (G, T) in enumerate([(1000, t) for t in (15, 25, 45, 65)]):
        p = pm.env_params(spec, G, T)
        V = np.linspace(0, pm.pv_voc(p) * 0.9999, 200)
        I = np.array([pm.pv_i(v, p) for v in V])
        c = plt.cm.plasma(j / 3.5)
        ax[0, 1].plot(V, I, color=c, label=f"{T}")
        ax[1, 1].plot(V, V * I, color=c)
        vm, im, pmx = pm.pv_mpp(p)
        ax[0, 1].plot(vm, im, "o", color=c, ms=3)
        ax[1, 1].plot(vm, pmx, "o", color=c, ms=3)
    ax[0, 0].legend(title="G [W/m$^2$], 25 °C", loc="lower left", frameon=False)
    ax[0, 1].legend(title="$T_c$ [°C], 1000 W/m$^2$", loc="lower left", frameon=False)
    for a in ax[1]:
        a.set_xlabel("$V_{pv}$ [V]")
    ax[0, 0].set_ylabel("$I_{pv}$ [A]"); ax[1, 0].set_ylabel("$P_{pv}$ [W]")
    for a, l in zip(ax.ravel(), "abcd"):
        a.text(0.02, 0.93, f"({l})", transform=a.transAxes, va="top", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig1_pv_curves")


def fig2(res, out):
    z = load(res, "B")
    fig, ax = plt.subplots(3, 1, figsize=(W2, 4.6), sharex=False)
    t = tr(z, "AMPC", "t")
    ax[0].plot(t, tr(z, "AMPC", "G"), "k")
    ax[0].set_ylabel("$G$ [W/m$^2$]")
    ax[1].plot(t, tr(z, "AMPC", "Pmpp"), "k--", label="$P_{mpp}$ (true)")
    for n in ("P&O", "AMPC"):
        ax[1].plot(t, tr(z, n, "Ppv"), color=COL[n], label=n)
    ax[1].set_ylabel("$P_{pv}$ [W]"); ax[1].legend(ncol=3, frameon=False, loc="lower right")
    w = (t >= 2.4) & (t <= 3.1)
    ax[2].plot(t[w], tr(z, "AMPC", "Pmpp")[w], "k--", label="$P_{mpp}$")
    for n in NAMES:
        ax[2].plot(t[w], tr(z, n, "Ppv")[w], color=COL[n], label=n)
    ax[2].set_ylabel("$P_{pv}$ [W] (cloud dip)"); ax[2].set_xlabel("time [s]")
    ax[2].legend(ncol=4, frameon=False, loc="lower right")
    for a, l in zip(ax, "abc"):
        a.text(0.01, 0.9, f"({l})", transform=a.transAxes, va="top", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig2_scenarioB_power")


def fig3(res, out):
    z = load(res, "B")
    t = tr(z, "AMPC", "t")
    w = (t >= 2.4) & (t <= 3.1)
    fig, ax = plt.subplots(4, 1, figsize=(W1, 5.6), sharex=True)
    ax[0].plot(t[w], tr(z, "AMPC", "Vmpp")[w], "k--", label="$V_{mpp}$ (true)")
    for n in ("P&O", "Adapt-PI", "AMPC"):
        ax[0].plot(t[w], tr(z, n, "Vpv")[w], color=COL[n], label=n)
    ax[0].set_ylabel("$V_{pv}$ [V]"); ax[0].legend(frameon=False, ncol=2)
    for n in ("P&O", "Adapt-PI", "AMPC"):
        ax[1].plot(t[w], tr(z, n, "d")[w], color=COL[n])
        ax[2].plot(t[w], tr(z, n, "iL")[w], color=COL[n])
        ax[3].plot(t[w], tr(z, n, "Vdc")[w], color=COL[n])
    ax[1].set_ylabel("$d$ [-]"); ax[2].set_ylabel("$i_L$ [A]"); ax[3].set_ylabel("$V_{dc}$ [V]")
    ax[3].set_xlabel("time [s]")
    fig.tight_layout()
    save(fig, out, "fig3_scenarioB_signals")


def fig4(res, out):
    z = load(res, "D")
    fig, ax = plt.subplots(3, 1, figsize=(W1, 4.8), sharex=True)
    t = tr(z, "AMPC", "t")
    m = pm.MISMATCH_D
    ax[0].plot(t, tr(z, "AMPC", "th0"), color=COL["AMPC"], label="estimate")
    ax[0].axhline(m.kph, color="k", ls="--", label="plant value")
    ax[0].set_ylabel("$\\hat k_{ph}$ [-]"); ax[0].legend(frameon=False)
    ax[1].plot(t, tr(z, "AMPC", "th1"), color=COL["AMPC"])
    ax[1].axhline(m.dT, color="k", ls="--")
    ax[1].set_ylabel("$\\hat{\\Delta T}$ [K]")
    ax[2].plot(t, tr(z, "AMPC", "Vmpp"), "k--", label="$V_{mpp}$ (true)")
    for n in ("MPC-nom", "AMPC"):
        ax[2].plot(t, tr(z, n, "vref"), color=COL[n], label=f"$V_{{ref}}$ {n}")
    ax[2].set_ylabel("[V]"); ax[2].set_xlabel("time [s]"); ax[2].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "fig4_estimator_D")


def fig5(res, out):
    d = pd.read_csv(os.path.join(res, "scenario_D.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
    for n in NAMES:
        s = d[d.controller == n]
        ax[0].errorbar(s.severity, s.eta_pct, yerr=s.eta_pct_sd, color=COL[n], marker="o", ms=3,
                       label=n, capsize=2)
        ax[1].plot(s.severity, s.I_model_rmse_A, color=COL[n], marker="o", ms=3)
    ax[0].set_xlabel("mismatch severity [-]"); ax[0].set_ylabel("$\\eta_{MPPT}$ [%]")
    ax[0].legend(frameon=False, ncol=2)
    ax[1].set_xlabel("mismatch severity [-]"); ax[1].set_ylabel("model current RMSE [A]")
    for a, l in zip(ax, "ab"):
        a.text(0.02, 0.93, f"({l})", transform=a.transAxes, va="top", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig5_robustness_D")


def fig6(res, out):
    rows = []
    for tag in ("A", "B", "C"):
        d = pd.read_csv(os.path.join(res, f"scenario_{tag}.csv"))
        for _, r in d.iterrows():
            rows.append((tag, r.controller, r.eta_pct, 0.0))
    e = pd.read_csv(os.path.join(res, "scenario_E.csv"))
    for _, r in e.iterrows():
        rows.append(("E", r.controller, r.eta_pct, r.eta_pct_sd))
    df = pd.DataFrame(rows, columns=["sc", "c", "eta", "sd"])
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    x = np.arange(4)
    for j, n in enumerate(NAMES):
        s = df[df.c == n].set_index("sc").loc[["A", "B", "C", "E"]]
        ax.bar(x + (j - 2.5) * 0.13, s.eta, 0.13, yerr=s.sd, color=COL[n], label=n, capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels(["A: STC", "B: irradiance", "C: temperature",
                                          "E: noise/load/sat. (10 seeds)"])
    ax.set_ylim(df.eta.min() - 1.0, 100.3); ax.set_ylabel("$\\eta_{MPPT}$ [%]")
    ax.legend(ncol=6, frameon=False, loc="lower center")
    fig.tight_layout()
    save(fig, out, "fig6_eta_summary")


def fig7(res, out):
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3))
    zs = [load(res, t) for t in ("A", "B", "D", "E")]
    for n in ("MPC-INC", "MPC-nom", "AMPC", "Adapt-PI", "P&O"):
        v = np.concatenate([tr(z, n, "tctl") for z in zs if f"{n}__tctl" in z]) * 1e6
        ax[0].hist(v, bins=np.logspace(0, 4, 80), histtype="step", color=COL[n], label=n)
    ax[0].set_xscale("log"); ax[0].axvline(500, color="k", ls=":", lw=0.7)
    ax[0].set_xlabel("controller execution time per step [µs] (dotted: 500 µs period)")
    ax[0].set_ylabel("count"); ax[0].legend(frameon=False)
    a = pd.read_csv(os.path.join(res, "ablation.csv"))
    s = a[a.variant.str.startswith("AMPC Np=")]
    Np = [int(v.split("=")[1]) for v in s.variant]
    ax[1].plot(Np, s.t_ctl_med_us, "o-", color=COL["AMPC"], label="median")
    ax[1].plot(Np, s.t_ctl_p99_us, "s--", color=COL["AMPC"], label="99th percentile")
    ax[1].set_xlabel("prediction horizon $N_p$"); ax[1].set_ylabel("execution time [µs]")
    ax[1].legend(frameon=False)
    for a_, l in zip(ax, "ab"):
        a_.text(0.02, 0.93, f"({l})", transform=a_.transAxes, va="top", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig7_solver_time")


def fig8(res, out):
    z = load(res, "H")
    fig, ax = plt.subplots(2, 1, figsize=(W1, 3.6), sharex=True)
    t = tr(z, "AMPC", "t")
    for n in ("P&O", "Adapt-PI", "AMPC"):
        ax[0].plot(t, tr(z, n, "Vdc"), color=COL[n], label=n)
        ax[1].plot(t, tr(z, n, "Ppv"), color=COL[n])
    ax[0].axhline(100, color="k", ls=":"); ax[0].set_ylabel("$V_{dc}$ [V]"); ax[0].legend(frameon=False)
    ax[1].set_ylabel("$P_{pv}$ [W]"); ax[1].set_xlabel("time [s]")
    fig.tight_layout()
    save(fig, out, "fig8_bus_limit_H")


def fig9(res, out):
    d = pd.read_csv(os.path.join(res, "scenario_F.csv"))
    labs = ["clear_m7", "variable_m1", "variable_m4", "variable_m7", "variable_m10"]
    fig, ax = plt.subplots(figsize=(W2, 2.4))
    x = np.arange(len(labs))
    for j, n in enumerate(NAMES):
        s = d[d.controller == n].set_index("label").loc[labs]
        ax.bar(x + (j - 2.5) * 0.13, s.eta_pct, 0.13, color=COL[n], label=n)
    days = json.load(open(os.path.join(res, "scenario_F_days.json")))
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n{days[l]}" for l in labs], fontsize=6.5)
    ax.set_ylabel("$\\eta_{MPPT}$ [%]"); ax.legend(ncol=6, frameon=False, loc="lower center")
    fig.tight_layout()
    save(fig, out, "fig9_tmy_replay")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1(a.out); fig2(a.res, a.out); fig3(a.res, a.out); fig4(a.res, a.out); fig5(a.res, a.out)
    fig6(a.res, a.out); fig7(a.res, a.out); fig8(a.res, a.out); fig9(a.res, a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
