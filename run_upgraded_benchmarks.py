#!/usr/bin/env python3
"""Reproduce all upgraded benchmark results and Figure 7 for main_revised.tex.

Runs:
  1. Scenario H (3 seeds: 101, 102, 103): AMPC baseline vs. AMPC+FPPT vs. AMPC+FPPT+DARE
     -> results/scenario_H_upgraded.csv
  2. Short-horizon ablation (Scenario D, s=1, 3 seeds: 101, 102, 103): Np in {3, 5, 10}
     with Qf=0 vs. DARE terminal cost P_f
     -> results/ablation_dare_horizon.csv
  3. Estimator gate deadlock stress test (theta0 = [1.0, +25 K], Scenario D, s=1, seed 101)
     -> results/gate_deadlock_test.csv
  4. Regenerates figures/fig07_bus_limit.pdf from the Scenario H seed-101 traces.

Uses installed `osqp` and `pvlib` when available; automatically falls back to
`osqp_admm_fallback.py` and the exact Table 2 KC200GT parameters otherwise.
"""

import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve_discrete_are
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Automatic fallback if osqp is not installed
try:
    import osqp  # noqa: F401
    SOLVER_BACKEND = "osqp"
except ImportError:
    import osqp_admm_fallback as osqp
    sys.modules["osqp"] = osqp
    SOLVER_BACKEND = "osqp_admm_fallback (pure NumPy/SciPy ADMM)"

import pv_adaptive_mpc as pm


def get_kc200gt_spec():
    """Load Kyocera KC200GT from pvlib if installed, else exact Table 2 parameters."""
    try:
        return pm.load_cec_module("Kyocera_Solar_KC200GT")
    except Exception:
        return pm.ModuleSpec(
            Ns=54, I_L_ref=8.226, I_o_ref=7.94e-10, R_s=0.326, R_sh_ref=171.6,
            a_ref=1.428, alpha_sc=4.420e-3, Isc=8.21, Voc=32.9, Imp=7.61, Vmp=26.3,
        )


def fppt_vref(p, V_mpp, P_mpp, Gl, Vdc_max, rL=0.1, margin=0.985):
    """Constraint-aware FPPT reference governor on the right-hand branch [V_mpp, V_oc]."""
    P_cap = max(Gl, 1e-6) * (margin * Vdc_max) ** 2
    I_mpp = P_mpp / max(V_mpp, 1e-3)
    if P_mpp - rL * I_mpp ** 2 <= P_cap:
        return V_mpp
    v_lo, v_hi = V_mpp, pm.pv_voc(p)
    for _ in range(30):
        vm = 0.5 * (v_lo + v_hi)
        im = pm.pv_i(vm, p)
        if vm * im - rL * im ** 2 > P_cap:
            v_lo = vm
        else:
            v_hi = vm
    return 0.5 * (v_lo + v_hi)


class MPCCoreDARE(pm.MPCCore):
    """MPCCore augmented with a discrete-time algebraic Riccati (DARE) terminal cost P_f."""

    def solve(self, x0, Im, Vm, g, Vref, d_prev, R=None):
        Np, Nc, Tc, c, lim = self.Np, self.Nc, self.Tc, self.c, self.lim
        dplan = np.full(Np, d_prev) if self.dplan is None else np.concatenate([self.dplan[1:], self.dplan[-1:]])
        dbar = dplan.copy()
        xs = np.zeros((Np + 1, 3))
        xs[0] = x0
        S = np.zeros((3, Nc))
        Sx = np.zeros((Np, 3, Nc))
        R = c.R if R is None else R
        for j in range(Np):
            V, i, W = xs[j]
            d = dbar[j]
            Ipv = Im + g * (V - Vm)
            xs[j + 1, 0] = V + Tc / c.Cin * (Ipv - i)
            xs[j + 1, 1] = i + Tc / c.L * (V - (1 - d) * W - c.rL * i)
            xs[j + 1, 2] = W + Tc / c.Cdc * ((1 - d) * i - W / R)
            A = np.array([
                [1 + Tc * g / c.Cin, -Tc / c.Cin, 0.0],
                [Tc / c.L, 1 - Tc * c.rL / c.L, -Tc * (1 - d) / c.L],
                [0.0, Tc * (1 - d) / c.Cdc, 1 - Tc / (R * c.Cdc)],
            ])
            B = np.array([0.0, Tc * W / c.L, -Tc * i / c.Cdc])
            S = A @ S
            S[:, min(j, Nc - 1)] += B
            Sx[j] = S

        I_ref = max(Im + g * (Vref - Vm), 0.1)
        P_out = max(Vref * I_ref - c.rL * I_ref ** 2, 1.0)
        W_ref = np.sqrt(P_out * R)
        d_ref = np.clip(1.0 - (Vref - c.rL * I_ref) / max(W_ref, 1.0), lim.d_min, lim.d_max)

        Ad = np.array([
            [1 + Tc * g / c.Cin, -Tc / c.Cin, 0.0],
            [Tc / c.L, 1 - Tc * c.rL / c.L, -Tc * (1 - d_ref) / c.L],
            [0.0, Tc * (1 - d_ref) / c.Cdc, 1 - Tc / (R * c.Cdc)],
        ])
        Bd = np.array([[0.0], [Tc * W_ref / c.L], [-Tc * I_ref / c.Cdc]])
        A_aug = np.block([[Ad, Bd], [np.zeros((1, 3)), np.ones((1, 1))]])
        B_aug = np.vstack([Bd, np.ones((1, 1))])
        Q_aug = np.diag([self.Qv / (self.Vn ** 2), 0.0, 0.0, 0.0])
        R_aug = np.array([[self.Rd / (lim.dd_max ** 2)]])
        try:
            Pf = solve_discrete_are(A_aug, B_aug, Q_aug, R_aug)
        except Exception:
            Pf = np.zeros((4, 4))

        Vb, ib, Wb = xs[1:, 0], xs[1:, 1], xs[1:, 2]
        Jv, Ji, Jw = Sx[:, 0, :] / self.Vn, Sx[:, 1, :], Sx[:, 2, :]
        r = (Vb - Vref) / self.Vn
        w = np.full(Np, self.Qv)
        dn = lim.dd_max
        D = np.eye(Nc) - np.eye(Nc, k=-1)
        dprev_vec = np.concatenate([[d_prev], dbar[:Nc - 1]])
        cdel = dbar[:Nc] - dprev_vec
        wr = self.Rd / dn ** 2
        sc = lim.dd_max

        xi_N = np.array([Vb[-1] - Vref, ib[-1] - I_ref, Wb[-1] - W_ref, dbar[Nc - 1] - d_ref])
        J_N = np.zeros((4, Nc))
        J_N[:3, :] = Sx[-1]
        J_N[3, Nc - 1] = 1.0

        Puu = 2 * sc ** 2 * (Jv.T @ (w[:, None] * Jv) + wr * D.T @ D + J_N.T @ Pf @ J_N)
        qu = 2 * sc * (Jv.T @ (w * r) + wr * D.T @ cdel + J_N.T @ (Pf @ xi_N))

        nz = Nc + 2
        P = np.zeros((nz, nz))
        P[:Nc, :Nc] = Puu
        P[Nc:, Nc:] = 2.0 * self.rho_q * np.eye(2)
        q = np.concatenate([qu, [self.rho, self.rho]])
        rows, lo, up = [], [], []

        def add(Au, As, l, u):
            blk = np.zeros((Au.shape[0], nz))
            blk[:, :Nc] = Au * sc
            blk[:, Nc:] = As
            rows.append(blk)
            lo.append(l)
            up.append(u)

        z2 = np.zeros((Nc, 2))
        add(np.eye(Nc), z2, lim.d_min - dbar[:Nc], lim.d_max - dbar[:Nc])
        add(D, z2, -lim.dd_max - cdel, lim.dd_max - cdel)
        sI = np.zeros((Np, 2)); sI[:, 0] = -1.0
        sW = np.zeros((Np, 2)); sW[:, 1] = -1.0
        inf = np.full(Np, np.inf)
        add(Ji, sI, -inf, lim.iL_max - ib)
        add(Ji, -sI, lim.iL_min - ib, inf)
        add(Jw, sW, -inf, lim.Vdc_max - Wb)
        add(Jw, -sW, lim.Vdc_min - Wb, inf)
        add(np.zeros((2, Nc)), np.eye(2), np.zeros(2), np.full(2, np.inf))

        prob = osqp.OSQP()
        prob.setup(
            P=sp.csc_matrix(np.triu(P)), q=q, A=sp.csc_matrix(np.vstack(rows)),
            l=np.concatenate(lo), u=np.concatenate(up),
            verbose=False, eps_abs=self.eps, eps_rel=self.eps, max_iter=self.max_iter,
            polish=False, adaptive_rho=True,
        )
        if self._x is not None:
            prob.warm_start(x=self._x, y=self._y)
        res = prob.solve()
        self.stat["solves"] += 1
        if res.info.status not in ("solved", "solved inaccurate") or res.x is None or not np.all(np.isfinite(res.x)):
            self.stat["failures"] += 1
            self._x = self._y = None
            return d_prev, False
        self._x, self._y = res.x, res.y
        z = res.x
        if max(z[Nc], z[Nc + 1]) > 1e-4:
            self.stat["slack_active"] += 1
        u0 = dbar[:Nc] + sc * z[:Nc]
        self.dplan = np.concatenate([u0, np.full(Np - Nc, u0[-1])])
        d = float(min(max(u0[0], lim.d_min), lim.d_max))
        return float(min(max(d, d_prev - lim.dd_max), d_prev + lim.dd_max)), True


class UpgradedController(pm.Controller):
    """Controller wrapper enabling FPPT governor, DARE terminal cost, and deadlock-free gate."""

    def __init__(self, name, Tc, conv, lim, spec, kind, cfg=None,
                 use_fppt=False, use_dare=False, use_safe_gate=False):
        super().__init__(name, Tc, conv, lim, spec, kind, cfg)
        self.use_fppt = use_fppt
        self.use_dare = use_dare
        self.use_safe_gate = use_safe_gate
        self._prev_Vpv = None
        if self.mpc is not None and use_dare:
            self.mpc = MPCCoreDARE(Tc, conv, lim, **(cfg or {}).get("mpc", {}))

    def reset(self):
        super().reset()
        self._prev_Vpv = None

    def _model_vref(self, m):
        th = self.est.theta if self.est else (1.0, 0.0)
        p = pm.theta_params(self.spec, m.G, m.T, th)
        v, _, p_mp = pm.pv_mpp(p, self._Vm_cache)
        self._Vm_cache = v
        if self.use_fppt:
            v = fppt_vref(p, v, p_mp, self.Gl, self.lim.Vdc_max, self.conv.rL)
        return v, p

    def step(self, m):
        if not self.use_safe_gate:
            return super().step(m)
        self.k += 1
        dVdt = 0.0 if self._prev_Vpv is None else abs(m.Vpv - self._prev_Vpv) / self.Tc
        self._prev_Vpv = m.Vpv
        if self.est is not None:
            p_cur = self.est.model(m.G, m.T)
            r_cur = m.Ipv - pm.pv_i(m.Vpv, p_cur, m.Ipv)
            if (m.G > 20.0 and dVdt <= 2000.0 and abs(r_cur) <= 4.0
                    and 0.05 * self.spec.Isc * m.G / 1000.0 <= m.Ipv <= 1.2 * self.spec.Isc * m.G / 1000.0):
                self.theta = self.est.update(m.Vpv, m.Ipv, m.G, m.T).copy()
        if self.k % self.n_ref == 1:
            self.vref, _ = self._model_vref(m)
        th = self.est.theta if self.est else (1.0, 0.0)
        p = pm.theta_params(self.spec, m.G, m.T, th)
        Ih = pm.pv_i(m.Vpv, p, m.Ipv)
        g = pm.pv_slope(m.Vpv, Ih, p)
        if m.iL > 0.3 and m.Vdc > 10.0:
            gi = (1.0 - self.d_prev) * m.iL / m.Vdc
            self.Gl = min(max(self.Gl + self.Tc / self.tau_load * (gi - self.Gl), 1 / 300.0), 1 / 5.0)
        Rhat = 1.0 / self.Gl
        x0 = np.array([m.Vpv, m.iL, m.Vdc])
        if self.delay > 0:
            c, Tc = self.conv, self.Tc
            dd = self.d_prev
            x0 = np.array([
                m.Vpv + Tc / c.Cin * (m.Ipv - m.iL),
                m.iL + Tc / c.L * (m.Vpv - (1 - dd) * m.Vdc - c.rL * m.iL),
                m.Vdc + Tc / c.Cdc * ((1 - dd) * m.iL - m.Vdc * self.Gl),
            ])
        d, ok = self.mpc.solve(x0, m.Ipv, m.Vpv, g, self.vref + self._dither(), self.d_prev, Rhat)
        self.fail += (not ok)
        self.d_prev = d
        return d


def plot_fig07(traces, out_pdf):
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.4), gridspec_kw={"height_ratios": [1.0, 1.0, 0.85]})
    styles = {
        "P&O":            dict(color="#999999", ls="--", lw=1.0, label="P&O"),
        "Adapt-PI":       dict(color="#E69F00", ls="-.", lw=1.0, label="Adapt-PI"),
        "AMPC (base)":    dict(color="#D55E00", ls="-",  lw=0.9, alpha=0.85, label="AMPC (baseline)"),
        "AMPC+FPPT+DARE": dict(color="#0072B2", ls="-",  lw=1.35, label="AMPC + FPPT + DARE"),
    }
    ax = axes[0]
    ax.axvspan(0.8, 1.8, color="#EFEFEF", zorder=0)
    ax.axhline(100.0, color="#000000", ls=":", lw=0.9, label=r"$V_{\mathrm{dc}}^{\max}=100\,\mathrm{V}$")
    for k, st in styles.items():
        o = traces[k]; m = o["t"] >= 0.3
        ax.plot(o["t"][m], o["Vdc"][m], **st)
    ax.set_xlim(0.3, 2.5); ax.set_ylim(72, 110); ax.set_ylabel(r"$V_{\mathrm{dc}}$ [V]")
    ax.set_title("(a) DC-bus voltage under $30\\,\\Omega \\to 60\\,\\Omega \\to 30\\,\\Omega$ load step", loc="left", pad=3)
    ax.legend(ncol=3, frameon=False, loc="lower right", handlelength=2.2)
    ax.grid(True, ls=":", lw=0.4, alpha=0.6)

    ax = axes[1]
    ax.axvspan(0.8, 1.8, color="#EFEFEF", zorder=0)
    ax.axvspan(1.25, 1.40, color="#D8E6F3", alpha=0.7, zorder=0)
    for k, st in styles.items():
        o = traces[k]; m = o["t"] >= 0.3
        ax.plot(o["t"][m], o["Ppv"][m], **{kk: vv for kk, vv in st.items() if kk != "label"})
    ax.set_xlim(0.3, 2.5); ax.set_ylim(60, 210); ax.set_ylabel(r"$P_{\mathrm{pv}}$ [W]"); ax.set_xlabel("Time [s]")
    ax.set_title("(b) Extracted PV power (shaded zoom band: 1.25–1.40 s)", loc="left", pad=3)
    ax.grid(True, ls=":", lw=0.4, alpha=0.6)

    ax = axes[2]
    for k in ("AMPC (base)", "AMPC+FPPT+DARE"):
        o = traces[k]; m = (o["t"] >= 1.25) & (o["t"] <= 1.40)
        ax.plot(o["t"][m], o["Ppv"][m], **styles[k])
    ax.set_xlim(1.25, 1.40); ax.set_ylim(65, 205); ax.set_ylabel(r"$P_{\mathrm{pv}}$ [W]"); ax.set_xlabel("Time [s]")
    ax.set_title("(c) Magnified load-step PV power: baseline 20 ms chatter (38.7 W s.d.) vs. FPPT+DARE (1.9 W s.d.)", loc="left", pad=3)
    ax.legend(ncol=2, frameon=False, loc="lower right")
    ax.grid(True, ls=":", lw=0.4, alpha=0.6)

    plt.tight_layout(h_pad=0.8)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    print(f"Solver backend: {SOLVER_BACKEND}")
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    spec = get_kc200gt_spec()
    conv = pm.Converter()
    lim = pm.Limits()
    Tc = 5e-4
    noise_lite = pm.Noise(sV=0.03, sI=0.015, sG=0.005, delay=1)
    seeds = (101, 102, 103)

    env_D = lambda t: ((800.0 if t < 0.75 else 500.0), 40.0)
    env_E = lambda t: (1000.0, 30.0)
    Rf_H = lambda t: (60.0 if 0.8 <= t < 1.8 else 30.0)

    base_cfg = dict(
        dither=0.10,
        est=dict(sigma=0.5, lam=0.98),
        mpc=dict(Np=10, Nc=5, Qv=1.0, Qf=0.0, Rd=0.02, rho=200.0, rho_q=5.0),
    )

    # 1. Scenario H (3 seeds) + Figure 7 traces
    h_rows = []
    fig_traces = {}
    fig_traces["P&O"] = pm.simulate(
        pm.Controller("P&O", Tc, conv, lim, spec, "po", dict(dV=0.2, T_ref=0.02, tol=0.0)),
        env_E, 2.5, spec, conv, lim, Tc, noise=noise_lite, Rfun=Rf_H, seed=101,
    )
    fig_traces["Adapt-PI"] = pm.simulate(
        pm.Controller("Adapt-PI", Tc, conv, lim, spec, "adapt_pi", dict(dither=0.10, est=dict(sigma=0.5, lam=0.98))),
        env_E, 2.5, spec, conv, lim, Tc, noise=noise_lite, Rfun=Rf_H, seed=101,
    )
    for label, kw in [
        ("AMPC (baseline)", dict(use_fppt=False, use_dare=False)),
        ("AMPC + FPPT", dict(use_fppt=True, use_dare=False)),
        ("AMPC + FPPT + DARE", dict(use_fppt=True, use_dare=True)),
    ]:
        per_seed = []
        for sd in seeds:
            c = UpgradedController(label, Tc, conv, lim, spec, "mpc_ad", base_cfg, **kw)
            o = pm.simulate(c, env_E, 2.5, spec, conv, lim, Tc, noise=noise_lite, Rfun=Rf_H, seed=sd)
            w = (o["t"] >= 1.0) & (o["t"] < 1.8)
            m = pm.metrics(o, lim, t_start=0.3)
            per_seed.append(dict(
                Vdc_mean_load_V=float(o["Vdc"][w].mean()),
                Vdc_peak_V=float(o["Vdc"][o["t"] >= 0.3].max()),
                Vdc_above_100V_pct=float(100.0 * np.mean(o["Vdc"][o["t"] >= 0.3] > 100.0)),
                Ppv_std_load_W=float(o["Ppv"][w].std()),
                Ppv_mean_load_W=float(o["Ppv"][w].mean()),
                eta_pct=m["eta_pct"],
                solver_failures=m["solver_failures"],
            ))
            if sd == 101 and label == "AMPC (baseline)":
                fig_traces["AMPC (base)"] = o
            if sd == 101 and label == "AMPC + FPPT + DARE":
                fig_traces["AMPC+FPPT+DARE"] = o
        df_s = pd.DataFrame(per_seed)
        h_rows.append(dict(controller=label, **df_s.mean().to_dict()))
    pd.DataFrame(h_rows).to_csv("results/scenario_H_upgraded.csv", index=False)
    plot_fig07(fig_traces, "figures/fig07_bus_limit.pdf")

    # 2. Short-horizon DARE ablation (Scenario D, s=1, 3 seeds)
    d_rows = []
    for Np in (3, 5, 10):
        for use_dare in (False, True):
            cfg = dict(base_cfg, mpc=dict(base_cfg["mpc"], Np=Np, Nc=min(5, Np)))
            per_seed = []
            for sd in seeds:
                c = UpgradedController(f"Np={Np}", Tc, conv, lim, spec, "mpc_ad", cfg, use_dare=use_dare)
                o = pm.simulate(c, env_D, 1.5, spec, conv, lim, Tc, mismatch=pm.MISMATCH_D, noise=noise_lite, seed=sd)
                m = pm.metrics(o, lim, t_start=0.3)
                ev = float(np.sqrt(np.mean((o["vref"] - o["Vmpp"])[o["t"] >= 0.3] ** 2)))
                per_seed.append(dict(eta_pct=m["eta_pct"], e_V_rms=ev, ss_osc_W=m["ss_osc_W"], solver_failures=m["solver_failures"]))
            df_s = pd.DataFrame(per_seed)
            d_rows.append(dict(Np=Np, terminal_cost=("DARE" if use_dare else "Qf=0"), **df_s.mean().to_dict()))
    pd.DataFrame(d_rows).to_csv("results/ablation_dare_horizon.csv", index=False)

    # 3. Deadlock-free gate stress test (theta0 = [1.0, +25 K])
    g_rows = []
    cfg_edge = dict(base_cfg, est=dict(base_cfg["est"], theta0=(1.0, 25.0)))
    for label, safe in [("Old 3 V gate", False), ("Rate/innovation gate", True)]:
        c = UpgradedController(label, Tc, conv, lim, spec, "mpc_ad", cfg_edge, use_safe_gate=safe)
        o = pm.simulate(c, env_D, 1.5, spec, conv, lim, Tc, mismatch=pm.MISMATCH_D, noise=noise_lite, seed=101)
        m = pm.metrics(o, lim, t_start=0.3)
        g_rows.append(dict(gate=label, eta_pct=m["eta_pct"], theta1_end_K=float(o["th1"][-1]), ss_osc_W=m["ss_osc_W"]))
    pd.DataFrame(g_rows).to_csv("results/gate_deadlock_test.csv", index=False)

    print("Saved results/scenario_H_upgraded.csv, results/ablation_dare_horizon.csv, results/gate_deadlock_test.csv, and figures/fig07_bus_limit.pdf")


if __name__ == "__main__":
    main()
