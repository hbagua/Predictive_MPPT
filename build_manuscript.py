#!/usr/bin/env python3
"""Build main.tex from main_template.tex.  Every number in the manuscript text and tables is read
from results/*.csv|json and results/selftest_output.txt; a missing key aborts the build.
Usage: python build_manuscript.py --res results --template main_template.tex --out main.tex
Also writes main_check.tex (option sn-basic instead of sn-apa) for compile checks when apacite is not installed.
"""
import argparse
import json
import math
import os
import re

import numpy as np
import pandas as pd

import pv_adaptive_mpc as pm

CODE = {"P&O": "PO", "INC": "INC", "MPC-INC": "MPCINC", "MPC-nom": "MPCnom", "Adapt-PI": "AdaptPI", "AMPC": "AMPC"}
NAMES = list(CODE)
TEXN = {"P&O": r"P\&O", "INC": "INC", "MPC-INC": "MPC-INC", "MPC-nom": "MPC-nom", "Adapt-PI": "Adapt-PI", "AMPC": "AMPC"}
SEV = {0.0: "00", 0.5: "05", 1.0: "10", 1.5: "15"}
ABL = {"AMPC (base)": "base", "MPC no adaptation": "noadapt", "Adaptation without MPC": "adaptonly",
       "AMPC no dither": "nodither", "AMPC lambda=0.95": "lam095", "AMPC lambda=0.98": "lam098",
       "AMPC lambda=0.995": "lam0995", "AMPC lambda=0.9995": "lam09995", "AMPC Np=3": "np3", "AMPC Np=5": "np5",
       "AMPC Np=10": "np10", "AMPC Np=20": "np20", "AMPC theta0=(0.8, -10.0)": "init1",
       "AMPC theta0=(1.2, 10.0)": "init2", "AMPC theta0=(1.0, 20.0)": "init3"}
ABLTEX = {"base": r"AMPC (base)", "noadapt": r"MPC-nom (no adapt.)", "adaptonly": r"Adapt-PI (no MPC)",
          "nodither": r"AMPC, no dither", "lam095": r"$\lambda=0.95$", "lam098": r"$\lambda=0.98$ (base)",
          "lam0995": r"$\lambda=0.995$", "lam09995": r"$\lambda=0.9995$", "np3": r"$N_p=3$", "np5": r"$N_p=5$",
          "np10": r"$N_p=10$ (base)", "np20": r"$N_p=20$", "init1": r"$\hat\theta_0{=}(0.8,-10)$",
          "init2": r"$\hat\theta_0{=}(1.2,+10)$", "init3": r"$\hat\theta_0{=}(1.0,+20)$"}


def load(res):
    V = {}
    R = lambda f: pd.read_csv(os.path.join(res, f))
    dfs = {}
    for S in "ABCEH":
        d = R(f"scenario_{S}.csv")
        dfs[S] = d
        for _, r in d.iterrows():
            c = CODE[r.controller]
            for col in d.columns:
                if col == "controller" or not np.issubdtype(type(r[col]), np.number):
                    continue
                V[f"{S}_{c}_{col}"] = float(r[col])
                if col.endswith("_s"):
                    V[f"{S}_{c}_{col}_ms"] = 1000 * float(r[col])
    for S in "AEH":
        for n in NAMES:
            c = CODE[n]
            V[f"{S}_{c}_sat_pct"] = 100 * V[f"{S}_{c}_sat_frac"]
            V[f"{S}_{c}_viol_pct"] = 100 * V[f"{S}_{c}_viol_frac"]
    V["A_min"], V["A_max"] = dfs["A"].eta_pct.min(), dfs["A"].eta_pct.max()
    V["A_spread"] = V["A_max"] - V["A_min"]
    model = ["MPCnom", "AdaptPI", "AMPC"]
    cs = [V[f"C_{m}_eta_pct"] for m in model]
    V["C_min_model"], V["C_max_model"] = min(cs), max(cs)
    assert max(cs) <= 100.0 + 1e-9, "efficiency above 100 %"
    V["conv_spread"] = max(dfs[S].eta_conv_pct.max() - dfs[S].eta_conv_pct.min() for S in "ABCE")
    D = R("scenario_D.csv")
    for _, r in D.iterrows():
        c, s = CODE[r.controller], SEV[float(r.severity)]
        for col in D.columns:
            if col not in ("controller", "severity"):
                V[f"D_{c}_{s}_{col}"] = float(r[col])
    V["D_ratio_min"] = min(V[f"D_MPCnom_{s}_I_model_rmse_A"] / V[f"D_AMPC_{s}_I_model_rmse_A"] for s in ("05", "10", "15"))
    V["D_ratio_max"] = max(V[f"D_MPCnom_{s}_I_model_rmse_A"] / V[f"D_AMPC_{s}_I_model_rmse_A"] for s in ("05", "10", "15"))
    e1 = V["D_MPCnom_10_vref_err_rms"]
    V["D_margin_MPCINC"] = max(V[f"D_AMPC_{s}_eta_pct"] - V[f"D_MPCINC_{s}_eta_pct"] for s in SEV.values())
    F = R("scenario_F.csv")
    labs = ["clear_m7", "variable_m1", "variable_m4", "variable_m7", "variable_m10"]
    for _, r in F.iterrows():
        V[f"F_{CODE[r.controller]}_{r.label}"] = float(r.eta_pct)
    for n in NAMES:
        c = CODE[n]
        v = [V[f"F_{c}_{l}"] for l in labs]
        V[f"F_{c}_min"], V[f"F_{c}_max"] = min(v), max(v)
    gaps = [V[f"F_AdaptPI_{l}"] - V[f"F_AMPC_{l}"] for l in labs]
    if min(gaps) <= 0:
        print(f"WARNING: AMPC is not strictly below Adapt-PI on every Scenario F day (min gap = {min(gaps):.4f})")
    V["F_gap_min"], V["F_gap_max"] = min(gaps), max(gaps)
    mp = ["MPCINC", "MPCnom", "AMPC"]
    pi = ["PO", "INC", "AdaptPI"]
    V["H_mpc_vmean_min"] = min(V[f"H_{c}_Vdc_mean_in_load_step_V"] for c in mp)
    V["H_mpc_vmean_max"] = max(V[f"H_{c}_Vdc_mean_in_load_step_V"] for c in mp)
    V["H_pi_vmean_min"] = min(V[f"H_{c}_Vdc_mean_in_load_step_V"] for c in pi)
    V["H_pi_vmean_max"] = max(V[f"H_{c}_Vdc_mean_in_load_step_V"] for c in pi)
    V["H_AMPC_P_pv"], V["H_PO_P_pv"] = V["H_AMPC_P_pv_mean_in_load_step_W"], V["H_PO_P_pv_mean_in_load_step_W"]
    V["E_gap_adapt"] = V["E_AMPC_eta_pct"] - V["E_AdaptPI_eta_pct"]
    V["H_fail_pct"] = 100 * max(V[f"H_{c}_solver_failures"] for c in mp) / 5000
    zH = np.load(os.path.join(res, "traces_H.npz"))
    tH = zH["AMPC__t"]
    wH = (tH >= 1.2) & (tH < 1.8)
    for n in NAMES:
        c = CODE[n]
        P = zH[f"{n}__Ppv"][wH]
        x = P - P.mean()
        zc = np.where(np.diff(np.sign(x)) != 0)[0]
        V[f"H_{c}_Pstd"], V[f"H_{c}_Pmin"], V[f"H_{c}_Pmax"] = P.std(), P.min(), P.max()
        V[f"H_{c}_period_ms"] = 2 * np.mean(np.diff(zc)) * 5e-4 * 1000 if len(zc) > 3 else float("nan")
    for c in mp:
        assert V[f"E_{c}_solver_failures"] == 0, "template says no solver failure in E"
    V["t_mpc_min"] = min(V[f"E_{c}_t_ctl_med_us"] for c in mp)
    V["t_mpc_max"] = max(V[f"E_{c}_t_ctl_med_us"] for c in mp)
    V["t_mpc_p99"] = max(V[f"E_{c}_t_ctl_p99_us"] for c in mp)
    V["t_adapt"], V["t_po"] = V["E_AdaptPI_t_ctl_med_us"], V["E_PO_t_ctl_med_us"]
    A = R("ablation.csv")
    for _, r in A.iterrows():
        k = ABL[r.variant]
        for col in A.columns:
            if col != "variant":
                V[f"abl_{k}_{col}"] = float(r[col])
    V["abl_adapt_eta_pct"] = V["abl_base_eta_pct"]
    V["abl_gain_adapt"] = V["abl_base_eta_pct"] - V["abl_noadapt_eta_pct"]
    V["abl_gain_mpc"] = V["abl_base_eta_pct"] - V["abl_adaptonly_eta_pct"]
    with open(os.path.join(res, "tuning.json"), encoding="utf-8") as fh:
        t = json.load(fh)["best"]
    V["T_lam"], V["T_sigma"] = t["AMPC"]["est"]["lam"], t["AMPC"]["est"]["sigma"]
    V["T_dither"], V["T_Qf"], V["T_Rd"] = t["AMPC"]["dither"], t["AMPC"]["mpc"]["Qf"], t["AMPC"]["mpc"]["Rd"]
    V["T_PO_dV"], V["T_PO_T"] = t["P&O"]["dV"], 1000 * t["P&O"]["T_ref"]
    V["T_INC_dV"], V["T_INC_T"] = t["INC"]["dV"], 1000 * t["INC"]["T_ref"]
    with open(os.path.join(res, "selftest_output.txt"), encoding="utf-8") as fh:
        st = fh.read()
    def num(name):
        m = re.search(re.escape(name) + r":\s*(?:np\.float64\()?([-+0-9.eE]+)", st)
        assert m, name
        return float(m.group(1))
    V["S_env"] = num("env_params_max_rel_err_vs_pvlib")
    V["S_pvi"] = num("pv_i_max_abs_err_A_vs_pvlib_lambertw")
    V["S_didv"] = num("dIdV_max_abs_err_S")
    V["S_mpp"] = num("mpp_power_max_rel_err_vs_pvlib")
    V["S_cond1"] = num("cond_scaledregressor_MPP_only")
    V["S_cond2"] = num("cond_scaledregressor_window_25.8_26.8V")
    V["S_cond3"] = num("cond_scaledregressor_window_20_31V")
    V["S_ripple"] = num("'inductor_ripple_pp_A'")
    V["S_iL"] = num("'iL_avg_A'")
    e = re.search(r"euler_one_step_error_\[V,A,V\]:\s*\[([^\]]+)\]", st).group(1).split(",")
    for i, x in enumerate(e):
        V[f"S_eul{i}"] = abs(float(x))
    with open(os.path.join(res, "model_constants.json"), encoding="utf-8") as fh:
        K = json.load(fh)
    cur = K["curvature"]
    V["K_Pmpp_STC"] = cur["STC (1000 W/m2, 25 C)"]["Pmpp"]
    V["K_d2P_STC"] = cur["STC (1000 W/m2, 25 C)"]["d2P_dV2_W_per_V2"]
    q = [c["quadratic_loss_pct_per_V2"] for c in cur.values()]
    V["K_loss_min"], V["K_loss_max"] = min(q), max(q)
    one = [c["exact_loss_pct_plusdV"]["1.0 V"] for c in cur.values()] + [c["exact_loss_pct_minusdV"]["-1.0 V"] for c in cur.values()]
    V["K_loss1V_min"], V["K_loss1V_max"] = min(one), max(one)
    g = list(K["Vmpp_vs_G_at_25C"].values())
    V["K_VmppG_span"] = max(g) - min(g)
    V["K_dVdT"] = K["Vmpp_sensitivity_800Wm2_40C"]["dVmpp_dDeltaT_V_per_K"]
    V["K_dVdk"] = K["Vmpp_sensitivity_800Wm2_40C"]["dVmpp_dkph_V_per_unit"]
    ev = K["linearised_plant_at_STC_MPP"]["eigenvalues_per_s"]
    V["K_eig_re"], V["K_eig_im"] = ev[0][0], abs(ev[0][1])
    V["K_eig_real"] = ev[2][0]
    V["K_Tw"] = 5e-4 * math.hypot(ev[0][0], ev[0][1])
    V["K_euler"] = K["forward_euler_stability_check"]["max|1+Tc*lambda|"]
    V["D_pred_min"], V["D_pred_max"] = V["K_loss_min"] * e1 ** 2, V["K_loss_max"] * e1 ** 2
    V["D_drop_MPCnom_10"] = V["D_MPCnom_00_eta_pct"] - V["D_MPCnom_10_eta_pct"]
    return V


def fmt(v, f):
    if f == "sci":
        m, e = f"{v:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    t = f.endswith("t")
    s = f"{v:.{int(f.rstrip('t'))}f}"
    if t and s.startswith("-"):
        s = "$-$" + s[1:]
    return s


def tab(rows, header, colspec):
    out = [r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\botrule", r"\end{tabular}"]
    return "\n".join(out)


def tables(V):
    T = {}
    f = lambda k, d: f"{V[k]:.{d}f}"
    spec = pm.load_cec_module()
    conv, lim = pm.Converter(), pm.Limits()
    left = [(r"$N_s$", f"{spec.Ns}", "-"), (r"$I_{L,\mathrm{ref}}$", f"{spec.I_L_ref:.3f}", "A"),
            (r"$I_{0,\mathrm{ref}}$", f"{spec.I_o_ref*1e9:.3f}e-9", "A"), (r"$R_s$", f"{spec.R_s:.3f}", r"$\Omega$"),
            (r"$R_{\mathrm{sh,ref}}$", f"{spec.R_sh_ref:.1f}", r"$\Omega$"), (r"$a_{\mathrm{ref}}$", f"{spec.a_ref:.3f}", "V"),
            (r"$\alpha_I$ (CEC-adj.)", f"{spec.alpha_sc*1e3:.3f}", "mA/K"),
            (r"$I_{sc},V_{oc}$", f"{spec.Isc:.2f}, {spec.Voc:.1f}", "A, V"),
            (r"$I_{mp},V_{mp}$", f"{spec.Imp:.2f}, {spec.Vmp:.1f}", "A, V"),
            (r"$L,\ r_L$", f"{conv.L*1e3:.1f}, {conv.rL:.2f}", r"mH, $\Omega$"),
            (r"$C_{in},C_{dc}$", f"{conv.Cin*1e6:.0f}, {conv.Cdc*1e6:.0f}", r"$\mu$F"),
            (r"$R,\ f_{sw}$", f"{conv.R:.0f}, {conv.fsw/1e3:.0f}", r"$\Omega$, kHz"),
            (r"$T_c$", "0.5", "ms")]
    right = [(r"$d_{\min},d_{\max}$", f"{lim.d_min}, {lim.d_max}", "-"), (r"$\Delta d_{\max}$", f"{lim.dd_max}", "per $T_c$"),
             (r"$i_L^{\max}$", f"{lim.iL_max:.0f}", "A"), (r"$V_{dc}^{\min},V_{dc}^{\max}$", f"{lim.Vdc_min:.0f}, {lim.Vdc_max:.0f}", "V"),
             (r"$N_p,N_c$", "10, 5", "-"), (r"$Q_v,Q_f,R_d$", f"1, {V['T_Qf']:.0f}, {V['T_Rd']:.2f}", "-"),
             (r"$\rho,\rho_q$", "200, 5", "-"), (r"$\lambda,\sigma$", f"{V['T_lam']:.2f}, {V['T_sigma']:.1f}", "A"),
             (r"estimator scales", "0.05, 8", "-, K"), (r"estimator box", "[0.75,1.15], [-25,25]", "-, K"),
             (r"dither", f"{V['T_dither']:.2f}", "V"), (r"P\&O, INC step/period", f"{V['T_PO_dV']:.1f} V/{V['T_PO_T']:.0f} ms; {V['T_INC_dV']:.1f} V/{V['T_INC_T']:.0f} ms", ""),
             (r"PI $\omega_i,\omega_v$", "1200, 600", "rad/s")]
    n = max(len(left), len(right))
    left += [("", "", "")] * (n - len(left))
    right += [("", "", "")] * (n - len(right))
    rows = [" & ".join(list(l) + list(r)) + r" \\" for l, r in zip(left, right)]
    T["params"] = "\n".join([r"\begin{tabular}{@{}llr@{\hspace{1.5em}}llr@{}}", r"\toprule",
                             r"Symbol & Value & Unit & Symbol & Value & Unit \\", r"\midrule"] + rows + [r"\botrule", r"\end{tabular}"])
    rows = []
    for n_ in NAMES:
        c = CODE[n_]
        rows.append([TEXN[n_], f("A_%s_eta_pct" % c, 2), f("B_%s_eta_pct" % c, 2), f("C_%s_eta_pct" % c, 2),
                     f("B_%s_settle_ev1_s_ms" % c, 0), f("B_%s_vref_err_rms" % c, 3)])
    T["abc"] = tab(rows, ["Controller", "$\eta_A$", "$\eta_B$", "$\eta_C$", "$t_s$ [ms]", "$e_V$ [V]"], "@{}lrrrrr@{}")
    rows = []
    for n_ in NAMES:
        c = CODE[n_]
        rows.append([TEXN[n_]] + [f(f"D_{c}_{s}_eta_pct", 2) for s in SEV.values()] +
                    [f(f"D_{c}_10_vref_err_rms", 2), f(f"D_{c}_10_I_model_rmse_A", 2)])
    T["D"] = tab(rows, ["Controller", "$s{=}0$", "$0.5$", "$1$", "$1.5$", "$e_V$", "$e_I$"], "@{}lrrrrrr@{}")
    rows = []
    for n_ in NAMES:
        c = CODE[n_]
        rows.append([TEXN[n_], rf"{f(f'E_{c}_eta_pct', 2)}$\pm${f(f'E_{c}_eta_pct_sd', 3)}", f(f"H_{c}_Vdc_mean_in_load_step_V", 1),
                     f(f"H_{c}_Vdc_peak_V", 1), f(f"H_{c}_viol_pct", 0), f(f"H_{c}_eta_pct", 1)])
    T["EH"] = tab(rows, ["Controller", "E: $\eta$", "$\overline{V}_{dc}$", "peak", "$>$100 V [\%]", "H: $\eta$"], "@{}lrrrrr@{}")
    labs = ["clear_m7", "variable_m1", "variable_m4", "variable_m7", "variable_m10"]
    rows = [[TEXN[n_]] + [f"{V[f'F_{CODE[n_]}_{l}']:.1f}" for l in labs] for n_ in NAMES]
    T["F"] = tab(rows, ["Controller", "CL", "Jan", "Apr", "Jul", "Oct"], "@{}lrrrrr@{}")
    rows = []
    for k in ABL.values():
        rows.append([ABLTEX[k], f(f"abl_{k}_eta_pct", 2), f(f"abl_{k}_vref_err_rms", 2), f(f"abl_{k}_ss_osc_W", 2),
                     f(f"abl_{k}_t_ctl_med_us", 0)])
    T["abl"] = tab(rows, ["Variant", "$\eta$", "$e_V$", "osc.", "$t_{50}$"], "@{}lrrrr@{}")
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--template", default="main_template.tex")
    ap.add_argument("--out", default="main.tex")
    a = ap.parse_args()
    V = load(a.res)
    T = tables(V)
    with open(a.template, encoding="utf-8") as fh:
        txt = fh.read()

    def sub(m):
        key, f = m.group(1), m.group(2)
        if key.startswith("TABLE_"):
            return T[key[6:]]
        if key == "CLASSLINE":
            return ""
        assert key in V, f"missing key {key}"
        return fmt(V[key], f or "2")
    out = re.sub(r"@@([A-Za-z0-9_]+)(?:\|([a-z0-9]+))?@@", sub, txt)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(out)
    chk = out.replace("sn-apa,iicol", "sn-basic,iicol")
    with open(a.out.replace(".tex", "_check.tex"), "w", encoding="utf-8") as fh:
        fh.write(chk)
    print("built", a.out, "with", len(V), "values")


if __name__ == "__main__":
    main()
