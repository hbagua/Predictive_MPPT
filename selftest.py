#!/usr/bin/env python3
"""Independent checks of the model code (run before trusting any controller result)."""
import math
import numpy as np
import pvlib
import pv_adaptive_mpc as pm

spec = pm.load_cec_module()
mod = pvlib.pvsystem.retrieve_sam("CECMod")["Kyocera_Solar_KC200GT"]
res = {}

# 1. env_params vs pvlib.calcparams_cec
worst = 0.0
for G, T in [(1000, 25), (600, 45), (200, 10), (800, 65)]:
    ref = pvlib.pvsystem.calcparams_cec(G, T, mod.alpha_sc, mod.a_ref, mod.I_L_ref, mod.I_o_ref,
                                        mod.R_sh_ref, mod.R_s, mod.Adjust)
    IL, I0, Rs, Rsh, A = pm.env_params(spec, G, T)
    mine = np.array([IL, I0, Rs, Rsh, A])
    theirs = np.array([ref[0], ref[1], ref[2], ref[3], ref[4]])
    worst = max(worst, float(np.max(np.abs(mine - theirs) / np.abs(theirs))))
res["env_params_max_rel_err_vs_pvlib"] = worst

# 2. pv_i vs pvlib.singlediode (lambertw) over a voltage sweep
worst = 0.0
for G, T in [(1000, 25), (300, 40), (800, 65)]:
    p = pm.env_params(spec, G, T)
    V = np.linspace(0, pm.pv_voc(p) * 0.999, 50)
    I_ref = pvlib.pvsystem.i_from_v(V, *[p[0], p[1], p[2], p[3], p[4]], method="lambertw")
    I_my = np.array([pm.pv_i(v, p) for v in V])
    worst = max(worst, float(np.max(np.abs(I_my - I_ref))))
res["pv_i_max_abs_err_A_vs_pvlib_lambertw"] = worst

# 3. dI/dV by implicit differentiation vs central finite difference
worst = 0.0
p = pm.env_params(spec, 700, 35)
for v in np.linspace(2, 0.95 * pm.pv_voc(p), 12):
    h = 1e-4
    fd = (pm.pv_i(v + h, p) - pm.pv_i(v - h, p)) / (2 * h)
    an = pm.pv_slope(v, pm.pv_i(v, p), p)
    worst = max(worst, abs(fd - an))
res["dIdV_max_abs_err_S"] = worst

# 4. MPP from dP/dV=0 vs pvlib.singlediode(ivcurve_pnts) maximum and datasheet
worst_P = 0.0
for G, T in [(1000, 25), (500, 25), (1000, 60), (200, 15)]:
    p = pm.env_params(spec, G, T)
    v, i, P = pm.pv_mpp(p)
    ref = pvlib.pvsystem.singlediode(*p, method="lambertw")
    worst_P = max(worst_P, abs(P - float(ref["p_mp"])) / float(ref["p_mp"]))
res["mpp_power_max_rel_err_vs_pvlib"] = worst_P
v, i, P = pm.pv_mpp(pm.env_params(spec, 1000, 25))
res["STC_model_Vmp_Imp_Pmp"] = [v, i, P]
res["STC_datasheet_Vmp_Imp_Pmp"] = [spec.Vmp, spec.Imp, spec.Vmp * spec.Imp]

# 5. regressor Jacobian of ExtRLS (theta = kph, dT) vs finite difference of the SDM current
est = pm.ExtRLS(spec)
V, G, T = 24.0, 800.0, 40.0
p = est.model(G, T)
I0_ = pm.pv_i(V, p)
H = est.jacobian(V, G, T, I0_, p)
fd = []
for k, h in ((0, 1e-6), (1, 1e-3)):
    th = est.theta.copy(); th[k] += h
    fd.append((pm.pv_i(V, est.model(G, T, th)) - I0_) / h)
res["regressor_jacobian_abs_err_[kph,dT]"] = np.abs(H - np.array(fd)).tolist()

# 6. identifiability: condition number of the SCALED regressor matrix over voltage windows
def cond_window(V0, V1, G=1000, T=25):
    rows = []
    for v in np.linspace(V0, V1, 20):
        p = est.model(G, T)
        I = pm.pv_i(v, p)
        rows.append(est.jacobian(v, G, T, I, p) * est.s)
    return float(np.linalg.cond(np.array(rows)))
res["cond_scaledregressor_MPP_only"] = cond_window(26.3, 26.3 + 1e-9)
res["cond_scaledregressor_window_25.8_26.8V"] = cond_window(25.8, 26.8)
res["cond_scaledregressor_window_20_31V"] = cond_window(20, 31)

# 7. plant steady-state at the MPP matching duty: power balance
conv, lim = pm.Converter(), pm.Limits()
plant = pm.Plant(spec, conv)
G, T = 1000.0, 25.0
p = plant.pv_params(G, T)
v, i, P = pm.pv_mpp(p)
# solve the duty for which Vpv = Vmpp at steady state: Vpv = (1-d)^... iterate with RK4 + bisection on d
def settle(d, G=G, T=T, t=2.0):
    x = np.array([v, i, math.sqrt(P * conv.R)])
    for _ in range(int(t / 5e-4)):
        x = plant.step(x, d, conv.R, G, T, 5e-4)
    return x
lo, hi = 0.3, 0.85
for _ in range(30):
    mid = 0.5 * (lo + hi)
    xs = settle(mid, t=0.6)
    if xs[0] > v:
        lo = mid
    else:
        hi = mid
d_mpp = 0.5 * (lo + hi)
xs = settle(d_mpp, t=1.5)
Ppv = xs[0] * pm.pv_i(xs[0], p)
Pout = xs[2] ** 2 / conv.R
Ploss_L = conv.rL * xs[1] ** 2
res["steady_state_at_MPP"] = {"d": d_mpp, "Vpv": xs[0], "Ppv_W": Ppv, "Pmpp_W": P,
                              "Pout_W": Pout, "balance_resid_W (Ppv-Pout-rL*iL^2)": Ppv - Pout - Ploss_L}
ripple = xs[0] * d_mpp / (conv.L * conv.fsw)
res["CCM_check"] = {"inductor_ripple_pp_A": ripple, "iL_avg_A": xs[1], "CCM_valid": bool(xs[1] > ripple / 2)}

# 8. Euler prediction error for one control period (one-step) vs RK4 plant
Tc = 5e-4
x = np.array([26.0, 7.0, 75.0]); d = 0.6
xp = plant.step(x, d, conv.R, G, T, Tc)
Ipv = pm.pv_i(x[0], p); g = pm.pv_slope(x[0], Ipv, p)
xe = np.array([x[0] + Tc / conv.Cin * (Ipv - x[1]),
               x[1] + Tc / conv.L * (x[0] - (1 - d) * x[2] - conv.rL * x[1]),
               x[2] + Tc / conv.Cdc * ((1 - d) * x[1] - x[2] / conv.R)])
res["euler_one_step_error_[V,A,V]"] = (xe - xp).tolist()
res["euler_one_step_error_pct_of_step"] = (np.abs(xe - xp) / (np.abs(xp - x) + 1e-12) * 100).tolist()

for k, v_ in res.items():
    print(f"{k}: {v_}")
