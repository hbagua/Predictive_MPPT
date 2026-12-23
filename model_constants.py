#!/usr/bin/env python3
"""Model-derived constants used in the manuscript's analysis (written to results/model_constants.json)."""
import json
import os
import numpy as np
import pv_adaptive_mpc as pm

spec = pm.load_cec_module()
out = {}


def P(V, p):
    return V * pm.pv_i(V, p)


def d2P(V, p, h=1e-3):
    return (P(V + h, p) - 2 * P(V, p) + P(V - h, p)) / h ** 2


# 1. Curvature of the P-V curve at the MPP and relative power loss for a voltage error
cases = {
    "STC (1000 W/m2, 25 C)": (1000, 25),
    "300 W/m2, 40 C": (300, 40),
    "1000 W/m2, 65 C": (1000, 65),
    "600 W/m2, 10 C": (600, 10),
}
out["curvature"] = {}
for name, (G, T) in cases.items():
    p = pm.env_params(spec, G, T)
    v, i, Pm = pm.pv_mpp(p)
    c = d2P(v, p)
    loss = {f"{dv} V": 100 * (Pm - P(v + dv, p)) / Pm for dv in (0.25, 0.5, 1.0, 2.0)}
    loss_neg = {f"-{dv} V": 100 * (Pm - P(v - dv, p)) / Pm for dv in (0.25, 0.5, 1.0, 2.0)}
    out["curvature"][name] = {
        "Vmpp": v, "Pmpp": Pm, "d2P_dV2_W_per_V2": c,
        "quadratic_loss_pct_per_V2": 100 * 0.5 * abs(c) / Pm,
        "exact_loss_pct_plusdV": loss, "exact_loss_pct_minusdV": loss_neg,
    }

# 2. Sensitivity of V_mpp to the two estimated parameters (central differences)
p0 = pm.env_params(spec, 800, 40)
v0 = pm.pv_mpp(p0)[0]
dT = 0.5
vp = pm.pv_mpp(pm.theta_params(spec, 800, 40, (1.0, dT)))[0]
vm = pm.pv_mpp(pm.theta_params(spec, 800, 40, (1.0, -dT)))[0]
dk = 0.005
kp = pm.pv_mpp(pm.theta_params(spec, 800, 40, (1.0 + dk, 0.0)))[0]
km = pm.pv_mpp(pm.theta_params(spec, 800, 40, (1.0 - dk, 0.0)))[0]
out["Vmpp_sensitivity_800Wm2_40C"] = {
    "dVmpp_dDeltaT_V_per_K": (vp - vm) / (2 * dT),
    "dVmpp_dkph_V_per_unit": (kp - km) / (2 * dk),
    "Vmpp": v0,
}

# 3. G-dependence of V_mpp
out["Vmpp_vs_G_at_25C"] = {str(G): pm.pv_mpp(pm.env_params(spec, G, 25))[0] for G in (200, 400, 600, 800, 1000)}

# 4. Discretisation: dominant mode of the linearised plant at STC MPP
conv = pm.Converter()
p = pm.env_params(spec, 1000, 25)
v, i, Pm = pm.pv_mpp(p)
g = pm.pv_slope(v, i, p)
W = np.sqrt(Pm * conv.R)
d = 1 - v / W
A = np.array([
    [g / conv.Cin, -1 / conv.Cin, 0],
    [1 / conv.L, -conv.rL / conv.L, -(1 - d) / conv.L],
    [0, (1 - d) / conv.Cdc, -1 / (conv.R * conv.Cdc)],
])
ev = np.linalg.eigvals(A)
out["linearised_plant_at_STC_MPP"] = {
    "duty": d, "Vdc": W, "slope_dIdV_S": g,
    "eigenvalues_per_s": [[float(e.real), float(e.imag)] for e in ev],
}
Tc = 5e-4
out["forward_euler_stability_check"] = {
    "max|1+Tc*lambda|": float(max(abs(1 + Tc * e) for e in ev)),
    "max|exp(Tc*lambda)|": float(max(abs(np.exp(Tc * e)) for e in ev)),
}

os.makedirs("results", exist_ok=True)
with open("results/model_constants.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1)[:3500])
