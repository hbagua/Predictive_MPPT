#!/usr/bin/env python3
"""Run all experiments and save raw results.  Usage:
    python run_experiments.py --out results [--only tune,A,B,C,D,E,F,abl]
Every number reported later is read from the files written here.
Seeds are fixed.  Tuning uses a profile that is NOT used for reporting.
"""
import argparse
import itertools
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import pv_adaptive_mpc as pm

Tc = 5e-4
spec = pm.load_cec_module()
conv = pm.Converter()
LIM = pm.Limits()
NOISE_LITE = pm.Noise(sV=0.03, sI=0.015, sG=0.005, delay=1)
NOISE_E = pm.Noise(sV=0.05, sI=0.02, sG=0.01, delay=1, adc_bits=12)
TUNE_SEEDS = (11, 12, 13, 14)
TEST_SEEDS = (101, 102, 103)
MM_TUNE = pm.MISMATCH_D.scaled(0.5)


# ---------------- environment profiles ----------------
def env_tune(t):
    G = 1000 if t < 0.3 else 500 if t < 0.6 else 800 if t < 0.9 else 300 if t < 1.2 else 700
    return float(G), 30.0


def Rfun_tune(t):
    return 40.0 if 0.9 <= t < 1.4 else 30.0


def env_A(t):
    return 1000.0, 25.0


def env_B(t):
    """Steps, ramp, cloud-like dip (synthetic stress test, NOT measured dynamics)."""
    if t < 0.5:
        G = 1000.0
    elif t < 1.5:
        G = 400.0
    elif t < 2.0:
        G = 400.0 + 500.0 * (t - 1.5) / 0.5          # 1000 W/m2/s ramp
    elif t < 2.5:
        G = 900.0
    elif t < 2.7:
        G = 900.0 - 650.0 * 0.5 * (1 - np.cos(2 * np.pi * (t - 2.5) / 0.2))  # cosine dip to 250
    else:
        G = 900.0
    return float(G), 35.0


def env_C(t):
    T = 25.0 if t < 0.5 else 65.0 if t > 2.0 else 25.0 + 40.0 * (t - 0.5) / 1.5
    return 800.0, float(T)


def env_D(t):
    return (800.0 if t < 0.75 else 500.0), 40.0


def env_E(t):
    return 1000.0, 30.0


def Rfun_E(t):
    return 30.0 if (t < 1.0 or t >= 2.0) else 45.0


# ---------------- controller factory ----------------
def make(name, params):
    kind = {"P&O": "po", "INC": "inc", "MPC-INC": "mpc_inc", "MPC-nom": "mpc_nom",
            "Adapt-PI": "adapt_pi", "AMPC": "mpc_ad"}[name]
    return pm.Controller(name, Tc, conv, LIM, spec, kind, params.get(name, {}))


def run(ctrl, env, T_end, **kw):
    return pm.simulate(ctrl, env, T_end, spec, conv, kw.pop("lim", LIM), Tc, **kw)


def i_pred_rmse(o, use_theta):
    """RMS error of the model PV current at the logged voltage (every 4th sample)."""
    err = []
    for k in range(0, len(o["t"]), 4):
        th = (o["th0"][k], o["th1"][k]) if use_theta else (1.0, 0.0)
        p = pm.theta_params(spec, o["G"][k], o["T"][k], th)
        err.append(pm.pv_i(o["Vpv"][k], p) - o["Ipv"][k])
    return float(np.sqrt(np.mean(np.square(err))))


def settle_after(o, t0, t1, tol=0.02):
    """Time from t0 until |Ppv-Pmpp| <= tol*Pmpp holds for the rest of [t0, t1]; nan if never."""
    m = (o["t"] >= t0) & (o["t"] < t1)
    ok = np.abs(o["Ppv"][m] - o["Pmpp"][m]) <= tol * o["Pmpp"][m]
    bad = np.where(~ok)[0]
    if len(bad) == 0:
        return 0.0
    if bad[-1] == len(ok) - 1:
        return float("nan")
    return float(o["t"][m][bad[-1]] + o["Tc"] - t0)


def stats(rows):
    df = pd.DataFrame(rows)
    return df.mean().to_dict(), df.std(ddof=1).to_dict() if len(df) > 1 else {k: 0.0 for k in df}


# ---------------- tuning ----------------
def tune(out):
    t0 = time.time()
    best = {}

    def score(name, params, mm=MM_TUNE, seeds=TUNE_SEEDS, T_end=1.8):
        c = make(name, {name: params})
        etas = [pm.metrics(run(c, env_tune, T_end, mismatch=mm, noise=NOISE_LITE, Rfun=Rfun_tune,
                               seed=s), LIM, t_start=0.1)["eta_pct"] for s in seeds]
        return float(np.mean(etas))

    log = {}
    for name in ("P&O", "INC"):
        grid = [dict(dV=dv, T_ref=tr, tol=tol) for dv in (0.1, 0.2, 0.4, 0.8)
                for tr in (0.005, 0.01, 0.02, 0.04) for tol in ((0.0,) if name == "P&O" else (0.0, 0.02))]
        res = [(score(name, g), g) for g in grid]
        res.sort(key=lambda x: -x[0])
        best[name] = res[0][1]
        log[name] = [(r[0], r[1]) for r in res[:5]]
    mpc_grid = [dict(mpc=dict(Qf=qf, Rd=rd)) for qf in (0.0, 5.0, 20.0) for rd in (0.02, 0.1, 0.5, 2.0)]
    res = [(score("MPC-nom", g), g) for g in mpc_grid]
    res.sort(key=lambda x: -x[0])
    best["MPC-nom"] = res[0][1]
    log["MPC-nom"] = [(r[0], r[1]) for r in res[:5]]
    best["MPC-INC"] = dict(best["INC"], **best["MPC-nom"])
    eres = []
    for sg, lam, dith in itertools.product((0.02, 0.05, 0.1, 0.2, 0.5), (0.98, 0.99, 0.995, 0.999),
                                           (0.1, 0.2, 0.4)):
        g = dict(dither=dith, est=dict(sigma=sg, lam=lam))
        eres.append((score("Adapt-PI", g), g))
    eres.sort(key=lambda x: -x[0])
    best["Adapt-PI"] = eres[0][1]
    best["AMPC"] = dict(best["MPC-nom"], **eres[0][1])
    dres = [(r[0], r[1]) for r in eres[:8]]
    log["estimator_top8"] = dres
    json.dump({"best": best, "top5": log, "tuning_profile": "env_tune, mismatch=0.5*D, noise lite, delay 1",
               "seeds": TUNE_SEEDS, "objective": "mean eta_pct over t>=0.1 s",
               "wall_s": time.time() - t0}, open(os.path.join(out, "tuning.json"), "w"), indent=2,
              default=str)
    return best


# ---------------- scenarios ----------------
NAMES = ["P&O", "INC", "MPC-INC", "MPC-nom", "Adapt-PI", "AMPC"]


def save_trace(out, tag, traces):
    np.savez_compressed(os.path.join(out, f"traces_{tag}.npz"),
                        **{f"{n}__{k}": v for n, o in traces.items() for k, v in o.items()
                           if isinstance(v, np.ndarray)})


def scen_simple(out, tag, env, T_end, params, t_start=0.0, mismatch=pm.Mismatch(), noise=pm.Noise(),
                Rfun=None, lim=LIM, seeds=(0,), events=()):
    rows, traces = [], {}
    for n in NAMES:
        c = make(n, params)
        ms = []
        for s in seeds:
            o = run(c, env, T_end, mismatch=mismatch, noise=noise, Rfun=Rfun, lim=lim, seed=s)
            m = pm.metrics(o, lim, t_start=t_start)
            m["vref_err_rms"] = float(np.sqrt(np.mean((o["vref"] - o["Vmpp"])[o["t"] >= t_start] ** 2)))
            m["I_model_rmse_A"] = i_pred_rmse(o, c.est is not None)
            for ie, (e0, e1) in enumerate(events):
                m[f"settle_ev{ie + 1}_s"] = settle_after(o, e0, e1)
            ms.append(m)
            if s == seeds[0]:
                traces[n] = o
        mean, sd = stats(ms)
        rows.append(dict(controller=n, **mean, **{k + "_sd": v for k, v in sd.items() if k in ("eta_pct", "RMSE_V")}))
    pd.DataFrame(rows).to_csv(os.path.join(out, f"scenario_{tag}.csv"), index=False)
    save_trace(out, tag, traces)
    return rows


def scen_D(out, params):
    rows = []
    traces = {}
    for sev in (0.0, 0.5, 1.0, 1.5):
        mm = pm.MISMATCH_D.scaled(sev)
        for n in NAMES:
            c = make(n, params)
            ms = []
            for s in TEST_SEEDS:
                o = run(c, env_D, 1.5, mismatch=mm, noise=NOISE_LITE, seed=s)
                m = pm.metrics(o, LIM, t_start=0.3)
                m["vref_err_rms"] = float(np.sqrt(np.mean((o["vref"] - o["Vmpp"])[o["t"] >= 0.3] ** 2)))
                m["I_model_rmse_A"] = i_pred_rmse(o, c.est is not None)
                ms.append(m)
                if s == TEST_SEEDS[0] and sev == 1.0:
                    traces[n] = o
            mean, sd = stats(ms)
            rows.append(dict(severity=sev, controller=n, **mean, eta_pct_sd=sd["eta_pct"]))
    pd.DataFrame(rows).to_csv(os.path.join(out, "scenario_D.csv"), index=False)
    save_trace(out, "D", traces)


def scen_E(out, params):
    lim = replace(LIM, d_max=0.70)
    mm = pm.MISMATCH_D.scaled(0.5)
    rows, traces = [], {}
    seeds = tuple(range(201, 211))
    for n in NAMES:
        c = make(n, params)
        ms = []
        for s in seeds:
            o = run(c, env_E, 3.0, mismatch=mm, noise=NOISE_E, Rfun=Rfun_E, lim=lim, seed=s)
            m = pm.metrics(o, lim, t_start=0.3)
            ms.append(m)
            if s == seeds[0]:
                traces[n] = o
        df = pd.DataFrame(ms)
        rows.append(dict(controller=n, **df.mean().to_dict(),
                         eta_pct_sd=df["eta_pct"].std(ddof=1), eta_pct_min=df["eta_pct"].min(),
                         eta_pct_max=df["eta_pct"].max(), n_seeds=len(seeds)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "scenario_E.csv"), index=False)
    save_trace(out, "E", traces)


def tmy_days(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "tmy3_poa.csv"), index_col=0, parse_dates=True)
    df["date"] = df.index.date
    picks = {}
    stat = []
    for d, g in df.groupby("date"):
        gg = g["G_poa_Wm2"].values
        pk = gg.max()
        var = np.abs(np.diff(gg)).sum() / max(gg.sum(), 1.0)
        stat.append((d, pk, var, d.month))
    st = pd.DataFrame(stat, columns=["date", "peak", "var", "month"])
    for mth in (1, 4, 7, 10):
        s = st[(st.month == mth) & (st.peak > 400)]
        picks[f"variable_m{mth}"] = s.sort_values("var").iloc[-1]["date"]
    s = st[(st.month == 7) & (st.peak > 700)]
    picks["clear_m7"] = s.sort_values("var").iloc[0]["date"]
    return df, picks


def scen_F(out, params, data_dir):
    df, picks = tmy_days(data_dir)
    mm = pm.MISMATCH_D.scaled(0.5)
    rows, traces = [], {}
    SEG, RAMP = 0.1, 0.02
    for label, day in picks.items():
        g = df[df["date"] == day]
        g = g[g["G_poa_Wm2"] > 5.0]
        Gh, Th = g["G_poa_Wm2"].values, g["T_cell_C"].values
        nh = len(Gh)

        def env(t, Gh=Gh, Th=Th, nh=nh):
            h = min(int(t / SEG), nh - 1)
            u = min((t - h * SEG) / RAMP, 1.0)
            hp = max(h - 1, 0)
            return float(Gh[hp] + u * (Gh[h] - Gh[hp])), float(Th[hp] + u * (Th[h] - Th[hp]))

        for n in NAMES:
            c = make(n, params)
            p0 = pm.env_params(spec, Gh[0], Th[0])
            x0 = np.array([0.9 * pm.pv_voc(p0), 0.0, 60.0])
            o = run(c, env, nh * SEG, mismatch=mm, noise=NOISE_LITE, seed=7, x0=x0)
            m = pm.metrics(o, LIM, t_start=0.1)
            rows.append(dict(day=str(day), label=label, controller=n, hours=nh,
                             G_peak=float(Gh.max()), **m))
            if label == "variable_m7" or label == "clear_m7":
                traces[f"{label}__{n}"] = o
    pd.DataFrame(rows).to_csv(os.path.join(out, "scenario_F.csv"), index=False)
    save_trace(out, "F", {k: v for k, v in traces.items()})
    json.dump({k: str(v) for k, v in picks.items()}, open(os.path.join(out, "scenario_F_days.json"), "w"),
              indent=2)


def scen_H(out, params):
    """Bus-voltage constraint test: R 30 -> 60 ohm needs 110 V for full power; Vdc_max = 100 V."""
    def Rf(t):
        return 60.0 if 0.8 <= t < 1.8 else 30.0
    rows, traces = [], {}
    for n in NAMES:
        c = make(n, params)
        ms = []
        for sd in TEST_SEEDS:
            o = run(c, env_E, 2.5, noise=NOISE_LITE, Rfun=Rf, seed=sd)
            m = pm.metrics(o, LIM, t_start=0.3)
            w = (o["t"] >= 1.0) & (o["t"] < 1.8)
            m["Vdc_peak_V"] = float(o["Vdc"][o["t"] >= 0.3].max())
            m["Vdc_mean_in_load_step_V"] = float(o["Vdc"][w].mean())
            m["P_pv_mean_in_load_step_W"] = float(o["Ppv"][w].mean())
            m["P_mpp_in_load_step_W"] = float(o["Pmpp"][w].mean())
            ms.append(m)
            if sd == TEST_SEEDS[0]:
                traces[n] = o
        df = pd.DataFrame(ms)
        rows.append(dict(controller=n, **df.mean().to_dict()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "scenario_H.csv"), index=False)
    save_trace(out, "H", traces)


def ablations(out, params):
    mm = pm.MISMATCH_D
    rows = []

    def one(tag, ctrl):
        ms = []
        for s in TEST_SEEDS:
            o = run(ctrl, env_D, 1.5, mismatch=mm, noise=NOISE_LITE, seed=s)
            m = pm.metrics(o, LIM, t_start=0.3)
            m["vref_err_rms"] = float(np.sqrt(np.mean((o["vref"] - o["Vmpp"])[o["t"] >= 0.3] ** 2)))
            m["th0_end"], m["th1_end"] = float(o["th0"][-1]), float(o["th1"][-1])
            ms.append(m)
        df = pd.DataFrame(ms)
        rows.append(dict(variant=tag, **df.mean().to_dict(), eta_pct_sd=df["eta_pct"].std(ddof=1)))

    base = params["AMPC"]
    one("AMPC (base)", pm.Controller("a", Tc, conv, LIM, spec, "mpc_ad", base))
    one("MPC no adaptation", make("MPC-nom", params))
    one("Adaptation without MPC", make("Adapt-PI", params))
    one("AMPC no dither", pm.Controller("a", Tc, conv, LIM, spec, "mpc_ad", dict(base, dither=0.0)))
    for lam in (0.95, 0.98, 0.995, 0.9995):
        one(f"AMPC lambda={lam}", pm.Controller("a", Tc, conv, LIM, spec, "mpc_ad",
                                                dict(base, est=dict(base.get("est", {}), lam=lam))))
    for Np in (3, 5, 10, 20):
        mp = dict(base.get("mpc", {}), Np=Np, Nc=min(5, Np))
        one(f"AMPC Np={Np}", pm.Controller("a", Tc, conv, LIM, spec, "mpc_ad", dict(base, mpc=mp)))
    for th0 in ((0.8, -10.0), (1.2, 10.0), (1.0, 20.0)):
        one(f"AMPC theta0={th0}", pm.Controller("a", Tc, conv, LIM, spec, "mpc_ad",
                                                dict(base, est=dict(base.get("est", {}), theta0=th0))))
    pd.DataFrame(rows).to_csv(os.path.join(out, "ablation.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--only", default="tune,A,B,C,D,E,F,H,abl")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    todo = a.only.split(",")
    tj = os.path.join(a.out, "tuning.json")
    if "tune" in todo or not os.path.exists(tj):
        params = tune(a.out)
    else:
        params = json.load(open(tj))["best"]
    t0 = time.time()
    if "A" in todo:
        scen_simple(a.out, "A", env_A, 1.0, params, events=((0.0, 1.0),))
    if "B" in todo:
        scen_simple(a.out, "B", env_B, 3.5, params, t_start=0.2, events=((0.5, 1.5), (2.7, 3.5)))
    if "C" in todo:
        scen_simple(a.out, "C", env_C, 2.5, params, t_start=0.2)
    if "D" in todo:
        scen_D(a.out, params)
    if "E" in todo:
        scen_E(a.out, params)
    if "F" in todo:
        scen_F(a.out, params, a.data)
    if "H" in todo:
        scen_H(a.out, params)
    if "abl" in todo:
        ablations(a.out, params)
    print("done, wall %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
