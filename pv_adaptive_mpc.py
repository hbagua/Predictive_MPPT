#!/usr/bin/env python3
"""Adaptive MPC-based MPPT for a single-diode PV module + boost converter.

Software-only simulation.  Nothing here is hardware evidence, and wall-clock times
measured in Python do not demonstrate real-time capability.

Contents
  1. Single-diode model (SDM): implicit current by Newton iteration, analytic
     dI/dV by implicit differentiation, MPP voltage from dP/dV = 0.
  2. Averaged CCM boost converter with input capacitor, RK4 plant integration.
  3. Extended RLS (recursive Gauss-Newton) estimator of two SDM parameters
     (kph, dT), with regularised forgetting, trust region and projection.
  4. Controllers: P&O, INC (PI cascade), MPC with INC reference, MPC with nominal
     model-based reference, adaptive reference + PI cascade (no MPC), adaptive MPC.
  5. Simulator, scenarios, metrics.

Notation (SI): Vpv [V], iL [A], Vdc [V], d duty ratio [-], Tc control period [s].
"""
import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq

import osqp

K_B_EV = 8.617333262e-5  # Boltzmann constant [eV/K]
EG_REF = 1.121           # band gap at reference [eV]
DEG_DT = -0.0002677      # band-gap temperature coefficient [1/K]
T_REF_K = 298.15


# ----------------------------------------------------------------------------
# 1. Single-diode model
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ModuleSpec:
    """De Soto / CEC single-diode parameters at STC (1000 W/m2, 25 degC)."""
    Ns: int
    I_L_ref: float    # photocurrent [A]
    I_o_ref: float    # diode saturation current [A]
    R_s: float        # series resistance [ohm]
    R_sh_ref: float   # shunt resistance at 1000 W/m2 [ohm]
    a_ref: float      # modified ideality factor n*Ns*Vth at 25 degC [V]
    alpha_sc: float   # Isc temperature coefficient, adjusted per CEC [A/K]
    Isc: float
    Voc: float
    Imp: float
    Vmp: float


def load_cec_module(name="Kyocera_Solar_KC200GT"):
    """Read the module from the CEC library bundled with pvlib (file sam-library-cec-modules-2019-03-05.csv)."""
    import pvlib
    m = pvlib.pvsystem.retrieve_sam("CECMod")[name]
    return ModuleSpec(
        Ns=int(m["N_s"]), I_L_ref=float(m["I_L_ref"]), I_o_ref=float(m["I_o_ref"]),
        R_s=float(m["R_s"]), R_sh_ref=float(m["R_sh_ref"]), a_ref=float(m["a_ref"]),
        alpha_sc=float(m["alpha_sc"]) * (1.0 - float(m["Adjust"]) / 100.0),
        Isc=float(m["I_sc_ref"]), Voc=float(m["V_oc_ref"]),
        Imp=float(m["I_mp_ref"]), Vmp=float(m["V_mp_ref"]))


def env_params(spec, G, Tc_C, kph=1.0, kRs=1.0, kRsh=1.0, ka=1.0):
    """SDM parameters (IL, I0, Rs, Rsh, A) at irradiance G and cell temperature Tc_C.

    kph, kRs, kRsh, ka are multiplicative factors on photocurrent, series resistance,
    shunt resistance and modified ideality factor A = a*Ns*Vth (used for the plant
    mismatch and for the estimator).
    """
    Tk = Tc_C + 273.15
    G = max(G, 1e-3)
    Eg = EG_REF * (1.0 + DEG_DT * (Tk - T_REF_K))
    A = spec.a_ref * ka * Tk / T_REF_K
    IL = (G / 1000.0) * (spec.I_L_ref + spec.alpha_sc * (Tk - T_REF_K)) * kph
    I0 = spec.I_o_ref * (Tk / T_REF_K) ** 3 * math.exp(
        EG_REF / (K_B_EV * T_REF_K) - Eg / (K_B_EV * Tk))
    Rsh = spec.R_sh_ref * 1000.0 / G * kRsh
    return (IL, I0, spec.R_s * kRs, Rsh, A)


def pv_i(V, p, Ig=None):
    """Solve I = IL - I0(exp((V+I Rs)/A)-1) - (V+I Rs)/Rsh for I (Newton).

    F(I) is concave and strictly decreasing, so Newton started at or to the right of
    the root converges monotonically; starting left of it overshoots once to the right.
    """
    IL, I0, Rs, Rsh, A = p
    I = IL if Ig is None else min(Ig, IL)
    for _ in range(40):
        x = min((V + I * Rs) / A, 120.0)
        e = math.exp(x)
        F = IL - I0 * (e - 1.0) - (V + I * Rs) / Rsh - I
        dF = -(I0 * Rs / A) * e - Rs / Rsh - 1.0
        step = F / dF
        I -= step
        if abs(step) < 1e-11:
            break
    return I


def pv_gd(V, I, p):
    """g_d = (I0/A) exp((V+I Rs)/A) + 1/Rsh  (differential diode+shunt conductance)."""
    IL, I0, Rs, Rsh, A = p
    return (I0 / A) * math.exp(min((V + I * Rs) / A, 120.0)) + 1.0 / Rsh


def pv_slope(V, I, p):
    """dI/dV by implicit differentiation: -g_d / (1 + Rs g_d)."""
    gd = pv_gd(V, I, p)
    return -gd / (1.0 + p[2] * gd)


def pv_dPdV(V, p, Ig=None):
    I = pv_i(V, p, Ig)
    return I + V * pv_slope(V, I, p)


def pv_voc(p):
    IL, I0, Rs, Rsh, A = p
    hi = A * math.log(IL / I0 + 1.0) + 1.0
    return brentq(lambda v: pv_i(v, p), 0.0, hi, xtol=1e-6)


def pv_mpp(p, V0=None):
    """MPP voltage, current, power from dP/dV = 0 (secant/Newton, brentq fallback)."""
    voc = pv_voc(p)
    if V0 is not None and 0.3 * voc < V0 < 0.99 * voc:
        v, h = V0, 1e-3
        for _ in range(8):
            f0 = pv_dPdV(v, p)
            f1 = pv_dPdV(v + h, p)
            df = (f1 - f0) / h
            if df >= 0.0:
                break
            vn = v - f0 / df
            if not (0.2 * voc < vn < voc):
                break
            if abs(vn - v) < 1e-5:
                v = vn
                I = pv_i(v, p)
                return v, I, v * I
            v = vn
    v = brentq(lambda x: pv_dPdV(x, p), 0.05 * voc, voc * 0.9999, xtol=1e-6)
    I = pv_i(v, p)
    return v, I, v * I


# ----------------------------------------------------------------------------
# 2. Boost converter (averaged CCM) and plant
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Converter:
    L: float = 5e-3        # inductance [H]
    rL: float = 0.1        # inductor series resistance [ohm]
    Cin: float = 470e-6    # input capacitance [F]
    Cdc: float = 470e-6    # output capacitance [F]
    R: float = 30.0        # load resistance [ohm]
    fsw: float = 20e3      # switching frequency [Hz] (ripple/CCM check only)


@dataclass(frozen=True)
class Limits:
    d_min: float = 0.05
    d_max: float = 0.90
    dd_max: float = 0.05    # max duty change per control period
    iL_max: float = 12.0    # [A]
    iL_min: float = 0.0
    Vdc_min: float = 20.0   # [V]
    Vdc_max: float = 100.0  # [V]


@dataclass(frozen=True)
class Mismatch:
    """Plant-vs-nominal differences (multiplicative)."""
    kph: float = 1.0
    kRs: float = 1.0
    kRsh: float = 1.0
    ka: float = 1.0
    kL: float = 1.0
    kCin: float = 1.0
    kCdc: float = 1.0
    kR: float = 1.0
    dT: float = 0.0     # true cell temperature minus temperature given to controller [K]

    def scaled(self, s):
        """Interpolate between no mismatch (s=0) and this mismatch (s=1)."""
        mult = [1.0 + s * (getattr(self, f) - 1.0) for f in
                ("kph", "kRs", "kRsh", "ka", "kL", "kCin", "kCdc", "kR")]
        return Mismatch(*mult, dT=s * self.dT)


MISMATCH_D = Mismatch(kph=0.93, kRs=1.6, kRsh=0.6, ka=1.03, kL=0.8, kCin=1.2, kCdc=0.8, dT=12.0)


class Plant:
    """True plant: SDM source + averaged boost, RK4 with sub-stepping."""

    def __init__(self, spec, conv, mismatch=Mismatch(), n_sub=5):
        self.spec, self.m, self.n_sub = spec, mismatch, n_sub
        self.L = conv.L * mismatch.kL
        self.Cin = conv.Cin * mismatch.kCin
        self.Cdc = conv.Cdc * mismatch.kCdc
        self.rL = conv.rL
        self.R0 = conv.R

    def pv_params(self, G, T):
        m = self.m
        return env_params(self.spec, G, T + m.dT, m.kph, m.kRs, m.kRsh, m.ka)

    def f(self, x, d, R, p):
        V, i, W = x
        Ipv = pv_i(V, p, self._Ig)
        self._Ig = Ipv
        return (
            (Ipv - i) / self.Cin,
            (V - (1.0 - d) * W - self.rL * i) / self.L,
            ((1.0 - d) * i - W / R) / self.Cdc,
        )

    def step(self, x, d, R, G, T, Tc):
        p = self.pv_params(G, T)
        h = Tc / self.n_sub
        self._Ig = None
        x = tuple(x)
        for _ in range(self.n_sub):
            k1 = self.f(x, d, R, p)
            x2 = tuple(a + 0.5 * h * b for a, b in zip(x, k1))
            k2 = self.f(x2, d, R, p)
            x3 = tuple(a + 0.5 * h * b for a, b in zip(x, k2))
            k3 = self.f(x3, d, R, p)
            x4 = tuple(a + h * b for a, b in zip(x, k3))
            k4 = self.f(x4, d, R, p)
            x = tuple(a + h / 6.0 * (b + 2 * c + 2 * e + g)
                      for a, b, c, e, g in zip(x, k1, k2, k3, k4))
            if x[1] < 0.0:       # diode blocks: CCM boundary (DCM not modelled)
                x = (x[0], 0.0, x[2])
        return np.array(x)


# ----------------------------------------------------------------------------
# 3. Extended RLS estimator  theta = (kph, dT)
# ----------------------------------------------------------------------------
def theta_params(spec, G, T, theta):
    """SDM parameters for estimate theta = (kph, dT): photocurrent scale and effective
    cell-temperature offset [K] relative to the temperature the controller is given."""
    return env_params(spec, G, T + theta[1], kph=theta[0])


class ExtRLS:
    """Extended RLS (recursive Gauss-Newton) with regularised forgetting, theta = (kph, dT).

    Measurement model y = h(theta; V, G, T) + noise, h = SDM current at the measured
    voltage.  The regressor is the Jacobian H = dh/dtheta (analytic for kph via implicit
    differentiation, central finite difference for dT), so the nonlinear regression is
    handled by linearising about the current estimate; plain linear RLS is not used.

    Information form (scaled coordinates theta = theta0 + s*z, prior information L0 = I):
        L_k = lam L_{k-1} + (1-lam) L0 + H H' / sigma^2
        z_k = z_{k-1} + L_k^{-1} [ H r / sigma^2 - (1-lam) L0 z_{k-1} ],   r = y - h
    i.e. exponential forgetting *toward the prior* theta0, so directions that the data
    do not excite (the regressor is rank-one at a single operating point) are anchored
    instead of drifting under noise.  Safeguards: trust region |dz| <= max_step per
    update, projection of theta onto a box, residual dead-zone.
    """

    def __init__(self, spec, lam=0.98, scale=(0.05, 8.0), sigma=0.5, max_step=0.05,
                 lo=(0.75, -25.0), hi=(1.15, 25.0), deadband=0.0, theta0=(1.0, 0.0),
                 prior_theta=(1.0, 0.0)):
        self.spec, self.lam, self.max_step, self.sig2 = spec, lam, max_step, sigma ** 2
        self.s = np.array(scale, dtype=float)
        self.L0 = np.eye(2)
        self.Lam = np.eye(2)
        self.prior = np.array(prior_theta, dtype=float)
        self.theta = np.array(theta0, dtype=float)
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.deadband = deadband

    def model(self, G, T, theta=None):
        return theta_params(self.spec, G, T, self.theta if theta is None else theta)

    def jacobian(self, V, G, T, Ih, p):
        gd = pv_gd(V, Ih, p)
        den = 1.0 + p[2] * gd
        dkph = (p[0] / self.theta[0]) / den
        h = 0.05
        pp = theta_params(self.spec, G, T, (self.theta[0], self.theta[1] + h))
        pn = theta_params(self.spec, G, T, (self.theta[0], self.theta[1] - h))
        dT = (pv_i(V, pp, Ih) - pv_i(V, pn, Ih)) / (2 * h)
        return np.array([dkph, dT])

    def update(self, V, I, G, T):
        p = self.model(G, T)
        Ih = pv_i(V, p, I)
        H = self.jacobian(V, G, T, Ih, p) * self.s
        r = I - Ih
        z = (self.theta - self.prior) / self.s
        if abs(r) <= self.deadband:
            H = np.zeros(2)
            r = 0.0
        self.Lam = self.lam * self.Lam + (1 - self.lam) * self.L0 + np.outer(H, H) / self.sig2
        rhs = H * r / self.sig2 - (1 - self.lam) * (self.L0 @ z)
        dz = np.clip(np.linalg.solve(self.Lam, rhs), -self.max_step, self.max_step)
        self.theta = np.clip(self.theta + self.s * dz, self.lo, self.hi)
        return self.theta


# ----------------------------------------------------------------------------
# 4. Controllers
# ----------------------------------------------------------------------------
@dataclass
class Meas:
    Vpv: float
    Ipv: float
    iL: float
    Vdc: float
    G: float
    T: float


class PICascade:
    """Voltage PI (outer) -> inductor-current PI (inner) with feed-forward."""

    def __init__(self, Tc, conv, lim, wi=1200.0, wv=600.0, Vdc_nom=78.0):
        self.Tc, self.conv, self.lim = Tc, conv, lim
        self.Kpi = wi * conv.L / Vdc_nom
        self.Kii = self.Kpi * conv.rL / conv.L
        self.Kpv = wv * conv.Cin
        self.Kiv = self.Kpv * wv / 3.0
        self.Iv = 0.0
        self.Ii = 0.0

    def reset(self):
        self.Iv = self.Ii = 0.0

    def step(self, m, vref):
        lim = self.lim
        ev = m.Vpv - vref
        iref_unsat = m.Ipv + self.Kpv * ev + self.Iv
        iref = min(max(iref_unsat, lim.iL_min), lim.iL_max * 0.95)
        if iref == iref_unsat:
            self.Iv += self.Kiv * self.Tc * ev
        ei = iref - m.iL
        d_ff = 1.0 - (m.Vpv - self.conv.rL * m.iL) / max(m.Vdc, 1.0)
        d_unsat = d_ff + self.Kpi * ei + self.Ii
        d = min(max(d_unsat, lim.d_min), lim.d_max)
        if d == d_unsat:
            self.Ii += self.Kii * self.Tc * ei
        return d


class RefHillClimb:
    """P&O or INC reference generator (perturbs the voltage reference)."""

    def __init__(self, kind, Tc, T_ref, dV, v0, tol=0.0, avg_n=8, spec=None):
        self.spec = spec
        self.kind, self.n_upd = kind, max(1, int(round(T_ref / Tc)))
        self.dV, self.tol, self.vref = dV, tol, v0
        self.avg_n, self.buf = min(avg_n, max(1, self.n_upd // 3)), []
        self.k = 0
        self.prev = None
        self.dir = 1.0

    def step(self, m):
        self.buf.append((m.Vpv, m.Ipv))
        if len(self.buf) > self.avg_n:
            self.buf.pop(0)
        self.k += 1
        if self.k % self.n_upd:
            return self.vref
        V = float(np.mean([b[0] for b in self.buf]))
        I = float(np.mean([b[1] for b in self.buf]))
        if I < 0.02 * self.spec.Isc:      # (almost) open circuit: fractional-Voc restart
            self.vref = 0.78 * self.spec.Voc
            self.prev = None
            return self.vref
        if self.prev is not None:
            Vp, Ip = self.prev
            dV, dI = V - Vp, I - Ip
            if self.kind == "po":
                dP = V * I - Vp * Ip
                if dP < -1e-9:
                    self.dir = -self.dir
            else:  # incremental conductance
                thr = max(self.tol, 0.03)           # noise floor [A] for the dV ~ 0 branch
                if abs(dV) < 1e-4:
                    if dI > thr:
                        self.dir = 1.0
                    elif dI < -thr:
                        self.dir = -1.0
                    else:
                        self.dir = 0.0
                else:
                    err = dI / dV + I / max(V, 1e-3)
                    if abs(err) <= self.tol:
                        self.dir = 0.0
                    else:
                        self.dir = 1.0 if err > 0 else -1.0
            self.vref += self.dir * self.dV
        else:
            self.vref += self.dir * self.dV
        # anti-windup (reference stays within 1.5 V of the measured voltage) and absolute clamp
        self.vref = min(max(self.vref, V - 1.5), V + 1.5)
        self.vref = min(max(self.vref, 0.35 * self.spec.Voc), 0.95 * self.spec.Voc)
        self.prev = (V, I)
        return self.vref


class MPCCore:
    """Constrained finite-horizon MPC for the voltage-tracking problem."""

    def __init__(self, Tc, conv, lim, Np=10, Nc=5, Qv=1.0, Qf=0.0, Rd=0.02,
                 rho=200.0, Vn=26.3, rho_q=5.0, eps=1e-6, max_iter=4000):
        self.Tc, self.c, self.lim = Tc, conv, lim
        self.Np, self.Nc, self.Qv, self.Qf, self.Rd = Np, Nc, Qv, Qf, Rd
        self.rho, self.Vn, self.rho_q = rho, Vn, rho_q
        self.eps, self.max_iter = eps, max_iter
        self.dplan = None
        self.d_prev = 0.5
        self.stat = {"solves": 0, "failures": 0, "slack_active": 0}
        self._x = None
        self._y = None

    def reset(self, d0=0.5):
        self.dplan = None
        self.d_prev = d0
        self._x = self._y = None

    def solve(self, x0, Im, Vm, g, Vref, d_prev, R=None):
        Np, Nc, Tc, c, lim = self.Np, self.Nc, self.Tc, self.c, self.lim
        if self.dplan is None:
            dplan = np.full(Np, d_prev)
        else:
            dplan = np.concatenate([self.dplan[1:], self.dplan[-1:]])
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
            A = np.array([[1 + Tc * g / c.Cin, -Tc / c.Cin, 0.0],
                          [Tc / c.L, 1 - Tc * c.rL / c.L, -Tc * (1 - d) / c.L],
                          [0.0, Tc * (1 - d) / c.Cdc, 1 - Tc / (R * c.Cdc)]])
            B = np.array([0.0, Tc * W / c.L, -Tc * i / c.Cdc])
            S = A @ S
            S[:, min(j, Nc - 1)] += B
            Sx[j] = S
        Vb, ib, Wb = xs[1:, 0], xs[1:, 1], xs[1:, 2]
        Jv = Sx[:, 0, :] / self.Vn
        Ji = Sx[:, 1, :]
        Jw = Sx[:, 2, :]
        r = (Vb - Vref) / self.Vn
        w = np.full(Np, self.Qv)
        w[-1] += self.Qf
        dn = lim.dd_max
        D = np.eye(Nc) - np.eye(Nc, k=-1)
        dprev_vec = np.concatenate([[d_prev], dbar[:Nc - 1]])
        cdel = dbar[:Nc] - dprev_vec
        wr = self.Rd / dn ** 2
        sc = lim.dd_max
        Puu = 2 * sc ** 2 * (Jv.T @ (w[:, None] * Jv) + wr * D.T @ D)
        qu = 2 * sc * (Jv.T @ (w * r) + wr * D.T @ cdel)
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
            rows.append(blk), lo.append(l), up.append(u)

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
        A = np.vstack(rows)
        l = np.concatenate(lo)
        u = np.concatenate(up)
        prob = osqp.OSQP()
        prob.setup(P=sp.csc_matrix(np.triu(P)), q=q, A=sp.csc_matrix(A), l=l, u=u,
                   verbose=False, eps_abs=self.eps, eps_rel=self.eps, max_iter=self.max_iter,
                   polish=False, adaptive_rho=True)
        if self._x is not None:
            prob.warm_start(x=self._x, y=self._y)
        res = prob.solve()
        self.stat["solves"] += 1
        st = res.info.status
        if st not in ("solved", "solved inaccurate") or res.x is None or not np.all(np.isfinite(res.x)):
            self.stat["failures"] += 1
            self._x = self._y = None
            return d_prev, False
        self._x, self._y = res.x, res.y
        z = res.x
        if max(z[Nc], z[Nc + 1]) > 1e-4:
            self.stat["slack_active"] += 1
        u0 = dbar[:Nc] + sc * z[:Nc]
        plan = np.concatenate([u0, np.full(Np - Nc, u0[-1])])
        self.dplan = plan
        d = float(min(max(u0[0], lim.d_min), lim.d_max))
        d = float(min(max(d, d_prev - lim.dd_max), d_prev + lim.dd_max))
        return d, True


class Controller:
    """Common interface.  `kind` selects the algorithm."""

    def __init__(self, name, Tc, conv, lim, spec, kind, cfg=None):
        cfg = cfg or {}
        self.name, self.kind, self.Tc, self.conv, self.lim, self.spec = name, kind, Tc, conv, lim, spec
        self.cfg = cfg
        self.d_prev = 0.5
        self.vref = 0.8 * spec.Voc
        self.theta = np.array([1.0, 0.0])
        self.pi = PICascade(Tc, conv, lim, **cfg.get("pi", {}))
        self.mpc = None
        self.est = None
        self.ref_gen = None
        self.k = 0
        self.n_ref = max(1, int(round(cfg.get("T_vref", 2e-3) / Tc)))
        self.dither_amp = cfg.get("dither", 0.0)
        self.dither_n = max(1, int(round(cfg.get("dither_T", 8e-3) / Tc / 2)))
        self.fail = 0
        self.delay = 0
        self.Gl = 1.0 / conv.R
        self.tau_load = cfg.get("tau_load", 0.02)
        v0 = 0.8 * spec.Voc
        if kind in ("po", "inc", "mpc_inc"):
            self.ref_gen = RefHillClimb("po" if kind == "po" else "inc", Tc,
                                        cfg.get("T_ref", 0.04), cfg.get("dV", 0.5), v0,
                                        tol=cfg.get("tol", 0.0), spec=spec)
        if kind in ("mpc_inc", "mpc_nom", "mpc_ad"):
            self.mpc = MPCCore(Tc, conv, lim, **cfg.get("mpc", {}))
        if kind in ("adapt_pi", "mpc_ad"):
            self.est = ExtRLS(spec, **cfg.get("est", {}))
        self._Vm_cache = v0

    def reset(self):
        self.d_prev = 0.5
        self.k = 0
        self.Gl = 1.0 / self.conv.R
        self.vref = 0.8 * self.spec.Voc
        self.pi.reset()
        if self.mpc:
            self.mpc.reset()
            self.mpc.stat = {"solves": 0, "failures": 0, "slack_active": 0}
        if self.est:
            self.est = ExtRLS(self.spec, **self.cfg.get("est", {}))
        if self.ref_gen:
            g = self.ref_gen
            self.ref_gen = RefHillClimb(g.kind, self.Tc, g.n_upd * self.Tc, g.dV,
                                        0.8 * self.spec.Voc, tol=g.tol, spec=self.spec)

    def _model_vref(self, m):
        th = self.est.theta if self.est else (1.0, 0.0)
        p = theta_params(self.spec, m.G, m.T, th)
        v, _, _ = pv_mpp(p, self._Vm_cache)
        self._Vm_cache = v
        return v, p

    def step(self, m):
        self.k += 1
        kind = self.kind
        if self.est is not None:
            if (m.G > 20.0 and abs(m.Vpv - self.vref) <= self.cfg.get("gate_V", 3.0)
                    and 0.05 * self.spec.Isc * m.G / 1000.0 <= m.Ipv <= 1.2 * self.spec.Isc * m.G / 1000.0):
                self.theta = self.est.update(m.Vpv, m.Ipv, m.G, m.T).copy()
        if kind in ("po", "inc"):
            self.vref = self.ref_gen.step(m)
            d = self.pi.step(m, self.vref)
        elif kind == "adapt_pi":
            if self.k % self.n_ref == 1:
                self.vref, _ = self._model_vref(m)
            d = self.pi.step(m, self.vref + self._dither())
        else:
            if kind == "mpc_inc":
                self.vref = self.ref_gen.step(m)
                th = (1.0, 0.0)
            else:
                if self.k % self.n_ref == 1:
                    self.vref, _ = self._model_vref(m)
                th = self.est.theta if self.est else (1.0, 0.0)
            p = theta_params(self.spec, m.G, m.T, th)
            Ih = pv_i(m.Vpv, p, m.Ipv)
            g = pv_slope(m.Vpv, Ih, p)
            if m.iL > 0.3 and m.Vdc > 10.0:
                gi = (1.0 - self.d_prev) * m.iL / m.Vdc
                self.Gl = min(max(self.Gl + self.Tc / self.tau_load * (gi - self.Gl), 1 / 300.0), 1 / 5.0)
            Rhat = 1.0 / self.Gl
            x0 = np.array([m.Vpv, m.iL, m.Vdc])
            if self.delay > 0:
                c, Tc = self.conv, self.Tc
                dd = self.d_prev
                x0 = np.array([m.Vpv + Tc / c.Cin * (m.Ipv - m.iL),
                               m.iL + Tc / c.L * (m.Vpv - (1 - dd) * m.Vdc - c.rL * m.iL),
                               m.Vdc + Tc / c.Cdc * ((1 - dd) * m.iL - m.Vdc * self.Gl)])
            d, ok = self.mpc.solve(x0, m.Ipv, m.Vpv, g, self.vref + self._dither(), self.d_prev, Rhat)
            self.fail += (not ok)
        self.d_prev = d
        return d

    def _dither(self):
        if self.dither_amp == 0.0 or self.kind not in ("adapt_pi", "mpc_ad"):
            return 0.0
        return self.dither_amp * (1.0 if (self.k // self.dither_n) % 2 == 0 else -1.0)


# ----------------------------------------------------------------------------
# 5. Simulator, scenarios, metrics
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Noise:
    sV: float = 0.0
    sI: float = 0.0
    sG: float = 0.0
    delay: int = 0
    adc_bits: int = 0


def _quant(x, fs, bits):
    if bits <= 0:
        return x
    lsb = fs / (2 ** bits)
    return round(x / lsb) * lsb


def simulate(ctrl, env, T_end, spec, conv, lim, Tc=5e-4, mismatch=Mismatch(),
             Rfun=None, noise=Noise(), seed=0, x0=None, log_every=1, true_mpp_every=1):
    """Run one closed-loop simulation.  env(t) -> (G, Tcell)."""
    rng = np.random.default_rng(seed)
    plant = Plant(spec, conv, mismatch)
    # Apply scenario limits to the controller as well as to the metrics
    ctrl.lim = ctrl.pi.lim = lim
    if ctrl.mpc:
        ctrl.mpc.lim = lim
    ctrl.reset()
    ctrl.delay = noise.delay
    n = int(round(T_end / Tc))
    if x0 is None:
        x0 = np.array([0.95 * spec.Voc, 0.0, 60.0])
    x = np.array(x0, dtype=float)
    Rf = Rfun or (lambda t: conv.R * mismatch.kR)
    nlog = n // log_every
    keys = ["t", "G", "T", "Vpv", "Ipv", "iL", "Vdc", "d", "vref", "Pmpp", "Vmpp", "Rl",
            "th0", "th1", "tctl"]
    out = {k: np.zeros(nlog) for k in keys}
    dq = [0.5] * (noise.delay + 1)
    last_mpp = (spec.Vmp, 0.0, 0.0)
    tctl = []
    for k in range(n):
        t = k * Tc
        G, T = env(t)
        R = Rf(t)
        p = plant.pv_params(G, T)
        Ipv = pv_i(x[0], p)
        Vm = x[0] + noise.sV * rng.standard_normal()
        Im = Ipv + noise.sI * rng.standard_normal()
        iLm = x[1] + noise.sI * rng.standard_normal()
        Wm = x[2] + noise.sV * rng.standard_normal()
        if noise.adc_bits:
            Vm, Wm = _quant(Vm, 120.0, noise.adc_bits), _quant(Wm, 120.0, noise.adc_bits)
            Im, iLm = _quant(Im, 16.0, noise.adc_bits), _quant(iLm, 16.0, noise.adc_bits)
        Gm = max(G * (1.0 + noise.sG * rng.standard_normal()), 1.0)
        t0 = time.perf_counter()
        d_cmd = ctrl.step(Meas(Vm, Im, iLm, Wm, Gm, T))
        tctl.append(time.perf_counter() - t0)
        dq.append(d_cmd)
        d_app = dq.pop(0)
        if k % true_mpp_every == 0:
            last_mpp = pv_mpp(p, last_mpp[0] if last_mpp[0] > 1 else None)
        if k % log_every == 0:
            j = k // log_every
            if j < nlog:
                for key, val in zip(keys, [t, G, T, x[0], Ipv, x[1], x[2], d_app, ctrl.vref,
                                           last_mpp[2], last_mpp[0], R, ctrl.theta[0],
                                           ctrl.theta[1], tctl[-1]]):
                    out[key][j] = val
        x = plant.step(x, d_app, R, G, T, Tc)
    out["Ppv"] = out["Vpv"] * out["Ipv"]
    out["Pout"] = out["Vdc"] ** 2 / out["Rl"]
    out["Tc"] = Tc * log_every
    out["stat"] = dict(ctrl.mpc.stat) if ctrl.mpc else {}
    return out


def metrics(o, lim, t_start=0.0, settle_tol=0.02, ss_window=0.2):
    t = o["t"]
    m = t >= t_start
    dt = o["Tc"]
    P, Pm = o["Ppv"][m], o["Pmpp"][m]
    e = (o["Vpv"] - o["Vmpp"])[m]
    eta = 100 * P.sum() / Pm.sum()
    eta_c = 100 * o["Pout"][m].sum() / max(P.sum(), 1e-9)
    ok = np.abs(P - Pm) <= settle_tol * Pm
    bad = np.where(~ok)[0]
    settle = (t[m][bad[-1]] - t_start + dt) if len(bad) else 0.0
    tail = t >= (t[-1] - ss_window)
    viol = np.mean((o["iL"][m] > lim.iL_max + 1e-3) | (o["iL"][m] < lim.iL_min - 1e-3) |
                   (o["Vdc"][m] > lim.Vdc_max + 1e-3) | (o["Vdc"][m] < lim.Vdc_min - 1e-3))
    sat = np.mean((o["d"][m] <= lim.d_min + 1e-6) | (o["d"][m] >= lim.d_max - 1e-6))
    tc = o["tctl"]
    return {
        "eta_pct": float(eta), "eta_conv_pct": float(eta_c),
        "E_pv_J": float(P.sum() * dt), "E_out_J": float(o["Pout"][m].sum() * dt),
        "RMSE_V": float(np.sqrt(np.mean(e ** 2))), "IAE_V": float(np.abs(e).sum() * dt),
        "ISE_V": float((e ** 2).sum() * dt), "settle_s": float(settle),
        "ss_osc_W": float(np.std(o["Ppv"][tail])), "viol_frac": float(viol),
        "sat_frac": float(sat),
        "t_ctl_med_us": float(np.median(tc) * 1e6), "t_ctl_p95_us": float(np.percentile(tc, 95) * 1e6),
        "t_ctl_p99_us": float(np.percentile(tc, 99) * 1e6), "t_ctl_max_us": float(np.max(tc) * 1e6),
        "solver_failures": int(o["stat"].get("failures", 0)),
        "solver_slack_frac": float(o["stat"].get("slack_active", 0) / max(o["stat"].get("solves", 1), 1)),
    }
