
import numpy as np
from scipy.linalg import cho_factor, cho_solve

class _Info:
    def __init__(self, status, iters):
        self.status = status
        self.iter = iters

class _Res:
    def __init__(self, x, y, status, iters):
        self.x = x
        self.y = y
        self.info = _Info(status, iters)

class OSQP:
    def setup(self, P, q, A, l, u, verbose=False, eps_abs=1e-3, eps_rel=1e-3,
              max_iter=4000, polish=False, adaptive_rho=True):
        P_dense = P.toarray()
        self.P = P_dense + np.triu(P_dense, 1).T
        self.q = np.asarray(q, dtype=float)
        self.A = A.toarray()
        self.l = np.asarray(l, dtype=float)
        self.u = np.asarray(u, dtype=float)
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.max_iter = max_iter
        self.x0 = None
        self.y0 = None

    def warm_start(self, x=None, y=None):
        self.x0 = None if x is None else np.asarray(x, dtype=float).copy()
        self.y0 = None if y is None else np.asarray(y, dtype=float).copy()

    def solve(self):
        P, q, A, l, u = self.P, self.q, self.A, self.l, self.u
        n, m = P.shape[0], A.shape[0]
        sigma = 1e-6
        rho = 0.1
        # Pre-factor K = P + sigma I + rho A^T A
        At = A.T
        AtA = At @ A
        K = P + sigma * np.eye(n) + rho * AtA
        cf = cho_factor(K, lower=True, check_finite=False)

        x = np.zeros(n) if self.x0 is None else self.x0.copy()
        z = A @ x
        y = np.zeros(m) if self.y0 is None else self.y0.copy()
        alpha = 1.6

        for it in range(1, self.max_iter + 1):
            rhs = sigma * x - q + At @ (rho * z - y)
            x_tilde = cho_solve(cf, rhs, check_finite=False)
            Ax_tilde = A @ x_tilde
            x = alpha * x_tilde + (1.0 - alpha) * x
            z_prev = z
            z_hat = alpha * Ax_tilde + (1.0 - alpha) * z_prev
            z = np.clip(z_hat + y / rho, l, u)
            y = y + rho * (z_hat - z)

            if it % 25 == 0:
                Ax = A @ x
                r_prim = np.max(np.abs(Ax - z))
                r_dual = np.max(np.abs(P @ x + q + At @ y))
                eps_p = self.eps_abs + self.eps_rel * max(np.max(np.abs(Ax)), np.max(np.abs(z)), 1e-9)
                eps_d = self.eps_abs + self.eps_rel * max(np.max(np.abs(P @ x)), np.max(np.abs(q)), np.max(np.abs(At @ y)), 1e-9)
                if r_prim <= eps_p and r_dual <= eps_d:
                    return _Res(x, y, "solved", it)
                # Adaptive rho update
                if it % 50 == 0 and r_prim > 0 and r_dual > 0:
                    ratio = np.sqrt((r_prim / max(eps_p, 1e-12)) / (r_dual / max(eps_d, 1e-12)))
                    if ratio > 5.0 or ratio < 0.2:
                        rho = np.clip(rho * ratio, 1e-4, 1e4)
                        K = P + sigma * np.eye(n) + rho * AtA
                        cf = cho_factor(K, lower=True, check_finite=False)
        return _Res(x, y, "max_iter", self.max_iter)
