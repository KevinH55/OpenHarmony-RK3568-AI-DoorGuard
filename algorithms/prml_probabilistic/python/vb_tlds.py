"""
Variational Bayesian Heavy-Tailed Linear Dynamical System (VB-tLDS)
PRML Ch.13.3 (Linear Dynamical Systems) + Ch.2.3.7 (Student-t) + Ch.10.1 (Variational Inference)

State-space model:
    z_t = F z_{t-1} + v_t,       v_t ~ N(0, Q)
    y_t | z_t, w_t ~ N(H z_t, R / w_t),   w_t ~ Gamma(nu/2, nu/2)

We also support:
  1. Standard Gaussian Kalman Filter (classic LDS baseline)
  2. VB-tLDS (online variational Student-t observation noise, per-step fixed-point iterations)
  3. VB-tLDS-Diag (per-dimension independent Gamma scales w_{t,d} for axis-decoupled outliers)
  4. Huber-KF / Mahalanobis-Gated KF baselines for thorough comparison
  5. VB-tLDS-RTS (variational Student-t fixed-lag/offline smoother, optional reference)
"""

import numpy as np
from scipy.special import gammaln, digamma


def build_cv_matrices(dt=0.102, q_pos=1.5, q_scale=0.5, q_vel=4.0, r_pos=25.0, r_scale=25.0):
    """Build 6D constant-velocity state-space model matching RK3568 tracker:
    z = [cx, cy, w, h, vx, vy]^T, y = [cx, cy, w, h]^T.
    """
    F = np.array([
        [1, 0, 0, 0, dt, 0],
        [0, 1, 0, 0, 0, dt],
        [0, 0, 1, 0, 0,  0],
        [0, 0, 0, 1, 0,  0],
        [0, 0, 0, 0, 1,  0],
        [0, 0, 0, 0, 0,  1],
    ], dtype=np.float64)
    H = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ], dtype=np.float64)
    Q = np.diag([q_pos, q_pos, q_scale, q_scale, q_vel, q_vel]).astype(np.float64)
    R = np.diag([r_pos, r_pos, r_scale, r_scale]).astype(np.float64)
    return F, H, Q, R


def kalman_filter(Y, F, H, Q, R, z0=None, P0=None):
    """Standard Gaussian Kalman Filter (PRML Eq. 13.88-13.92)."""
    T, d = Y.shape
    m = F.shape[0]
    if z0 is None:
        z0 = np.zeros(m)
        z0[:d] = Y[0]
    if P0 is None:
        P0 = np.eye(m) * 100.0

    Z_est = np.zeros((T, m))
    P_est = np.zeros((T, m, m))
    nis = np.zeros(T)
    innov = np.zeros((T, d))

    z = z0.copy()
    P = P0.copy()
    I = np.eye(m)
    for t in range(T):
        if t == 0:
            z_pred = z0.copy()
            P_pred = P0.copy()
        else:
            z_pred = F @ z
            P_pred = F @ P @ F.T + Q
        v = Y[t] - H @ z_pred
        S = H @ P_pred @ H.T + R
        S_inv = np.linalg.inv(S)
        nis[t] = float(v @ S_inv @ v)
        innov[t] = v
        K = P_pred @ H.T @ S_inv
        z = z_pred + K @ v
        # Joseph stabilized covariance update
        IKH = I - K @ H
        P = IKH @ P_pred @ IKH.T + K @ R @ K.T
        P = 0.5 * (P + P.T)
        Z_est[t] = z
        P_est[t] = P
    return {"z": Z_est, "P": P_est, "nis": nis, "innov": innov}


def vb_tlds_filter(Y, F, H, Q, R, nu=3.0, n_vb_iter=10, z0=None, P0=None, diag_scale=False, estimate_nu=False):
    """Online Variational Bayesian Student-t LDS (VB-tLDS).

    At each time step t, approximates p(z_t, w_t | y_{1:t}) by factorized
    q(z_t) q(w_t) using mean-field coordinate ascent:
      q(w_t) = Gamma(a_t, b_t) with E[w_t] = a_t / b_t
      - Coupled multivariate Student-t (diag_scale=False):
          a_t = (nu + d) / 2
          b_t = (nu + E[(y_t - H z_t)^T R^{-1} (y_t - H z_t)]) / 2
          where E[(y-Hz)^T R^{-1} (y-Hz)] = e^T R^{-1} e + tr(R^{-1} H P_t H^T)
      - Per-dimension Student-t (diag_scale=True):
          a_{t,j} = (nu + 1) / 2
          b_{t,j} = (nu + (e_j^2 + (H P_t H^T)_{jj}) / R_{jj}) / 2
    """
    T, d = Y.shape
    m = F.shape[0]
    if z0 is None:
        z0 = np.zeros(m)
        z0[:d] = Y[0]
    if P0 is None:
        P0 = np.eye(m) * 100.0

    R_inv = np.linalg.inv(R)
    R_diag = np.diag(R).copy()
    I = np.eye(m)

    Z_est = np.zeros((T, m))
    P_est = np.zeros((T, m, m))
    W_est = np.zeros((T, d)) if diag_scale else np.zeros(T)
    R_eff_trace = np.zeros(T)
    elbo_hist = []

    z = z0.copy()
    P = P0.copy()
    for t in range(T):
        if t == 0:
            z_pred = z0.copy()
            P_pred = P0.copy()
        else:
            z_pred = F @ z
            P_pred = F @ P @ F.T + Q
        P_pred_inv = np.linalg.inv(P_pred + 1e-12 * I)

        # Initialize w_t = 1
        w = np.ones(d) if diag_scale else 1.0
        z_cur = z_pred.copy()
        P_cur = P_pred.copy()

        step_elbos = []
        for it in range(n_vb_iter):
            if t == 0:
                # Keep frame-0 initialization clean
                z_cur = Y[0].copy()
                z_vec = z0.copy()
                z_vec[:d] = z_cur
                z_cur = z_vec
                P_cur = P0.copy()
                break
            if diag_scale:
                R_eff = np.diag(R_diag / np.maximum(w, 1e-6))
            else:
                R_eff = R / max(w, 1e-6)
            S = H @ P_pred @ H.T + R_eff
            S_inv = np.linalg.inv(S)
            K = P_pred @ H.T @ S_inv
            v = Y[t] - H @ z_pred
            z_cur = z_pred + K @ v
            IKH = I - K @ H
            P_cur = IKH @ P_pred @ IKH.T + K @ R_eff @ K.T
            P_cur = 0.5 * (P_cur + P_cur.T)

            # Update q(w_t)
            err = Y[t] - H @ z_cur
            HPHT = H @ P_cur @ H.T
            if diag_scale:
                quad = (err ** 2 + np.diag(HPHT)) / R_diag
                a = 0.5 * (nu + 1.0)
                b = 0.5 * (nu + quad)
                w = a / b
            else:
                quad = float(err @ R_inv @ err + np.trace(R_inv @ HPHT))
                a = 0.5 * (nu + d)
                b = 0.5 * (nu + quad)
                w = a / b

            # Track local ELBO up to constants
            if not diag_scale:
                ew = a / b
                elogw = digamma(a) - np.log(b)
                sign_p, logdet_p = np.linalg.slogdet(P_cur + 1e-12 * I)
                dz = z_cur - z_pred
                e_prior = -0.5 * (dz @ P_pred_inv @ dz + np.trace(P_pred_inv @ P_cur))
                e_lik = 0.5 * d * elogw - 0.5 * ew * quad
                e_w = (0.5 * nu - 1.0) * elogw - 0.5 * nu * ew
                h_z = 0.5 * logdet_p
                h_w = a - np.log(b) + gammaln(a) + (1.0 - a) * digamma(a)
                step_elbos.append(float(e_prior + e_lik + e_w + h_z + h_w))

        z = z_cur
        P = P_cur
        Z_est[t] = z
        P_est[t] = P
        W_est[t] = w
        if diag_scale:
            R_eff_trace[t] = float(np.sum(R_diag / np.maximum(w, 1e-6)))
        else:
            R_eff_trace[t] = float(np.trace(R) / max(w, 1e-6))
        if step_elbos:
            elbo_hist.append(step_elbos)

    return {"z": Z_est, "P": P_est, "w": W_est, "R_eff_trace": R_eff_trace, "elbo_hist": elbo_hist}


def huber_kalman_filter(Y, F, H, Q, R, c_huber=1.345, z0=None, P0=None):
    """M-estimation Huber-weighted Kalman Filter baseline."""
    T, d = Y.shape
    m = F.shape[0]
    if z0 is None:
        z0 = np.zeros(m)
        z0[:d] = Y[0]
    if P0 is None:
        P0 = np.eye(m) * 100.0
    R_inv = np.linalg.inv(R)
    I = np.eye(m)
    Z_est = np.zeros((T, m))
    W_est = np.zeros(T)
    z, P = z0.copy(), P0.copy()
    for t in range(T):
        if t == 0:
            z, P = z0.copy(), P0.copy()
            Z_est[0] = z
            W_est[0] = 1.0
            continue
        z_pred = F @ z
        P_pred = F @ P @ F.T + Q
        v = Y[t] - H @ z_pred
        S_nom = H @ P_pred @ H.T + R
        d_mah = np.sqrt(max(1e-12, float(v @ np.linalg.inv(S_nom) @ v)))
        w = 1.0 if d_mah <= c_huber else (c_huber / d_mah)
        R_eff = R / max(w, 1e-6)
        S = H @ P_pred @ H.T + R_eff
        K = P_pred @ H.T @ np.linalg.inv(S)
        z = z_pred + K @ v
        IKH = I - K @ H
        P = IKH @ P_pred @ IKH.T + K @ R_eff @ K.T
        Z_est[t] = z
        W_est[t] = w
    return {"z": Z_est, "w": W_est}


def rts_smoother_vb_tlds(Y, F, H, Q, R, nu=3.0, n_outer=15, z0=None, P0=None):
    """Offline Variational Bayesian Student-t RTS Smoother (reference)."""
    T, d = Y.shape
    m = F.shape[0]
    if z0 is None:
        z0 = np.zeros(m)
        z0[:d] = Y[0]
    if P0 is None:
        P0 = np.eye(m) * 100.0
    R_inv = np.linalg.inv(R)
    I = np.eye(m)
    w = np.ones(T)
    Z_s = np.zeros((T, m))
    P_s = np.zeros((T, m, m))
    for _ in range(n_outer):
        # Forward Kalman pass with current w_t
        Z_f = np.zeros((T, m))
        P_f = np.zeros((T, m, m))
        Z_p = np.zeros((T, m))
        P_p = np.zeros((T, m, m))
        for t in range(T):
            if t == 0:
                zp, Pp = z0.copy(), P0.copy()
            else:
                zp = F @ Z_f[t - 1]
                Pp = F @ P_f[t - 1] @ F.T + Q
            Z_p[t], P_p[t] = zp, Pp
            R_eff = R / max(w[t], 1e-6)
            S = H @ Pp @ H.T + R_eff
            K = Pp @ H.T @ np.linalg.inv(S)
            Z_f[t] = zp + K @ (Y[t] - H @ zp)
            IKH = I - K @ H
            P_f[t] = IKH @ Pp @ IKH.T + K @ R_eff @ K.T
        # Backward RTS pass
        Z_s[-1], P_s[-1] = Z_f[-1], P_f[-1]
        for t in range(T - 2, -1, -1):
            G = P_f[t] @ F.T @ np.linalg.inv(P_p[t + 1] + 1e-12 * I)
            Z_s[t] = Z_f[t] + G @ (Z_s[t + 1] - Z_p[t + 1])
            P_s[t] = P_f[t] + G @ (P_s[t + 1] - P_p[t + 1]) @ G.T
        # Update w_t
        for t in range(T):
            err = Y[t] - H @ Z_s[t]
            quad = float(err @ R_inv @ err + np.trace(R_inv @ H @ P_s[t] @ H.T))
            w[t] = (nu + d) / (nu + quad)
    return {"z": Z_s, "P": P_s, "w": w}
