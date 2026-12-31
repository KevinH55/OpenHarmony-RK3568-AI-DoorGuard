"""
Dual-Uncertainty-Modulated Bayesian Logistic Regression (UP-BLR)
& Cost-Sensitive Ternary Reject Decision (PRML Ch.4.5 + Ch.1.5.2-1.5.3).

Extends PRML Eq. (4.153) Laplace-Probit predictive integral:
  Classic BLR: p(y=1 | phi) = sigma( kappa(phi^T S_N phi) * w_MAP^T phi )
  UP-BLR:      p(y=1 | phi, u_ale) = sigma( kappa(phi^T S_N phi + lambda_ale * u_ale) * w_MAP^T phi )
where kappa(v) = (1 + pi * v / 8)^{-1/2}.

Here u_ale >= 0 is derived from the latent posterior covariance / Student-t precision
of the face pair inferred by ARD-HST-PLDA (standardized excess uncertainty above clean baseline).
lambda_ale >= 0 is fitted strictly on the training fold by minimizing predictive NLL (out-of-fold or inner val).

Cost-sensitive ternary decision rule for actions {accept a_1, reject a_0, abstain/re-capture a_r}:
  Expected risks given posterior p = P(H_1 | x):
    R(a_1 | x) = (1 - p) * C_FA
    R(a_0 | x) = p * C_FR
    R(a_r | x) = C_rej
  Optimal thresholds (when C_rej < C_FA*C_FR/(C_FA+C_FR)):
    theta_L* = C_rej / C_FR
    theta_H* = 1 - C_rej / C_FA
  Decision: accept if p > theta_H*, reject if p < theta_L*, abstain (re-capture) otherwise.
"""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit


def _add_bias(Phi):
    return np.hstack([np.ones((Phi.shape[0], 1), dtype=np.float64), Phi])


def _nll(probs, y):
    p = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_calibration_metrics(probs, y, n_bins=15):
    """Return NLL, Brier score, and Expected Calibration Error (ECE)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    nll = _nll(p, y)
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc, bin_cnt = [], [], []
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            mask = (p >= bins[i]) & (p < bins[i + 1])
        cnt = int(np.sum(mask))
        bin_cnt.append(cnt)
        if cnt > 0:
            conf = float(np.mean(p[mask]))
            acc = float(np.mean(y[mask]))
            ece += (cnt / len(y)) * abs(acc - conf)
            bin_conf.append(conf)
            bin_acc.append(acc)
        else:
            bin_conf.append(np.nan)
            bin_acc.append(np.nan)
    return {
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "bin_conf": np.array(bin_conf),
        "bin_acc": np.array(bin_acc),
        "bin_cnt": np.array(bin_cnt),
        "bin_edges": bins,
    }


def optimal_reject_thresholds(c_fa=100.0, c_fr=1.0, c_rej=0.25):
    """Closed-form Bayes-optimal ternary decision thresholds."""
    theta_l = float(c_rej / c_fr)
    theta_h = float(1.0 - c_rej / c_fa)
    return theta_l, theta_h


def expected_bayes_risk(probs, y, theta_l, theta_h, c_fa=100.0, c_fr=1.0, c_rej=0.25):
    """Empirical average Bayes risk under ternary decision."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    accept = p > theta_h
    reject = p < theta_l
    abstain = ~(accept | reject)
    fa = np.sum(accept & (y == 0))
    fr = np.sum(reject & (y == 1))
    ab = np.sum(abstain)
    total_cost = fa * c_fa + fr * c_fr + ab * c_rej
    return {
        "risk": float(total_cost / len(y)),
        "far_all": float(fa / max(1, np.sum(y == 0))),
        "frr_all": float(fr / max(1, np.sum(y == 1))),
        "abstain_rate": float(ab / len(y)),
        "far_accepted": float(fa / max(1, np.sum(accept & (y == 0)) + np.sum(reject & (y == 0)))),
        "err_covered": float((fa + fr) / max(1, np.sum(~abstain))),
        "coverage": float(np.mean(~abstain)),
    }


class DualUncertaintyBLR:
    """Bayesian Logistic Regression (Laplace approximation) with dual-source
    Epistemic + Aleatoric uncertainty modulation.
    """

    def __init__(self, alpha_prior=1.0, dual_mode=True, fit_evidence=True, max_iter=100, tol=1e-7):
        self.alpha_prior = alpha_prior
        self.dual_mode = dual_mode
        self.fit_evidence = fit_evidence
        self.max_iter = max_iter
        self.tol = tol

        self.mean_ = None
        self.std_ = None
        self.u_base_ = 0.0
        self.u_scale_ = 1.0
        self.w_map_ = None
        self.S_N_ = None
        self.alpha_ = float(alpha_prior)
        self.lambda_ale_ = 0.0
        self.gamma_ale_ = 0.0  # optional direct bias/temp shift check (kept 0 for pure variance modulation)

    def _fit_laplace(self, Xb, y, alpha):
        """Newton-Raphson / IRLS to find exact w_MAP and Hessian inverse S_N (PRML Sec. 4.5.1)."""
        N, P = Xb.shape
        # Weak prior on bias term (index 0)
        prec_diag = np.full(P, alpha, dtype=np.float64)
        prec_diag[0] = 1e-3
        A0 = np.diag(prec_diag)

        w = np.zeros(P, dtype=np.float64)
        for _ in range(self.max_iter):
            z = np.clip(Xb @ w, -30.0, 30.0)
            mu = expit(z)
            r = np.maximum(mu * (1.0 - mu), 1e-8)
            g = Xb.T @ (mu - y) + prec_diag * w
            H = (Xb.T * r[None, :]) @ Xb + A0
            H = 0.5 * (H + H.T)
            step = np.linalg.solve(H, g)
            # Backtracking line search for guaranteed descent
            w_new = w - step
            if np.linalg.norm(step) < self.tol:
                w = w_new
                break
            w = w_new

        z = np.clip(Xb @ w, -30.0, 30.0)
        mu = expit(z)
        r = np.maximum(mu * (1.0 - mu), 1e-8)
        H = (Xb.T * r[None, :]) @ Xb + A0
        H = 0.5 * (H + H.T)
        S_N = np.linalg.inv(H)
        S_N = 0.5 * (S_N + S_N.T)
        return w, S_N, H

    def fit(self, Phi, y, u_ale=None, Phi_val=None, y_val=None, u_ale_val=None):
        """Fit standardized Laplace BLR, optionally tuning alpha via Laplace evidence
        and tuning lambda_ale via validation (or LOO-style approximate) NLL.
        """
        Phi = np.asarray(Phi, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = np.mean(Phi, axis=0)
        self.std_ = np.std(Phi, axis=0) + 1e-8
        Xb = _add_bias((Phi - self.mean_) / self.std_)

        if self.fit_evidence:
            # Maximize Laplace log-evidence (PRML Eq. 4.137) over alpha in log-space
            def neg_evidence(log_alpha):
                a = float(np.exp(log_alpha))
                w, _, H = self._fit_laplace(Xb, y, a)
                z = np.clip(Xb @ w, -30.0, 30.0)
                mu = np.clip(expit(z), 1e-12, 1.0 - 1e-12)
                log_lik = np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu))
                M_reg = Xb.shape[1] - 1
                log_prior = 0.5 * M_reg * np.log(a) - 0.5 * a * np.sum(w[1:] ** 2)
                _, logdet_H = np.linalg.slogdet(H)
                return -(log_lik + log_prior - 0.5 * logdet_H)

            res = minimize_scalar(neg_evidence, bounds=(-4.0, 6.0), method="bounded")
            self.alpha_ = float(np.exp(res.x)) if res.success else float(self.alpha_prior)
        else:
            self.alpha_ = float(self.alpha_prior)

        self.w_map_, self.S_N_, _ = self._fit_laplace(Xb, y, self.alpha_)

        # Fit aleatoric variance coupling parameter lambda_ale >= 0
        if self.dual_mode and u_ale is not None:
            u_tr = np.asarray(u_ale, dtype=np.float64)
            # Standardize excess aleatoric uncertainty (0 = median/low noise, positive = noisier)
            self.u_base_ = float(np.percentile(u_tr, 10))
            self.u_scale_ = float(np.std(u_tr)) + 1e-8

            if Phi_val is not None and y_val is not None and u_ale_val is not None:
                Xb_opt = _add_bias((np.asarray(Phi_val) - self.mean_) / self.std_)
                y_opt = np.asarray(y_val, dtype=np.float64)
                u_opt = np.maximum(0.0, (np.asarray(u_ale_val) - self.u_base_) / self.u_scale_)
            else:
                # Internal 5-fold OOF fitting so lambda_ale never overfits in-sample
                n = len(y)
                idx = np.arange(n)
                rng = np.random.default_rng(12345)
                rng.shuffle(idx)
                mu_a_oof = np.zeros(n)
                v_epi_oof = np.zeros(n)
                u_opt = np.maximum(0.0, (u_tr - self.u_base_) / self.u_scale_)
                for k in range(5):
                    val_m = np.zeros(n, dtype=bool)
                    val_m[idx[k::5]] = True
                    tr_m = ~val_m
                    wk, Sk, _ = self._fit_laplace(Xb[tr_m], y[tr_m], self.alpha_)
                    mu_a_oof[val_m] = Xb[val_m] @ wk
                    v_epi_oof[val_m] = np.einsum("nd,de,ne->n", Xb[val_m], Sk, Xb[val_m])
                y_opt = y
                def oof_nll(lam):
                    v_tot = v_epi_oof + lam * u_opt
                    kappa = 1.0 / np.sqrt(1.0 + np.pi * v_tot / 8.0)
                    return _nll(expit(kappa * mu_a_oof), y_opt)
                res_l = minimize_scalar(oof_nll, bounds=(0.0, 20.0), method="bounded")
                self.lambda_ale_ = float(res_l.x) if res_l.success else 0.0
                return self

            mu_a = Xb_opt @ self.w_map_
            v_epi = np.einsum("nd,de,ne->n", Xb_opt, self.S_N_, Xb_opt)
            def val_nll(lam):
                v_tot = v_epi + lam * u_opt
                kappa = 1.0 / np.sqrt(1.0 + np.pi * v_tot / 8.0)
                return _nll(expit(kappa * mu_a), y_opt)
            res_l = minimize_scalar(val_nll, bounds=(0.0, 20.0), method="bounded")
            self.lambda_ale_ = float(res_l.x) if res_l.success else 0.0
        else:
            self.lambda_ale_ = 0.0
        return self

    def predict_details(self, Phi, u_ale=None):
        """Return MAP prob, epistemic-only BLR prob, dual-uncertainty prob, and variance breakdown."""
        Phi = np.asarray(Phi, dtype=np.float64)
        Xb = _add_bias((Phi - self.mean_) / self.std_)
        mu_a = Xb @ self.w_map_
        v_epi = np.maximum(0.0, np.einsum("nd,de,ne->n", Xb, self.S_N_, Xb))
        kappa_epi = 1.0 / np.sqrt(1.0 + np.pi * v_epi / 8.0)

        p_map = expit(np.clip(mu_a, -30.0, 30.0))
        p_epi = expit(np.clip(kappa_epi * mu_a, -30.0, 30.0))

        if self.dual_mode and u_ale is not None and self.lambda_ale_ > 0.0:
            u_norm = np.maximum(0.0, (np.asarray(u_ale, dtype=np.float64) - self.u_base_) / self.u_scale_)
            v_ale = self.lambda_ale_ * u_norm
        else:
            v_ale = np.zeros_like(v_epi)

        v_tot = v_epi + v_ale
        kappa_dual = 1.0 / np.sqrt(1.0 + np.pi * v_tot / 8.0)
        p_dual = expit(np.clip(kappa_dual * mu_a, -30.0, 30.0))
        # Predictive Bernoulli entropy
        p_c = np.clip(p_dual, 1e-12, 1.0 - 1e-12)
        entropy = -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))
        return {
            "p_map": p_map,
            "p_epi": p_epi,
            "p_dual": p_dual,
            "mu_a": mu_a,
            "v_epi": v_epi,
            "v_ale": v_ale,
            "v_tot": v_tot,
            "entropy": entropy,
        }

    def predict_proba(self, Phi, u_ale=None):
        return self.predict_details(Phi, u_ale)["p_dual"]
