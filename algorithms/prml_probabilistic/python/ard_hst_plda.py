"""
Quality-Aware Heteroscedastic Student-t Variational PLDA with ARD (ARD-HST-PLDA)
Extends PRML Ch.2.3.7 (Student-t), Ch.6.4.4 (ARD), Ch.10.1 (Variational EM), Ch.12.2 (PPCA/FA).

Generative model for face embedding x_n in R^D of identity c_n with quality indicator q_n:
    h_c ~ N(0, I_M)
    u_n ~ Gamma(nu/2, nu/2)
    f_m | alpha_m, Sigma ~ N(0, alpha_m^{-1} Sigma)   (conjugate matrix-normal ARD prior)
    x_n | h_{c_n}, u_n, q_n ~ N(mu + F h_{c_n}, (s(q_n) / u_n) * Sigma)
    where s(q_n) = exp(beta_1 * q_n), with q_n standardized to mean 0, std 1.

Supports controlled ablations via flags:
  - heavy_tail=False, hetero=False, use_ard=False -> Gaussian PLDA
  - heavy_tail=True,  hetero=False, use_ard=False -> Student-t PLDA
  - heavy_tail=True,  hetero=True,  use_ard=False -> HST-PLDA
  - heavy_tail=True,  hetero=True,  use_ard=True  -> ARD-HST-PLDA (full)
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import digamma, gammaln


def _safe_slogdet_inv(A):
    """Return (log|A^{-1}|, A^{-1}) for SPD matrix A."""
    L = np.linalg.cholesky(A)
    logdet_A = 2.0 * np.sum(np.log(np.diag(L)))
    A_inv = np.linalg.inv(L)
    A_inv = A_inv.T @ A_inv
    return -logdet_A, 0.5 * (A_inv + A_inv.T)


def _solve_spd(A, B):
    """Solve A X = B for SPD matrix A."""
    L = np.linalg.cholesky(A)
    Y = np.linalg.solve(L, B)
    return np.linalg.solve(L.T, Y)


class ARDHSTPLDA:
    def __init__(
        self,
        n_latent=128,
        heavy_tail=True,
        hetero=True,
        use_ard=True,
        nu_init=12.0,
        learn_nu=True,
        nu_bounds=(2.5, 80.0),
        beta_clip=1.2,
        n_iter=35,
        cov_shrink=0.15,
        ard_prune_thresh=1e-2,
        ard_energy_frac=None,
        random_state=42,
        tol=1e-4,
        verbose=False,
    ):
        self.n_latent = n_latent
        self.heavy_tail = heavy_tail
        self.hetero = hetero
        self.use_ard = use_ard
        self.nu_init = nu_init
        self.learn_nu = learn_nu
        self.nu_bounds = nu_bounds
        self.beta_clip = beta_clip
        self.n_iter = n_iter
        self.cov_shrink = cov_shrink
        self.ard_prune_thresh = ard_prune_thresh
        self.ard_energy_frac = ard_energy_frac
        self.random_state = random_state
        self.tol = tol
        self.verbose = verbose

        # Learned parameters
        self.mu_ = None
        self.q_mean_ = 0.0
        self.q_std_ = 1.0
        self.F_ = None
        self.Sigma_ = None
        self.Lambda_ = None
        self.alpha_ = None
        self.beta1_ = 0.0
        self.nu_ = float(nu_init)
        self.active_idx_ = None
        self.V_diag_ = None
        self.psi_ = None
        self.W_proj_ = None  # shape (M_active, D): V^T F^T Lambda
        self.elbo_history_ = []
        self.ard_rel_energy_ = None
        self.train_eu_ = None
        self.train_sq_ = None

    def _std_q(self, q):
        if q is None or not self.hetero:
            return np.zeros(0 if q is None else len(q), dtype=np.float64)
        qs = (np.asarray(q, dtype=np.float64) - self.q_mean_) / (self.q_std_ + 1e-8)
        return np.clip(qs, -3.5, 3.5)

    def _prep_diag_space(self):
        """Pre-diagonalize G = F^T Lambda F for fast O(M) exact test-time LLR."""
        F = self.F_
        Lam = self.Lambda_
        G = F.T @ Lam @ F
        G = 0.5 * (G + G.T)
        eigvals, eigvecs = np.linalg.eigh(G)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        self.all_psi_ = eigvals.copy()

        # Energy per raw ARD column (before pruning, in original latent order)
        LF = Lam @ F
        col_energy = np.sum(F * LF, axis=0)
        self.ard_col_energy_ = col_energy
        self.ard_rel_energy_ = col_energy / (np.max(col_energy) + 1e-12)

        if self.use_ard:
            if self.ard_energy_frac is not None:
                cum_e = np.cumsum(eigvals) / (np.sum(eigvals) + 1e-12)
                k_keep = int(np.searchsorted(cum_e, self.ard_energy_frac) + 1)
                k_keep = max(1, min(k_keep, len(eigvals)))
                keep = np.zeros(len(eigvals), dtype=bool)
                keep[:k_keep] = True
            else:
                keep = eigvals > (self.ard_prune_thresh * np.max(eigvals))
                if not np.any(keep):
                    keep[0] = True
        else:
            keep = np.ones(len(eigvals), dtype=bool)

        self.psi_ = eigvals[keep]
        self.V_diag_ = eigvecs[:, keep]
        self.M_active_ = int(np.sum(keep))
        # W_proj_: (M_active, D) such that w = W_proj_ @ (x - mu)
        self.W_proj_ = self.V_diag_.T @ (F.T @ Lam)
        # Precompute precision-weighted orthogonal residual metric for fast test-time u_n
        # Note: (r - F h)^T Lambda (r - F h) = r^T Lambda r - 2 h^T z + h^T G h
        self.logdet_Lambda_ = float(np.linalg.slogdet(Lam)[1])

    def fit(self, X, y_id, q=None):
        """Fit ARD-HST-PLDA via Variational EM.

        Parameters
        ----------
        X : array (N, D) — typically L2-normalized embeddings (or whitened/centered)
        y_id : array (N,) — integer/string identity labels
        q : array (N,) or None — scalar quality indicator (e.g., log raw norm)
        """
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=np.float64)
        N, D = X.shape
        M = min(self.n_latent, D)

        _, inv_id = np.unique(y_id, return_inverse=True)
        C = int(inv_id.max()) + 1
        # Group sample indices by identity
        id_groups = [[] for _ in range(C)]
        for i, c in enumerate(inv_id):
            id_groups[c].append(i)
        id_groups = [np.asarray(g, dtype=np.int64) for g in id_groups]

        # Standardize quality indicator
        if q is not None and self.hetero:
            q_arr = np.asarray(q, dtype=np.float64)
            self.q_mean_ = float(np.mean(q_arr))
            self.q_std_ = float(np.std(q_arr)) + 1e-8
            qs = np.clip((q_arr - self.q_mean_) / self.q_std_, -3.5, 3.5)
        else:
            qs = np.zeros(N, dtype=np.float64)

        self.mu_ = np.mean(X, axis=0)
        R_mat = X - self.mu_  # (N, D)

        # Smart initialization using between-class / within-class scatter
        counts = np.bincount(inv_id, minlength=C).astype(np.float64)
        cls_means = np.zeros((C, D), dtype=np.float64)
        np.add.at(cls_means, inv_id, R_mat)
        cls_means /= counts[:, None]

        # Within-class residuals for initial Sigma
        multi_mask = counts[inv_id] >= 2
        if np.sum(multi_mask) > 20:
            Rw = R_mat[multi_mask] - cls_means[inv_id[multi_mask]]
            dof = max(1.0, float(np.sum(multi_mask) - np.sum(counts >= 2)))
            S_w = (Rw.T @ Rw) / dof
        else:
            S_w = (R_mat.T @ R_mat) / max(1.0, N - 1.0)
        tr_avg = np.trace(S_w) / D
        Sigma = (1.0 - self.cov_shrink) * S_w + self.cov_shrink * tr_avg * np.eye(D)
        Sigma = 0.5 * (Sigma + Sigma.T)

        # Initialize F from top eigenvectors of between-class covariance
        multi_c = counts >= 2
        if np.sum(multi_c) >= M:
            cm_w = cls_means[multi_c] * np.sqrt(counts[multi_c, None])
            S_b = (cm_w.T @ cm_w) / max(1.0, np.sum(counts[multi_c]))
        else:
            S_b = (cls_means.T @ cls_means) / max(1.0, C)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (S_b + S_b.T))
        idx = np.argsort(eigvals)[::-1][:M]
        init_scale = np.sqrt(np.maximum(eigvals[idx], 1e-6))
        F = eigvecs[:, idx] * init_scale[None, :]
        # Small random perturbation to break exact symmetry
        F = F + 1e-4 * rng.standard_normal(F.shape) * (np.sqrt(tr_avg) + 1e-6)

        alpha = np.ones(M, dtype=np.float64)
        beta1 = 0.0
        nu = float(self.nu_init)
        eu = np.ones(N, dtype=np.float64)
        elog_u = np.zeros(N, dtype=np.float64)

        self.elbo_history_ = []
        I_M = np.eye(M, dtype=np.float64)
        I_D = np.eye(D, dtype=np.float64)

        for it in range(self.n_iter):
            # Precision matrix Lambda = Sigma^{-1}
            try:
                logdet_Sig_inv, Lambda = _safe_slogdet_inv(Sigma)
            except np.linalg.LinAlgError:
                Sigma = Sigma + 1e-5 * (np.trace(Sigma) / D + 1e-6) * I_D
                logdet_Sig_inv, Lambda = _safe_slogdet_inv(Sigma)

            # Quality variance scales s(q_n) = exp(beta1 * q_n)
            sq = np.exp(beta1 * qs) if self.hetero else np.ones(N, dtype=np.float64)
            tau = eu / sq  # effective per-sample precision weight

            # Precompute quantities shared across identities
            FL = Lambda @ F  # (D, M)
            G = F.T @ FL     # (M, M)
            G = 0.5 * (G + G.T)
            Z_all = R_mat @ FL  # (N, M)

            # -------- E-step 1: q(h_c) = N(m_c, S_c) --------
            tau_sum_c = np.zeros(C, dtype=np.float64)
            np.add.at(tau_sum_c, inv_id, tau)
            tz_sum_c = np.zeros((C, M), dtype=np.float64)
            np.add.at(tz_sum_c, inv_id, tau[:, None] * Z_all)

            # Speedup: eigendecompose G once per EM iter so all C solves are O(M^2) not O(M^3)!
            g_vals, g_vecs = np.linalg.eigh(G)
            g_vals = np.maximum(g_vals, 0.0)
            # In eigenbasis: S_c = V diag(1 / (1 + tau_sum_c * g_vals)) V^T
            tz_rot = tz_sum_c @ g_vecs  # (C, M)
            denom = 1.0 + tau_sum_c[:, None] * g_vals[None, :]  # (C, M)
            inv_denom = 1.0 / denom
            m_rot = tz_rot * inv_denom  # (C, M)
            M_c = m_rot @ g_vecs.T      # (C, M)

            logdet_Sc_sum = -float(np.sum(np.log(denom)))
            # Sum_n tau_n E[h_c h_c^T] = V diag(sum_c tau_sum_c / denom_c) V^T + M_c^T diag(tau_sum_c) M_c
            sum_tau_S_diag = np.sum(tau_sum_c[:, None] * inv_denom, axis=0)  # (M,)
            sum_tau_Ehh = (g_vecs * sum_tau_S_diag[None, :]) @ g_vecs.T + (M_c.T * tau_sum_c[None, :]) @ M_c
            sum_tau_Ehh = 0.5 * (sum_tau_Ehh + sum_tau_Ehh.T)

            # For per-sample residual quadratic form d_n^2 = E[(r_n - F h_c)^T Lambda (r_n - F h_c)]
            tr_G_Sc = np.sum(g_vals[None, :] * inv_denom, axis=1)  # (C,)
            rLr = np.sum((R_mat @ Lambda) * R_mat, axis=1)
            m_per_n = M_c[inv_id]  # (N, M)
            mGm_per_c = np.sum((M_c @ G) * M_c, axis=1)
            d2 = np.maximum(
                1e-10,
                rLr - 2.0 * np.sum(Z_all * m_per_n, axis=1) + mGm_per_c[inv_id] + tr_G_Sc[inv_id],
            )

            # -------- Compute ELBO (exact up to additive constants) --------
            # E[log p(X|H,U,F,Sigma)]
            e_log_px = (
                0.5 * N * logdet_Sig_inv
                - 0.5 * D * float(np.sum(np.log(sq)))
                + 0.5 * D * float(np.sum(elog_u))
                - 0.5 * float(np.sum((eu / sq) * d2))
            )
            # E[log p(H)] + H[q(H)]
            e_h_sum = float(np.sum(np.sum(inv_denom, axis=1) + np.sum(M_c ** 2, axis=1)))
            kl_h = 0.5 * (e_h_sum - C * M - logdet_Sc_sum)
            # E[log p(F|alpha,Sigma)]
            fLf = np.sum(F * FL, axis=0)
            if self.use_ard:
                e_log_pf = 0.5 * M * logdet_Sig_inv + 0.5 * D * float(np.sum(np.log(alpha + 1e-30))) - 0.5 * float(np.sum(alpha * fLf))
            else:
                e_log_pf = 0.5 * M * logdet_Sig_inv - 0.5 * float(np.sum(fLf))
            # KL[q(U) || p(U)]
            if self.heavy_tail:
                # At iter 0 we haven't updated q(u) yet so KL=0
                kl_u = 0.0
                if it > 0:
                    a_u = 0.5 * (nu + D)
                    b_u = 0.5 * (nu + d2_prev / sq_prev)
                    kl_u = float(np.sum(
                        (a_u - 0.5 * nu) * digamma(a_u)
                        - gammaln(a_u) + gammaln(0.5 * nu)
                        + 0.5 * nu * np.log(b_u / (0.5 * nu))
                        + a_u * (0.5 * nu / b_u - 1.0)
                    ))
                elbo = e_log_px - kl_h + e_log_pf - kl_u
            else:
                elbo = e_log_px - kl_h + e_log_pf

            self.elbo_history_.append(float(elbo))
            if self.verbose and (it % 5 == 0 or it == self.n_iter - 1):
                print(f"  [EM {it:02d}] ELBO={elbo:.2f} nu={nu:.2f} beta1={beta1:.4f} mean_u={eu.mean():.4f}")

            # -------- E-step 2: q(u_n) = Gamma(a_u, b_n) --------
            if self.heavy_tail:
                a_u = 0.5 * (nu + D)
                b_u = 0.5 * (nu + d2 / sq)
                eu = a_u / b_u
                elog_u = digamma(a_u) - np.log(b_u)
                d2_prev = d2.copy()
                sq_prev = sq.copy()
                # Recompute tau with updated E[u_n] for M-step
                tau = eu / sq
            else:
                eu = np.ones(N, dtype=np.float64)
                elog_u = np.zeros(N, dtype=np.float64)

            # -------- M-step 1: Update F (exact closed-form with conjugate ARD) --------
            A_mat = np.diag(alpha) if self.use_ard else I_M * 1e-2
            sum_tau_rm = (R_mat.T * tau[None, :]) @ m_per_n  # (D, M)
            # Recompute sum_tau_Ehh with updated tau
            if self.heavy_tail:
                tau_sum_c_new = np.zeros(C, dtype=np.float64)
                np.add.at(tau_sum_c_new, inv_id, tau)
                sum_tau_S_diag = np.sum(tau_sum_c_new[:, None] * inv_denom, axis=0)
                sum_tau_Ehh = (g_vecs * sum_tau_S_diag[None, :]) @ g_vecs.T + (M_c.T * tau_sum_c_new[None, :]) @ M_c
                sum_tau_Ehh = 0.5 * (sum_tau_Ehh + sum_tau_Ehh.T)
            F_new = _solve_spd(sum_tau_Ehh + A_mat + 1e-8 * I_M, sum_tau_rm.T).T

            # -------- M-step 2: Update Sigma (PX-EM / Liu & Rubin 1995 scale stabilization) --------
            # Dividing by sum(eu) breaks the high-dimensional (u_n, Sigma) scale non-identifiability
            # and keeps E[u_n] anchored near 1.0 so inliers/outliers separate cleanly.
            S_res = (R_mat.T * tau[None, :]) @ R_mat
            S_res = S_res - sum_tau_rm @ F_new.T - F_new @ sum_tau_rm.T + F_new @ sum_tau_Ehh @ F_new.T
            if self.use_ard:
                S_res = S_res + (F_new * alpha[None, :]) @ F_new.T
                denom_sig = float(np.sum(eu) + M) if self.heavy_tail else float(N + M)
            else:
                denom_sig = float(np.sum(eu)) if self.heavy_tail else float(N)
            Sigma_emp = 0.5 * (S_res + S_res.T) / max(denom_sig, 1.0)
            tr_emp = np.trace(Sigma_emp) / D
            Sigma_new = (1.0 - self.cov_shrink) * Sigma_emp + self.cov_shrink * tr_emp * I_D
            Sigma_new = 0.5 * (Sigma_new + Sigma_new.T)

            # -------- M-step 3: Update ARD precisions alpha_m --------
            if self.use_ard:
                _, Lam_tmp = _safe_slogdet_inv(Sigma_new)
                fLf_new = np.sum(F_new * (Lam_tmp @ F_new), axis=0)
                # Empirical Bayes / MacKay update with safe bounds
                alpha = np.clip(D / np.maximum(fLf_new, 1e-10), 1e-2, 1e6)

            # -------- M-step 4: Update heteroscedastic quality slope beta1 (strictly concave!) --------
            if self.hetero and q is not None:
                b1 = beta1
                # Use current residual d2 (recomputing with F_new would be tighter; d2 is standard coordinate ascent)
                ud2 = eu * d2
                for _ in range(8):
                    ebq = np.exp(-b1 * qs)
                    grad = -0.5 * D * np.sum(qs) + 0.5 * np.sum(qs * ebq * ud2)
                    hess = -0.5 * np.sum((qs ** 2) * ebq * ud2)
                    if abs(hess) < 1e-12:
                        break
                    step = grad / hess
                    b1 = float(np.clip(b1 - step, -self.beta_clip, self.beta_clip))
                    if abs(step) < 1e-6:
                        break
                beta1 = b1

            # -------- M-step 5: Update Student-t dof nu (exact digamma eq.) --------
            if self.heavy_tail and self.learn_nu:
                c_eu = float(np.mean(elog_u - eu))
                def neg_exact(nv):
                    h = 0.5 * nv
                    return -(h * np.log(h) - gammaln(h) + h * c_eu)
                res_nu = minimize_scalar(neg_exact, bounds=self.nu_bounds, method="bounded")
                if res_nu.success:
                    nu = float(res_nu.x)

            # Check convergence
            F = F_new
            Sigma = Sigma_new
            if it >= 5 and abs(self.elbo_history_[-1] - self.elbo_history_[-2]) / (abs(self.elbo_history_[-2]) + 1e-8) < self.tol:
                break

        self.F_ = F
        self.Sigma_ = Sigma
        self.Lambda_ = _safe_slogdet_inv(Sigma)[1]
        self.alpha_ = alpha
        self.beta1_ = beta1
        self.nu_ = nu
        self.train_eu_ = eu.copy()
        self.train_sq_ = np.exp(beta1 * qs) if self.hetero else np.ones(N, dtype=np.float64)
        self._prep_diag_space()
        return self

    def infer_samples(self, X, q=None, n_vb_iter=6):
        """Infer compact identity coordinates w, precision weight tau, posterior E[u],
        variance scale s(q), and sample-level aleatoric uncertainty sigma_ale^2.
        """
        X = np.asarray(X, dtype=np.float64)
        N, D = X.shape
        R_mat = X - self.mu_
        qs = self._std_q(q) if (q is not None and self.hetero) else np.zeros(N, dtype=np.float64)
        sq = np.exp(self.beta1_ * qs) if self.hetero else np.ones(N, dtype=np.float64)

        # Diagonalized projection w = V^T F^T Lambda (x - mu): shape (N, M_active)
        W = R_mat @ self.W_proj_.T
        psi = self.psi_  # (M_active,)
        rLr = np.sum((R_mat @ self.Lambda_) * R_mat, axis=1)

        eu = np.ones(N, dtype=np.float64)
        if self.heavy_tail:
            a_u = 0.5 * (self.nu_ + D)
            for _ in range(n_vb_iter):
                tau = eu / sq
                # Single-sample posterior q(h) in diagonalized eigenbasis
                denom = 1.0 + tau[:, None] * psi[None, :]  # (N, M)
                inv_d = 1.0 / denom
                m_rot = (tau[:, None] * W) * inv_d  # (N, M)
                # E[(r - F h)^T Lambda (r - F h)] = rLr - 2 sum(W * m_rot) + sum(psi * (m_rot^2 + inv_d))
                d2 = np.maximum(
                    1e-10,
                    rLr - 2.0 * np.sum(W * m_rot, axis=1) + np.sum(psi[None, :] * (m_rot ** 2 + inv_d), axis=1),
                )
                b_u = 0.5 * (self.nu_ + d2 / sq)
                eu = a_u / b_u

        tau = eu / sq
        denom = 1.0 + tau[:, None] * psi[None, :]
        inv_d = 1.0 / denom
        # Posterior mean in latent space & sample-level aleatoric uncertainty
        m_lat = (tau[:, None] * W) * inv_d
        sigma_ale2 = np.mean(inv_d, axis=1)  # trace(S_i) / M_active in (0, 1]
        return {
            "w": W,
            "m_lat": m_lat,
            "tau": tau,
            "eu": eu,
            "sq": sq,
            "sigma_ale2": sigma_ale2,
        }

    def score_pairs(self, X1, X2, q1=None, q2=None):
        """Compute exact conditional heteroscedastic Student-t LLR and uncertainties for pairs (X1, X2)."""
        s1 = self.infer_samples(X1, q1)
        s2 = self.infer_samples(X2, q2)
        w1, t1 = s1["w"], s1["tau"][:, None]
        w2, t2 = s2["w"], s2["tau"][:, None]
        psi = self.psi_[None, :]

        d1 = 1.0 + t1 * psi
        d2 = 1.0 + t2 * psi
        d12 = 1.0 + (t1 + t2) * psi

        log_term = np.log(d1) + np.log(d2) - np.log(d12)
        quad_12 = ((t1 * w1 + t2 * w2) ** 2) / d12
        quad_1 = ((t1 * w1) ** 2) / d1
        quad_2 = ((t2 * w2) ** 2) / d2

        llr = 0.5 * np.sum(log_term + quad_12 - quad_1 - quad_2, axis=1)
        # Pair-level aleatoric uncertainty: average trace(S_i)/M plus inverse-tau mismatch
        ale_pair = 0.5 * (s1["sigma_ale2"] + s2["sigma_ale2"])
        # Normalized latent cosine on posterior mean vectors for discriminative fusion
        m1 = s1["m_lat"]
        m2 = s2["m_lat"]
        m1n = m1 / (np.linalg.norm(m1, axis=1, keepdims=True) + 1e-10)
        m2n = m2 / (np.linalg.norm(m2, axis=1, keepdims=True) + 1e-10)
        lat_cos = np.sum(m1n * m2n, axis=1)
        return {
            "llr": llr,
            "lat_cos": lat_cos,
            "sigma_ale2": ale_pair,
            "eu1": s1["eu"],
            "eu2": s2["eu"],
            "sq1": s1["sq"],
            "sq2": s2["sq"],
            "tau1": s1["tau"],
            "tau2": s2["tau"],
            "m1": m1,
            "m2": m2,
        }
