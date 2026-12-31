"""
Classical PRML Baselines for Comprehensive Comparison:
  - Ch.12: PCA, PCA+Whitening, PPCA (exact EM/ML per Tipping & Bishop 1999), Kernel PCA (RBF/Cosine)
  - Ch.2 / Ch.9 / Ch.10: Single Gaussian, KDE, EM-GMM (with BIC selection), Variational Bayesian GMM (Dirichlet pruning)
  - Ch.4 / Ch.6 / Ch.7 / Ch.14: Fisher LDA, MAP Logistic Regression, Linear & RBF SVM, Gaussian Process Classifier (Laplace),
    AdaBoost, Gradient Boosting, Heterogeneous Stacking (VB-GMM + UP-BLR + RBF-SVM).
"""

import numpy as np
from scipy.special import expit
from sklearn.decomposition import KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def compute_verification_metrics(scores, y):
    """Compute EER, AUC, TAR@FAR=1%, TAR@FAR=0.1%, best-acc threshold."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    auc = float(roc_auc_score(y, s))
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))
    eer_thr = float(thr[eer_idx])

    def tar_at_far(target_far):
        valid = np.where(fpr <= target_far)[0]
        if len(valid) == 0:
            return 0.0
        return float(np.max(tpr[valid]))

    # Best accuracy
    accs = 0.5 * (tpr + (1.0 - fpr))  # exact for balanced pos/neg
    best_i = int(np.argmax(accs))
    return {
        "auc": auc,
        "eer": eer,
        "eer_thr": eer_thr,
        "tar_far_1e2": tar_at_far(0.01),
        "tar_far_1e3": tar_at_far(0.001),
        "best_acc": float(accs[best_i]),
        "best_thr": float(thr[best_i]),
        "fpr": fpr,
        "tpr": tpr,
        "thr": thr,
    }


def apply_threshold_metrics(scores, y, thr):
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= thr).astype(int)
    acc = float(np.mean(pred == y))
    far = float(np.sum((pred == 1) & (y == 0)) / max(1, np.sum(y == 0)))
    frr = float(np.sum((pred == 0) & (y == 1)) / max(1, np.sum(y == 1)))
    return {"acc": acc, "far": far, "frr": frr}


class PPCA:
    """Exact Maximum-Likelihood Probabilistic PCA (PRML Sec. 12.2.1, Eq. 12.45-12.46)."""

    def __init__(self, n_components=64, whiten=False):
        self.n_components = n_components
        self.whiten = whiten
        self.mu_ = None
        self.U_ = None
        self.eigvals_ = None
        self.sigma2_ = 0.0
        self.W_ = None
        self.M_inv_WT_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        N, D = X.shape
        q = min(self.n_components, D)
        self.mu_ = np.mean(X, axis=0)
        Xc = X - self.mu_
        # SVD avoids forming huge covariance if N < D
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        eigvals = (s ** 2) / max(1, N)
        # Pad remaining eigenvalues with 0 if N < D
        if len(eigvals) < D:
            full_eig = np.zeros(D, dtype=np.float64)
            full_eig[:len(eigvals)] = eigvals
        else:
            full_eig = eigvals

        self.eigvals_ = full_eig
        self.U_ = Vt[:q].T  # (D, q)
        if q < D:
            self.sigma2_ = float(np.mean(full_eig[q:]))
        else:
            self.sigma2_ = 0.0
        lam_q = np.maximum(full_eig[:q], self.sigma2_ + 1e-12)
        self.W_ = self.U_ * np.sqrt(np.maximum(lam_q - self.sigma2_, 0.0))[None, :]
        # Posterior mean projection: E[z | x] = M^{-1} W^T (x - mu)
        # In eigenbasis of W: M = diag(lam_q)
        if self.whiten:
            self.M_inv_WT_ = (np.sqrt(np.maximum(lam_q - self.sigma2_, 0.0)) / lam_q)[:, None] * self.U_.T
        else:
            # Standardize back to unit variance if desired, or exact posterior mean
            self.M_inv_WT_ = (np.sqrt(np.maximum(lam_q - self.sigma2_, 0.0)) / lam_q)[:, None] * self.U_.T
        return self

    def transform(self, X):
        Xc = np.asarray(X, dtype=np.float64) - self.mu_
        Z = Xc @ self.M_inv_WT_.T
        return Z

    def reconstruct_mse(self, X):
        Xc = np.asarray(X, dtype=np.float64) - self.mu_
        Z = Xc @ self.U_
        Xhat = Z @ self.U_.T
        return float(np.mean((Xc - Xhat) ** 2))


def fit_eval_pca_family(X_tr, X_te1, X_te2, y_te, dims=(16, 32, 64, 96, 128, 192, 256, 384, 512)):
    """Evaluate PCA, PCA-Whitening, and PPCA across latent dimensions M."""
    mu = np.mean(X_tr, axis=0)
    Xc = X_tr - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigvals = (s ** 2) / max(1, X_tr.shape[0])
    total_var = float(np.sum(eigvals))
    evr_cum = np.cumsum(eigvals) / (total_var + 1e-12)

    X1c = X_te1 - mu
    X2c = X_te2 - mu
    D = X_tr.shape[1]

    out = {"eigvals": eigvals, "evr_cum": evr_cum, "dims": list(dims), "pca": {}, "pca_w": {}, "ppca": {}}
    for M in dims:
        q = min(M, D, Vt.shape[0])
        U = Vt[:q].T
        lam_q = np.maximum(eigvals[:q], 1e-12)
        sig2 = float(np.sum(eigvals[q:]) / max(1, D - q)) if q < D else 0.0

        # PCA (L2-normalized cosine)
        Z1 = X1c @ U
        Z2 = X2c @ U
        Z1n = Z1 / (np.linalg.norm(Z1, axis=1, keepdims=True) + 1e-10)
        Z2n = Z2 / (np.linalg.norm(Z2, axis=1, keepdims=True) + 1e-10)
        sc_pca = np.sum(Z1n * Z2n, axis=1)
        m_pca = compute_verification_metrics(sc_pca, y_te)
        m_pca["recon_mse"] = float(np.mean((X1c - Z1 @ U.T) ** 2))
        m_pca["evr"] = float(evr_cum[q - 1])
        out["pca"][M] = m_pca

        # PCA + Whitening
        W_wh = U / np.sqrt(lam_q)[None, :]
        Z1w = X1c @ W_wh
        Z2w = X2c @ W_wh
        Z1wn = Z1w / (np.linalg.norm(Z1w, axis=1, keepdims=True) + 1e-10)
        Z2wn = Z2w / (np.linalg.norm(Z2w, axis=1, keepdims=True) + 1e-10)
        sc_pw = np.sum(Z1wn * Z2wn, axis=1)
        out["pca_w"][M] = compute_verification_metrics(sc_pw, y_te)

        # PPCA posterior mean E[z | x] with ML sigma^2 shrinkage
        # E[z | x] = (sqrt(max(lam_q - sig2, 0)) / lam_q) U^T (x - mu)
        scale = np.sqrt(np.maximum(lam_q - sig2, 1e-12)) / np.maximum(lam_q, 1e-12)
        Z1p = (X1c @ U) * scale[None, :]
        Z2p = (X2c @ U) * scale[None, :]
        Z1pn = Z1p / (np.linalg.norm(Z1p, axis=1, keepdims=True) + 1e-10)
        Z2pn = Z2p / (np.linalg.norm(Z2p, axis=1, keepdims=True) + 1e-10)
        sc_pp = np.sum(Z1pn * Z2pn, axis=1)
        m_pp = compute_verification_metrics(sc_pp, y_te)
        m_pp["sigma2"] = sig2
        out["ppca"][M] = m_pp

    return out


def fit_eval_gmm_family(scores_tr, y_tr, scores_te, y_te, seed=42):
    """Compare Single Gaussian, KDE, EM-GMM (BIC K=1..6), and VB-GMM (K_max=8 Dirichlet pruning)
    on 1D verification score distributions p(s | H_0) and p(s | H_1).
    """
    s_tr = np.asarray(scores_tr).reshape(-1, 1)
    s_te = np.asarray(scores_te).reshape(-1, 1)
    s0 = s_tr[y_tr == 0]
    s1 = s_tr[y_tr == 1]
    prior1 = float(np.mean(y_tr == 1))
    prior0 = 1.0 - prior1

    def posterior_from_ll(ll0, ll1):
        log_num = ll1 + np.log(prior1 + 1e-12)
        log_den = np.logaddexp(log_num, ll0 + np.log(prior0 + 1e-12))
        return np.exp(log_num - log_den), (ll1 - ll0)

    def test_nll(p):
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_te * np.log(pc) + (1.0 - y_te) * np.log(1.0 - pc)))

    def test_avg_ll(ll0, ll1):
        return float(np.mean(np.where(y_te == 1, ll1, ll0)))

    res = {}

    # 1. Single Gaussian ML
    g0 = GaussianMixture(n_components=1, random_state=seed).fit(s0)
    g1 = GaussianMixture(n_components=1, random_state=seed).fit(s1)
    ll0, ll1 = g0.score_samples(s_te), g1.score_samples(s_te)
    p, llr = posterior_from_ll(ll0, ll1)
    res["Gaussian-ML"] = {
        "k0": 1, "k1": 1,
        "bic": float(g0.bic(s0) + g1.bic(s1)),
        "avg_ll": test_avg_ll(ll0, ll1),
        "nll": test_nll(p),
        "probs": p, "llr": llr,
        **{k: v for k, v in compute_verification_metrics(llr, y_te).items() if k not in ("fpr", "tpr", "thr")},
    }

    # 2. EM-GMM with BIC model selection (K=1..6)
    bic_curve_0, bic_curve_1 = [], []
    best_g0, best_g1 = None, None
    best_b0, best_b1 = np.inf, np.inf
    for K in range(1, 7):
        m0 = GaussianMixture(n_components=K, n_init=5, random_state=seed).fit(s0)
        m1 = GaussianMixture(n_components=K, n_init=5, random_state=seed).fit(s1)
        b0, b1 = float(m0.bic(s0)), float(m1.bic(s1))
        bic_curve_0.append(b0)
        bic_curve_1.append(b1)
        if b0 < best_b0:
            best_b0, best_g0 = b0, m0
        if b1 < best_b1:
            best_b1, best_g1 = b1, m1
    ll0, ll1 = best_g0.score_samples(s_te), best_g1.score_samples(s_te)
    p, llr = posterior_from_ll(ll0, ll1)
    res["EM-GMM (BIC)"] = {
        "k0": int(best_g0.n_components), "k1": int(best_g1.n_components),
        "bic": float(best_b0 + best_b1),
        "bic_curve_0": bic_curve_0, "bic_curve_1": bic_curve_1,
        "avg_ll": test_avg_ll(ll0, ll1),
        "nll": test_nll(p),
        "probs": p, "llr": llr,
        "model0": best_g0, "model1": best_g1,
        **{k: v for k, v in compute_verification_metrics(llr, y_te).items() if k not in ("fpr", "tpr", "thr")},
    }

    # 3. VB-GMM (K_max=8, Dirichlet Process prior prunes redundant components)
    vb0 = BayesianGaussianMixture(
        n_components=8, weight_concentration_prior_type="dirichlet_distribution",
        weight_concentration_prior=0.05, max_iter=500, n_init=5, random_state=seed
    ).fit(s0)
    vb1 = BayesianGaussianMixture(
        n_components=8, weight_concentration_prior_type="dirichlet_distribution",
        weight_concentration_prior=0.05, max_iter=500, n_init=5, random_state=seed
    ).fit(s1)
    ll0, ll1 = vb0.score_samples(s_te), vb1.score_samples(s_te)
    p, llr = posterior_from_ll(ll0, ll1)
    eff_k0 = int(np.sum(vb0.weights_ > 0.02))
    eff_k1 = int(np.sum(vb1.weights_ > 0.02))
    res["VB-GMM (DP)"] = {
        "k0": eff_k0, "k1": eff_k1,
        "weights0": vb0.weights_.copy(), "weights1": vb1.weights_.copy(),
        "avg_ll": test_avg_ll(ll0, ll1),
        "nll": test_nll(p),
        "probs": p, "llr": llr,
        "model0": vb0, "model1": vb1,
        **{k: v for k, v in compute_verification_metrics(llr, y_te).items() if k not in ("fpr", "tpr", "thr")},
    }

    # 4. Nonparametric KDE (Silverman bandwidth)
    bw0 = 1.06 * np.std(s0) * (len(s0) ** -0.2)
    bw1 = 1.06 * np.std(s1) * (len(s1) ** -0.2)
    kde0 = KernelDensity(kernel="gaussian", bandwidth=max(bw0, 1e-3)).fit(s0)
    kde1 = KernelDensity(kernel="gaussian", bandwidth=max(bw1, 1e-3)).fit(s1)
    ll0, ll1 = kde0.score_samples(s_te), kde1.score_samples(s_te)
    p, llr = posterior_from_ll(ll0, ll1)
    res["KDE"] = {
        "k0": -1, "k1": -1,
        "avg_ll": test_avg_ll(ll0, ll1),
        "nll": test_nll(p),
        "probs": p, "llr": llr,
        **{k: v for k, v in compute_verification_metrics(llr, y_te).items() if k not in ("fpr", "tpr", "thr")},
    }

    return res


def make_pair_features(Z1, Z2):
    """Symmetric pair representation: [|z1 - z2|, z1 * z2, cos, l2_dist]."""
    diff = np.abs(Z1 - Z2)
    had = Z1 * Z2
    z1n = Z1 / (np.linalg.norm(Z1, axis=1, keepdims=True) + 1e-10)
    z2n = Z2 / (np.linalg.norm(Z2, axis=1, keepdims=True) + 1e-10)
    cos = np.sum(z1n * z2n, axis=1, keepdims=True)
    l2 = np.linalg.norm(z1n - z2n, axis=1, keepdims=True)
    return np.hstack([diff, had, cos, l2])


def fit_predict_discriminative_baselines(Phi_tr, y_tr, Phi_te, seed=42, run_gpc=True, gpc_max_n=1500):
    """Fit standard PRML discriminative/kernel/ensemble classifiers on pair features Phi_tr."""
    scaler = StandardScaler().fit(Phi_tr)
    Xtr = scaler.transform(Phi_tr)
    Xte = scaler.transform(Phi_te)
    out = {}

    # 1. Fisher LDA (PRML Ch.4.1.4)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y_tr)
    out["LDA"] = lda.predict_proba(Xte)[:, 1]

    # 2. L2-regularized Logistic Regression (MAP, PRML Ch.4.3.2)
    lr = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(Xtr, y_tr)
    out["MAP-LR"] = lr.predict_proba(Xte)[:, 1]

    # 3. Linear SVM (PRML Ch.7.1)
    lsvm = SVC(kernel="linear", C=0.5, probability=True, random_state=seed).fit(Xtr, y_tr)
    out["Linear-SVM"] = lsvm.predict_proba(Xte)[:, 1]

    # 4. RBF Kernel SVM (PRML Ch.7.1)
    rsvm = SVC(kernel="rbf", C=1.5, gamma="scale", probability=True, random_state=seed).fit(Xtr, y_tr)
    out["RBF-SVM"] = rsvm.predict_proba(Xte)[:, 1]
    out["_rbf_sv_ratio"] = float(np.mean(rsvm.n_support_) * 2.0 / len(y_tr))

    # 5. Gaussian Process Classifier (Laplace approximation, PRML Ch.6.4.5-6.4.6)
    if run_gpc:
        rng = np.random.default_rng(seed)
        if len(y_tr) > gpc_max_n:
            idx = rng.choice(len(y_tr), size=gpc_max_n, replace=False)
        else:
            idx = np.arange(len(y_tr))
        kernel = C(1.0, (0.1, 10.0)) * RBF(length_scale=5.0, length_scale_bounds=(0.5, 50.0))
        gpc = GaussianProcessClassifier(kernel=kernel, random_state=seed, n_jobs=1, max_iter_predict=100).fit(Xtr[idx], y_tr[idx])
        out["GPC (Laplace)"] = gpc.predict_proba(Xte)[:, 1]

    # 6. AdaBoost (PRML Ch.14.3)
    ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.3, random_state=seed).fit(Xtr, y_tr)
    out["AdaBoost"] = ada.predict_proba(Xte)[:, 1]

    # 7. Gradient Boosting (PRML Ch.14.3-14.4)
    gb = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=seed).fit(Xtr, y_tr)
    out["GBDT"] = gb.predict_proba(Xte)[:, 1]

    return out
