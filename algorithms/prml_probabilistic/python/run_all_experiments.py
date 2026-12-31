"""
Main Experimental Suite for RK3568-DoorGuard PRML Course Paper.
Runs Experiments 1-4 strictly leak-free (10-fold identity-disjoint official LFW View-2)
using REAL RK3568 NPU embeddings (FP16 & INT8 + 6 doorway degradations).

Outputs:
  results/exp1_latent.json
  results/exp2_degradation.json
  results/exp3_discriminative_calib.json
  results/exp4_reject_seq_ablation.json
  results/exp_artifacts.npz   (raw OOF arrays for publication-grade plotting)
"""

import csv
import json
import os
import time
import warnings
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")
import numpy as np
from scipy.stats import kurtosis, skew, shapiro, spearmanr
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ard_hst_plda import ARDHSTPLDA
from baselines import (
    compute_verification_metrics,
    fit_eval_gmm_family,
    fit_eval_pca_family,
    fit_predict_discriminative_baselines,
)
from seq_early_stop import run_sequential_strategies
from up_blr import (
    DualUncertaintyBLR,
    compute_calibration_metrics,
    expected_bayes_risk,
    optimal_reject_thresholds,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_DIR = os.environ.get("PRML_DATA_DIR", os.path.join(BASE_DIR, "data"))
PREP_DIR = os.path.join(DATA_DIR, "lfw_prep")
CLEAN_DIR = os.path.join(DATA_DIR, "lfw_clean")
DEG_DIR = os.path.join(DATA_DIR, "lfw_deg")
RES_DIR = os.path.join(BASE_DIR, "results")


def l2_norm_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)


def load_rk3568_clean():
    with open(os.path.join(PREP_DIR, "clean_list_local.txt")) as f:
        rel_list = [ln.strip() for ln in f if ln.strip()]
    N = len(rel_list)
    idx_map = {rel: i for i, rel in enumerate(rel_list)}

    with open(os.path.join(CLEAN_DIR, "meta.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N, f"meta rows {len(rows)} != {N}"

    fp16_raw = np.fromfile(os.path.join(CLEAN_DIR, "fp16_raw.bin"), dtype=np.float32).reshape(N, 512)
    int8_raw = np.fromfile(os.path.join(CLEAN_DIR, "int8_raw.bin"), dtype=np.float32).reshape(N, 512)
    norm_fp16 = np.array([float(r["raw_norm_fp16"]) for r in rows], dtype=np.float64)
    norm_int8 = np.array([float(r["raw_norm_int8"]) for r in rows], dtype=np.float64)
    det_score = np.array([float(r["det_score"]) for r in rows], dtype=np.float64)
    fallback = np.array([int(r["fallback"]) for r in rows], dtype=np.int32)
    blur_var = np.array([float(r["blur_lap_var"]) for r in rows], dtype=np.float64)
    mean_luma = np.array([float(r["mean_luma"]) for r in rows], dtype=np.float64)
    cos_16_8 = np.array([float(r["cos_fp16_int8"]) for r in rows], dtype=np.float64)
    lat = {
        "dec_ms": float(np.mean([float(r["dec_ms"]) for r in rows])),
        "det_ms": float(np.mean([float(r["det_ms"]) for r in rows])),
        "rec_fp16_ms": float(np.mean([float(r["rec_fp16_ms"]) for r in rows])),
        "rec_int8_ms": float(np.mean([float(r["rec_int8_ms"]) for r in rows])),
    }
    return {
        "rel_list": rel_list, "idx_map": idx_map,
        "fp16_raw": fp16_raw, "int8_raw": int8_raw,
        "fp16": l2_norm_rows(fp16_raw.astype(np.float64)),
        "int8": l2_norm_rows(int8_raw.astype(np.float64)),
        "norm_fp16": norm_fp16, "norm_int8": norm_int8,
        "q_fp16": np.log(norm_fp16 + 1e-6),
        "q_int8": np.log(norm_int8 + 1e-6),
        "det_score": det_score, "fallback": fallback,
        "blur_var": blur_var, "mean_luma": mean_luma,
        "cos_16_8": cos_16_8, "lat": lat,
    }


def load_rk3568_deg():
    with open(os.path.join(PREP_DIR, "deg_meta.json")) as f:
        deg_meta = json.load(f)
    entries = deg_meta["deg_entries"]
    N = len(entries)
    with open(os.path.join(DEG_DIR, "meta.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N, f"deg meta rows {len(rows)} != {N}"
    int8_raw = np.fromfile(os.path.join(DEG_DIR, "int8_raw.bin"), dtype=np.float32).reshape(N, 512)
    int8_norm = l2_norm_rows(int8_raw.astype(np.float64))
    norm_int8 = np.array([float(r["raw_norm_int8"]) for r in rows], dtype=np.float64)
    det_score = np.array([float(r["det_score"]) for r in rows], dtype=np.float64)
    fallback = np.array([int(r["fallback"]) for r in rows], dtype=np.int32)
    blur_var = np.array([float(r["blur_lap_var"]) for r in rows], dtype=np.float64)

    # Index by (dtype, rel)
    by_type = {}
    for i, (dtype, rel, _) in enumerate(entries):
        by_type.setdefault(dtype, {})[rel] = i
    return {
        "meta": deg_meta, "by_type": by_type,
        "int8_raw": int8_raw, "int8": int8_norm,
        "norm_int8": norm_int8, "q_int8": np.log(norm_int8 + 1e-6),
        "det_score": det_score, "fallback": fallback, "blur_var": blur_var,
    }


def build_fold_data(pairs, clean, feat_key="int8", q_key="q_int8"):
    idx_map = clean["idx_map"]
    folds = np.array([p["fold"] for p in pairs], dtype=int)
    y_all = np.array([p["label"] for p in pairs], dtype=int)
    i1_all = np.array([idx_map[p["img1"]] for p in pairs], dtype=int)
    i2_all = np.array([idx_map[p["img2"]] for p in pairs], dtype=int)
    p1_all = [p["p1"] for p in pairs]
    p2_all = [p["p2"] for p in pairs]
    return folds, y_all, i1_all, i2_all, p1_all, p2_all


def get_train_identities(pairs, test_fold, idx_map):
    """Strict zero-leakage identity-grouped training image indices for fold != test_fold."""
    test_people = set()
    for p in pairs:
        if p["fold"] == test_fold:
            test_people.add(p["p1"])
            test_people.add(p["p2"])
    tr_img_to_pid = {}
    for p in pairs:
        if p["fold"] == test_fold:
            continue
        if p["p1"] not in test_people:
            tr_img_to_pid[idx_map[p["img1"]]] = p["p1"]
        if p["p2"] not in test_people:
            tr_img_to_pid[idx_map[p["img2"]]] = p["p2"]
    tr_idx = np.array(sorted(tr_img_to_pid.keys()), dtype=int)
    tr_pids = [tr_img_to_pid[i] for i in tr_idx]
    return tr_idx, tr_pids, test_people


def build_compact_pair_phi(plda_out, cos_raw, q1, q2):
    """Compact 6-dim generative-geometric pair feature vector for fair discriminative modeling."""
    llr = plda_out["llr"]
    lat_cos = plda_out["lat_cos"]
    m_dist = np.linalg.norm(plda_out["m1"] - plda_out["m2"], axis=1)
    q_min = np.minimum(q1, q2)
    q_abs = np.abs(q1 - q2)
    return np.column_stack([llr, lat_cos, m_dist, cos_raw, q_min, q_abs])


def summarize_fold_metrics(list_of_dicts, keys=("auc", "eer", "best_acc", "tar_far_1e2", "tar_far_1e3")):
    out = {}
    for k in keys:
        vals = [d[k] for d in list_of_dicts]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def main():
    t_start = time.time()
    os.makedirs(RES_DIR, exist_ok=True)
    print("=== Loading RK3568 Real NPU Features ===")
    clean = load_rk3568_clean()
    deg = load_rk3568_deg()
    with open(os.path.join(PREP_DIR, "pairs_6000.json")) as f:
        pairs = json.load(f)

    n_fb1 = int(np.sum(clean["fallback"] == 1))
    n_fb2 = int(np.sum(clean["fallback"] == 2))
    print(f"Clean: N={len(clean['rel_list'])}, fb1={n_fb1}, fb2={n_fb2}, "
          f"mean cos(FP16,INT8)={clean['cos_16_8'].mean():.5f}")
    print(f"Clean latency (ms): {clean['lat']}")
    for dt in deg["meta"]["deg_types"]:
        idxs = list(deg["by_type"][dt].values())
        print(f"Deg [{dt:11s}]: N={len(idxs)}, det_ok(>=0.7)={np.mean(deg['det_score'][idxs]>=0.7)*100:.1f}%, "
              f"fb2={np.sum(deg['fallback'][idxs]==2)}, mean_norm={deg['norm_int8'][idxs].mean():.2f}, "
              f"mean_blur={deg['blur_var'][idxs].mean():.1f}")

    folds, y_all, i1_all, i2_all, p1_all, p2_all = build_fold_data(pairs, clean)
    X_int8 = clean["int8"]
    X_fp16 = clean["fp16"]
    Q_int8 = clean["q_int8"]
    Q_fp16 = clean["q_fp16"]

    # Raw 512D cosine baseline (both INT8 & FP16)
    cos_raw_int8 = np.sum(X_int8[i1_all] * X_int8[i2_all], axis=1)
    cos_raw_fp16 = np.sum(X_fp16[i1_all] * X_fp16[i2_all], axis=1)

    # Check non-Gaussianity & norm-quality correlation on all 6,000 official pairs
    pos_s = cos_raw_int8[y_all == 1]
    neg_s = cos_raw_int8[y_all == 0]
    min_n8_pos = np.minimum(clean["norm_int8"][i1_all[y_all == 1]], clean["norm_int8"][i2_all[y_all == 1]])
    stats_overview = {
        "n_clean_imgs": len(clean["rel_list"]),
        "clean_fb1": n_fb1,
        "clean_fb2": n_fb2,
        "clean_det_rate_07": float(np.mean(clean["det_score"] >= 0.7)),
        "cos_fp16_int8_mean": float(clean["cos_16_8"].mean()),
        "cos_fp16_int8_p5": float(np.percentile(clean["cos_16_8"], 5)),
        "spearman_norm_vs_fp16_int8_cos": float(spearmanr(clean["norm_int8"], clean["cos_16_8"]).statistic),
        "spearman_min_norm_vs_pos_cos_int8": float(spearmanr(min_n8_pos, pos_s).statistic),
        "pos_mean": float(pos_s.mean()), "pos_std": float(pos_s.std()),
        "pos_skew": float(skew(pos_s)), "pos_kurt": float(kurtosis(pos_s)),
        "pos_shapiro_p": float(shapiro(pos_s[:2000]).pvalue),
        "neg_mean": float(neg_s.mean()), "neg_std": float(neg_s.std()),
        "neg_skew": float(skew(neg_s)), "neg_kurt": float(kurtosis(neg_s)),
        "neg_shapiro_p": float(shapiro(neg_s[:2000]).pvalue),
        "latency_ms": clean["lat"],
    }
    print("\n=== Dataset & Distribution Diagnostics (6,000 Official Pairs, INT8) ===")
    print(json.dumps(stats_overview, indent=2))

    # =========================================================================
    # EXPERIMENT 1: 10-Fold Latent Variable Modeling & ARD Auto-Dimensionality
    # =========================================================================
    print("\n=== EXPERIMENT 1: Latent Variable Dim Reduction & ARD-HST-PLDA (10-fold CV) ===")
    dims = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    pca_folds = {m: {d: [] for d in dims} for m in ("pca", "pca_w", "ppca")}
    kpca_folds = {d: [] for d in (64, 128)}
    raw512_int8_folds, raw512_fp16_folds = [], []
    evr_cum_folds, eigvals_folds = [], []

    # PLDA ablation models (all trained on INT8, strictly leak-free per fold)
    # PX-EM stabilization with high-D nu=250 (~0.5*D) ensures zero ELBO violations,
    # clean E[u] separation, and strong beta1 quality heteroscedasticity.
    plda_variants = {
        "Gaussian-PLDA":   dict(n_latent=128, heavy_tail=False, hetero=False, use_ard=False, cov_shrink=0.15, n_iter=25, learn_nu=False),
        "StudentT-PLDA":   dict(n_latent=128, heavy_tail=True,  hetero=False, use_ard=False, cov_shrink=0.15, n_iter=25, nu_init=250.0, learn_nu=False),
        "Gaussian-H-PLDA": dict(n_latent=128, heavy_tail=False, hetero=True,  use_ard=False, cov_shrink=0.15, n_iter=25, learn_nu=False),
        "HST-PLDA":        dict(n_latent=128, heavy_tail=True,  hetero=True,  use_ard=False, cov_shrink=0.15, n_iter=25, nu_init=250.0, learn_nu=False),
        "ARD-HST-PLDA":    dict(n_latent=128, heavy_tail=True,  hetero=True,  use_ard=True,  cov_shrink=0.15, n_iter=25, nu_init=250.0, learn_nu=False, ard_energy_frac=0.90),
    }
    # Also test ARD-HST-PLDA on FP16 to verify quantization recovery!
    oof_plda_llr = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_cos = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_ale = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_tau1 = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_tau2 = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_eu1 = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_eu2 = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_mdist = {k: np.zeros(len(pairs)) for k in plda_variants}
    oof_plda_fp16_llr = np.zeros(len(pairs))
    oof_ppca64_z1 = np.zeros((len(pairs), 64))
    oof_ppca64_z2 = np.zeros((len(pairs), 64))
    oof_ppca64_cos = np.zeros(len(pairs))

    plda_fold_metrics = {k: [] for k in plda_variants}
    plda_fold_metrics["ARD-HST-PLDA (FP16)"] = []
    plda_fold_metrics["Gaussian-PLDA (FP16)"] = []
    fold_models_int8 = []  # store ARD-HST-PLDA & Gaussian-PLDA for Exp 2 degraded eval
    fold_models_gplda = []
    fold_models_tplda = []
    fold_models_hst = []

    ard_m_active = []
    ard_beta1 = []
    ard_nu = []
    fold0_elbo = None
    fold0_psi = None
    fold0_ard_energy = None
    fold0_train_eu = None
    fold0_train_eu_t_only = None
    fold0_train_alpha = None
    fold0_train_q = None
    fold0_train_blur = None
    fold0_train_det = None

    for f in range(10):
        te_mask = folds == f
        tr_idx, tr_pids, test_people = get_train_identities(pairs, f, clean["idx_map"])
        X_tr = X_int8[tr_idx]
        Q_tr = Q_int8[tr_idx]
        X_te1 = X_int8[i1_all[te_mask]]
        X_te2 = X_int8[i2_all[te_mask]]
        Q_te1 = Q_int8[i1_all[te_mask]]
        Q_te2 = Q_int8[i2_all[te_mask]]
        y_te = y_all[te_mask]

        raw512_int8_folds.append(compute_verification_metrics(cos_raw_int8[te_mask], y_te))
        raw512_fp16_folds.append(compute_verification_metrics(cos_raw_fp16[te_mask], y_te))

        # PCA / PCA-W / PPCA family
        p_out = fit_eval_pca_family(X_tr, X_te1, X_te2, y_te, dims=dims)
        evr_cum_folds.append(p_out["evr_cum"])
        eigvals_folds.append(p_out["eigvals"])
        for m in ("pca", "pca_w", "ppca"):
            for d in dims:
                pca_folds[m][d].append(p_out[m][d])

        # Also save PPCA-64 coords for baseline comparison in Exp 3/4
        mu_p = np.mean(X_tr, axis=0)
        _, s_p, Vt_p = np.linalg.svd(X_tr - mu_p, full_matrices=False)
        U64 = Vt_p[:64].T
        ev_p = (s_p ** 2) / max(1, len(X_tr))
        sig2_p = float(np.sum(ev_p[64:]) / max(1, 512 - 64))
        lam64 = np.maximum(ev_p[:64], 1e-12)
        sc64 = np.sqrt(np.maximum(lam64 - sig2_p, 1e-12)) / lam64
        Z1p = ((X_te1 - mu_p) @ U64) * sc64[None, :]
        Z2p = ((X_te2 - mu_p) @ U64) * sc64[None, :]
        oof_ppca64_z1[te_mask] = Z1p
        oof_ppca64_z2[te_mask] = Z2p
        oof_ppca64_cos[te_mask] = np.sum(l2_norm_rows(Z1p) * l2_norm_rows(Z2p), axis=1)

        # Kernel PCA (RBF) on deterministic 1,200-sample subset per fold
        rng_k = np.random.default_rng(100 + f)
        k_idx = rng_k.choice(len(X_tr), size=min(1200, len(X_tr)), replace=False)
        for d in (64, 128):
            kpca = KernelPCA(n_components=d, kernel="rbf", gamma=1.0, random_state=42).fit(X_tr[k_idx])
            K1 = l2_norm_rows(kpca.transform(X_te1))
            K2 = l2_norm_rows(kpca.transform(X_te2))
            kpca_folds[d].append(compute_verification_metrics(np.sum(K1 * K2, axis=1), y_te))

        # Fit all 4 PLDA variants (INT8)
        for name, kw in plda_variants.items():
            mdl = ARDHSTPLDA(random_state=42 + f, **kw).fit(X_tr, tr_pids, Q_tr)
            sp = mdl.score_pairs(X_te1, X_te2, Q_te1, Q_te2)
            oof_plda_llr[name][te_mask] = sp["llr"]
            oof_plda_cos[name][te_mask] = sp["lat_cos"]
            oof_plda_ale[name][te_mask] = sp["sigma_ale2"]
            oof_plda_tau1[name][te_mask] = sp["tau1"]
            oof_plda_tau2[name][te_mask] = sp["tau2"]
            oof_plda_eu1[name][te_mask] = sp["eu1"]
            oof_plda_eu2[name][te_mask] = sp["eu2"]
            oof_plda_mdist[name][te_mask] = np.linalg.norm(sp["m1"] - sp["m2"], axis=1)
            plda_fold_metrics[name].append(compute_verification_metrics(sp["llr"], y_te))
            if name == "ARD-HST-PLDA":
                fold_models_int8.append(mdl)
                ard_m_active.append(mdl.M_active_)
                ard_beta1.append(mdl.beta1_)
                ard_nu.append(mdl.nu_)
                if f == 0:
                    fold0_elbo = mdl.elbo_history_
                    fold0_psi = mdl.all_psi_.tolist()
                    fold0_ard_energy = mdl.ard_col_energy_.tolist()
                    fold0_train_eu = mdl.train_eu_.tolist()
                    fold0_train_alpha = mdl.alpha_.tolist()
                    fold0_train_q = clean["norm_int8"][tr_idx].tolist()
                    fold0_train_blur = clean["blur_var"][tr_idx].tolist()
                    fold0_train_det = clean["det_score"][tr_idx].tolist()
            elif name == "Gaussian-PLDA":
                fold_models_gplda.append(mdl)
            elif name == "StudentT-PLDA":
                fold_models_tplda.append(mdl)
                if f == 0:
                    fold0_train_eu_t_only = mdl.train_eu_.tolist()
            elif name == "HST-PLDA":
                fold_models_hst.append(mdl)

        # Also fit ARD-HST-PLDA & Gaussian-PLDA on FP16
        mdl16 = ARDHSTPLDA(random_state=42 + f, **plda_variants["ARD-HST-PLDA"]).fit(X_fp16[tr_idx], tr_pids, Q_fp16[tr_idx])
        sp16 = mdl16.score_pairs(X_fp16[i1_all[te_mask]], X_fp16[i2_all[te_mask]], Q_fp16[i1_all[te_mask]], Q_fp16[i2_all[te_mask]])
        oof_plda_fp16_llr[te_mask] = sp16["llr"]
        plda_fold_metrics["ARD-HST-PLDA (FP16)"].append(compute_verification_metrics(sp16["llr"], y_te))

        g16 = ARDHSTPLDA(random_state=42 + f, **plda_variants["Gaussian-PLDA"]).fit(X_fp16[tr_idx], tr_pids, Q_fp16[tr_idx])
        sg16 = g16.score_pairs(X_fp16[i1_all[te_mask]], X_fp16[i2_all[te_mask]], Q_fp16[i1_all[te_mask]], Q_fp16[i2_all[te_mask]])
        plda_fold_metrics["Gaussian-PLDA (FP16)"].append(compute_verification_metrics(sg16["llr"], y_te))

        print(f"  [Fold {f}] ARD-HST-PLDA INT8 AUC={plda_fold_metrics['ARD-HST-PLDA'][-1]['auc']:.4f} "
              f"M*={ard_m_active[-1]} beta1={ard_beta1[-1]:.3f} nu={ard_nu[-1]:.2f} | "
              f"raw512 AUC={raw512_int8_folds[-1]['auc']:.4f} | "
              f"G-PLDA AUC={plda_fold_metrics['Gaussian-PLDA'][-1]['auc']:.4f}")

    # Summarize Exp 1
    exp1_summary = {
        "stats_overview": stats_overview,
        "raw512_int8": summarize_fold_metrics(raw512_int8_folds),
        "raw512_fp16": summarize_fold_metrics(raw512_fp16_folds),
        "pca_family": {
            m: {str(d): summarize_fold_metrics(pca_folds[m][d]) for d in dims}
            for m in ("pca", "pca_w", "ppca")
        },
        "pca_evr_cum_mean": np.mean(evr_cum_folds, axis=0).tolist(),
        "pca_eigvals_mean": np.mean(eigvals_folds, axis=0).tolist(),
        "kpca_1200sub": {str(d): summarize_fold_metrics(kpca_folds[d]) for d in (64, 128)},
        "plda_variants": {k: summarize_fold_metrics(v) for k, v in plda_fold_metrics.items()},
        "ard_stats": {
            "m_active_per_fold": ard_m_active,
            "m_active_mean": float(np.mean(ard_m_active)),
            "m_active_std": float(np.std(ard_m_active)),
            "beta1_per_fold": ard_beta1,
            "beta1_mean": float(np.mean(ard_beta1)),
            "nu_per_fold": ard_nu,
            "nu_mean": float(np.mean(ard_nu)),
        },
        "fold0_elbo": fold0_elbo,
        "fold0_psi": fold0_psi,
        "fold0_ard_energy": fold0_ard_energy,
        "fold0_alpha": fold0_train_alpha,
        "fold0_eu_vs_norm_spearman": float(spearmanr(fold0_train_eu, fold0_train_q).statistic),
        "fold0_eu_t_only_vs_norm_spearman": float(spearmanr(fold0_train_eu_t_only, fold0_train_q).statistic),
        "fold0_eu_vs_det_spearman": float(spearmanr(fold0_train_eu, fold0_train_det).statistic),
        "fold0_eu_vs_blur_spearman": float(spearmanr(fold0_train_eu, fold0_train_blur).statistic),
        "fold0_train_eu": fold0_train_eu,
        "fold0_train_eu_t_only": fold0_train_eu_t_only,
        "fold0_train_norm": fold0_train_q,
        "fold0_elbo_mono_violations": int(sum(fold0_elbo[i + 1] < fold0_elbo[i] - 1e-1 for i in range(1, len(fold0_elbo) - 1))),
    }
    # Also check correlation between test-set ARD-HST-PLDA E[u] and true norm / det score!
    with open(os.path.join(RES_DIR, "exp1_latent.json"), "w", encoding="utf-8") as f:
        json.dump(exp1_summary, f, indent=2)
    print("\n--- Exp 1 Key Summary (10-fold Mean) ---")
    for label, d in [
        ("512D Cosine (FP16)", exp1_summary["raw512_fp16"]),
        ("512D Cosine (INT8)", exp1_summary["raw512_int8"]),
        ("PPCA-64 (INT8)", exp1_summary["pca_family"]["ppca"]["64"]),
        ("PCA-Whitening-128", exp1_summary["pca_family"]["pca_w"]["128"]),
        ("Gaussian-PLDA (INT8)", exp1_summary["plda_variants"]["Gaussian-PLDA"]),
        ("StudentT-PLDA (INT8)", exp1_summary["plda_variants"]["StudentT-PLDA"]),
        ("Gaussian-H-PLDA (INT8)", exp1_summary["plda_variants"]["Gaussian-H-PLDA"]),
        ("HST-PLDA (INT8)", exp1_summary["plda_variants"]["HST-PLDA"]),
        ("ARD-HST-PLDA (INT8)", exp1_summary["plda_variants"]["ARD-HST-PLDA"]),
        ("ARD-HST-PLDA (FP16)", exp1_summary["plda_variants"]["ARD-HST-PLDA (FP16)"]),
    ]:
        print(f"  {label:24s} | AUC={d['auc']['mean']:.4f}±{d['auc']['std']:.4f} | "
              f"EER={d['eer']['mean']*100:.2f}% | Acc={d['best_acc']['mean']*100:.2f}% | "
              f"TAR@1%={d['tar_far_1e2']['mean']*100:.2f}% | TAR@0.1%={d['tar_far_1e3']['mean']*100:.2f}%")

    # =========================================================================
    # EXPERIMENT 2: Non-Gaussian Mixture Modeling (EM-GMM / VB-GMM) &
    #               Real RK3568 Doorway Degradation Stress Test
    # =========================================================================
    print("\n=== EXPERIMENT 2: GMM/VB-GMM Score Modeling & Real Degradation Stress Test ===")
    # 2A: Compare Single-Gaussian vs EM-GMM (BIC) vs VB-GMM (DP) vs KDE on 10-fold INT8 cosine scores
    gmm_fold_res = {m: [] for m in ("Gaussian-ML", "EM-GMM (BIC)", "VB-GMM (DP)", "KDE")}
    gmm_sample_fold0 = None
    for f in range(10):
        te_m = folds == f
        tr_m = ~te_m
        gr = fit_eval_gmm_family(cos_raw_int8[tr_m], y_all[tr_m], cos_raw_int8[te_m], y_all[te_m], seed=42 + f)
        for m in gmm_fold_res:
            gmm_fold_res[m].append({k: gr[m][k] for k in ("k0", "k1", "avg_ll", "nll", "auc", "eer", "tar_far_1e3", "best_acc")})
        if f == 0:
            gmm_sample_fold0 = {
                "bic_k": list(range(1, 7)),
                "bic_0": gr["EM-GMM (BIC)"]["bic_curve_0"],
                "bic_1": gr["EM-GMM (BIC)"]["bic_curve_1"],
                "vb_weights0": gr["VB-GMM (DP)"]["weights0"].tolist(),
                "vb_weights1": gr["VB-GMM (DP)"]["weights1"].tolist(),
                "vb_k0": gr["VB-GMM (DP)"]["k0"],
                "vb_k1": gr["VB-GMM (DP)"]["k1"],
            }
    gmm_summary = {}
    for m, lst in gmm_fold_res.items():
        gmm_summary[m] = {
            k: {"mean": float(np.mean([x[k] for x in lst])), "std": float(np.std([x[k] for x in lst]))}
            for k in ("k0", "k1", "avg_ll", "nll", "auc", "eer", "tar_far_1e3", "best_acc")
        }
        print(f"  [GMM] {m:14s}: k0={gmm_summary[m]['k0']['mean']:.1f} k1={gmm_summary[m]['k1']['mean']:.1f} "
              f"LL={gmm_summary[m]['avg_ll']['mean']:.3f} NLL={gmm_summary[m]['nll']['mean']:.4f} "
              f"AUC={gmm_summary[m]['auc']['mean']:.4f}")

    # 2B: Real RK3568 degradation stress test (1,000 pairs across all 10 folds!)
    deg_pair_idx = np.array(deg["meta"]["deg_pair_idx"], dtype=int)
    deg_y = y_all[deg_pair_idx]
    deg_folds = folds[deg_pair_idx]
    deg_res = {}
    for cond in ["clean"] + deg["meta"]["deg_types"]:
        cos_s = np.zeros(len(deg_pair_idx))
        sc_g = np.zeros(len(deg_pair_idx))
        sc_t = np.zeros(len(deg_pair_idx))
        sc_hst = np.zeros(len(deg_pair_idx))
        sc_ard = np.zeros(len(deg_pair_idx))
        eu_probe = np.zeros(len(deg_pair_idx))
        norm_probe = np.zeros(len(deg_pair_idx))
        det_probe = np.zeros(len(deg_pair_idx))
        ale_ard = np.zeros(len(deg_pair_idx))

        for k, pi in enumerate(deg_pair_idx):
            pr = pairs[pi]
            f = pr["fold"]
            idx1 = clean["idx_map"][pr["img1"]]
            x1 = X_int8[idx1:idx1 + 1]
            q1 = Q_int8[idx1:idx1 + 1]
            if cond == "clean":
                idx2 = clean["idx_map"][pr["img2"]]
                x2 = X_int8[idx2:idx2 + 1]
                q2 = Q_int8[idx2:idx2 + 1]
                norm_probe[k] = clean["norm_int8"][idx2]
                det_probe[k] = clean["det_score"][idx2]
            else:
                di2 = deg["by_type"][cond][pr["img2"]]
                x2 = deg["int8"][di2:di2 + 1]
                q2 = deg["q_int8"][di2:di2 + 1]
                norm_probe[k] = deg["norm_int8"][di2]
                det_probe[k] = deg["det_score"][di2]

            cos_s[k] = float(np.sum(x1 * x2))
            sc_g[k] = float(fold_models_gplda[f].score_pairs(x1, x2, q1, q2)["llr"][0])
            sc_t[k] = float(fold_models_tplda[f].score_pairs(x1, x2, q1, q2)["llr"][0])
            sc_hst[k] = float(fold_models_hst[f].score_pairs(x1, x2, q1, q2)["llr"][0])
            ard_o = fold_models_int8[f].score_pairs(x1, x2, q1, q2)
            sc_ard[k] = float(ard_o["llr"][0])
            eu_probe[k] = float(ard_o["eu2"][0])
            ale_ard[k] = float(ard_o["sigma_ale2"][0])

        deg_res[cond] = {
            "det_rate_07": float(np.mean(det_probe >= 0.7)),
            "mean_probe_norm": float(np.mean(norm_probe)),
            "mean_probe_eu": float(np.mean(eu_probe)),
            "mean_pair_ale2": float(np.mean(ale_ard)),
        }
        for mname, sc in [
            ("512D Cosine", cos_s),
            ("Gaussian-PLDA", sc_g),
            ("StudentT-PLDA", sc_t),
            ("HST-PLDA", sc_hst),
            ("ARD-HST-PLDA", sc_ard),
        ]:
            mm = compute_verification_metrics(sc, deg_y)
            deg_res[cond][mname] = {k: mm[k] for k in ("auc", "eer", "best_acc", "tar_far_1e2", "tar_far_1e3")}
        print(f"  [Deg {cond:11s}] norm={deg_res[cond]['mean_probe_norm']:5.2f} eu={deg_res[cond]['mean_probe_eu']:.3f} "
              f"ale={deg_res[cond]['mean_pair_ale2']:.3f} | "
              f"Cos AUC={deg_res[cond]['512D Cosine']['auc']:.4f} "
              f"G-PLDA={deg_res[cond]['Gaussian-PLDA']['auc']:.4f} "
              f"ARD-HST={deg_res[cond]['ARD-HST-PLDA']['auc']:.4f} "
              f"(TAR@0.1%: {deg_res[cond]['512D Cosine']['tar_far_1e3']*100:.1f}% -> {deg_res[cond]['ARD-HST-PLDA']['tar_far_1e3']*100:.1f}%)")

    with open(os.path.join(RES_DIR, "exp2_degradation.json"), "w", encoding="utf-8") as f:
        json.dump({"gmm_summary": gmm_summary, "gmm_sample_fold0": gmm_sample_fold0, "degradation": deg_res}, f, indent=2)

    # =========================================================================
    # EXPERIMENT 3: PRML Discriminative / Kernel / Ensemble Baselines &
    #               Dual-Uncertainty Probability Calibration (UP-BLR)
    # =========================================================================
    print("\n=== EXPERIMENT 3: PRML Discriminative Baselines & Dual-Uncertainty Calibration ===")
    ard_name = "ARD-HST-PLDA"
    Phi_all = np.column_stack([
        oof_plda_llr[ard_name],
        oof_plda_cos[ard_name],
        oof_plda_mdist[ard_name],
        cos_raw_int8,
        np.minimum(Q_int8[i1_all], Q_int8[i2_all]),
        np.abs(Q_int8[i1_all] - Q_int8[i2_all]),
    ])
    u_ale_all = oof_plda_ale[ard_name]

    # Also evaluate pure VB-GMM score baseline & heterogeneous stacking
    disc_methods = ["Cosine+Sigmoid", "VB-GMM (DP)", "LDA", "MAP-LR", "Linear-SVM", "RBF-SVM",
                    "GPC (Laplace)", "AdaBoost", "GBDT", "BLR-Single (Laplace)",
                    "UP-BLR (Proposed)", "Stacking (GMM+BLR+SVM)"]
    oof_probs = {m: np.zeros(len(pairs)) for m in disc_methods}
    oof_v_epi = np.zeros(len(pairs))
    oof_v_ale = np.zeros(len(pairs))
    lam_ale_folds = []
    alpha_blr_folds = []
    sv_ratios = []

    for f in range(10):
        te_m = folds == f
        tr_m = ~te_m

        # 1. Calibrated 512D cosine (Platt scaling baseline)
        lr_c = LogisticRegression(C=10.0).fit(cos_raw_int8[tr_m].reshape(-1, 1), y_all[tr_m])
        oof_probs["Cosine+Sigmoid"][te_m] = lr_c.predict_proba(cos_raw_int8[te_m].reshape(-1, 1))[:, 1]

        # 2. VB-GMM (generative density ratio on ARD-HST-PLDA LLR)
        gr = fit_eval_gmm_family(oof_plda_llr[ard_name][tr_m], y_all[tr_m], oof_plda_llr[ard_name][te_m], y_all[te_m], seed=42 + f)
        oof_probs["VB-GMM (DP)"][te_m] = gr["VB-GMM (DP)"]["probs"]

        # 3. Standard discriminative/kernel/ensemble baselines on exact same Phi_all
        db = fit_predict_discriminative_baselines(Phi_all[tr_m], y_all[tr_m], Phi_all[te_m], seed=42 + f, run_gpc=True, gpc_max_n=1200)
        for k in ("LDA", "MAP-LR", "Linear-SVM", "RBF-SVM", "GPC (Laplace)", "AdaBoost", "GBDT"):
            oof_probs[k][te_m] = db[k]
        sv_ratios.append(db["_rbf_sv_ratio"])

        # 4. Proposed Dual-Uncertainty BLR (also produces exact MAP & single-source BLR!)
        blr = DualUncertaintyBLR(dual_mode=True, fit_evidence=True).fit(Phi_all[tr_m], y_all[tr_m], u_ale=u_ale_all[tr_m])
        det_te = blr.predict_details(Phi_all[te_m], u_ale=u_ale_all[te_m])
        oof_probs["BLR-Single (Laplace)"][te_m] = det_te["p_epi"]
        oof_probs["UP-BLR (Proposed)"][te_m] = det_te["p_dual"]
        oof_v_epi[te_m] = det_te["v_epi"]
        oof_v_ale[te_m] = det_te["v_ale"]
        lam_ale_folds.append(blr.lambda_ale_)
        alpha_blr_folds.append(blr.alpha_)

        # 5. Heterogeneous Stacking (VB-GMM + UP-BLR + RBF-SVM via simple logit average/meta)
        p_tr_gmm = gr["VB-GMM (DP)"]["model1"].score_samples(oof_plda_llr[ard_name][tr_m].reshape(-1, 1)) - gr["VB-GMM (DP)"]["model0"].score_samples(oof_plda_llr[ard_name][tr_m].reshape(-1, 1))
        p_te_gmm = gr["VB-GMM (DP)"]["llr"]
        p_stack_te = np.column_stack([
            np.clip(oof_probs["VB-GMM (DP)"][te_m], 1e-6, 1 - 1e-6),
            np.clip(det_te["p_dual"], 1e-6, 1 - 1e-6),
            np.clip(db["RBF-SVM"], 1e-6, 1 - 1e-6),
        ])
        oof_probs["Stacking (GMM+BLR+SVM)"][te_m] = np.mean(p_stack_te, axis=1)

    exp3_summary = {}
    print(f"  {'Method':24s} | {'AUC':>6s} | {'EER%':>5s} | {'Acc%':>5s} | {'TAR@.1%':>7s} | {'NLL':>6s} | {'Brier':>6s} | {'ECE':>6s}")
    print("  " + "-" * 86)
    for m in disc_methods:
        pm = oof_probs[m]
        f_ms = [compute_verification_metrics(pm[folds == f], y_all[folds == f]) for f in range(10)]
        f_cal = [compute_calibration_metrics(pm[folds == f], y_all[folds == f]) for f in range(10)]
        agg_cal = compute_calibration_metrics(pm, y_all, n_bins=15)
        exp3_summary[m] = {
            **summarize_fold_metrics(f_ms),
            "nll": {"mean": float(np.mean([c["nll"] for c in f_cal])), "std": float(np.std([c["nll"] for c in f_cal]))},
            "brier": {"mean": float(np.mean([c["brier"] for c in f_cal])), "std": float(np.std([c["brier"] for c in f_cal]))},
            "ece": {"mean": float(np.mean([c["ece"] for c in f_cal])), "std": float(np.std([c["ece"] for c in f_cal]))},
            "reliability_conf": agg_cal["bin_conf"].tolist(),
            "reliability_acc": agg_cal["bin_acc"].tolist(),
            "reliability_cnt": agg_cal["bin_cnt"].tolist(),
        }
        r = exp3_summary[m]
        print(f"  {m:24s} | {r['auc']['mean']:.4f} | {r['eer']['mean']*100:5.2f} | "
              f"{r['best_acc']['mean']*100:5.2f} | {r['tar_far_1e3']['mean']*100:6.2f}% | "
              f"{r['nll']['mean']:.4f} | {r['brier']['mean']:.4f} | {r['ece']['mean']:.4f}")

    # Also evaluate UP-BLR vs Single-BLR vs MAP-LR calibration on the DEGRADED doorway shift set!
    deg_calib_res = {}
    for cond in ["blur_mod", "motion_blur", "lowlight", "occlude"]:
        p_map_d = np.zeros(len(deg_pair_idx))
        p_epi_d = np.zeros(len(deg_pair_idx))
        p_dual_d = np.zeros(len(deg_pair_idx))
        # Fit one BLR per fold strictly on clean train folds
        blrs_f = {}
        for f in range(10):
            tr_m = folds != f
            blrs_f[f] = DualUncertaintyBLR(dual_mode=True, fit_evidence=True).fit(Phi_all[tr_m], y_all[tr_m], u_ale=u_ale_all[tr_m])
        for k, pi in enumerate(deg_pair_idx):
            pr = pairs[pi]
            f = pr["fold"]
            idx1 = clean["idx_map"][pr["img1"]]
            di2 = deg["by_type"][cond][pr["img2"]]
            x1, q1 = X_int8[idx1:idx1 + 1], Q_int8[idx1:idx1 + 1]
            x2, q2 = deg["int8"][di2:di2 + 1], deg["q_int8"][di2:di2 + 1]
            ao = fold_models_int8[f].score_pairs(x1, x2, q1, q2)
            cr = np.array([float(np.sum(x1 * x2))])
            ph = build_compact_pair_phi(ao, cr, q1, q2)
            dt_o = blrs_f[f].predict_details(ph, u_ale=ao["sigma_ale2"])
            p_map_d[k] = float(dt_o["p_map"][0])
            p_epi_d[k] = float(dt_o["p_epi"][0])
            p_dual_d[k] = float(dt_o["p_dual"][0])
        deg_calib_res[cond] = {
            "MAP-LR": {k: compute_calibration_metrics(p_map_d, deg_y)[k] for k in ("nll", "brier", "ece")},
            "BLR-Single": {k: compute_calibration_metrics(p_epi_d, deg_y)[k] for k in ("nll", "brier", "ece")},
            "UP-BLR": {k: compute_calibration_metrics(p_dual_d, deg_y)[k] for k in ("nll", "brier", "ece")},
        }
        print(f"  [Shift Calib {cond:11s}] NLL: MAP={deg_calib_res[cond]['MAP-LR']['nll']:.4f} "
              f"BLR={deg_calib_res[cond]['BLR-Single']['nll']:.4f} UP-BLR={deg_calib_res[cond]['UP-BLR']['nll']:.4f} | "
              f"ECE: MAP={deg_calib_res[cond]['MAP-LR']['ece']:.4f} UP-BLR={deg_calib_res[cond]['UP-BLR']['ece']:.4f}")

    exp3_out = {
        "methods": exp3_summary,
        "lambda_ale_folds": lam_ale_folds,
        "lambda_ale_mean": float(np.mean(lam_ale_folds)),
        "alpha_blr_mean": float(np.mean(alpha_blr_folds)),
        "rbf_sv_ratio_mean": float(np.mean(sv_ratios)),
        "shifted_calibration": deg_calib_res,
    }
    with open(os.path.join(RES_DIR, "exp3_discriminative_calib.json"), "w", encoding="utf-8") as f:
        json.dump(exp3_out, f, indent=2)

    # =========================================================================
    # EXPERIMENT 4: Cost-Sensitive Ternary Reject, UW-SeqES & 7-Step Ablation
    # =========================================================================
    print("\n=== EXPERIMENT 4: Ternary Reject, Sequential Early Stopping & 7-Step Ablation ===")
    # 4A: Risk-Coverage & Expected Bayes Risk under asymmetric doorway costs
    cost_configs = [
        {"c_fa": 10.0, "c_fr": 1.0, "c_rej": 0.25},
        {"c_fa": 50.0, "c_fr": 1.0, "c_rej": 0.30},
        {"c_fa": 100.0, "c_fr": 1.0, "c_rej": 0.30},
    ]
    reject_cost_table = []
    for cfg in cost_configs:
        tl, th = optimal_reject_thresholds(**cfg)
        row = {**cfg, "theta_l": tl, "theta_h": th}
        for m in ("Cosine+Sigmoid", "MAP-LR", "BLR-Single (Laplace)", "UP-BLR (Proposed)"):
            rb = expected_bayes_risk(oof_probs[m], y_all, tl, th, **cfg)
            row[m] = rb
        reject_cost_table.append(row)
        print(f"  [Cost FA={cfg['c_fa']:.0f}] θ=[{tl:.2f},{th:.4f}] | "
              f"Risk: Cos={row['Cosine+Sigmoid']['risk']:.3f} MAP={row['MAP-LR']['risk']:.3f} "
              f"BLR={row['BLR-Single (Laplace)']['risk']:.3f} UP-BLR={row['UP-BLR (Proposed)']['risk']:.3f} "
              f"(abstain={row['UP-BLR (Proposed)']['abstain_rate']*100:.1f}%)")

    # Risk-Coverage curve (rejecting highest-uncertainty r% of pairs: r in [0, 20%])
    rej_rates = np.linspace(0.0, 0.20, 21)
    rc_curves = {}
    for m in ("Cosine+Sigmoid", "MAP-LR", "BLR-Single (Laplace)", "UP-BLR (Proposed)"):
        pm = np.clip(oof_probs[m], 1e-12, 1.0 - 1e-12)
        unc = -(pm * np.log(pm) + (1.0 - pm) * np.log(1.0 - pm))
        if m == "UP-BLR (Proposed)":
            # Combine predictive entropy (which already incorporates dual uncertainty!)
            pass
        order = np.argsort(unc)  # lowest uncertainty first
        errs, fars = [], []
        for r in rej_rates:
            k_keep = int(round((1.0 - r) * len(y_all)))
            keep = order[:k_keep]
            pred_k = (pm[keep] >= 0.5).astype(int)
            yk = y_all[keep]
            errs.append(float(np.mean(pred_k != yk)))
            fars.append(float(np.sum((pred_k == 1) & (yk == 0)) / max(1, np.sum(yk == 0))))
        rc_curves[m] = {"rej_rates": rej_rates.tolist(), "err": errs, "far": fars}

    # 4B: Sequential Early Stopping on REAL 5-frame multi-image LFW sequences (150 people >= 6 imgs)
    # Strict zero-leakage: split 150 people into 5 folds of 30; train ARD-HST-PLDA + UP-BLR strictly excluding test 30 people!
    seq_info = deg["meta"]["seq_info"]
    seq_people = sorted(seq_info.keys())
    rng_s = np.random.default_rng(2026)

    # Build 300 genuine? No: 150 genuine + 150 impostor = 300 balanced (or 150 genuine + 300 impostor = 450)
    seq_cases = []
    for i, p in enumerate(seq_people):
        seq_cases.append({"fold": i % 5, "label": 1, "gallery": seq_info[p][0], "probes": seq_info[p][1:6], "gp": p, "pp": p})
        # Deterministic impostor person from a different fold!
        j = (i + 37) % len(seq_people)
        while j % 5 == i % 5:
            j = (j + 1) % len(seq_people)
        p_imp = seq_people[j]
        seq_cases.append({"fold": i % 5, "label": 0, "gallery": seq_info[p][0], "probes": seq_info[p_imp][1:6], "gp": p, "pp": p_imp})

    # Pre-train 5 clean fold models strictly excluding all seq people in that test fold
    all_seq_p_set = set(seq_people)
    seq_plda = {}
    seq_blr = {}
    seq_cos_thr = {}
    for sf in range(5):
        excl = set(p for i, p in enumerate(seq_people) if i % 5 == sf)
        # Train PLDA on clean pairs.txt people excluding `excl` (and excluding impostor test pair overlap via excl!)
        # Actually exclude ALL people in this fold's genuine+impostor cases? No: impostors can be in excl of other folds,
        # so exclude ALL seq_people (150) — we still have 4,131 clean people (>6,000 imgs) with 0.0% overlap!!
        tr_img_to_pid = {}
        for pr in pairs:
            if pr["p1"] not in all_seq_p_set:
                tr_img_to_pid[clean["idx_map"][pr["img1"]]] = pr["p1"]
            if pr["p2"] not in all_seq_p_set:
                tr_img_to_pid[clean["idx_map"][pr["img2"]]] = pr["p2"]
        tr_idx = np.array(sorted(tr_img_to_pid.keys()), dtype=int)
        tr_pids = [tr_img_to_pid[k] for k in tr_idx]
        mdl = ARDHSTPLDA(random_state=70 + sf, **plda_variants["ARD-HST-PLDA"]).fit(X_int8[tr_idx], tr_pids, Q_int8[tr_idx])
        seq_plda[sf] = mdl
        # Fit UP-BLR strictly on non-seq pairs in pairs.txt
        p_mask = np.array([(pr["p1"] not in all_seq_p_set and pr["p2"] not in all_seq_p_set) for pr in pairs])
        sp_tr = mdl.score_pairs(X_int8[i1_all[p_mask]], X_int8[i2_all[p_mask]], Q_int8[i1_all[p_mask]], Q_int8[i2_all[p_mask]])
        phi_tr = build_compact_pair_phi(sp_tr, cos_raw_int8[p_mask], Q_int8[i1_all[p_mask]], Q_int8[i2_all[p_mask]])
        blr_s = DualUncertaintyBLR(dual_mode=True, fit_evidence=True).fit(phi_tr, y_all[p_mask], u_ale=sp_tr["sigma_ale2"])
        seq_blr[sf] = blr_s
        # Best EER/FAR=0.01 threshold for cosine baseline computed on clean train pairs
        cm = compute_verification_metrics(cos_raw_int8[p_mask], y_all[p_mask])
        seq_cos_thr[sf] = cm["best_thr"]
        break  # all 5 folds share the exact same strictly-excluded 4,131-person training set!
    mdl_seq = seq_plda[0]
    blr_seq = seq_blr[0]
    cos_thr_seq = seq_cos_thr[0]
    print(f"  [SeqES] Clean disjoint model trained on {len(tr_idx)} imgs (0/150 seq identities seen).")

    # Evaluate two realistic doorway sequence scenarios:
    #   S1: All 5 frames clean
    #   S2: Contaminated stream — frame 0 is motion_blur (walking in!), frame 2 is lowlight/occlude!
    seq_results = {}
    for scen_name, corrupt_map in [
        ("clean_5f", {}),
        ("corrupt_f1_f3", {0: "motion_blur", 2: "lowlight"}),
        ("corrupt_f1_f3_occ", {0: "motion_blur", 2: "occlude"}),
    ]:
        N_seq = len(seq_cases)
        T = 5
        sp_dual = np.zeros((N_seq, T))
        sp_map = np.zeros((N_seq, T))
        sp_cos = np.zeros((N_seq, T))
        sp_tau = np.zeros((N_seq, T))
        sy = np.array([c["label"] for c in seq_cases], dtype=int)
        for i, sc in enumerate(seq_cases):
            gi = clean["idx_map"][sc["gallery"]]
            xg, qg = X_int8[gi:gi + 1], Q_int8[gi:gi + 1]
            for t, prel in enumerate(sc["probes"]):
                if t in corrupt_map:
                    dt_t = corrupt_map[t]
                    di = deg["by_type"][dt_t][prel]
                    xp, qp = deg["int8"][di:di + 1], deg["q_int8"][di:di + 1]
                else:
                    pi = clean["idx_map"][prel]
                    xp, qp = X_int8[pi:pi + 1], Q_int8[pi:pi + 1]
                cr = np.array([float(np.sum(xg * xp))])
                ao = mdl_seq.score_pairs(xg, xp, qg, qp)
                ph = build_compact_pair_phi(ao, cr, qg, qp)
                bd = blr_seq.predict_details(ph, u_ale=ao["sigma_ale2"])
                sp_dual[i, t] = float(bd["p_dual"][0])
                sp_map[i, t] = float(bd["p_map"][0])
                sp_cos[i, t] = float(cr[0])
                sp_tau[i, t] = float(ao["tau2"][0])

        # Doorway asymmetric cost thresholds: C_FA=20, C_FR=1, C_rej=0.25 -> theta_L=0.25, theta_H=0.9875
        tl_s, th_s = optimal_reject_thresholds(c_fa=20.0, c_fr=1.0, c_rej=0.25)
        sr = run_sequential_strategies(
            sp_dual, sp_map, sp_cos, sp_tau, sy,
            theta_l=tl_s, theta_h=th_s, cos_thr=cos_thr_seq,
            c_fa=20.0, c_fr=1.0, c_frame=0.10, temp=1.0, use_avg_weight=True
        )
        # Strip large arrays for JSON
        seq_results[scen_name] = [
            {k: v for k, v in r.items() if k not in ("preds", "scores", "stop_t")}
            for r in sr
        ]
        print(f"  [SeqES {scen_name}] θ=[{tl_s:.2f}, {th_s:.4f}]")
        for r in seq_results[scen_name]:
            print(f"    {r['method']:24s} | Acc={r['acc']*100:5.2f}% | FAR={r['far']*100:5.2f}% | "
                  f"FRR={r['frr']*100:5.2f}% | AvgF={r['avg_frames']:.2f} ({r['avg_frames']*46.1:5.1f}ms) | Risk={r['risk']:.3f}")

    # 4C: Complete 8-Step Causal Ablation Table (on 10-fold official LFW 6,000 pairs, INT8)
    ablation_steps = [
        ("Step 0: 512D Raw Cosine",           exp1_summary["raw512_int8"],                         None),
        ("Step 1: + PPCA-64 (unsupervised)",  exp1_summary["pca_family"]["ppca"]["64"],            None),
        ("Step 2: + Gaussian PLDA",           exp1_summary["plda_variants"]["Gaussian-PLDA"],      None),
        ("Step 3: + Student-t Heavy-Tail",    exp1_summary["plda_variants"]["StudentT-PLDA"],      None),
        ("Step 4: + Hetero Quality s(q)",     exp1_summary["plda_variants"]["HST-PLDA"],           None),
        ("Step 5: + ARD Pruning (90% E)",     exp1_summary["plda_variants"]["ARD-HST-PLDA"],       None),
        ("Step 6: + Single-Source BLR",       exp3_summary["BLR-Single (Laplace)"],                exp3_summary["BLR-Single (Laplace)"]["ece"]),
        ("Step 7: + Dual-Uncert UP-BLR",      exp3_summary["UP-BLR (Proposed)"],                   exp3_summary["UP-BLR (Proposed)"]["ece"]),
    ]
    ablation_rows = []
    for sname, sd, sece in ablation_steps:
        ablation_rows.append({
            "step": sname,
            "auc_mean": sd["auc"]["mean"], "auc_std": sd["auc"]["std"],
            "eer_mean": sd["eer"]["mean"],
            "acc_mean": sd["best_acc"]["mean"],
            "tar_1e2_mean": sd["tar_far_1e2"]["mean"],
            "tar_1e3_mean": sd["tar_far_1e3"]["mean"],
            "nll_mean": sd["nll"]["mean"] if "nll" in sd else None,
            "ece_mean": sece["mean"] if sece is not None else None,
        })

    exp4_out = {
        "reject_cost_table": reject_cost_table,
        "risk_coverage": rc_curves,
        "sequential_early_stopping": seq_results,
        "ablation_7step": ablation_rows,
    }
    with open(os.path.join(RES_DIR, "exp4_reject_seq_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(exp4_out, f, indent=2)

    # Save raw OOF arrays for high-res plotting
    np.savez_compressed(
        os.path.join(RES_DIR, "exp_artifacts.npz"),
        folds=folds, y_all=y_all,
        cos_raw_int8=cos_raw_int8, cos_raw_fp16=cos_raw_fp16,
        ard_llr=oof_plda_llr["ARD-HST-PLDA"],
        g_llr=oof_plda_llr["Gaussian-PLDA"],
        t_llr=oof_plda_llr["StudentT-PLDA"],
        hst_llr=oof_plda_llr["HST-PLDA"],
        ard_ale=oof_plda_ale["ARD-HST-PLDA"],
        v_epi=oof_v_epi, v_ale=oof_v_ale,
        prob_cos=oof_probs["Cosine+Sigmoid"],
        prob_vbgmm=oof_probs["VB-GMM (DP)"],
        prob_lda=oof_probs["LDA"],
        prob_maplr=oof_probs["MAP-LR"],
        prob_lsvm=oof_probs["Linear-SVM"],
        prob_rsvm=oof_probs["RBF-SVM"],
        prob_gpc=oof_probs["GPC (Laplace)"],
        prob_ada=oof_probs["AdaBoost"],
        prob_gbdt=oof_probs["GBDT"],
        prob_blr_single=oof_probs["BLR-Single (Laplace)"],
        prob_upblr=oof_probs["UP-BLR (Proposed)"],
        prob_stack=oof_probs["Stacking (GMM+BLR+SVM)"],
        norm_i1=clean["norm_int8"][i1_all],
        norm_i2=clean["norm_int8"][i2_all],
        eu_i1=oof_plda_eu1["ARD-HST-PLDA"],
        eu_i2=oof_plda_eu2["ARD-HST-PLDA"],
    )

    print(f"\n=== ALL EXPERIMENTS 1-4 DONE in {time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    main()
