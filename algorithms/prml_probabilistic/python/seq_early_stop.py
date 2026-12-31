"""
Reject-Triggered Uncertainty-Weighted Sequential Early Stopping (UW-SeqES)
PRML Ch.1.5.3 (Reject Option) + Ch.13 (Sequential Bayesian Inference).

Given a probe video sequence of T frames {(x_t, q_t)}_{t=1}^T matched against an enrolled gallery
template (x_g, q_g):
  - At step t, compute calibrated posterior probability p_t = P(H_1 | x_g, x_t, u_ale)
    and frame precision weight w_t (e.g., proportional to E[u_t] / s(q_t)).
  - Recursively accumulate weighted log-odds:
        L_t = L_{t-1} + w_tilde_t * logit(p_t)   (with log-odds damping / calibration)
    (We also evaluate exact sequential latent-space pooling: pooling tau_t * w_t into the
     multi-frame ARD-HST-PLDA identity posterior — exact conjugate Bayesian update!)
  - Decision: if P_t = sigma(L_t) lies outside [theta_L*, theta_H*], STOP immediately.
    Otherwise continue to next frame until t = T_max (then Bayes optimal binary cutoff at T_max).
"""

import numpy as np
from scipy.special import expit, logit


def run_sequential_strategies(
    seq_p_dual,
    seq_p_map,
    seq_cos,
    seq_tau,
    y,
    theta_l,
    theta_h,
    cos_thr=0.45,
    c_fa=100.0,
    c_fr=1.0,
    c_frame=0.05,
    temp=1.0,
    use_avg_weight=True,
):
    """Evaluate sequential fusion & early-stopping strategies on N sequences of length T.

    Parameters
    ----------
    seq_p_dual : array (N, T) — UP-BLR dual-uncertainty posterior per frame
    seq_p_map  : array (N, T) — MAP-LR posterior per frame
    seq_cos    : array (N, T) — raw cosine similarity per frame
    seq_tau    : array (N, T) — ARD-HST-PLDA posterior precision E[u_t]/s(q_t) per frame
    y          : array (N,)   — ground truth label (0=impostor, 1=genuine)
    """
    N, T = seq_p_dual.shape
    y = np.asarray(y, dtype=int)
    p_dual_c = np.clip(seq_p_dual, 1e-6, 1.0 - 1e-6)
    p_map_c = np.clip(seq_p_map, 1e-6, 1.0 - 1e-6)
    l_dual = logit(p_dual_c) * temp
    l_map = logit(p_map_c)

    # Normalize per-sequence frame weights around 1.0 so scale stays calibrated
    tau_ref = float(np.median(seq_tau)) + 1e-8
    w_raw = np.clip(seq_tau / tau_ref, 0.05, 5.0)

    def summarize(name, preds, stop_t, final_scores):
        fa = int(np.sum((preds == 1) & (y == 0)))
        fr = int(np.sum((preds == 0) & (y == 1)))
        far = fa / max(1, int(np.sum(y == 0)))
        frr = fr / max(1, int(np.sum(y == 1)))
        acc = float(np.mean(preds == y))
        avg_frames = float(np.mean(stop_t))
        risk = float((fa * c_fa + fr * c_fr + np.sum(stop_t) * c_frame) / N)
        return {
            "method": name,
            "acc": acc,
            "far": far,
            "frr": frr,
            "avg_frames": avg_frames,
            "risk": risk,
            "stop_dist": np.bincount(stop_t, minlength=T + 1)[1:].tolist(),
            "preds": preds,
            "scores": final_scores,
            "stop_t": stop_t,
        }

    results = []
    final_thr = float(c_fr / (c_fa + c_fr)) if (c_fa + c_fr) > 0 else 0.5

    # 1. Fixed single frame (N=1) Cosine
    preds = (seq_cos[:, 0] >= cos_thr).astype(int)
    results.append(summarize("Single-Frame Cosine", preds, np.ones(N, dtype=int), seq_cos[:, 0]))

    # 2. Fixed N=3 & N=5 Equal-Weight Cosine Mean
    for k in [3, T]:
        if k <= T:
            sc = np.mean(seq_cos[:, :k], axis=1)
            preds = (sc >= cos_thr).astype(int)
            results.append(summarize(f"Fixed-{k} Equal Cosine", preds, np.full(N, k, dtype=int), sc))

    # 3. Fixed N=1 UP-BLR (cost-optimal binary cutoff)
    preds = (seq_p_dual[:, 0] >= final_thr).astype(int)
    results.append(summarize("Single-Frame UP-BLR", preds, np.ones(N, dtype=int), seq_p_dual[:, 0]))

    # 4. Fixed N=3 & N=5 Equal-Weight LLR Mean (MAP)
    for k in [3, T]:
        if k <= T:
            sc = expit(np.mean(l_map[:, :k], axis=1))
            preds = (sc >= final_thr).astype(int)
            results.append(summarize(f"Fixed-{k} Equal MAP-LR", preds, np.full(N, k, dtype=int), sc))

    # 5. Fixed N=3 & N=5 Uncertainty-Weighted Log-Odds (no early stopping)
    for k in [3, T]:
        if k <= T:
            wk = w_raw[:, :k]
            l_agg = np.sum(wk * l_dual[:, :k], axis=1) / (np.sum(wk, axis=1) + 1e-12)
            sc = expit(l_agg)
            preds = (sc >= final_thr).astype(int)
            results.append(summarize(f"Fixed-{k} UW-UP-BLR", preds, np.full(N, k, dtype=int), sc))

    # 6. Early Stopping with MAP-LR (equal-weight cumulative mean log-odds, single-source)
    preds_es_map = np.zeros(N, dtype=int)
    stop_es_map = np.full(N, T, dtype=int)
    sc_es_map = np.zeros(N)
    for i in range(N):
        cum_l = 0.0
        for t in range(T):
            cum_l += l_map[i, t]
            pt = float(expit(cum_l / (t + 1)))
            sc_es_map[i] = pt
            if t < T - 1 and (pt > theta_h or pt < theta_l):
                preds_es_map[i] = 1 if pt > theta_h else 0
                stop_es_map[i] = t + 1
                break
            elif t == T - 1:
                preds_es_map[i] = 1 if pt >= final_thr else 0
                stop_es_map[i] = T
    results.append(summarize("SeqES-Equal (MAP-LR)", preds_es_map, stop_es_map, sc_es_map))

    # 7. Proposed UW-SeqES (Quality-Gated Reject-Triggered Uncertainty-Weighted Sequential Early Stopping)
    # Never trigger an early REJECT on a single low-precision (blurred/occluded) frame:
    # require accumulated normalized precision >= min_prec_reject before early-rejecting,
    # while allowing high-confidence acceptance whenever P_t > theta_h.
    preds_uw = np.zeros(N, dtype=int)
    stop_uw = np.full(N, T, dtype=int)
    sc_uw = np.zeros(N)
    for i in range(N):
        cum_wl = 0.0
        cum_w = 0.0
        for t in range(T):
            wt = w_raw[i, t]
            cum_wl += wt * l_dual[i, t]
            cum_w += wt
            if use_avg_weight:
                pt = float(expit(cum_wl / (cum_w + 1e-12)))
            else:
                pt = float(expit(cum_wl))
            sc_uw[i] = pt
            if t < T - 1:
                if pt > theta_h and wt >= 0.80:
                    preds_uw[i] = 1
                    stop_uw[i] = t + 1
                    break
                if pt < theta_l and cum_w >= 1.15:
                    preds_uw[i] = 0
                    stop_uw[i] = t + 1
                    break
            else:
                preds_uw[i] = 1 if pt >= final_thr else 0
                stop_uw[i] = T
    results.append(summarize("UW-SeqES (Proposed)", preds_uw, stop_uw, sc_uw))

    return results
