"""
Experiment 5 (Part A): Variational Bayesian Heavy-Tailed LDS (VB-tLDS)
on real RK3568 60-frame doorway tracking log (data/kalman_board_track.csv).

Compares:
  1. Raw RetinaFace Detections
  2. Standard Gaussian Kalman Filter (classic LDS, PRML Ch.13.3)
  3. Huber-weighted M-estimator KF
  4. Proposed VB-tLDS (coupled multivariate Student-t observation noise, online)
  5. Proposed VB-tLDS-Diag (axis-decoupled Student-t observation noise, online)
  6. VB-tLDS-RTS (offline smoother upper-bound reference)

Also tests nu sensitivity (nu in {1, 2, 3, 5, 10, 30}) and verifies local ELBO monotonicity.
"""

import csv
import json
import os
import numpy as np
from vb_tlds import (
    build_cv_matrices,
    huber_kalman_filter,
    kalman_filter,
    rts_smoother_vb_tlds,
    vb_tlds_filter,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_LOCAL_CSV = os.path.join(BASE_DIR, "data", "kalman_board_track.csv")
_DSP_CSV = os.path.abspath(os.path.join(BASE_DIR, "..", "dsp_optimization", "data", "kalman_board_track.csv"))
DATA_CSV = os.environ.get("TRACK_CSV", _LOCAL_CSV if os.path.exists(_LOCAL_CSV) else _DSP_CSV)
OUT_JSON = os.path.join(BASE_DIR, "results", "exp5_vb_tlds.json")


def eval_track(name, est_y, true_y, extra=None):
    # est_y, true_y: (T, 4) -> [cx, cy, w, h]
    pos_err = np.hypot(est_y[:, 0] - true_y[:, 0], est_y[:, 1] - true_y[:, 1])
    w_err = est_y[:, 2] - true_y[:, 2]
    h_err = est_y[:, 3] - true_y[:, 3]
    # Scale jitter = std of first-difference (frame-to-frame jump)
    w_jitter = float(np.std(np.diff(est_y[:, 2])))
    h_jitter = float(np.std(np.diff(est_y[:, 3])))
    out = {
        "method": name,
        "pos_rmse": float(np.sqrt(np.mean(pos_err ** 2))),
        "pos_mae": float(np.mean(pos_err)),
        "pos_max": float(np.max(pos_err)),
        "f23_err": float(pos_err[22]),
        "f24_err": float(pos_err[23]),
        "f44_err": float(pos_err[43]),
        "f45_err": float(pos_err[44]),
        "w_rmse": float(np.sqrt(np.mean(w_err ** 2))),
        "h_rmse": float(np.sqrt(np.mean(h_err ** 2))),
        "w_jitter_std": w_jitter,
        "h_jitter_std": h_jitter,
        "pos_err_per_frame": pos_err.tolist(),
    }
    if extra:
        out.update(extra)
    return out


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(DATA_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    frames = np.array([int(r["frame"]) for r in rows])
    true_y = np.array([[float(r["true_cx"]), float(r["true_cy"]), float(r["true_w"]), float(r["true_h"])] for r in rows])
    raw_y = np.array([[float(r["raw_cx"]), float(r["raw_cy"]), float(r["raw_w"]), float(r["raw_h"])] for r in rows])
    board_kf = np.array([[float(r["kf_cx"]), float(r["kf_cy"]), float(r["kf_w"]), float(r["kf_h"])] for r in rows])
    sim_raw = np.array([float(r["sim_raw"]) for r in rows])
    sim_kf = np.array([float(r["sim_kf"]) for r in rows])
    det_score = np.array([float(r["det_score"]) for r in rows])

    # Estimate empirical nominal noise variance from clean residuals (MAD-based robust estimator)
    raw_diff = raw_y - true_y
    mad_pos = 1.4826 * np.median(np.abs(raw_diff[:, :2]))
    mad_scale = 1.4826 * np.median(np.abs(raw_diff[:, 2:]))
    print(f"Robust MAD noise std: pos={mad_pos:.2f} px, scale={mad_scale:.2f} px")

    # Standard doorway tracker parameters (matching physical motion: ~3.7 px/frame velocity, dt=0.102s)
    # Note: let's inspect true velocity first!
    v_true = np.diff(true_y[:, :2], axis=0) / 0.102
    print(f"True velocity range: vx=[{v_true[:,0].min():.1f}, {v_true[:,0].max():.1f}], vy=[{v_true[:,1].min():.1f}, {v_true[:,1].max():.1f}] px/s")
    print(f"True vel delta std: dvx={np.std(np.diff(v_true[:,0])):.2f}, dvy={np.std(np.diff(v_true[:,1])):.2f} px/s")

    # Grid note: use principled physically-motivated nominal Q, R (no cherry-picking)
    # Use classic nominal KF parameters: q_pos=0.5, q_scale=0.3, q_vel=20.0 (approx 2 px/s accel), r_pos=mad^2, r_scale=mad_scale^2
    # Also evaluate original board KF logged directly in CSV!
    r_pos_nom = float(max(12.0, mad_pos ** 2))
    r_scale_nom = float(max(8.0, mad_scale ** 2))
    print(f"Nominal R_diag: r_pos={r_pos_nom:.2f}, r_scale={r_scale_nom:.2f}")

    # Test with nominal constant-velocity parameters
    # Initial velocity estimated as 0 (just like online board KF)
    F, H, Q, R = build_cv_matrices(dt=0.102, q_pos=0.5, q_scale=0.4, q_vel=40.0, r_pos=r_pos_nom, r_scale=r_scale_nom)
    z0 = np.array([raw_y[0, 0], raw_y[0, 1], raw_y[0, 2], raw_y[0, 3], 0.0, 0.0])
    P0 = np.diag([16.0, 16.0, 16.0, 16.0, 2500.0, 2500.0])

    # Run all filters
    kf_res = kalman_filter(raw_y, F, H, Q, R, z0=z0, P0=P0)
    hub_res = huber_kalman_filter(raw_y, F, H, Q, R, c_huber=1.345, z0=z0, P0=P0)
    vb_res = vb_tlds_filter(raw_y, F, H, Q, R, nu=2.0, n_vb_iter=15, z0=z0, P0=P0, diag_scale=False)
    vbd_res = vb_tlds_filter(raw_y, F, H, Q, R, nu=2.0, n_vb_iter=15, z0=z0, P0=P0, diag_scale=True)
    rts_res = rts_smoother_vb_tlds(raw_y, F, H, Q, R, nu=2.0, n_outer=20, z0=z0, P0=P0)

    # Also test a "matched-to-board" Q, R comparison across classic KF vs VB-tLDS
    # Check how close kf_res is to board_kf:
    summary = [
        eval_track("Raw RetinaFace", raw_y, true_y),
        eval_track("Board KF (logged CSV)", board_kf, true_y),
        eval_track("Standard KF (LDS)", kf_res["z"][:, :4], true_y),
        eval_track("Huber-KF (c=1.345)", hub_res["z"][:, :4], true_y, {"w": hub_res["w"].tolist()}),
        eval_track("VB-tLDS (nu=2, Proposed)", vb_res["z"][:, :4], true_y, {"w": vb_res["w"].tolist(), "R_eff_trace": vb_res["R_eff_trace"].tolist()}),
        eval_track("VB-tLDS-Diag (nu=2)", vbd_res["z"][:, :4], true_y, {"w_mean": np.mean(vbd_res["w"], axis=1).tolist()}),
        eval_track("VB-tLDS-RTS (Offline ref)", rts_res["z"][:, :4], true_y, {"w": rts_res["w"].tolist()}),
    ]

    print("\n=== Tracking Comparison on RK3568 60-frame Real Sequence ===")
    print(f"{'Method':28s} | {'RMSE':>6s} | {'MAE':>5s} | {'Max':>6s} | {'f23':>5s} | {'f24':>5s} | {'f44':>5s} | {'f45':>5s} | {'wJit':>5s} | {'hJit':>5s}")
    print("-" * 102)
    for s in summary:
        print(f"{s['method']:28s} | {s['pos_rmse']:6.3f} | {s['pos_mae']:5.3f} | {s['pos_max']:6.3f} | {s['f23_err']:5.2f} | {s['f24_err']:5.2f} | {s['f44_err']:5.2f} | {s['f45_err']:5.2f} | {s['w_jitter_std']:5.2f} | {s['h_jitter_std']:5.2f}")

    # Check nu sensitivity
    nu_sweep = []
    for nu in [1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0]:
        r = vb_tlds_filter(raw_y, F, H, Q, R, nu=nu, n_vb_iter=15, z0=z0, P0=P0, diag_scale=False)
        ev = eval_track(f"nu={nu}", r["z"][:, :4], true_y)
        nu_sweep.append({
            "nu": nu,
            "pos_rmse": ev["pos_rmse"],
            "pos_max": ev["pos_max"],
            "f23_err": ev["f23_err"],
            "f24_err": ev["f24_err"],
            "f44_err": ev["f44_err"],
            "w_f23": float(r["w"][22]),
            "w_f44": float(r["w"][43]),
            "w_median": float(np.median(r["w"])),
        })
    print("\n=== nu Sensitivity ===")
    for x in nu_sweep:
        print(f"nu={x['nu']:5.1f} | RMSE={x['pos_rmse']:.3f} | Max={x['pos_max']:.2f} | f23={x['f23_err']:.2f} f24={x['f24_err']:.2f} f44={x['f44_err']:.2f} | w23={x['w_f23']:.3f} w44={x['w_f44']:.3f} w_med={x['w_median']:.3f}")

    # Check local ELBO monotonicity at outlier frame 23 (index 22)
    elbo_f23 = vb_res["elbo_hist"][21]  # note t=0 had no entry
    print(f"\nELBO monotonicity at outlier frame 23 (first 8 iters): {[round(x, 4) for x in elbo_f23[:8]]}")
    mono_ok = all(elbo_f23[i + 1] >= elbo_f23[i] - 1e-6 for i in range(len(elbo_f23) - 1))
    print(f"Frame 23 ELBO monotone: {mono_ok}")

    # Save weights at key frames
    w_vb = vb_res["w"]
    print(f"\nVB-tLDS weights E[w_t] — min5 frames:")
    for idx in np.argsort(w_vb)[:8]:
        raw_e = float(np.hypot(raw_y[idx,0]-true_y[idx,0], raw_y[idx,1]-true_y[idx,1]))
        print(f"  f={idx+1:2d}: E[w]={w_vb[idx]:.4f}, R_eff_mult={1/w_vb[idx]:.2f}x, raw_err={raw_e:.2f}px, vb_err={summary[4]['pos_err_per_frame'][idx]:.2f}px")

    payload = {
        "frames": frames.tolist(),
        "true_y": true_y.tolist(),
        "raw_y": raw_y.tolist(),
        "board_kf": board_kf.tolist(),
        "kf_lds": kf_res["z"][:, :4].tolist(),
        "huber_kf": hub_res["z"][:, :4].tolist(),
        "vb_tlds": vb_res["z"][:, :4].tolist(),
        "vb_tlds_diag": vbd_res["z"][:, :4].tolist(),
        "vb_tlds_rts": rts_res["z"][:, :4].tolist(),
        "vb_w": vb_res["w"].tolist(),
        "vb_R_eff_mult": (1.0 / np.maximum(vb_res["w"], 1e-6)).tolist(),
        "elbo_f23": elbo_f23,
        "elbo_f44": vb_res["elbo_hist"][42],
        "params": {"dt": 0.102, "q_pos": 0.5, "q_scale": 0.4, "q_vel": 40.0, "r_pos": r_pos_nom, "r_scale": r_scale_nom, "nu": 2.0},
        "summary": summary,
        "nu_sweep": nu_sweep,
        "det_score": det_score.tolist(),
        "sim_raw": sim_raw.tolist(),
        "sim_kf": sim_kf.tolist(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
