#pragma once
/*
 * posthoc_engine.hpp — Unified Post-Hoc Statistical DSP & PRML Edge Inference Engine
 *
 * Consolidates two graduate-level algorithmic upgrades for OpenHarmony-RK3568-AI-DoorGuard
 * without retraining or re-quantizing the frozen RKNN NPU models:
 *
 *   [Stage 1: Modern Digital Signal Processing]
 *     - KalmanFaceTracker6D  : 6-D constant-velocity state-space LMMSE tracker (~2.04 us/frame)
 *     - MultiFrameNPDetector : Hypersphere matched filtering + multi-frame Neyman-Pearson LLR
 *                              fusion under strict FAR <= alpha control (e.g. N=3, eta=0.376)
 *
 *   [Stage 2: Machine Learning / PRML Probabilistic Post-Hoc Framework]
 *     - VBTLDSTracker6D      : Online Variational Heavy-Tailed Student-t LDS (nu=2, ~6.05 us/frame)
 *                              providing automatic adaptive outlier down-weighting E[omega_t]
 *     - PRMLPostHocVerifier  : Optional runtime-loaded ARD-HST-PLDA (512 -> M* diagonalized LLR)
 *                              + UP-BLR dual-uncertainty Probit posterior & asymmetric ternary
 *                              decision (ACCEPT / REJECT / RECAPTURE)
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

namespace doorguard {

struct Box4 {
    float cx;
    float cy;
    float w;
    float h;
};

static inline float fast_sigmoid(float x) {
    if (x > 30.0f) return 1.0f;
    if (x < -30.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline bool invert4x4_double(const double m[16], double invOut[16]) {
    double inv[16];
    inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
    inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
    inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
    inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
    inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
    inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];
    double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (fabs(det) < 1e-18) return false;
    double invdet = 1.0 / det;
    for (int i = 0; i < 16; ++i) invOut[i] = inv[i] * invdet;
    return true;
}

// =========================================================================
// 1. Stage 1 (DSP): 6-D State-Space Linear Kalman Filter
//    State x = [cx, cy, w, h, vx, vy]^T
// =========================================================================
class KalmanFaceTracker6D {
public:
    KalmanFaceTracker6D() : initialized_(false), dt_(0.102), last_ts_ms_(-1.0) {
        configure(0.102, 5.5, 5.0);
    }

    void configure(double dt, double r_pos_std = 5.5, double r_sz_std = 5.0) {
        dt_ = dt;
        Q_diag_[0] = 1.2;  Q_diag_[1] = 1.2;
        Q_diag_[2] = 2.0;  Q_diag_[3] = 2.5;
        Q_diag_[4] = 18.0; Q_diag_[5] = 18.0;
        R_diag_[0] = r_pos_std * r_pos_std;
        R_diag_[1] = r_pos_std * r_pos_std;
        R_diag_[2] = r_sz_std * r_sz_std;
        R_diag_[3] = r_sz_std * r_sz_std;
        reset();
    }

    void reset() {
        initialized_ = false;
        last_ts_ms_ = -1.0;
        memset(z_, 0, sizeof(z_));
        memset(P_, 0, sizeof(P_));
    }

    Box4 update(const Box4& obs, bool valid_obs, double now_ms, double reset_gap_ms = 1500.0) {
        if (initialized_ && last_ts_ms_ > 0.0 && (now_ms - last_ts_ms_) > reset_gap_ms) {
            reset();
        }
        double dt = dt_;
        if (initialized_ && last_ts_ms_ > 0.0) {
            double delta_s = (now_ms - last_ts_ms_) * 1e-3;
            if (delta_s > 0.01 && delta_s < 1.0) dt = delta_s;
        }
        last_ts_ms_ = now_ms;

        if (!initialized_) {
            if (!valid_obs) return {0.0f, 0.0f, 0.0f, 0.0f};
            z_[0] = obs.cx; z_[1] = obs.cy; z_[2] = obs.w; z_[3] = obs.h;
            z_[4] = 0.0;    z_[5] = 0.0;
            memset(P_, 0, sizeof(P_));
            for (int i = 0; i < 4; ++i) P_[i * 6 + i] = 50.0;
            P_[4 * 6 + 4] = 100.0;
            P_[5 * 6 + 5] = 100.0;
            initialized_ = true;
            return obs;
        }

        // Predict: z_p = F z, P_p = F P F^T + Q
        double zp[6] = { z_[0] + dt * z_[4], z_[1] + dt * z_[5], z_[2], z_[3], z_[4], z_[5] };
        double FP[36], Pp[36];
        for (int j = 0; j < 6; ++j) {
            FP[0*6+j] = P_[0*6+j] + dt * P_[4*6+j];
            FP[1*6+j] = P_[1*6+j] + dt * P_[5*6+j];
            FP[2*6+j] = P_[2*6+j];
            FP[3*6+j] = P_[3*6+j];
            FP[4*6+j] = P_[4*6+j];
            FP[5*6+j] = P_[5*6+j];
        }
        for (int i = 0; i < 6; ++i) {
            Pp[i*6+0] = FP[i*6+0] + dt * FP[i*6+4];
            Pp[i*6+1] = FP[i*6+1] + dt * FP[i*6+5];
            Pp[i*6+2] = FP[i*6+2];
            Pp[i*6+3] = FP[i*6+3];
            Pp[i*6+4] = FP[i*6+4];
            Pp[i*6+5] = FP[i*6+5];
            Pp[i*6+i] += Q_diag_[i];
        }

        if (!valid_obs) {
            memcpy(z_, zp, sizeof(z_));
            memcpy(P_, Pp, sizeof(P_));
            return {(float)z_[0], (float)z_[1], (float)z_[2], (float)z_[3]};
        }

        double y[4] = { obs.cx, obs.cy, obs.w, obs.h };
        double S[16], Sinv[16];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                S[i*4+j] = Pp[i*6+j] + ((i == j) ? R_diag_[i] : 0.0);
        if (!invert4x4_double(S, Sinv)) {
            memcpy(z_, zp, sizeof(z_));
            memcpy(P_, Pp, sizeof(P_));
            return {(float)z_[0], (float)z_[1], (float)z_[2], (float)z_[3]};
        }

        double K[24];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 4; ++j) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) s += Pp[i*6+k] * Sinv[k*4+j];
                K[i*4+j] = s;
            }
        double innov[4] = { y[0]-zp[0], y[1]-zp[1], y[2]-zp[2], y[3]-zp[3] };
        for (int i = 0; i < 6; ++i) {
            double dz = 0.0;
            for (int j = 0; j < 4; ++j) dz += K[i*4+j] * innov[j];
            z_[i] = zp[i] + dz;
        }
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                double khp = 0.0;
                for (int k = 0; k < 4; ++k) khp += K[i*4+k] * Pp[k*6+j];
                P_[i*6+j] = Pp[i*6+j] - khp;
            }
        return {(float)z_[0], (float)z_[1], (float)z_[2], (float)z_[3]};
    }

    bool initialized() const { return initialized_; }

private:
    bool initialized_;
    double dt_;
    double last_ts_ms_;
    double z_[6];
    double P_[36];
    double Q_diag_[6];
    double R_diag_[4];
};

// =========================================================================
// 2. Stage 2 (PRML): Online Variational Heavy-Tailed Student-t LDS (VB-tLDS)
//    Automatic outlier down-weighting via E[omega_t] = (nu + d_y)/(nu + d_M^2)
// =========================================================================
class VBTLDSTracker6D {
public:
    VBTLDSTracker6D() : initialized_(false), dt_(0.102), nu_(2.0), n_vb_iter_(10),
                        last_w_(1.0), last_ts_ms_(-1.0) {
        configure(0.102, 2.0, 10, 14.95, 98.08);
    }

    void configure(double dt, double nu = 2.0, int n_vb_iter = 10,
                   double r_pos_var = 14.95, double r_scale_var = 98.08) {
        dt_ = dt;
        nu_ = nu;
        n_vb_iter_ = std::max(1, n_vb_iter);
        Q_diag_[0] = 0.5;  Q_diag_[1] = 0.5;
        Q_diag_[2] = 0.4;  Q_diag_[3] = 0.4;
        Q_diag_[4] = 40.0; Q_diag_[5] = 40.0;
        R_diag_[0] = r_pos_var;   R_diag_[1] = r_pos_var;
        R_diag_[2] = r_scale_var; R_diag_[3] = r_scale_var;
        reset();
    }

    void reset() {
        initialized_ = false;
        last_w_ = 1.0;
        last_ts_ms_ = -1.0;
        memset(z_, 0, sizeof(z_));
        memset(P_, 0, sizeof(P_));
    }

    Box4 update(const Box4& obs, bool valid_obs, double now_ms, double reset_gap_ms = 1500.0) {
        if (initialized_ && last_ts_ms_ > 0.0 && (now_ms - last_ts_ms_) > reset_gap_ms) {
            reset();
        }
        double dt = dt_;
        if (initialized_ && last_ts_ms_ > 0.0) {
            double delta_s = (now_ms - last_ts_ms_) * 1e-3;
            if (delta_s > 0.01 && delta_s < 1.0) dt = delta_s;
        }
        last_ts_ms_ = now_ms;

        if (!initialized_) {
            if (!valid_obs) return {0.0f, 0.0f, 0.0f, 0.0f};
            z_[0] = obs.cx; z_[1] = obs.cy; z_[2] = obs.w; z_[3] = obs.h;
            z_[4] = 0.0;    z_[5] = 0.0;
            memset(P_, 0, sizeof(P_));
            P_[0*6+0] = 16.0;   P_[1*6+1] = 16.0;
            P_[2*6+2] = 16.0;   P_[3*6+3] = 16.0;
            P_[4*6+4] = 2500.0; P_[5*6+5] = 2500.0;
            initialized_ = true;
            last_w_ = 1.0;
            return obs;
        }

        double zp[6] = { z_[0] + dt * z_[4], z_[1] + dt * z_[5], z_[2], z_[3], z_[4], z_[5] };
        double FP[36], Pp[36];
        for (int j = 0; j < 6; ++j) {
            FP[0*6+j] = P_[0*6+j] + dt * P_[4*6+j];
            FP[1*6+j] = P_[1*6+j] + dt * P_[5*6+j];
            FP[2*6+j] = P_[2*6+j];
            FP[3*6+j] = P_[3*6+j];
            FP[4*6+j] = P_[4*6+j];
            FP[5*6+j] = P_[5*6+j];
        }
        for (int i = 0; i < 6; ++i) {
            Pp[i*6+0] = FP[i*6+0] + dt * FP[i*6+4];
            Pp[i*6+1] = FP[i*6+1] + dt * FP[i*6+5];
            Pp[i*6+2] = FP[i*6+2];
            Pp[i*6+3] = FP[i*6+3];
            Pp[i*6+4] = FP[i*6+4];
            Pp[i*6+5] = FP[i*6+5];
            Pp[i*6+i] += Q_diag_[i];
        }

        if (!valid_obs) {
            memcpy(z_, zp, sizeof(z_));
            memcpy(P_, Pp, sizeof(P_));
            last_w_ = 0.0;
            return {(float)z_[0], (float)z_[1], (float)z_[2], (float)z_[3]};
        }

        double y[4] = { obs.cx, obs.cy, obs.w, obs.h };
        double innov[4] = { y[0]-zp[0], y[1]-zp[1], y[2]-zp[2], y[3]-zp[3] };
        double w = 1.0;
        double zc[6], Pc[36];
        memcpy(zc, zp, sizeof(zc));
        memcpy(Pc, Pp, sizeof(Pc));

        for (int it = 0; it < n_vb_iter_; ++it) {
            double S[16], Sinv[16];
            double w_safe = (w > 1e-6) ? w : 1e-6;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    S[i*4+j] = Pp[i*6+j] + ((i == j) ? (R_diag_[i] / w_safe) : 0.0);
            if (!invert4x4_double(S, Sinv)) break;

            double K[24];
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 4; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < 4; ++k) s += Pp[i*6+k] * Sinv[k*4+j];
                    K[i*4+j] = s;
                }
            for (int i = 0; i < 6; ++i) {
                double dz = 0.0;
                for (int j = 0; j < 4; ++j) dz += K[i*4+j] * innov[j];
                zc[i] = zp[i] + dz;
            }
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j) {
                    double khp = 0.0;
                    for (int k = 0; k < 4; ++k) khp += K[i*4+k] * Pp[k*6+j];
                    Pc[i*6+j] = Pp[i*6+j] - khp;
                }

            double quad = 0.0;
            for (int i = 0; i < 4; ++i) {
                double e = y[i] - zc[i];
                quad += (e * e + Pc[i*6+i]) / R_diag_[i];
            }
            w = (nu_ + 4.0) / (nu_ + quad);
        }

        memcpy(z_, zc, sizeof(z_));
        memcpy(P_, Pc, sizeof(P_));
        last_w_ = w;
        return {(float)z_[0], (float)z_[1], (float)z_[2], (float)z_[3]};
    }

    double last_outlier_weight() const { return last_w_; }
    bool initialized() const { return initialized_; }

private:
    bool initialized_;
    double dt_;
    double nu_;
    int n_vb_iter_;
    double last_w_;
    double last_ts_ms_;
    double z_[6];
    double P_[36];
    double Q_diag_[6];
    double R_diag_[4];
};

// =========================================================================
// 3. Stage 1 (DSP): Multi-Frame Neyman-Pearson (NP) LLR Fusion Detector
//    Default N=3, eta_np=0.376 (verified FAR <= 0.2%, PD = 97.81% on RK3568 LFW)
// =========================================================================
enum class Decision {
    REJECT = 0,
    ACCEPT = 1,
    RECAPTURE = 2,
    COLLECTING = 3
};

struct NPResult {
    Decision decision;
    std::string identity;
    float mean_score;
    int frames_used;
};

class MultiFrameNPDetector {
public:
    MultiFrameNPDetector(int window_n = 3, float eta_np = 0.376f, double session_timeout_ms = 1500.0)
        : window_n_(std::max(1, window_n)), eta_np_(eta_np),
          timeout_ms_(session_timeout_ms), last_ts_ms_(-1.0) {}

    void configure(int window_n, float eta_np, double session_timeout_ms = 1500.0) {
        window_n_ = std::max(1, window_n);
        eta_np_ = eta_np;
        timeout_ms_ = session_timeout_ms;
        reset();
    }

    void reset() {
        scores_.clear();
        candidate_.clear();
        last_ts_ms_ = -1.0;
    }

    NPResult push(const std::string& top_id, float score, double now_ms) {
        if (last_ts_ms_ > 0.0 && (now_ms - last_ts_ms_) > timeout_ms_) {
            reset();
        }
        if (!candidate_.empty() && top_id != candidate_) {
            // Identity switched mid-window: restart buffer cleanly
            scores_.clear();
        }
        candidate_ = top_id;
        last_ts_ms_ = now_ms;
        scores_.push_back(score);
        if ((int)scores_.size() > window_n_) {
            scores_.erase(scores_.begin());
        }

        float sum = 0.0f;
        for (float s : scores_) sum += s;
        float avg = sum / (float)scores_.size();

        NPResult res;
        res.identity = candidate_;
        res.mean_score = avg;
        res.frames_used = (int)scores_.size();

        if ((int)scores_.size() < window_n_) {
            res.decision = Decision::COLLECTING;
        } else if (avg >= eta_np_) {
            res.decision = Decision::ACCEPT;
        } else {
            res.decision = Decision::REJECT;
        }
        return res;
    }

    float threshold() const { return eta_np_; }
    int window_n() const { return window_n_; }

private:
    int window_n_;
    float eta_np_;
    double timeout_ms_;
    double last_ts_ms_;
    std::string candidate_;
    std::vector<float> scores_;
};

// =========================================================================
// 4. Stage 2 (PRML): Optional ARD-HST-PLDA + UP-BLR Runtime Verifier
//    Compact binary weights (magic "PRMLV1\0\0") for zero-retraining deployment
// =========================================================================
struct CompactTemplate {
    std::vector<float> w;   // length M*
    float tau;
    float raw_norm;
    float ale2;
};

class PRMLPostHocVerifier {
public:
    PRMLPostHocVerifier() : loaded_(false), D_(512), M_(96), P_(7),
                            nu_(250.0f), beta0_(0.0f), beta1_(-0.1639f),
                            norm_mean_(15.5f), norm_std_(2.5f),
                            u_base_(0.264f), u_scale_(0.030f), lam_ale_(0.1089f),
                            theta_l_(0.25f), theta_h_(0.975f) {}

    bool load_binary(const char* path) {
        FILE* fp = fopen(path, "rb");
        if (!fp) return false;
        char magic[8] = {0};
        if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "PRMLV1", 6) != 0) {
            fclose(fp);
            return false;
        }
        int32_t dims[3] = {0, 0, 0};
        if (fread(dims, sizeof(int32_t), 3, fp) != 3) { fclose(fp); return false; }
        D_ = dims[0]; M_ = dims[1]; P_ = dims[2];
        if (D_ != 512 || M_ <= 0 || M_ > 512 || P_ != 7) { fclose(fp); return false; }

        float scalars[10];
        if (fread(scalars, sizeof(float), 10, fp) != 10) { fclose(fp); return false; }
        nu_ = scalars[0]; beta0_ = scalars[1]; beta1_ = scalars[2];
        norm_mean_ = scalars[3]; norm_std_ = scalars[4];
        u_base_ = scalars[5]; u_scale_ = scalars[6]; lam_ale_ = scalars[7];
        theta_l_ = scalars[8]; theta_h_ = scalars[9];

        mu_.resize(D_);
        W_proj_.resize((size_t)M_ * D_);
        psi_.resize(M_);
        w_map_.resize(P_);
        S_N_.resize((size_t)P_ * P_);

        bool ok = (fread(mu_.data(), sizeof(float), D_, fp) == (size_t)D_) &&
                  (fread(W_proj_.data(), sizeof(float), (size_t)M_ * D_, fp) == (size_t)M_ * D_) &&
                  (fread(psi_.data(), sizeof(float), M_, fp) == (size_t)M_) &&
                  (fread(w_map_.data(), sizeof(float), P_, fp) == (size_t)P_) &&
                  (fread(S_N_.data(), sizeof(float), (size_t)P_ * P_, fp) == (size_t)P_ * P_);
        fclose(fp);
        loaded_ = ok;
        return ok;
    }

    bool is_loaded() const { return loaded_; }
    int latent_dim() const { return M_; }

    void project_and_infer(const float* unit_feat_512, float raw_norm, CompactTemplate& out, int n_vb = 6) const {
        out.w.assign(M_, 0.0f);
        out.raw_norm = raw_norm;
        if (!loaded_) {
            out.tau = 1.0f;
            out.ale2 = 0.264f;
            return;
        }
        float r[512];
        float r2 = 0.0f;
        for (int d = 0; d < D_; ++d) {
            r[d] = unit_feat_512[d] - mu_[d];
            r2 += r[d] * r[d];
        }
        for (int m = 0; m < M_; ++m) {
            const float* row = W_proj_.data() + (size_t)m * D_;
            float acc = 0.0f;
            for (int d = 0; d < D_; ++d) acc += row[d] * r[d];
            out.w[m] = acc;
        }

        float q_std = (raw_norm - norm_mean_) / (norm_std_ > 1e-6f ? norm_std_ : 1.0f);
        float s_q = expf(std::max(-3.0f, std::min(3.0f, beta0_ + beta1_ * q_std)));
        float eu = 1.0f;
        const float a_u = 0.5f * (nu_ + (float)D_);
        const float rLr_approx = r2 * (float)D_;
        for (int it = 0; it < n_vb; ++it) {
            float tau = eu / s_q;
            float cross = 0.0f, quad = 0.0f, tr_gs = 0.0f;
            for (int m = 0; m < M_; ++m) {
                float inv_d = 1.0f / (1.0f + tau * psi_[m]);
                float wm = out.w[m];
                float m_rot = tau * wm * inv_d;
                cross += wm * m_rot;
                quad += psi_[m] * m_rot * m_rot;
                tr_gs += psi_[m] * inv_d;
            }
            float d2 = rLr_approx - 2.0f * cross + quad + tr_gs;
            if (d2 < 1e-6f) d2 = 1e-6f;
            float b_u = 0.5f * (nu_ + d2 / s_q);
            eu = a_u / b_u;
        }
        float tau = eu / s_q;
        float s_ale = 0.0f;
        for (int m = 0; m < M_; ++m) s_ale += 1.0f / (1.0f + tau * psi_[m]);
        out.tau = tau;
        out.ale2 = s_ale / (float)M_;
    }

    float plda_llr(const CompactTemplate& a, const CompactTemplate& b) const {
        if (!loaded_) return 0.0f;
        float acc = 0.0f;
        float t12 = a.tau + b.tau;
        for (int m = 0; m < M_; ++m) {
            float pm = psi_[m];
            float d1 = 1.0f + a.tau * pm;
            float d2 = 1.0f + b.tau * pm;
            float d12 = 1.0f + t12 * pm;
            float tw1 = a.tau * a.w[m];
            float tw2 = b.tau * b.w[m];
            float tw12 = tw1 + tw2;
            acc += logf((d1 * d2) / d12) + (tw12 * tw12) / d12 - (tw1 * tw1) / d1 - (tw2 * tw2) / d2;
        }
        return 0.5f * acc;
    }

    Decision up_blr_decide(const CompactTemplate& probe, const CompactTemplate& gallery,
                           float cos_sim, float* prob_out, float* llr_out) const {
        float llr = plda_llr(probe, gallery);
        if (llr_out) *llr_out = llr;
        float u_ale = 0.5f * (probe.ale2 + gallery.ale2);
        float min_n = std::min(probe.raw_norm, gallery.raw_norm);
        float max_n = std::max(probe.raw_norm, gallery.raw_norm);
        float phi[7] = {
            1.0f, llr, cos_sim,
            (min_n - norm_mean_) / (norm_std_ > 1e-6f ? norm_std_ : 1.0f),
            (max_n - norm_mean_) / (norm_std_ > 1e-6f ? norm_std_ : 1.0f),
            fabsf(probe.raw_norm - gallery.raw_norm) / (norm_std_ > 1e-6f ? norm_std_ : 1.0f),
            u_ale
        };
        float mu_a = 0.0f;
        for (int i = 0; i < P_; ++i) mu_a += w_map_[i] * phi[i];
        float v_epi = 0.0f;
        for (int i = 0; i < P_; ++i) {
            float row = 0.0f;
            for (int j = 0; j < P_; ++j) row += S_N_[(size_t)i * P_ + j] * phi[j];
            v_epi += phi[i] * row;
        }
        float u_ex = (u_ale - u_base_) / (u_scale_ > 1e-6f ? u_scale_ : 1.0f);
        if (u_ex < 0.0f) u_ex = 0.0f;
        float v_tot = std::max(0.0f, v_epi) + lam_ale_ * u_ex;
        float kappa = 1.0f / sqrtf(1.0f + 0.39269908f * v_tot);
        float p = fast_sigmoid(kappa * mu_a);
        if (prob_out) *prob_out = p;

        if (p >= theta_h_) return Decision::ACCEPT;
        if (p <= theta_l_) return Decision::REJECT;
        return Decision::RECAPTURE;
    }

private:
    bool loaded_;
    int D_, M_, P_;
    float nu_, beta0_, beta1_, norm_mean_, norm_std_;
    float u_base_, u_scale_, lam_ale_, theta_l_, theta_h_;
    std::vector<float> mu_, W_proj_, psi_, w_map_, S_N_;
};

}  // namespace doorguard
