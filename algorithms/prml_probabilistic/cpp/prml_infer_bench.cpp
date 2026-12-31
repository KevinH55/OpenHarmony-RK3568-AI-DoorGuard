/*
 * prml_infer_bench.cpp — Real RK3568 Cortex-A55 C++ Edge Benchmark
 * Measures microsecond-level edge CPU inference latency & storage footprint for:
 *   1. Baseline 512D FP32 Cosine 1:1 & 1:1000 matching
 *   2. Proposed ARD-HST-PLDA projection (512 -> M*) + O(M*) exact diagonalized LLR
 *   3. Proposed UP-BLR dual-uncertainty Probit posterior & ternary reject decision
 *   4. Standard 6D Gaussian Kalman Filter (LDS) vs Proposed VB-tLDS (nu=2, K_vb=5/10)
 *
 * Also validates numerical parity on the 60-frame board track CSV (kalman_board_track.csv).
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vector>
#include <string>
#include <algorithm>

static inline double now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static inline float rand_uniform() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (float)((rng_state * 2685821657736338717ULL) >> 40) / (float)(1ULL << 24);
}
static inline float rand_norm() {
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static inline float sigmoidf(float x) {
    if (x > 30.0f) return 1.0f;
    if (x < -30.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

// ------------------------------------------------------------------
// 1. Baseline 512D Cosine
// ------------------------------------------------------------------
static inline float cosine_512(const float* __restrict__ a, const float* __restrict__ b) {
    float dot = 0.0f;
    for (int i = 0; i < 512; ++i) dot += a[i] * b[i];
    return dot;
}

// ------------------------------------------------------------------
// 2. ARD-HST-PLDA Projection (512 -> M*) & Exact Diagonalized LLR
// ------------------------------------------------------------------
static void plda_project_and_infer(
    const float* __restrict__ x,
    const float* __restrict__ mu,
    const float* __restrict__ W_proj,   // M x 512
    const float* __restrict__ psi,      // M
    float rLr_approx,
    float s_q,
    float nu,
    int D,
    int M,
    int n_vb,
    float* __restrict__ w_out,
    float* tau_out,
    float* ale2_out
) {
    float r[512];
    for (int d = 0; d < D; ++d) r[d] = x[d] - mu[d];
    for (int m = 0; m < M; ++m) {
        const float* row = W_proj + m * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += row[d] * r[d];
        w_out[m] = acc;
    }
    float eu = 1.0f;
    const float a_u = 0.5f * (nu + (float)D);
    for (int it = 0; it < n_vb; ++it) {
        float tau = eu / s_q;
        float cross = 0.0f, quad = 0.0f, tr_gs = 0.0f;
        for (int m = 0; m < M; ++m) {
            float inv_d = 1.0f / (1.0f + tau * psi[m]);
            float wm = w_out[m];
            float m_rot = tau * wm * inv_d;
            cross += wm * m_rot;
            quad += psi[m] * m_rot * m_rot;
            tr_gs += psi[m] * inv_d;
        }
        float d2 = rLr_approx - 2.0f * cross + quad + tr_gs;
        if (d2 < 1e-6f) d2 = 1e-6f;
        float b_u = 0.5f * (nu + d2 / s_q);
        eu = a_u / b_u;
    }
    float tau = eu / s_q;
    float s_ale = 0.0f;
    for (int m = 0; m < M; ++m) s_ale += 1.0f / (1.0f + tau * psi[m]);
    *tau_out = tau;
    *ale2_out = s_ale / (float)M;
}

static inline float plda_llr_pair(
    const float* __restrict__ w1, float t1,
    const float* __restrict__ w2, float t2,
    const float* __restrict__ psi, int M
) {
    float acc = 0.0f;
    float t12 = t1 + t2;
    for (int m = 0; m < M; ++m) {
        float pm = psi[m];
        float d1 = 1.0f + t1 * pm;
        float d2 = 1.0f + t2 * pm;
        float d12 = 1.0f + t12 * pm;
        float tw1 = t1 * w1[m];
        float tw2 = t2 * w2[m];
        float tw12 = tw1 + tw2;
        acc += logf((d1 * d2) / d12) + (tw12 * tw12) / d12 - (tw1 * tw1) / d1 - (tw2 * tw2) / d2;
    }
    return 0.5f * acc;
}

// ------------------------------------------------------------------
// 3. UP-BLR Dual-Uncertainty Probit Decision (6-dim compact features)
// ------------------------------------------------------------------
static inline int up_blr_decide(
    const float* phi, const float* w_map, const float* S_N, int P,
    float u_ale, float u_base, float u_scale, float lam_ale,
    float theta_l, float theta_h, float* p_out
) {
    float mu_a = 0.0f;
    for (int i = 0; i < P; ++i) mu_a += w_map[i] * phi[i];
    float v_epi = 0.0f;
    for (int i = 0; i < P; ++i) {
        float row = 0.0f;
        for (int j = 0; j < P; ++j) row += S_N[i * P + j] * phi[j];
        v_epi += phi[i] * row;
    }
    float u_ex = (u_ale - u_base) / u_scale;
    if (u_ex < 0.0f) u_ex = 0.0f;
    float v_tot = v_epi + lam_ale * u_ex;
    float kappa = 1.0f / sqrtf(1.0f + 0.39269908f * v_tot);
    float p = sigmoidf(kappa * mu_a);
    *p_out = p;
    if (p > theta_h) return 1;
    if (p < theta_l) return 0;
    return 2; // abstain / re-capture
}

// ------------------------------------------------------------------
// 4. 6D State-Space Standard KF & VB-tLDS (double precision)
// ------------------------------------------------------------------
static bool invert4x4(const double m[16], double invOut[16]) {
    double inv[16];
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (fabs(det) < 1e-18) return false;
    double invdet = 1.0 / det;
    for (int i = 0; i < 16; ++i) invOut[i] = inv[i] * invdet;
    return true;
}

struct Tracker6D {
    double z[6];
    double P[36];
    double dt;
    double Q_diag[6];
    double R_diag[4];
    double nu;
    double last_w;

    void init(const double y0[4], double dt_in, double nu_in,
              double r_pos = 14.95, double r_scale = 98.08) {
        dt = dt_in; nu = nu_in; last_w = 1.0;
        z[0] = y0[0]; z[1] = y0[1]; z[2] = y0[2]; z[3] = y0[3]; z[4] = 0.0; z[5] = 0.0;
        memset(P, 0, sizeof(P));
        P[0*6+0]=16.0; P[1*6+1]=16.0; P[2*6+2]=16.0; P[3*6+3]=16.0; P[4*6+4]=2500.0; P[5*6+5]=2500.0;
        Q_diag[0]=0.5; Q_diag[1]=0.5; Q_diag[2]=0.4; Q_diag[3]=0.4; Q_diag[4]=40.0; Q_diag[5]=40.0;
        R_diag[0]=r_pos; R_diag[1]=r_pos; R_diag[2]=r_scale; R_diag[3]=r_scale;
    }

    void step(const double y[4], int n_vb_iter) {
        // Predict: z_p = F z, P_p = F P F^T + Q (using sparsity of CV F!)
        double zp[6];
        zp[0] = z[0] + dt * z[4];
        zp[1] = z[1] + dt * z[5];
        zp[2] = z[2]; zp[3] = z[3]; zp[4] = z[4]; zp[5] = z[5];

        double FP[36], Pp[36];
        for (int j = 0; j < 6; ++j) {
            FP[0*6+j] = P[0*6+j] + dt * P[4*6+j];
            FP[1*6+j] = P[1*6+j] + dt * P[5*6+j];
            FP[2*6+j] = P[2*6+j];
            FP[3*6+j] = P[3*6+j];
            FP[4*6+j] = P[4*6+j];
            FP[5*6+j] = P[5*6+j];
        }
        for (int i = 0; i < 6; ++i) {
            Pp[i*6+0] = FP[i*6+0] + dt * FP[i*6+4];
            Pp[i*6+1] = FP[i*6+1] + dt * FP[i*6+5];
            Pp[i*6+2] = FP[i*6+2];
            Pp[i*6+3] = FP[i*6+3];
            Pp[i*6+4] = FP[i*6+4];
            Pp[i*6+5] = FP[i*6+5];
            Pp[i*6+i] += Q_diag[i];
        }

        double innov[4] = { y[0]-zp[0], y[1]-zp[1], y[2]-zp[2], y[3]-zp[3] };
        double w = 1.0;
        double zc[6], Pc[36];
        int iters = (n_vb_iter <= 0) ? 1 : n_vb_iter;

        for (int it = 0; it < iters; ++it) {
            double S[16], Sinv[16];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    S[i*4+j] = Pp[i*6+j] + ((i == j) ? (R_diag[i] / (w > 1e-6 ? w : 1e-6)) : 0.0);
            invert4x4(S, Sinv);

            double K[24]; // 6 x 4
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
            // P_c = (I - K H) Pp
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j) {
                    double khp = 0.0;
                    for (int k = 0; k < 4; ++k) khp += K[i*4+k] * Pp[k*6+j];
                    Pc[i*6+j] = Pp[i*6+j] - khp;
                }

            if (n_vb_iter > 0) {
                double quad = 0.0;
                for (int i = 0; i < 4; ++i) {
                    double e = y[i] - zc[i];
                    quad += (e * e + Pc[i*6+i]) / R_diag[i];
                }
                w = (nu + 4.0) / (nu + quad);
            }
        }
        memcpy(z, zc, sizeof(z));
        memcpy(P, Pc, sizeof(P));
        last_w = w;
    }
};

int main(int argc, char** argv) {
    int M = (argc >= 2) ? atoi(argv[1]) : 64;
    if (M <= 0 || M > 256) M = 64;
    const int D = 512;
    const int N_DB = 1000;
    const int N_REP = 5000;

    printf("=== RK3568 Cortex-A55 PRML Edge Benchmark (D=%d, M*=%d, N_DB=%d) ===\n", D, M, N_DB);

    // Allocate dummy deterministic data (real cache/memory access pattern!)
    std::vector<float> db512(N_DB * D), dbM(N_DB * M), dbTau(N_DB);
    std::vector<float> probe512(D), mu(D), W_proj(M * D), psi(M), probeM(M);
    for (auto& v : db512) v = rand_norm();
    for (auto& v : dbM) v = rand_norm();
    for (auto& v : dbTau) v = 0.8f + 0.4f * rand_uniform();
    for (auto& v : probe512) v = rand_norm();
    for (auto& v : mu) v = 0.01f * rand_norm();
    for (auto& v : W_proj) v = 0.05f * rand_norm();
    for (int m = 0; m < M; ++m) psi[m] = 5.0f / (1.0f + 0.1f * m);

    volatile float sink = 0.0f;

    // 1. 512D Cosine 1:1
    double t0 = now_us();
    for (int r = 0; r < N_REP * 10; ++r) sink += cosine_512(probe512.data(), db512.data() + (r % N_DB) * D);
    double us_cos_1to1 = (now_us() - t0) / (N_REP * 10);

    // 2. 512D Cosine 1:1000
    t0 = now_us();
    for (int r = 0; r < 500; ++r) {
        float best = -1e9f;
        for (int i = 0; i < N_DB; ++i) {
            float s = cosine_512(probe512.data(), db512.data() + i * D);
            if (s > best) best = s;
        }
        sink += best;
    }
    double us_cos_1to1000 = (now_us() - t0) / 500.0;

    // 3. ARD-HST-PLDA projection + 6-iter single-sample VB
    float ptau = 1.0f, pale = 0.1f;
    t0 = now_us();
    for (int r = 0; r < N_REP; ++r) {
        plda_project_and_infer(probe512.data(), mu.data(), W_proj.data(), psi.data(),
                               512.0f, 1.0f, 8.0f, D, M, 6, probeM.data(), &ptau, &pale);
        sink += ptau + pale;
    }
    double us_plda_proj = (now_us() - t0) / N_REP;

    // 4. ARD-HST-PLDA diagonalized LLR 1:1
    t0 = now_us();
    for (int r = 0; r < N_REP * 10; ++r) {
        int i = r % N_DB;
        sink += plda_llr_pair(probeM.data(), ptau, dbM.data() + i * M, dbTau[i], psi.data(), M);
    }
    double us_plda_llr_1to1 = (now_us() - t0) / (N_REP * 10);

    // 5. ARD-HST-PLDA diagonalized LLR 1:1000
    t0 = now_us();
    for (int r = 0; r < 500; ++r) {
        float best = -1e9f;
        for (int i = 0; i < N_DB; ++i) {
            float s = plda_llr_pair(probeM.data(), ptau, dbM.data() + i * M, dbTau[i], psi.data(), M);
            if (s > best) best = s;
        }
        sink += best;
    }
    double us_plda_llr_1to1000 = (now_us() - t0) / 500.0;

    // 6. UP-BLR Probit posterior (P=7 dims incl. bias)
    const int P = 7;
    float phi[P] = {1.0f, 2.5f, 0.6f, 0.55f, 0.1f, 0.2f, 0.3f};
    float w_map[P] = {0.1f, 1.2f, 0.8f, 0.5f, -0.3f, 0.1f, -0.1f};
    float S_N[P * P];
    for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j) S_N[i * P + j] = (i == j) ? 0.02f : 0.001f;
    float p_out = 0.0f;
    t0 = now_us();
    for (int r = 0; r < N_REP * 20; ++r) {
        int d = up_blr_decide(phi, w_map, S_N, P, pale, 0.05f, 0.1f, 1.5f, 0.25f, 0.9975f, &p_out);
        sink += p_out + (float)d;
    }
    double us_upblr = (now_us() - t0) / (N_REP * 20);

    // 7. Standard 6D KF vs VB-tLDS (10 iters & 5 iters)
    Tracker6D tr;
    double y0[4] = {230.0, 239.0, 81.0, 112.0};
    double yk[4] = {234.0, 240.0, 81.5, 112.8};
    tr.init(y0, 0.102, 2.0);
    t0 = now_us();
    for (int r = 0; r < 20000; ++r) {
        yk[0] = 230.0 + (r % 20) * 1.5;
        tr.step(yk, 0);
        sink += (float)tr.z[0];
    }
    double us_kf = (now_us() - t0) / 20000.0;

    tr.init(y0, 0.102, 2.0);
    t0 = now_us();
    for (int r = 0; r < 20000; ++r) {
        yk[0] = 230.0 + (r % 20) * 1.5 + ((r % 23 == 0) ? 17.5 : 0.0);
        tr.step(yk, 5);
        sink += (float)tr.z[0];
    }
    double us_vbtlds_5 = (now_us() - t0) / 20000.0;

    tr.init(y0, 0.102, 2.0);
    t0 = now_us();
    for (int r = 0; r < 20000; ++r) {
        yk[0] = 230.0 + (r % 20) * 1.5 + ((r % 23 == 0) ? 17.5 : 0.0);
        tr.step(yk, 10);
        sink += (float)tr.z[0];
    }
    double us_vbtlds_10 = (now_us() - t0) / 20000.0;

    // 8. Validate exact parity on kalman_board_track.csv if present
    const char* csv_path = (argc >= 3) ? argv[2] : "/data/rknn_env/kalman_board_track.csv";
    FILE* fcsv = fopen(csv_path, "r");
    double board_vb_rmse = -1.0, board_kf_rmse = -1.0;
    double board_f23_vb = -1.0, board_f23_kf = -1.0, board_w23 = -1.0, board_w44 = -1.0;
    if (fcsv) {
        char line[512];
        fgets(line, sizeof(line), fcsv); // header
        Tracker6D t_kf, t_vb;
        double sum_kf = 0.0, sum_vb = 0.0;
        int n = 0;
        while (fgets(line, sizeof(line), fcsv)) {
            int frame;
            double tcx, tcy, tw, th, rcx, rcy, rw, rh;
            if (sscanf(line, "%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
                       &frame, &tcx, &tcy, &tw, &th, &rcx, &rcy, &rw, &rh) == 9) {
                double y[4] = {rcx, rcy, rw, rh};
                if (n == 0) {
                    t_kf.init(y, 0.102, 2.0);
                    t_vb.init(y, 0.102, 2.0);
                } else {
                    t_kf.step(y, 0);
                    t_vb.step(y, 10);
                }
                double ek = hypot(t_kf.z[0] - tcx, t_kf.z[1] - tcy);
                double ev = hypot(t_vb.z[0] - tcx, t_vb.z[1] - tcy);
                sum_kf += ek * ek;
                sum_vb += ev * ev;
                if (frame == 23) { board_f23_kf = ek; board_f23_vb = ev; board_w23 = t_vb.last_w; }
                if (frame == 44) { board_w44 = t_vb.last_w; }
                n++;
            }
        }
        fclose(fcsv);
        if (n > 0) {
            board_kf_rmse = sqrt(sum_kf / n);
            board_vb_rmse = sqrt(sum_vb / n);
        }
    }

    int bytes_512 = D * 4;
    int bytes_M = (M + 1) * 4; // M floats + 1 scalar tau
    printf("RESULTS:\n");
    printf("  gallery_bytes_512   = %d B/person\n", bytes_512);
    printf("  gallery_bytes_M     = %d B/person (%.2fx compression)\n", bytes_M, (float)bytes_512 / bytes_M);
    printf("  cos_512_1to1_us     = %.3f us\n", us_cos_1to1);
    printf("  cos_512_1to1000_us  = %.3f us\n", us_cos_1to1000);
    printf("  plda_proj_vb6_us    = %.3f us\n", us_plda_proj);
    printf("  plda_llr_1to1_us    = %.3f us\n", us_plda_llr_1to1);
    printf("  plda_llr_1to1000_us = %.3f us\n", us_plda_llr_1to1000);
    printf("  up_blr_decide_us    = %.3f us\n", us_upblr);
    printf("  kf_6d_us            = %.3f us\n", us_kf);
    printf("  vb_tlds_5iter_us    = %.3f us\n", us_vbtlds_5);
    printf("  vb_tlds_10iter_us   = %.3f us\n", us_vbtlds_10);
    printf("  board_kf_rmse       = %.4f px (f23=%.3f px)\n", board_kf_rmse, board_f23_kf);
    printf("  board_vb_rmse       = %.4f px (f23=%.3f px, w23=%.4f, w44=%.4f)\n",
           board_vb_rmse, board_f23_vb, board_w23, board_w44);
    printf("  sink                = %.3f\n", sink);
    return 0;
}
