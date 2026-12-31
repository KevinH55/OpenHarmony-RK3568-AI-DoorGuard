#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <vector>
#include <algorithm>
#include <string>

#include "rknn_api.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

#define DETECT_MODEL_PATH "retinaface_320_int8.rknn"
#define RECOG_MODEL_PATH  "mobilefacenet_int8.rknn"
#define OBJ_THRESH 0.7f
#define NMS_THRESH 0.4f
#define FEATURE_DIM 512

typedef struct { float x, y, w, h; } box;
typedef struct { box bbox; float score; } face_box;

static rknn_context ctx_detect = 0, ctx_recog = 0;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

// Simple deterministic PRNG (LCG + Box-Muller Gaussian)
static unsigned int g_rng_state = 20261201u;
static float rand_uniform() {
    g_rng_state = g_rng_state * 1664525u + 1013904223u;
    return ((g_rng_state >> 8) & 0xFFFFFF) / 16777216.0f;
}
static float rand_normal(float mean, float std) {
    float u1 = std::max(1e-6f, rand_uniform());
    float u2 = rand_uniform();
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    return mean + std * z;
}

static float iou(box a, box b) {
    float area_a = a.w * a.h, area_b = b.w * b.h;
    float ix1 = std::max(a.x, b.x), iy1 = std::max(a.y, b.y);
    float ix2 = std::min(a.x + a.w, b.x + b.w), iy2 = std::min(a.y + a.h, b.y + b.h);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float ia = iw * ih;
    if (area_a + area_b - ia <= 0.0f) return 0.0f;
    return ia / (area_a + area_b - ia);
}

static void l2_normalize(float* v, int len) {
    float n = 0.0f;
    for (int i = 0; i < len; ++i) n += v[i] * v[i];
    n = sqrtf(n) + 1e-10f;
    for (int i = 0; i < len; ++i) v[i] /= n;
}

static float cosine_sim(const float* a, const float* b) {
    float dot = 0.0f;
    for (int i = 0; i < FEATURE_DIM; ++i) dot += a[i] * b[i];
    return dot;
}

static int load_model(const char* path, rknn_context* ctx) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void* data = malloc(len);
    if (fread(data, 1, len, fp) != (size_t)len) { fclose(fp); free(data); return -1; }
    fclose(fp);
    int ret = rknn_init(ctx, data, (uint32_t)len, 0, NULL);
    free(data);
    return ret;
}

// Exact RetinaFace INT8 inference from user's face_server_v3.cpp
static face_box detect_largest_face(unsigned char* img_data, int width, int height) {
    face_box largest = {{0,0,0,0}, 0.0f};
    float scale = std::min(320.0f / width, 320.0f / height);
    int nw = (int)(width * scale), nh = (int)(height * scale);
    int dx = (320 - nw) / 2, dy = (320 - nh) / 2;

    unsigned char* input_buf = (unsigned char*)calloc(320 * 320 * 3, 1);
    unsigned char* resized = (unsigned char*)malloc(nw * nh * 3);
    stbir_resize_uint8(img_data, width, height, 0, resized, nw, nh, 0, 3);
    for (int i = 0; i < nh; i++) {
        memcpy(input_buf + ((i + dy) * 320 + dx) * 3, resized + i * nw * 3, nw * 3);
    }
    free(resized);

    // RGB -> BGR
    for (int i = 0; i < 320 * 320; i++) {
        unsigned char r = input_buf[i * 3 + 0];
        input_buf[i * 3 + 0] = input_buf[i * 3 + 2];
        input_buf[i * 3 + 2] = r;
    }

    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = 320 * 320 * 3;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = input_buf;

    rknn_inputs_set(ctx_detect, 1, inputs);
    rknn_run(ctx_detect, NULL);

    rknn_output outputs[3];
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < 3; i++) outputs[i].want_float = 1;
    rknn_outputs_get(ctx_detect, 3, outputs, NULL);

    float *p_loc = NULL, *p_conf = NULL;
    for (int i = 0; i < 3; i++) {
        if (outputs[i].size / 4 == 4200 * 4) p_loc = (float*)outputs[i].buf;
        else if (outputs[i].size / 4 == 4200 * 2) p_conf = (float*)outputs[i].buf;
    }

    if (p_loc && p_conf) {
        std::vector<face_box> boxes;
        int strides[] = {8, 16, 32};
        float anchor_min_sizes[][2] = {{16, 32}, {64, 128}, {256, 512}};
        float variance[] = {0.1f, 0.2f};
        int anchor_idx = 0;
        for (int i = 0; i < 3; ++i) {
            int gw = 320 / strides[i], gh = 320 / strides[i];
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x) {
                    for (int a = 0; a < 2; ++a) {
                        float score = p_conf[anchor_idx * 2 + 1];
                        if (score > OBJ_THRESH) {
                            float cx = (x + 0.5f) * strides[i] / 320.0f;
                            float cy = (y + 0.5f) * strides[i] / 320.0f;
                            float sk = anchor_min_sizes[i][a] / 320.0f;
                            float pcx = cx + p_loc[anchor_idx * 4 + 0] * variance[0] * sk;
                            float pcy = cy + p_loc[anchor_idx * 4 + 1] * variance[0] * sk;
                            float pw  = sk * expf(p_loc[anchor_idx * 4 + 2] * variance[1]);
                            float ph  = sk * expf(p_loc[anchor_idx * 4 + 3] * variance[1]);
                            face_box b;
                            b.score = score;
                            b.bbox.x = pcx - pw * 0.5f;
                            b.bbox.y = pcy - ph * 0.5f;
                            b.bbox.w = pw;
                            b.bbox.h = ph;
                            boxes.push_back(b);
                        }
                        anchor_idx++;
                    }
                }
            }
        }
        std::sort(boxes.begin(), boxes.end(), [](const face_box& a, const face_box& b) { return a.score > b.score; });
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].score < 0.001f) continue;
            for (size_t j = i + 1; j < boxes.size(); ++j) {
                if (boxes[j].score > 0.001f && iou(boxes[i].bbox, boxes[j].bbox) > NMS_THRESH) boxes[j].score = 0.0f;
            }
        }
        float max_area = 0.0f;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].score < OBJ_THRESH) continue;
            float rx = (boxes[i].bbox.x * 320.0f - dx) / scale;
            float ry = (boxes[i].bbox.y * 320.0f - dy) / scale;
            float rw = (boxes[i].bbox.w * 320.0f) / scale;
            float rh = (boxes[i].bbox.h * 320.0f) / scale;
            if (rw * rh > max_area) {
                max_area = rw * rh;
                largest.bbox = {rx, ry, rw, rh};
                largest.score = boxes[i].score;
            }
        }
    }
    rknn_outputs_release(ctx_detect, 3, outputs);
    free(input_buf);
    return largest;
}

// Exact MobileFaceNet INT8 inference from user's face_server_v3.cpp
static int extract_feature(unsigned char* img_data, int img_w, int img_h, face_box fb, float* out_feat) {
    float cx = fb.bbox.x + fb.bbox.w * 0.5f;
    float cy = fb.bbox.y + fb.bbox.h * 0.5f;
    float side = std::max(fb.bbox.w, fb.bbox.h) * 1.4f;
    int crop_w = std::max(4, (int)side);
    int crop_h = std::max(4, (int)side);
    int x1 = (int)(cx - side * 0.5f);
    int y1 = (int)(cy - side * 0.5f);

    unsigned char* crop_buf = (unsigned char*)calloc(crop_w * crop_h * 3, 1);
    int sx1 = std::max(0, x1), sy1 = std::max(0, y1);
    int sx2 = std::min(img_w, x1 + crop_w), sy2 = std::min(img_h, y1 + crop_h);
    int cw = sx2 - sx1, ch = sy2 - sy1;
    if (cw > 0 && ch > 0) {
        int dst_x = sx1 - x1, dst_y = sy1 - y1;
        for (int i = 0; i < ch; ++i) {
            memcpy(crop_buf + ((dst_y + i) * crop_w + dst_x) * 3,
                   img_data + ((sy1 + i) * img_w + sx1) * 3, cw * 3);
        }
    }

    unsigned char* resized = (unsigned char*)malloc(112 * 112 * 3);
    stbir_resize_uint8(crop_buf, crop_w, crop_h, 0, resized, 112, 112, 0, 3);
    free(crop_buf);

    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = 112 * 112 * 3;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = resized;

    rknn_inputs_set(ctx_recog, 1, inputs);
    rknn_run(ctx_recog, NULL);

    rknn_output outputs[1];
    memset(outputs, 0, sizeof(outputs));
    outputs[0].want_float = 1;
    rknn_outputs_get(ctx_recog, 1, outputs, NULL);

    memcpy(out_feat, outputs[0].buf, FEATURE_DIM * sizeof(float));
    l2_normalize(out_feat, FEATURE_DIM);

    rknn_outputs_release(ctx_recog, 1, outputs);
    free(resized);
    return 0;
}

// ================= 6-D Kalman Filter (Real C++ On-Board Implementation) =================
struct KalmanFaceTracker {
    float x[6];       // [cx, cy, w, h, vx, vy]
    float P[6][6];
    float F[6][6];
    float Q[6][6];
    float R[4][4];
    bool initialized;

    void init(float dt, float r_pos = 7.0f, float r_sz = 6.5f) {
        initialized = false;
        memset(x, 0, sizeof(x));
        memset(P, 0, sizeof(P));
        memset(F, 0, sizeof(F));
        memset(Q, 0, sizeof(Q));
        memset(R, 0, sizeof(R));
        for (int i = 0; i < 6; ++i) F[i][i] = 1.0f;
        F[0][4] = dt;
        F[1][5] = dt;
        Q[0][0] = 1.2f; Q[1][1] = 1.2f; Q[2][2] = 2.0f; Q[3][3] = 2.5f;
        Q[4][4] = 18.0f; Q[5][5] = 18.0f;
        R[0][0] = r_pos * r_pos; R[1][1] = r_pos * r_pos;
        R[2][2] = r_sz * r_sz;   R[3][3] = r_sz * r_sz;
    }

    static bool invert4x4(const float A[4][4], float inv[4][4]) {
        float aug[4][8];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                aug[i][j] = A[i][j];
                aug[i][j + 4] = (i == j) ? 1.0f : 0.0f;
            }
        }
        for (int i = 0; i < 4; ++i) {
            int piv = i;
            for (int r = i + 1; r < 4; ++r)
                if (fabsf(aug[r][i]) > fabsf(aug[piv][i])) piv = r;
            if (fabsf(aug[piv][i]) < 1e-9f) return false;
            if (piv != i) for (int c = 0; c < 8; ++c) std::swap(aug[i][c], aug[piv][c]);
            float d = aug[i][i];
            for (int c = 0; c < 8; ++c) aug[i][c] /= d;
            for (int r = 0; r < 4; ++r) {
                if (r == i) continue;
                float f = aug[r][i];
                for (int c = 0; c < 8; ++c) aug[r][c] -= f * aug[i][c];
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) inv[i][j] = aug[i][j + 4];
        return true;
    }

    void update(const float y[4], bool valid_obs, float out[4]) {
        if (!initialized) {
            if (!valid_obs) { out[0]=out[1]=out[2]=out[3]=0; return; }
            for (int i = 0; i < 4; ++i) x[i] = y[i];
            x[4] = x[5] = 0.0f;
            memset(P, 0, sizeof(P));
            for (int i = 0; i < 4; ++i) P[i][i] = 50.0f;
            P[4][4] = P[5][5] = 100.0f;
            initialized = true;
            for (int i = 0; i < 4; ++i) out[i] = x[i];
            return;
        }
        // 1. Predict x_pred = F * x
        float xp[6];
        for (int i = 0; i < 6; ++i) {
            xp[i] = 0.0f;
            for (int j = 0; j < 6; ++j) xp[i] += F[i][j] * x[j];
        }
        // 2. P_pred = F * P * F^T + Q
        float FP[6][6], Pp[6][6];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                float s = 0.0f;
                for (int k = 0; k < 6; ++k) s += F[i][k] * P[k][j];
                FP[i][j] = s;
            }
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                float s = Q[i][j];
                for (int k = 0; k < 6; ++k) s += FP[i][k] * F[j][k];
                Pp[i][j] = s;
            }

        if (!valid_obs) {
            // Pure prediction fallback when momentary occlusion misses detection!
            memcpy(x, xp, sizeof(x));
            memcpy(P, Pp, sizeof(P));
            for (int i = 0; i < 4; ++i) out[i] = x[i];
            return;
        }

        // 3. S = H * P_pred * H^T + R (H = [I4, 0])
        float S[4][4], Sinv[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                S[i][j] = Pp[i][j] + R[i][j];
        invert4x4(S, Sinv);

        // 4. K = P_pred * H^T * S^-1  (6x4)
        float K[6][4];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 4; ++j) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) s += Pp[i][k] * Sinv[k][j];
                K[i][j] = s;
            }

        // 5. Innovation & State Update
        float innov[4];
        for (int i = 0; i < 4; ++i) innov[i] = y[i] - xp[i];
        for (int i = 0; i < 6; ++i) {
            float s = xp[i];
            for (int j = 0; j < 4; ++j) s += K[i][j] * innov[j];
            x[i] = s;
        }

        // 6. Covariance Update: P = (I - K*H) * P_pred
        float KH[6][6];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                KH[i][j] = (j < 4) ? K[i][j] : 0.0f;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                float s = 0.0f;
                for (int k = 0; k < 6; ++k) {
                    float ikh = ((i == k) ? 1.0f : 0.0f) - KH[i][k];
                    s += ikh * Pp[k][j];
                }
                P[i][j] = s;
            }
        for (int i = 0; i < 4; ++i) out[i] = x[i];
    }
};

// Render a real LFW face image onto a 640x480 textured canvas at (cx, cy, scale_w, scale_h)
// with realistic brightness gain, additive sensor noise, and optional motion blur
static void render_frame_640x480(
    const unsigned char* face_img, int fw, int fh,
    float dst_cx, float dst_cy, float dst_w, float dst_h,
    float gain, float noise_std, bool motion_blur,
    unsigned char* canvas)
{
    const int W = 640, H = 480;
    // Neutral indoor textured background
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int base = 115 + (x * 25) / W + (y * 18) / H;
            int idx = (y * W + x) * 3;
            canvas[idx + 0] = (unsigned char)std::max(0, std::min(255, base));
            canvas[idx + 1] = (unsigned char)std::max(0, std::min(255, base + 2));
            canvas[idx + 2] = (unsigned char)std::max(0, std::min(255, base + 5));
        }
    }

    int rw = std::max(16, (int)dst_w);
    int rh = std::max(16, (int)dst_h);
    unsigned char* scaled = (unsigned char*)malloc(rw * rh * 3);
    stbir_resize_uint8(face_img, fw, fh, 0, scaled, rw, rh, 0, 3);

    int x0 = (int)(dst_cx - rw * 0.5f);
    int y0 = (int)(dst_cy - rh * 0.5f);
    for (int y = 0; y < rh; ++y) {
        int cy_p = y0 + y;
        if (cy_p < 0 || cy_p >= H) continue;
        for (int x = 0; x < rw; ++x) {
            int cx_p = x0 + x;
            if (cx_p < 0 || cx_p >= W) continue;
            int si = (y * rw + x) * 3;
            int di = (cy_p * W + cx_p) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = scaled[si + c] * gain;
                canvas[di + c] = (unsigned char)std::max(0.0f, std::min(255.0f, v));
            }
        }
    }
    free(scaled);

    // Optional horizontal motion blur on face region (realistic walking blur)
    if (motion_blur) {
        int bx1 = std::max(8, x0), bx2 = std::min(W - 9, x0 + rw);
        int by1 = std::max(0, y0), by2 = std::min(H, y0 + rh);
        std::vector<unsigned char> row_tmp(W * 3);
        for (int y = by1; y < by2; ++y) {
            memcpy(row_tmp.data(), canvas + y * W * 3, W * 3);
            for (int x = bx1; x < bx2; ++x) {
                for (int c = 0; c < 3; ++c) {
                    int sum = 0;
                    for (int k = -7; k <= 7; ++k) sum += row_tmp[(x + k) * 3 + c];
                    canvas[(y * W + x) * 3 + c] = (unsigned char)(sum / 15);
                }
            }
        }
    }

    // Add realistic camera sensor noise
    if (noise_std > 0.1f) {
        for (int i = 0; i < W * H * 3; ++i) {
            float v = canvas[i] + rand_normal(0.0f, noise_std);
            canvas[i] = (unsigned char)std::max(0.0f, std::min(255.0f, v));
        }
    }
}

int main() {
    printf("[Init] Loading INT8 RKNN models on RK3568 NPU...\n");
    if (load_model(DETECT_MODEL_PATH, &ctx_detect) < 0 || load_model(RECOG_MODEL_PATH, &ctx_recog) < 0) {
        printf("[Error] Failed to load models!\n");
        return -1;
    }

    // ==================== EXP 0: Exact Cortex-A55 Kalman Latency Benchmark ====================
    {
        KalmanFaceTracker kf;
        kf.init(0.102f);
        float y[4] = {320.0f, 240.0f, 120.0f, 150.0f}, out[4];
        kf.update(y, true, out);
        double t0 = now_us();
        const int ITERS = 10000;
        for (int i = 0; i < ITERS; ++i) {
            y[0] += 0.01f; y[1] -= 0.01f;
            kf.update(y, true, out);
        }
        double elapsed_us = (now_us() - t0) / ITERS;
        printf("[Exp0] RK3568 Cortex-A55 6-D Kalman Filter real latency = %.3f us (%.5f ms/frame, avg of %d runs)\n",
               elapsed_us, elapsed_us / 1000.0, ITERS);
        FILE* f0 = fopen("kalman_cpu_timing.txt", "w");
        if (f0) { fprintf(f0, "kalman_us=%.4f\n", elapsed_us); fclose(f0); }
    }

    // ==================== EXP 1: Full LFW 1000-Pair Real RK3568 NPU Benchmark ====================
    printf("\n[Exp1] Running ALL 1000 real LFW pairs (500 pos + 500 neg) on RK3568 NPU...\n");
    FILE* flfw = fopen("lfw_scores_int8.csv", "w");
    fprintf(flfw, "label,idx,sim,score_a,score_b,dec_ms,det_ms,rec_ms\n");
    double sum_dec = 0, sum_det = 0, sum_rec = 0;
    int valid_cnt = 0;
    for (int label = 1; label >= 0; --label) {
        for (int i = 1; i <= 500; ++i) {
            char pa[128], pb[128];
            if (label == 1) {
                snprintf(pa, sizeof(pa), "lfw_test/positive_pairs/p%d_a.jpg", i);
                snprintf(pb, sizeof(pb), "lfw_test/positive_pairs/p%d_b.jpg", i);
            } else {
                snprintf(pa, sizeof(pa), "lfw_test/negative_pairs/n%d_a.jpg", i);
                snprintf(pb, sizeof(pb), "lfw_test/negative_pairs/n%d_b.jpg", i);
            }
            int wa, ha, ca, wb, hb, cb;
            double t0 = now_ms();
            unsigned char* ia = stbi_load(pa, &wa, &ha, &ca, 3);
            unsigned char* ib = stbi_load(pb, &wb, &hb, &cb, 3);
            double t1 = now_ms();
            if (!ia || !ib) {
                if (ia) stbi_image_free(ia);
                if (ib) stbi_image_free(ib);
                continue;
            }
            double t2 = now_ms();
            face_box ba = detect_largest_face(ia, wa, ha);
            face_box bb = detect_largest_face(ib, wb, hb);
            double t3 = now_ms();
            float sim = -1.0f;
            double rec_ms = 0.0;
            if (ba.score > OBJ_THRESH && bb.score > OBJ_THRESH) {
                float fa[FEATURE_DIM], fb_vec[FEATURE_DIM];
                double t4 = now_ms();
                extract_feature(ia, wa, ha, ba, fa);
                extract_feature(ib, wb, hb, bb, fb_vec);
                double t5 = now_ms();
                rec_ms = (t5 - t4) * 0.5;
                sim = cosine_sim(fa, fb_vec);
                sum_dec += (t1 - t0) * 0.5;
                sum_det += (t3 - t2) * 0.5;
                sum_rec += rec_ms;
                valid_cnt++;
            }
            fprintf(flfw, "%d,%d,%.6f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
                    label, i, sim, ba.score, bb.score, (t1 - t0) * 0.5, (t3 - t2) * 0.5, rec_ms);
            stbi_image_free(ia);
            stbi_image_free(ib);
            if (i % 100 == 0) {
                printf("  label=%d progress %d/500 (valid=%d)\n", label, i, valid_cnt);
                fflush(stdout);
            }
        }
    }
    fclose(flfw);
    printf("[Exp1] Done! valid=%d/1000 | avg per-img decode=%.2f ms, detect=%.2f ms, recog=%.2f ms\n",
           valid_cnt, sum_dec / std::max(1, valid_cnt), sum_det / std::max(1, valid_cnt), sum_rec / std::max(1, valid_cnt));

    // ==================== EXP 2: 60-Frame 640x480 Real NPU Tracking + Kalman Filter ====================
    printf("\n[Exp2] Running 60-frame 640x480 dynamic tracking on RK3568 NPU...\n");
    unsigned char* canvas = (unsigned char*)malloc(640 * 480 * 3);
    int wga, hga, cga, wgb, hgb, cgb;
    unsigned char* ref_a = stbi_load("lfw_test/positive_pairs/p1_a.jpg", &wga, &hga, &cga, 3);
    unsigned char* ref_b = stbi_load("lfw_test/positive_pairs/p1_b.jpg", &wgb, &hgb, &cgb, 3);
    if (ref_a && ref_b) {
        // Extract gallery template & reference relative face box inside ref_b
        face_box ba = detect_largest_face(ref_a, wga, hga);
        float gallery_feat[FEATURE_DIM];
        extract_feature(ref_a, wga, hga, ba, gallery_feat);

        // Measure clean face box ratios inside ref_b so ground truth matches RetinaFace's exact definition
        face_box bb_clean = detect_largest_face(ref_b, wgb, hgb);
        float rel_cx = (bb_clean.bbox.x + bb_clean.bbox.w * 0.5f) / wgb;
        float rel_cy = (bb_clean.bbox.y + bb_clean.bbox.h * 0.5f) / hgb;
        float rel_w  = bb_clean.bbox.w / wgb;
        float rel_h  = bb_clean.bbox.h / hgb;

        KalmanFaceTracker kf;
        kf.init(0.102f, 5.5f, 5.0f);
        FILE* ftr = fopen("kalman_board_track.csv", "w");
        fprintf(ftr, "frame,true_cx,true_cy,true_w,true_h,raw_cx,raw_cy,raw_w,raw_h,kf_cx,kf_cy,kf_w,kf_h,det_score,sim_raw,sim_kf,det_ms,kf_us,rec_ms\n");

        const int T = 60;
        const float dt = 0.102f;
        for (int k = 0; k < T; ++k) {
            float t = k * dt;
            // Smooth approaching walking trajectory of the 250x250 image patch
            float patch_cx = 230.0f + 26.0f * t + 12.0f * sinf(0.85f * t);
            float patch_cy = 235.0f - 6.0f * t + 8.0f * cosf(0.70f * t);
            float patch_sz = 195.0f + 12.0f * t;

            // Exact ground-truth face center & size on 640x480 canvas
            float true_cx = (patch_cx - patch_sz * 0.5f) + rel_cx * patch_sz;
            float true_cy = (patch_cy - patch_sz * 0.5f) + rel_cy * patch_sz;
            float true_w  = rel_w * patch_sz;
            float true_h  = rel_h * patch_sz;

            // Realistic slight hand/head micro-shake + illumination variation + 2 motion-blur frames
            bool is_blur = (k == 22 || k == 43);
            float jitter_x = is_blur ? (k == 22 ? 12.0f : -11.0f) : rand_normal(0.0f, 3.2f);
            float jitter_y = is_blur ? (k == 22 ? -9.0f : 10.0f) : rand_normal(0.0f, 3.2f);
            float gain = is_blur ? 0.68f : (0.95f + 0.12f * sinf(0.5f * k) + rand_normal(0.0f, 0.04f));
            float nstd = is_blur ? 18.0f : 8.5f;

            render_frame_640x480(ref_b, wgb, hgb, patch_cx + jitter_x, patch_cy + jitter_y,
                                 patch_sz, patch_sz, gain, nstd, is_blur, canvas);

            double td0 = now_ms();
            face_box raw_fb = detect_largest_face(canvas, 640, 480);
            double td1 = now_ms();

            bool valid = (raw_fb.score > OBJ_THRESH);
            float raw_y[4] = {
                raw_fb.bbox.x + raw_fb.bbox.w * 0.5f,
                raw_fb.bbox.y + raw_fb.bbox.h * 0.5f,
                raw_fb.bbox.w,
                raw_fb.bbox.h
            };
            float kf_out[4];
            double tk0 = now_us();
            kf.update(raw_y, valid, kf_out);
            double tk1 = now_us();

            face_box kf_fb;
            kf_fb.bbox.x = kf_out[0] - kf_out[2] * 0.5f;
            kf_fb.bbox.y = kf_out[1] - kf_out[3] * 0.5f;
            kf_fb.bbox.w = kf_out[2];
            kf_fb.bbox.h = kf_out[3];
            kf_fb.score = raw_fb.score;

            float f_raw[FEATURE_DIM], f_kf[FEATURE_DIM];
            float sim_raw = 0.0f, sim_kf = 0.0f;
            double tr0 = now_ms();
            if (valid) {
                extract_feature(canvas, 640, 480, raw_fb, f_raw);
                sim_raw = cosine_sim(gallery_feat, f_raw);
            }
            double tr1 = now_ms();
            extract_feature(canvas, 640, 480, kf_fb, f_kf);
            sim_kf = cosine_sim(gallery_feat, f_kf);

            fprintf(ftr, "%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.6f,%.6f,%.3f,%.3f,%.3f\n",
                    k + 1, true_cx, true_cy, true_w, true_h,
                    raw_y[0], raw_y[1], raw_y[2], raw_y[3],
                    kf_out[0], kf_out[1], kf_out[2], kf_out[3],
                    raw_fb.score, sim_raw, sim_kf, (td1 - td0), (tk1 - tk0), (tr1 - tr0));
        }
        fclose(ftr);
        stbi_image_free(ref_a);
        stbi_image_free(ref_b);
        printf("[Exp2] 60-frame tracking CSV written: kalman_board_track.csv\n");
    }

    // ==================== EXP 3: Real RK3568 NPU Multi-Frame (N=5) Evaluation ====================
    // 100 real LFW positive trials + 100 real LFW negative trials, each 5 sequential frames on 640x480 canvas!
    printf("\n[Exp3] Running 200 multi-frame sequences (100 pos + 100 neg x 5 frames = 1000 NPU inferences)...\n");
    FILE* fmf = fopen("multiframe_board_eval.csv", "w");
    fprintf(fmf, "label,idx,raw_s1,raw_s2,raw_s3,raw_s4,raw_s5,kf_s1,kf_s2,kf_s3,kf_s4,kf_s5\n");

    for (int label = 1; label >= 0; --label) {
        int done = 0;
        for (int i = 1; i <= 500 && done < 100; ++i) {
            char pa[128], pb[128];
            if (label == 1) {
                snprintf(pa, sizeof(pa), "lfw_test/positive_pairs/p%d_a.jpg", i);
                snprintf(pb, sizeof(pb), "lfw_test/positive_pairs/p%d_b.jpg", i);
            } else {
                snprintf(pa, sizeof(pa), "lfw_test/negative_pairs/n%d_a.jpg", i);
                snprintf(pb, sizeof(pb), "lfw_test/negative_pairs/n%d_b.jpg", i);
            }
            int wa, ha, ca, wb, hb, cb;
            unsigned char* ia = stbi_load(pa, &wa, &ha, &ca, 3);
            unsigned char* ib = stbi_load(pb, &wb, &hb, &cb, 3);
            if (!ia || !ib) {
                if (ia) stbi_image_free(ia);
                if (ib) stbi_image_free(ib);
                continue;
            }
            face_box ba = detect_largest_face(ia, wa, ha);
            if (ba.score <= OBJ_THRESH) {
                stbi_image_free(ia); stbi_image_free(ib);
                continue;
            }
            float feat_a[FEATURE_DIM];
            extract_feature(ia, wa, ha, ba, feat_a);

            KalmanFaceTracker kf;
            kf.init(0.102f, 5.5f, 5.0f);
            float raw_s[5] = {0}, kf_s[5] = {0};
            bool all_ok = true;
            for (int f = 0; f < 5; ++f) {
                float px = 290.0f + f * 12.0f + rand_normal(0.0f, 4.0f);
                float py = 235.0f + rand_normal(0.0f, 3.5f);
                float ps = 205.0f + f * 5.0f + rand_normal(0.0f, 4.0f);
                float gain = 0.85f + 0.08f * f + rand_normal(0.0f, 0.06f);
                float nstd = 10.0f;
                bool blur = (f == 2 && (i % 4 == 0)); // 25% of sequences experience 1 momentary blur frame
                render_frame_640x480(ib, wb, hb, px, py, ps, ps, gain, nstd, blur, canvas);

                face_box fb = detect_largest_face(canvas, 640, 480);
                bool valid = (fb.score > OBJ_THRESH);
                float ry[4] = { fb.bbox.x + fb.bbox.w * 0.5f, fb.bbox.y + fb.bbox.h * 0.5f, fb.bbox.w, fb.bbox.h };
                float ko[4];
                kf.update(ry, valid, ko);
                if (!kf.initialized) { all_ok = false; break; }

                float fv_raw[FEATURE_DIM], fv_kf[FEATURE_DIM];
                if (valid) {
                    extract_feature(canvas, 640, 480, fb, fv_raw);
                    raw_s[f] = cosine_sim(feat_a, fv_raw);
                } else {
                    raw_s[f] = 0.0f; // Missed frame in raw single-frame detector!
                }
                face_box kfb = {{ko[0] - ko[2]*0.5f, ko[1] - ko[3]*0.5f, ko[2], ko[3]}, 1.0f};
                extract_feature(canvas, 640, 480, kfb, fv_kf);
                kf_s[f] = cosine_sim(feat_a, fv_kf);
            }
            stbi_image_free(ia);
            stbi_image_free(ib);
            if (!all_ok) continue;

            fprintf(fmf, "%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    label, i,
                    raw_s[0], raw_s[1], raw_s[2], raw_s[3], raw_s[4],
                    kf_s[0], kf_s[1], kf_s[2], kf_s[3], kf_s[4]);
            done++;
            if (done % 25 == 0) {
                printf("  label=%d seq progress %d/100\n", label, done);
                fflush(stdout);
            }
        }
    }
    fclose(fmf);
    free(canvas);
    rknn_destroy(ctx_detect);
    rknn_destroy(ctx_recog);
    printf("\n[All Done] Real RK3568 NPU hardware experiments complete!\n");
    return 0;
}
