/*
 * face_server_v4.cpp — Upgraded Zero-Copy UDS + Post-Hoc DSP/PRML Inference Service
 *
 * Preserves full UDS + SCM_RIGHTS + mmap zero-copy compatibility with OpenHarmony ArkTS client
 * while integrating both graduate algorithmic upgrades on RK3568 Cortex-A55 (< 0.2 ms overhead):
 *
 *   1. Tracking ROI Stabilization:
 *        --tracker vbtlds  (default) : Online Variational Heavy-Tailed Student-t LDS (nu=2)
 *        --tracker kalman            : 6-D State-Space Linear Kalman Filter (DSP stage)
 *        --tracker none              : Raw RetinaFace single-frame box (v3 baseline)
 *
 *   2. Verification & Decision Stage:
 *        --mode dsp_np     (default) : Multi-Frame Neyman-Pearson LLR Fusion (N=3, eta=0.376)
 *        --mode prml                 : ARD-HST-PLDA + UP-BLR Ternary Reject (requires --prml-model)
 *        --mode baseline             : Single-frame fixed cosine threshold (eta=0.55)
 *
 *   3. Optional Auto-Registration:
 *        --auto-reg                  : Automatically enroll rejected faces (off by default for security)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <dirent.h>
#include <vector>
#include <iostream>
#include <algorithm>
#include <map>
#include <cmath>
#include <time.h>
#include <sys/time.h>
#include <fcntl.h>
#include <arpa/inet.h>

#include "rknn_api.h"
#include "posthoc_engine.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

#define SOCKET_PATH "/data/app/el2/100/base/com.example.facerecapp/files/face_server.sock"
#define FACE_DB_DIR "/data/rknn_env/faces/"
#define DETECT_MODEL_PATH "retinaface_320_int8.rknn"
#define RECOG_MODEL_PATH  "mobilefacenet_int8.rknn"

#define OBJ_THRESH 0.7f
#define NMS_THRESH 0.4f
#define BASELINE_THRESHOLD 0.55f
#define DETECT_INPUT_SIZE 320
#define FEATURE_DIM 512

typedef struct { float x, y, w, h; } box;
typedef struct { box bbox; float score; } face_box;

struct GalleryEntry {
    std::vector<float> unit_feat;          // 512-D L2-normalized embedding
    float raw_norm;                        // pre-normalization L2 norm (quality proxy)
    doorguard::CompactTemplate prml_tpl;   // M*-D compact PRML template (if loaded)
};

static rknn_context ctx_detect = 0, ctx_recog = 0;
static std::map<std::string, GalleryEntry> face_database;
static doorguard::PRMLPostHocVerifier prml_verifier;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static double now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static float calc_iou(box a, box b) {
    float area_a = a.w * a.h;
    float area_b = b.w * b.h;
    float ix1 = std::max(a.x, b.x), iy1 = std::max(a.y, b.y);
    float ix2 = std::min(a.x + a.w, b.x + b.w), iy2 = std::min(a.y + a.h, b.y + b.h);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float ia = iw * ih;
    if (area_a + area_b - ia <= 0.0f) return 0.0f;
    return ia / (area_a + area_b - ia);
}

static float l2_normalize_and_get_norm(float* v, int len) {
    double s = 0.0;
    for (int i = 0; i < len; ++i) s += (double)v[i] * (double)v[i];
    float raw_norm = (float)sqrt(s);
    float inv = 1.0f / (raw_norm + 1e-10f);
    for (int i = 0; i < len; ++i) v[i] *= inv;
    return raw_norm;
}

static float cosine_similarity(const float* v1, const float* v2) {
    float dot = 0.0f;
    for (int i = 0; i < FEATURE_DIM; ++i) dot += v1[i] * v2[i];
    return dot;
}

static face_box detect_largest_face(unsigned char* img_data, int width, int height) {
    face_box largest = {{0, 0, 0, 0}, 0.0f};
    float scale = std::min((float)DETECT_INPUT_SIZE / width, (float)DETECT_INPUT_SIZE / height);
    int nw = std::max(1, (int)(width * scale));
    int nh = std::max(1, (int)(height * scale));
    int dx = (DETECT_INPUT_SIZE - nw) / 2;
    int dy = (DETECT_INPUT_SIZE - nh) / 2;

    unsigned char* input_buf = (unsigned char*)calloc(DETECT_INPUT_SIZE * DETECT_INPUT_SIZE * 3, 1);
    unsigned char* resized = (unsigned char*)malloc(nw * nh * 3);
    stbir_resize_uint8(img_data, width, height, 0, resized, nw, nh, 0, 3);
    for (int i = 0; i < nh; ++i) {
        memcpy(input_buf + ((i + dy) * DETECT_INPUT_SIZE + dx) * 3, resized + i * nw * 3, nw * 3);
    }
    free(resized);

    // RGB -> BGR for RetinaFace
    for (int i = 0; i < DETECT_INPUT_SIZE * DETECT_INPUT_SIZE; ++i) {
        unsigned char r = input_buf[i * 3 + 0];
        input_buf[i * 3 + 0] = input_buf[i * 3 + 2];
        input_buf[i * 3 + 2] = r;
    }

    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = DETECT_INPUT_SIZE * DETECT_INPUT_SIZE * 3;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = input_buf;

    rknn_inputs_set(ctx_detect, 1, inputs);
    rknn_run(ctx_detect, NULL);

    rknn_output outputs[3];
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < 3; ++i) outputs[i].want_float = 1;
    rknn_outputs_get(ctx_detect, 3, outputs, NULL);

    float *p_loc = NULL, *p_conf = NULL;
    for (int i = 0; i < 3; ++i) {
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
            int gw = DETECT_INPUT_SIZE / strides[i];
            int gh = DETECT_INPUT_SIZE / strides[i];
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x) {
                    for (int a = 0; a < 2; ++a) {
                        float score = p_conf[anchor_idx * 2 + 1];
                        if (score > OBJ_THRESH) {
                            float cx = (x + 0.5f) * strides[i] / (float)DETECT_INPUT_SIZE;
                            float cy = (y + 0.5f) * strides[i] / (float)DETECT_INPUT_SIZE;
                            float sk = anchor_min_sizes[i][a] / (float)DETECT_INPUT_SIZE;
                            float pcx = cx + p_loc[anchor_idx * 4 + 0] * variance[0] * sk;
                            float pcy = cy + p_loc[anchor_idx * 4 + 1] * variance[0] * sk;
                            float pw  = sk * expf(p_loc[anchor_idx * 4 + 2] * variance[1]);
                            float ph  = sk * expf(p_loc[anchor_idx * 4 + 3] * variance[1]);
                            face_box b;
                            b.score = score;
                            b.bbox = {pcx - pw * 0.5f, pcy - ph * 0.5f, pw, ph};
                            boxes.push_back(b);
                        }
                        anchor_idx++;
                    }
                }
            }
        }

        std::sort(boxes.begin(), boxes.end(), [](const face_box& a, const face_box& b) {
            return a.score > b.score;
        });
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].score < 0.001f) continue;
            for (size_t j = i + 1; j < boxes.size(); ++j) {
                if (boxes[j].score > 0.001f && calc_iou(boxes[i].bbox, boxes[j].bbox) > NMS_THRESH) {
                    boxes[j].score = 0.0f;
                }
            }
        }

        float max_area = 0.0f;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].score < OBJ_THRESH) continue;
            float rx = (boxes[i].bbox.x * DETECT_INPUT_SIZE - dx) / scale;
            float ry = (boxes[i].bbox.y * DETECT_INPUT_SIZE - dy) / scale;
            float rw = (boxes[i].bbox.w * DETECT_INPUT_SIZE) / scale;
            float rh = (boxes[i].bbox.h * DETECT_INPUT_SIZE) / scale;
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

static float extract_feature(unsigned char* img_data, int img_w, int img_h, const box& b, float* out_unit_feat) {
    float cx = b.x + b.w * 0.5f;
    float cy = b.y + b.h * 0.5f;
    float side = std::max(b.w, b.h) * 1.4f;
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

    memcpy(out_unit_feat, outputs[0].buf, FEATURE_DIM * sizeof(float));
    float raw_norm = l2_normalize_and_get_norm(out_unit_feat, FEATURE_DIM);

    rknn_outputs_release(ctx_recog, 1, outputs);
    free(resized);
    return raw_norm;
}

static int load_model(const char* path, rknn_context* ctx) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[Error] Cannot open RKNN model: %s\n", path);
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void* data = malloc(len);
    if (!data) { fclose(fp); return -1; }
    size_t n = fread(data, 1, len, fp);
    fclose(fp);
    if ((long)n != len) { free(data); return -1; }
    int ret = rknn_init(ctx, data, (uint32_t)len, 0, NULL);
    free(data);
    return ret;
}

static void load_face_db() {
    face_database.clear();
    mkdir(FACE_DB_DIR, 0777);
    DIR* dir = opendir(FACE_DB_DIR);
    if (!dir) return;
    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strstr(entry->d_name, ".bin")) {
            std::string name = entry->d_name;
            name = name.substr(0, name.find(".bin"));
            std::vector<float> feat(FEATURE_DIM);
            FILE* f = fopen((std::string(FACE_DB_DIR) + entry->d_name).c_str(), "rb");
            if (f) {
                size_t got = fread(feat.data(), sizeof(float), FEATURE_DIM, f);
                float raw_norm = 15.5f;
                if (fread(&raw_norm, sizeof(float), 1, f) != 1) {
                    // Backward-compatible with v3 512-float templates
                    raw_norm = 15.5f;
                }
                fclose(f);
                if (got == FEATURE_DIM) {
                    GalleryEntry ge;
                    ge.unit_feat = feat;
                    ge.raw_norm = raw_norm;
                    if (prml_verifier.is_loaded()) {
                        prml_verifier.project_and_infer(ge.unit_feat.data(), ge.raw_norm, ge.prml_tpl);
                    }
                    face_database[name] = ge;
                    printf("[DB] Loaded: %s (norm=%.2f)\n", name.c_str(), raw_norm);
                }
            }
        }
    }
    closedir(dir);
}

static int receive_fd(int socket_fd, int* img_size) {
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    uint32_t size_buf = 0;
    struct iovec io;
    io.iov_base = &size_buf;
    io.iov_len = sizeof(size_buf);

    union {
        struct cmsghdr cm;
        char control[CMSG_SPACE(sizeof(int))];
    } control_un;
    memset(&control_un, 0, sizeof(control_un));

    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = control_un.control;
    msg.msg_controllen = sizeof(control_un.control);

    ssize_t n = recvmsg(socket_fd, &msg, 0);
    if (n <= 0) return -1;

    *img_size = (int)ntohl(size_buf);
    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    if (cmsg && cmsg->cmsg_len == CMSG_LEN(sizeof(int))) {
        return *(int*)CMSG_DATA(cmsg);
    }
    return -1;
}

int main(int argc, char** argv) {
    std::string tracker_mode = "vbtlds"; // vbtlds | kalman | none
    std::string verify_mode = "dsp_np";  // dsp_np | prml | baseline
    std::string prml_model_path;
    int np_frames = 3;
    float np_eta = 0.376f;
    bool auto_reg = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--tracker") == 0 && i + 1 < argc) tracker_mode = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) verify_mode = argv[++i];
        else if (strcmp(argv[i], "--prml-model") == 0 && i + 1 < argc) prml_model_path = argv[++i];
        else if (strcmp(argv[i], "--np-frames") == 0 && i + 1 < argc) np_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--np-eta") == 0 && i + 1 < argc) np_eta = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--auto-reg") == 0) auto_reg = true;
    }

    if (!prml_model_path.empty()) {
        if (prml_verifier.load_binary(prml_model_path.c_str())) {
            printf("[PRML] Loaded ARD-HST-PLDA + UP-BLR model (%s, M*=%d)\n",
                   prml_model_path.c_str(), prml_verifier.latent_dim());
        } else {
            fprintf(stderr, "[Warn] Failed to load PRML model '%s', falling back to dsp_np.\n",
                    prml_model_path.c_str());
            if (verify_mode == "prml") verify_mode = "dsp_np";
        }
    } else if (verify_mode == "prml") {
        fprintf(stderr, "[Warn] --mode prml requires --prml-model <path>, falling back to dsp_np.\n");
        verify_mode = "dsp_np";
    }

    if (load_model(DETECT_MODEL_PATH, &ctx_detect) < 0 || load_model(RECOG_MODEL_PATH, &ctx_recog) < 0) {
        return -1;
    }
    load_face_db();

    doorguard::KalmanFaceTracker6D kf_tracker;
    doorguard::VBTLDSTracker6D vb_tracker;
    doorguard::MultiFrameNPDetector np_detector(np_frames, np_eta);

    int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, SOCKET_PATH, sizeof(addr.sun_path) - 1);

    unlink(SOCKET_PATH);
    if (bind(server_fd, (struct sockaddr*)&addr, sizeof(addr)) == -1) {
        perror("Bind failed");
        return -1;
    }
    chmod(SOCKET_PATH, 0777);
    listen(server_fd, 5);

    printf("\n--- Zero-Copy DoorGuard Server v4 [UDS + %s + %s] ---\n",
           tracker_mode.c_str(), verify_mode.c_str());

    while (1) {
        int client_fd = accept(server_fd, NULL, NULL);
        if (client_fd < 0) continue;

        double t_total_start = now_ms();
        int img_size = 0;
        int shm_fd = receive_fd(client_fd, &img_size);

        if (shm_fd > 0 && img_size > 0) {
            unsigned char* mmap_ptr = (unsigned char*)mmap(NULL, img_size, PROT_READ, MAP_SHARED, shm_fd, 0);
            if (mmap_ptr != MAP_FAILED) {
                double t_dec0 = now_ms();
                int w = 0, h = 0, c = 0;
                unsigned char* img = stbi_load_from_memory(mmap_ptr, img_size, &w, &h, &c, 3);
                double t_dec1 = now_ms();

                if (img) {
                    double t_det0 = now_ms();
                    face_box fb = detect_largest_face(img, w, h);
                    double t_det1 = now_ms();

                    bool valid_det = (fb.score > OBJ_THRESH);
                    doorguard::Box4 raw_b = {
                        fb.bbox.x + fb.bbox.w * 0.5f,
                        fb.bbox.y + fb.bbox.h * 0.5f,
                        fb.bbox.w, fb.bbox.h
                    };

                    double t_post0 = now_us();
                    doorguard::Box4 est_b = raw_b;
                    double w_outlier = 1.0;
                    bool has_box = valid_det;

                    if (tracker_mode == "vbtlds") {
                        est_b = vb_tracker.update(raw_b, valid_det, t_det1);
                        w_outlier = vb_tracker.last_outlier_weight();
                        has_box = vb_tracker.initialized() && est_b.w > 8.0f && est_b.h > 8.0f;
                    } else if (tracker_mode == "kalman") {
                        est_b = kf_tracker.update(raw_b, valid_det, t_det1);
                        has_box = kf_tracker.initialized() && est_b.w > 8.0f && est_b.h > 8.0f;
                    }
                    double track_us = now_us() - t_post0;

                    char response[512] = "{\"status\":\"no_face\"}";

                    if (has_box) {
                        box stab_box = { est_b.cx - est_b.w * 0.5f, est_b.cy - est_b.h * 0.5f, est_b.w, est_b.h };
                        double t_rec0 = now_ms();
                        float current_feat[FEATURE_DIM];
                        float raw_norm = extract_feature(img, w, h, stab_box, current_feat);
                        double t_rec1 = now_ms();

                        double t_ver0 = now_us();
                        float best_cos = -1.0f;
                        std::string best_name = "Unknown";
                        const GalleryEntry* best_entry = NULL;

                        for (const auto& item : face_database) {
                            float sim = cosine_similarity(current_feat, item.second.unit_feat.data());
                            if (sim > best_cos) {
                                best_cos = sim;
                                best_name = item.first;
                                best_entry = &item.second;
                            }
                        }

                        doorguard::Decision dec = doorguard::Decision::REJECT;
                        float out_score = best_cos;
                        float out_prob = best_cos;
                        int frames_used = 1;

                        if (verify_mode == "prml" && prml_verifier.is_loaded() && best_entry != NULL) {
                            doorguard::CompactTemplate probe_tpl;
                            prml_verifier.project_and_infer(current_feat, raw_norm, probe_tpl);
                            float best_llr = -1e9f;
                            for (const auto& item : face_database) {
                                float llr = prml_verifier.plda_llr(probe_tpl, item.second.prml_tpl);
                                if (llr > best_llr) {
                                    best_llr = llr;
                                    best_name = item.first;
                                    best_entry = &item.second;
                                }
                            }
                            best_cos = cosine_similarity(current_feat, best_entry->unit_feat.data());
                            dec = prml_verifier.up_blr_decide(probe_tpl, best_entry->prml_tpl, best_cos, &out_prob, &best_llr);
                            out_score = best_cos;
                        } else if (verify_mode == "dsp_np" && best_entry != NULL) {
                            doorguard::NPResult npr = np_detector.push(best_name, best_cos, t_rec1);
                            dec = npr.decision;
                            best_name = npr.identity;
                            out_score = npr.mean_score;
                            out_prob = npr.mean_score;
                            frames_used = npr.frames_used;
                        } else if (best_entry != NULL) {
                            dec = (best_cos >= BASELINE_THRESHOLD) ? doorguard::Decision::ACCEPT : doorguard::Decision::REJECT;
                        }

                        double verify_us = now_us() - t_ver0;
                        double posthoc_us = track_us + verify_us;
                        double total_ms = now_ms() - t_total_start;

                        const char* status_str = "reject";
                        if (dec == doorguard::Decision::ACCEPT) status_str = "success";
                        else if (dec == doorguard::Decision::RECAPTURE) status_str = "recapture";
                        else if (dec == doorguard::Decision::COLLECTING) status_str = "collecting";

                        if (dec == doorguard::Decision::REJECT && auto_reg) {
                            static int user_count = (int)face_database.size();
                            char new_name[64];
                            snprintf(new_name, sizeof(new_name), "User_%d", ++user_count);
                            char path[256];
                            snprintf(path, sizeof(path), "%s%s.bin", FACE_DB_DIR, new_name);
                            FILE* f = fopen(path, "wb");
                            if (f) {
                                fwrite(current_feat, sizeof(float), FEATURE_DIM, f);
                                fwrite(&raw_norm, sizeof(float), 1, f);
                                fclose(f);
                                load_face_db();
                            }
                            snprintf(response, sizeof(response),
                                     "{\"status\":\"success\",\"name\":\"%s(Reg)\",\"sim\":1.00,\"raw_norm\":%.2f,\"w_outlier\":%.4f,\"posthoc_us\":%.1f}",
                                     new_name, raw_norm, w_outlier, posthoc_us);
                        } else {
                            snprintf(response, sizeof(response),
                                     "{\"status\":\"%s\",\"name\":\"%s\",\"sim\":%.3f,\"prob\":%.4f,\"raw_norm\":%.2f,\"w_outlier\":%.4f,\"frames\":%d,\"posthoc_us\":%.1f}",
                                     status_str, best_name.c_str(), out_score, out_prob,
                                     raw_norm, w_outlier, frames_used, posthoc_us);
                        }

                        printf("[v4] dec=%.1fms det=%.1fms rec=%.1fms posthoc=%.1fus total=%.1fms | %s (%s sim=%.3f norm=%.2f w=%.3f f=%d)\n",
                               t_dec1 - t_dec0, t_det1 - t_det0, t_rec1 - t_rec0, posthoc_us, total_ms,
                               status_str, best_name.c_str(), out_score, raw_norm, w_outlier, frames_used);
                    }

                    send(client_fd, response, strlen(response), 0);
                    stbi_image_free(img);
                }
                munmap(mmap_ptr, img_size);
            }
            close(shm_fd);
        }
        close(client_fd);
    }
    return 0;
}
