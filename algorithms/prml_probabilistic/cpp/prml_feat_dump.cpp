#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <fstream>

#include "rknn_api.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

#define OBJ_THRESH 0.7f
#define LOW_THRESH 0.05f
#define NMS_THRESH 0.4f
#define DETECT_INPUT_SIZE 320
#define FEATURE_DIM 512

typedef struct { float x, y, w, h; } box;
typedef struct { box bbox; float score; } face_box;

static double now_ms() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

static float calc_iou(box a, box b) {
    float area_a = a.w * a.h;
    float area_b = b.w * b.h;
    float inter_x1 = std::max(a.x, b.x);
    float inter_y1 = std::max(a.y, b.y);
    float inter_x2 = std::min(a.x + a.w, b.x + b.w);
    float inter_y2 = std::min(a.y + a.h, b.y + b.h);
    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;
    float denom = area_a + area_b - inter_area;
    if (denom <= 0.0f) return 0.0f;
    return inter_area / denom;
}

static float vec_norm(const float* v, int len) {
    double s = 0.0;
    for (int i = 0; i < len; ++i) s += (double)v[i] * (double)v[i];
    return (float)sqrt(s);
}

static float vec_cosine(const float* a, const float* b, int len) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < len; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    double denom = sqrt(na) * sqrt(nb);
    if (denom < 1e-12) return 0.0f;
    return (float)(dot / denom);
}

static int load_model(const char* path, rknn_context* ctx) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[Error] Cannot open model: %s\n", path);
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void* data = malloc(len);
    if (!data) {
        fclose(fp);
        return -1;
    }
    size_t nread = fread(data, 1, len, fp);
    fclose(fp);
    if ((long)nread != len) {
        free(data);
        return -1;
    }
    int ret = rknn_init(ctx, data, (uint32_t)len, 0, NULL);
    free(data);
    if (ret < 0) {
        fprintf(stderr, "[Error] rknn_init(%s) failed: %d\n", path, ret);
        return ret;
    }
    return 0;
}

static face_box detect_face(rknn_context ctx_detect, const unsigned char* img_data, int width, int height, int* fallback) {
    face_box best = {{0, 0, 0, 0}, 0.0f};
    *fallback = 0;

    float scale = std::min((float)DETECT_INPUT_SIZE / width, (float)DETECT_INPUT_SIZE / height);
    int nw = std::max(1, (int)(width * scale));
    int nh = std::max(1, (int)(height * scale));
    int dx = (DETECT_INPUT_SIZE - nw) / 2;
    int dy = (DETECT_INPUT_SIZE - nh) / 2;

    unsigned char* input_buf = (unsigned char*)calloc(DETECT_INPUT_SIZE * DETECT_INPUT_SIZE * 3, 1);
    unsigned char* resized_img = (unsigned char*)malloc(nw * nh * 3);
    stbir_resize_uint8(img_data, width, height, 0, resized_img, nw, nh, 0, 3);
    for (int i = 0; i < nh; ++i) {
        memcpy(input_buf + ((i + dy) * DETECT_INPUT_SIZE + dx) * 3, resized_img + i * nw * 3, nw * 3);
    }
    free(resized_img);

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
            int grid_w = DETECT_INPUT_SIZE / strides[i];
            int grid_h = DETECT_INPUT_SIZE / strides[i];
            for (int y = 0; y < grid_h; ++y) {
                for (int x = 0; x < grid_w; ++x) {
                    for (int a = 0; a < 2; ++a) {
                        float score = p_conf[anchor_idx * 2 + 1];
                        if (score > LOW_THRESH) {
                            float cx = (x + 0.5f) * strides[i] / (float)DETECT_INPUT_SIZE;
                            float cy = (y + 0.5f) * strides[i] / (float)DETECT_INPUT_SIZE;
                            float s_kx = anchor_min_sizes[i][a] / (float)DETECT_INPUT_SIZE;
                            float s_ky = anchor_min_sizes[i][a] / (float)DETECT_INPUT_SIZE;
                            float pred_cx = cx + p_loc[anchor_idx * 4 + 0] * variance[0] * s_kx;
                            float pred_cy = cy + p_loc[anchor_idx * 4 + 1] * variance[0] * s_ky;
                            float pred_w  = s_kx * expf(p_loc[anchor_idx * 4 + 2] * variance[1]);
                            float pred_h  = s_ky * expf(p_loc[anchor_idx * 4 + 3] * variance[1]);
                            face_box b;
                            b.score = score;
                            b.bbox.x = pred_cx - pred_w / 2.0f;
                            b.bbox.y = pred_cy - pred_h / 2.0f;
                            b.bbox.w = pred_w;
                            b.bbox.h = pred_h;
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

        // First match benchmark_test.cpp exact rule: largest area with score >= OBJ_THRESH
        float max_area = 0.0f;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].score < OBJ_THRESH) continue;
            float rx = (boxes[i].bbox.x * DETECT_INPUT_SIZE - dx) / scale;
            float ry = (boxes[i].bbox.y * DETECT_INPUT_SIZE - dy) / scale;
            float rw = (boxes[i].bbox.w * DETECT_INPUT_SIZE) / scale;
            float rh = (boxes[i].bbox.h * DETECT_INPUT_SIZE) / scale;
            if (rw * rh > max_area) {
                max_area = rw * rh;
                best.bbox = {rx, ry, rw, rh};
                best.score = boxes[i].score;
            }
        }
        // Fallback 1: highest-score box above LOW_THRESH
        if (best.score <= 0.0f && !boxes.empty() && boxes[0].score > LOW_THRESH) {
            float rx = (boxes[0].bbox.x * DETECT_INPUT_SIZE - dx) / scale;
            float ry = (boxes[0].bbox.y * DETECT_INPUT_SIZE - dy) / scale;
            float rw = (boxes[0].bbox.w * DETECT_INPUT_SIZE) / scale;
            float rh = (boxes[0].bbox.h * DETECT_INPUT_SIZE) / scale;
            best.bbox = {rx, ry, rw, rh};
            best.score = boxes[0].score;
            *fallback = 1;
        }
    }

    rknn_outputs_release(ctx_detect, 3, outputs);
    free(input_buf);

    // Fallback 2: centered square box (LFW faces are roughly centered)
    if (best.score <= 0.0f || best.bbox.w < 4.0f || best.bbox.h < 4.0f) {
        float side = 0.45f * std::min(width, height);
        best.bbox.x = (width - side) * 0.5f;
        best.bbox.y = (height - side) * 0.5f;
        best.bbox.w = side;
        best.bbox.h = side;
        best.score = 0.0f;
        *fallback = 2;
    }
    return best;
}

static void crop_face_112(const unsigned char* img_data, int img_w, int img_h, face_box fbox, unsigned char* out_112) {
    float cx = fbox.bbox.x + fbox.bbox.w * 0.5f;
    float cy = fbox.bbox.y + fbox.bbox.h * 0.5f;
    float side_length = std::max(fbox.bbox.w, fbox.bbox.h) * 1.4f;
    int crop_w = std::max(1, (int)side_length);
    int crop_h = std::max(1, (int)side_length);
    int x1 = (int)(cx - side_length * 0.5f);
    int y1 = (int)(cy - side_length * 0.5f);

    unsigned char* crop_buf = (unsigned char*)calloc(crop_w * crop_h * 3, 1);
    int src_x1 = std::max(0, x1);
    int src_y1 = std::max(0, y1);
    int src_x2 = std::min(img_w, x1 + crop_w);
    int src_y2 = std::min(img_h, y1 + crop_h);
    int copy_w = src_x2 - src_x1;
    int copy_h = src_y2 - src_y1;
    if (copy_w > 0 && copy_h > 0) {
        int dst_x = src_x1 - x1;
        int dst_y = src_y1 - y1;
        for (int i = 0; i < copy_h; ++i) {
            memcpy(crop_buf + ((dst_y + i) * crop_w + dst_x) * 3,
                   img_data + ((src_y1 + i) * img_w + src_x1) * 3,
                   copy_w * 3);
        }
    }
    stbir_resize_uint8(crop_buf, crop_w, crop_h, 0, out_112, 112, 112, 0, 3);
    free(crop_buf);
}

static void compute_crop_stats(const unsigned char* rgb112, float* blur_lap_var, float* mean_luma, float* std_luma) {
    static float gray[112 * 112];
    double sum = 0.0, sum2 = 0.0;
    const int n = 112 * 112;
    for (int i = 0; i < n; ++i) {
        float g = 0.299f * rgb112[i * 3 + 0] + 0.587f * rgb112[i * 3 + 1] + 0.114f * rgb112[i * 3 + 2];
        gray[i] = g;
        sum += g;
        sum2 += g * g;
    }
    double m = sum / n;
    double v = std::max(0.0, sum2 / n - m * m);
    *mean_luma = (float)m;
    *std_luma = (float)sqrt(v);

    double lsum = 0.0, lsum2 = 0.0;
    int cnt = 0;
    for (int y = 1; y < 111; ++y) {
        for (int x = 1; x < 111; ++x) {
            float lap = gray[(y - 1) * 112 + x] + gray[(y + 1) * 112 + x]
                      + gray[y * 112 + (x - 1)] + gray[y * 112 + (x + 1)]
                      - 4.0f * gray[y * 112 + x];
            lsum += lap;
            lsum2 += lap * lap;
            cnt++;
        }
    }
    double lm = lsum / cnt;
    *blur_lap_var = (float)std::max(0.0, lsum2 / cnt - lm * lm);
}

static int run_recog_raw(rknn_context ctx_rec, unsigned char* rgb112, float* out_raw) {
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = 112 * 112 * 3;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = rgb112;
    int ret = rknn_inputs_set(ctx_rec, 1, inputs);
    if (ret < 0) return ret;
    ret = rknn_run(ctx_rec, NULL);
    if (ret < 0) return ret;

    rknn_output outputs[1];
    memset(outputs, 0, sizeof(outputs));
    outputs[0].want_float = 1;
    ret = rknn_outputs_get(ctx_rec, 1, outputs, NULL);
    if (ret < 0) return ret;
    if (outputs[0].size < FEATURE_DIM * sizeof(float)) {
        rknn_outputs_release(ctx_rec, 1, outputs);
        return -2;
    }
    memcpy(out_raw, outputs[0].buf, FEATURE_DIM * sizeof(float));
    rknn_outputs_release(ctx_rec, 1, outputs);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 6 || argc > 7) {
        printf("Usage: %s <det.rknn> <rec_fp16.rknn|none> <rec_int8.rknn|none> <img_list.txt> <out_dir> [skip_det_mode=0|1]\n", argv[0]);
        return -1;
    }
    const char* det_path = argv[1];
    const char* fp16_path = argv[2];
    const char* int8_path = argv[3];
    const char* list_path = argv[4];
    const char* out_dir = argv[5];
    int force_center = (argc == 7) ? atoi(argv[6]) : 0;

    bool use_det = (strcmp(det_path, "none") != 0) && !force_center;
    bool use_fp16 = (strcmp(fp16_path, "none") != 0);
    bool use_int8 = (strcmp(int8_path, "none") != 0);

    mkdir(out_dir, 0775);

    rknn_context ctx_det = 0, ctx_fp16 = 0, ctx_int8 = 0;
    double t_init0 = now_ms();
    if (use_det && load_model(det_path, &ctx_det) < 0) return -1;
    if (use_fp16 && load_model(fp16_path, &ctx_fp16) < 0) return -1;
    if (use_int8 && load_model(int8_path, &ctx_int8) < 0) return -1;

    rknn_context ver_ctx = use_int8 ? ctx_int8 : (use_fp16 ? ctx_fp16 : ctx_det);
    rknn_sdk_version sdk_ver;
    if (rknn_query(ver_ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver)) == RKNN_SUCC) {
        printf("[SDK] api=%s drv=%s\n", sdk_ver.api_version, sdk_ver.drv_version);
    }
    printf("[Init] Loaded models in %.1f ms (det=%d fp16=%d int8=%d)\n", now_ms() - t_init0, use_det, use_fp16, use_int8);

    std::ifstream ifs(list_path);
    if (!ifs.is_open()) {
        fprintf(stderr, "[Error] Cannot open list: %s\n", list_path);
        return -1;
    }
    std::vector<std::string> paths;
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) paths.push_back(line);
    }
    ifs.close();
    printf("[List] Total images: %zu\n", paths.size());

    std::string meta_path = std::string(out_dir) + "/meta.csv";
    FILE* fmeta = fopen(meta_path.c_str(), "w");
    FILE* f_fp16 = use_fp16 ? fopen((std::string(out_dir) + "/fp16_raw.bin").c_str(), "wb") : NULL;
    FILE* f_int8 = use_int8 ? fopen((std::string(out_dir) + "/int8_raw.bin").c_str(), "wb") : NULL;
    if (!fmeta) return -1;

    fprintf(fmeta, "idx,path,ok,img_w,img_h,det_score,fallback,bbox_x,bbox_y,bbox_w,bbox_h,raw_norm_fp16,raw_norm_int8,cos_fp16_int8,blur_lap_var,mean_luma,std_luma,dec_ms,det_ms,rec_fp16_ms,rec_int8_ms\n");

    std::vector<float> feat_fp16(FEATURE_DIM, 0.0f);
    std::vector<float> feat_int8(FEATURE_DIM, 0.0f);
    std::vector<float> zeros(FEATURE_DIM, 0.0f);
    unsigned char crop112[112 * 112 * 3];

    double t_all0 = now_ms();
    int ok_cnt = 0, fb1_cnt = 0, fb2_cnt = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        int w = 0, h = 0, c = 0;
        double t0 = now_ms();
        unsigned char* img = stbi_load(paths[i].c_str(), &w, &h, &c, 3);
        double dec_ms = now_ms() - t0;

        if (!img) {
            fprintf(fmeta, "%zu,%s,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,%.3f,0,0,0\n", i, paths[i].c_str(), dec_ms);
            if (f_fp16) fwrite(zeros.data(), sizeof(float), FEATURE_DIM, f_fp16);
            if (f_int8) fwrite(zeros.data(), sizeof(float), FEATURE_DIM, f_int8);
            continue;
        }

        face_box fbox = {{0, 0, 0, 0}, 0.0f};
        int fallback = 0;
        double det_ms = 0.0;
        if (use_det) {
            double td0 = now_ms();
            fbox = detect_face(ctx_det, img, w, h, &fallback);
            det_ms = now_ms() - td0;
        } else {
            float side = 0.45f * std::min(w, h);
            fbox.bbox = {(w - side) * 0.5f, (h - side) * 0.5f, side, side};
            fbox.score = 0.0f;
            fallback = 2;
        }
        if (fallback == 1) fb1_cnt++;
        else if (fallback == 2) fb2_cnt++;

        crop_face_112(img, w, h, fbox, crop112);
        stbi_image_free(img);

        float blur_var = 0.0f, mean_l = 0.0f, std_l = 0.0f;
        compute_crop_stats(crop112, &blur_var, &mean_l, &std_l);

        double rec16_ms = 0.0, rec8_ms = 0.0;
        float norm16 = 0.0f, norm8 = 0.0f, cos_16_8 = 0.0f;
        int rc = 0;
        if (use_fp16) {
            double tr0 = now_ms();
            rc = run_recog_raw(ctx_fp16, crop112, feat_fp16.data());
            rec16_ms = now_ms() - tr0;
            if (rc == 0) norm16 = vec_norm(feat_fp16.data(), FEATURE_DIM);
            else std::fill(feat_fp16.begin(), feat_fp16.end(), 0.0f);
            fwrite(feat_fp16.data(), sizeof(float), FEATURE_DIM, f_fp16);
        }
        if (use_int8) {
            double tr0 = now_ms();
            rc = run_recog_raw(ctx_int8, crop112, feat_int8.data());
            rec8_ms = now_ms() - tr0;
            if (rc == 0) norm8 = vec_norm(feat_int8.data(), FEATURE_DIM);
            else std::fill(feat_int8.begin(), feat_int8.end(), 0.0f);
            fwrite(feat_int8.data(), sizeof(float), FEATURE_DIM, f_int8);
        }
        if (use_fp16 && use_int8) {
            cos_16_8 = vec_cosine(feat_fp16.data(), feat_int8.data(), FEATURE_DIM);
        }
        ok_cnt++;

        fprintf(fmeta, "%zu,%s,1,%d,%d,%.5f,%d,%.2f,%.2f,%.2f,%.2f,%.5f,%.5f,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                i, paths[i].c_str(), w, h, fbox.score, fallback,
                fbox.bbox.x, fbox.bbox.y, fbox.bbox.w, fbox.bbox.h,
                norm16, norm8, cos_16_8, blur_var, mean_l, std_l,
                dec_ms, det_ms, rec16_ms, rec8_ms);

        if ((i + 1) % 500 == 0 || i + 1 == paths.size()) {
            double elapsed_s = (now_ms() - t_all0) / 1000.0;
            double rate = (i + 1) / std::max(0.001, elapsed_s);
            printf("[Progress] %zu/%zu ok=%d fb1=%d fb2=%d elapsed=%.1fs (%.2f img/s)\n",
                   i + 1, paths.size(), ok_cnt, fb1_cnt, fb2_cnt, elapsed_s, rate);
            fflush(stdout);
        }
    }

    fclose(fmeta);
    if (f_fp16) fclose(f_fp16);
    if (f_int8) fclose(f_int8);
    if (ctx_det) rknn_destroy(ctx_det);
    if (ctx_fp16) rknn_destroy(ctx_fp16);
    if (ctx_int8) rknn_destroy(ctx_int8);

    printf("[Done] Total %zu images, ok=%d, fb1(low_conf)=%d, fb2(center)=%d, time=%.2fs\n",
           paths.size(), ok_cnt, fb1_cnt, fb2_cnt, (now_ms() - t_all0) / 1000.0);
    return 0;
}
