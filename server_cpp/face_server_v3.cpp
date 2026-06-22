#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>       // UDS 头文件
#include <sys/mman.h>     // mmap 头文件
#include <sys/stat.h>
#include <dirent.h>
#include <vector>
#include <iostream>
#include <algorithm>
#include <map>
#include <cmath>
#include <sys/time.h>
#include <fcntl.h>
#include <arpa/inet.h>

#include "rknn_api.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

// --- 配置 ---
#define SOCKET_PATH "/data/app/el2/100/base/com.example.facerecapp/files/face_server.sock"
#define FACE_DB_DIR "/data/rknn_env/faces/"
#define DETECT_MODEL_PATH "retinaface_320_int8.rknn"
#define RECOG_MODEL_PATH "mobilefacenet_int8.rknn"

#define OBJ_THRESH 0.7f     
#define NMS_THRESH 0.4f     
#define RECOG_THRESHOLD 0.55f 
#define DETECT_INPUT_SIZE 320
#define FEATURE_DIM 512

typedef struct { float x, y, w, h; } box;
typedef struct { box bbox; float score; float landmarks[10]; } face_box;

rknn_context ctx_detect = 0, ctx_recog = 0;
std::map<std::string, std::vector<float>> face_database;

// ================= 基础函数 =================

static double get_current_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

float iou(box a, box b) {
    float area_a = a.w * a.h;
    float area_b = b.w * b.h;
    float inter_x1 = std::max(a.x, b.x);
    float inter_y1 = std::max(a.y, b.y);
    float inter_x2 = std::min(a.x + a.w, b.x + b.w);
    float inter_y2 = std::min(a.y + a.h, b.y + b.h);
    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;
    if (area_a + area_b - inter_area <= 0) return 0;
    return inter_area / (area_a + area_b - inter_area);
}

void l2_normalize(float* v, int len) {
    float norm = 0.0f;
    for (int i = 0; i < len; ++i) norm += v[i] * v[i];
    norm = sqrtf(norm) + 1e-10f;
    for (int i = 0; i < len; ++i) v[i] /= norm;
}

float calculate_similarity(float* v1, float* v2) {
    float dot = 0.0f;
    for (int i = 0; i < FEATURE_DIM; ++i) dot += v1[i] * v2[i];
    return dot;
}

// ================= 检测逻辑 =================

face_box detect_largest_face(unsigned char* img_data, int width, int height) {
    face_box largest_box = {{0,0,0,0}, 0.0f};
    
    // 1. Letterbox 逻辑
    float scale = std::min(320.0f / width, 320.0f / height);
    int nw = (int)(width * scale), nh = (int)(height * scale);
    int dx = (320 - nw) / 2, dy = (320 - nh) / 2;

    unsigned char* input_buf = (unsigned char*)calloc(320 * 320 * 3, 1);
    unsigned char* resized_img = (unsigned char*)malloc(nw * nh * 3);
    stbir_resize_uint8(img_data, width, height, 0, resized_img, nw, nh, 0, 3);
    for(int i = 0; i < nh; i++) memcpy(input_buf + ((i + dy) * 320 + dx) * 3, resized_img + i * nw * 3, nw * 3);
    free(resized_img);

    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0; inputs[0].type = RKNN_TENSOR_UINT8; inputs[0].size = 320*320*3;
    inputs[0].fmt = RKNN_TENSOR_NHWC; inputs[0].buf = input_buf;
    
    // 在给检测模型输入前，将 RGB 翻转为 BGR
    for (int i = 0; i < 320 * 320; i++) {
        unsigned char r = input_buf[i * 3 + 0];
        unsigned char g = input_buf[i * 3 + 1];
        unsigned char b = input_buf[i * 3 + 2];
        input_buf[i * 3 + 0] = b; // R 和 B 交换
        input_buf[i * 3 + 1] = g;
        input_buf[i * 3 + 2] = r;
    }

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
            int grid_w = 320 / strides[i], grid_h = 320 / strides[i];
            for (int y = 0; y < grid_h; ++y) {
                for (int x = 0; x < grid_w; ++x) {
                    for (int a = 0; a < 2; ++a) {
                        float score = p_conf[anchor_idx * 2 + 1];
                        if (score > OBJ_THRESH) {
                            float cx = (x + 0.5f) * strides[i] / 320.0f;
                            float cy = (y + 0.5f) * strides[i] / 320.0f;
                            float s_kx = anchor_min_sizes[i][a] / 320.0f;
                            float s_ky = anchor_min_sizes[i][a] / 320.0f;

                            float pred_cx = cx + p_loc[anchor_idx * 4 + 0] * variance[0] * s_kx;
                            float pred_cy = cy + p_loc[anchor_idx * 4 + 1] * variance[0] * s_ky;
                            float pred_w  = s_kx * expf(p_loc[anchor_idx * 4 + 2] * variance[1]);
                            float pred_h  = s_ky * expf(p_loc[anchor_idx * 4 + 3] * variance[1]);

                            face_box b;
                            b.score = score;
                            b.bbox.x = pred_cx - pred_w / 2.0f;
                            b.bbox.y = pred_cy - pred_h / 2.0f;
                            b.bbox.w = pred_w; b.bbox.h = pred_h;
                            boxes.push_back(b);
                        }
                        anchor_idx++;
                    }
                }
            }
        }

        // NMS 和最大脸筛选
        std::sort(boxes.begin(), boxes.end(), [](face_box a, face_box b) { return a.score > b.score; });
        for (size_t i = 0; i < boxes.size(); i++) {
            if (boxes[i].score < 0.001f) continue;
            for (size_t j = i + 1; j < boxes.size(); j++) {
                if (boxes[j].score > 0.001f && iou(boxes[i].bbox, boxes[j].bbox) > NMS_THRESH) boxes[j].score = 0;
            }
        }

        float max_area = 0;
        for (size_t i = 0; i < boxes.size(); i++) {
            if (boxes[i].score < OBJ_THRESH) continue;
            // 关键映射：从 320x320 还原到原图
            float rx = (boxes[i].bbox.x * 320.0f - dx) / scale;
            float ry = (boxes[i].bbox.y * 320.0f - dy) / scale;
            float rw = (boxes[i].bbox.w * 320.0f) / scale;
            float rh = (boxes[i].bbox.h * 320.0f) / scale;
            
            if (rw * rh > max_area) {
                max_area = rw * rh;
		largest_box.bbox.x = rx;
		largest_box.bbox.y = ry;
		largest_box.bbox.w = rw;
		largest_box.bbox.h = rh;
                largest_box.score = boxes[i].score;
            }
        }
    }
    rknn_outputs_release(ctx_detect, 3, outputs);
    free(input_buf);
    return largest_box;
}

// ================= 特征提取(RGB+Padding) =================

int extract_feature(unsigned char* img_data, int img_w, int img_h, face_box box, float* out_feat) {
    //1.计算人脸中心 
    float cx = box.bbox.x + box.bbox.w / 2.0f;
    float cy = box.bbox.y + box.bbox.h / 2.0f;

    //2.扩充比例为1.4
    float scale = 1.4f;
    float side_length = std::max(box.bbox.w, box.bbox.h) * scale;

    //3.计算裁剪区域
    int crop_w = (int)side_length;
    int crop_h = (int)side_length;
    int x1 = (int)(cx - side_length/2.0f);
    int y1 = (int)(cy - side_length/2.0f);
    
    //4.安全裁剪与Padding
    
    unsigned char* crop_buf = (unsigned char*)calloc(crop_w * crop_h * 3, 1); // calloc 初始化为 0 (黑色
    
    //计算原图与裁剪框的交集
    int src_x1 = std::max(0,x1);
    int src_y1 = std::max(0,y1);
    int src_x2 = std::min(img_w, x1 + crop_w);
    int src_y2 = std::min(img_h, y1 + crop_h);

    int copy_w = src_x2 - src_x1;
    int copy_h = src_y2 - src_y1;

    // 如果有交集，则拷贝图像
    if (copy_w > 0 && copy_h > 0) {
        // 计算在 crop_buf 中的偏移量
        int dst_x = src_x1 - x1;
        int dst_y = src_y1 - y1;

        for (int i = 0; i < copy_h; i++) {
            memcpy(
                crop_buf + ((dst_y + i) * crop_w + dst_x) * 3, // 目标位置
                img_data + ((src_y1 + i) * img_w + src_x1) * 3, // 源位置
                copy_w * 3
            );
        }
    }
    
    //Resize到112x112
    unsigned char* resized_buf = (unsigned char*)malloc(112 * 112 * 3);
    stbir_resize_uint8(crop_buf, crop_w, crop_h, 0, resized_buf, 112, 112, 0, 3);
    free(crop_buf);

    // 6.BGR 转换逻辑，如果模型时BGR则启用这一段
    /*
    for (int i = 0; i < 112 * 112; i++) {
            unsigned char r = resized_buf[i * 3 + 0]; // 原图是 RGB
	    unsigned char g = resized_buf[i * 3 + 1];
    	    unsigned char b = resized_buf[i * 3 + 2];
    		
    	    // 变成 BGR
    	    resized_buf[i * 3 + 0] = b; 
    	    resized_buf[i * 3 + 1] = g; 
    	    resized_buf[i * 3 + 2] = r; 
    }*/

    //7.RKNN推理
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8; 
    inputs[0].size = 112*112*3;
    inputs[0].fmt = RKNN_TENSOR_NHWC; 
    inputs[0].buf = resized_buf;

    rknn_inputs_set(ctx_recog, 1, inputs);
    rknn_run(ctx_recog, NULL);

    rknn_output outputs[1];
    memset(outputs, 0, sizeof(outputs));
    outputs[0].want_float = 1;
    rknn_outputs_get(ctx_recog, 1, outputs, NULL);

    //8.拷贝特征并归一化
    memcpy(out_feat, outputs[0].buf, FEATURE_DIM * sizeof(float));
    l2_normalize(out_feat, FEATURE_DIM);

    rknn_outputs_release(ctx_recog, 1, outputs);
    free(resized_buf);
    return 0;
}

// ================= 系统管理与主循环 =================

int load_model(const char* path, rknn_context* ctx) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    int len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void *data = malloc(len);
    fread(data, 1, len, fp);
    fclose(fp);
    int ret = rknn_init(ctx, data, len, 0, NULL);
    free(data);
    return ret;
}

void load_face_db() {
    face_database.clear();
    mkdir(FACE_DB_DIR, 0777);
    DIR *dir = opendir(FACE_DB_DIR);
    if (!dir) return;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strstr(entry->d_name, ".bin")) {
            std::string name = entry->d_name;
            name = name.substr(0, name.find(".bin"));
            std::vector<float> feat(FEATURE_DIM);
            FILE *f = fopen((std::string(FACE_DB_DIR) + entry->d_name).c_str(), "rb");
            if(f) { fread(feat.data(), sizeof(float), FEATURE_DIM, f); fclose(f);
                face_database[name] = feat; printf("[DB] 加载: %s\n", name.c_str()); }
        }
    }
    closedir(dir);
}

// --- 接收 FD 的核心函数 ---
int receive_fd(int socket, int* img_size) {
    struct msghdr msg = {0};
    uint32_t size_buf = 0;
    struct iovec io = { .iov_base = &size_buf, .iov_len = sizeof(size_buf) };
    
    union {
        struct cmsghdr cm;
        char control[CMSG_SPACE(sizeof(int))];
    } control_un;

    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = control_un.control;
    msg.msg_controllen = sizeof(control_un.control);

    ssize_t n = recvmsg(socket, &msg, 0);
    if (n <= 0) return -1;
    
    *img_size = (int)ntohl(size_buf); // 获取图片大小

    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    if (cmsg && cmsg->cmsg_len == CMSG_LEN(sizeof(int))) {
        return *(int *)CMSG_DATA(cmsg); // 返回传过来的 FD
    }
    return -1;
}

int main() {
    // 1. 初始化推理模型
    if (load_model(DETECT_MODEL_PATH, &ctx_detect) < 0 || load_model(RECOG_MODEL_PATH, &ctx_recog) < 0) return -1;
    load_face_db();

    // 2. 初始化 Unix Domain Socket
    int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, SOCKET_PATH, sizeof(addr.sun_path) - 1);
    
    unlink(SOCKET_PATH);
    if (bind(server_fd, (struct sockaddr *)&addr, sizeof(addr)) == -1) {
        perror("Bind failed");
        return -1;
    }
    chmod(SOCKET_PATH, 0777);
    listen(server_fd, 5);

    printf("\n--- 零拷贝人脸识别引擎启动 [UDS] ---\n");

    while(1) {
        int client_fd = accept(server_fd, NULL, NULL);
        if (client_fd < 0) continue;

        double t_total_start = get_current_time(); // 

        int img_size = 0;
        int shm_fd = receive_fd(client_fd, &img_size); // 1. 拿到 FD

        if (shm_fd > 0 && img_size > 0) {
            // 2. 直接 mmap 共享内存，零拷贝读取
            unsigned char* mmap_ptr = (unsigned char*)mmap(NULL, img_size, PROT_READ, MAP_SHARED, shm_fd, 0);
            
            if (mmap_ptr != MAP_FAILED) {
                // 3. 图片解码
                double t_decode_start = get_current_time();
                int w, h, c;
                unsigned char* img = stbi_load_from_memory(mmap_ptr, img_size, &w, &h, &c, 3);
                double t_decode_end = get_current_time();
                
                if (img) {
                    // 4. 人脸检测
                    double t_detect_start = get_current_time();
                    face_box fb = detect_largest_face(img, w, h); 
                    double t_detect_end = get_current_time();

                    char response[256] = "{\"status\":\"no_face\"}";
                    
                    if(fb.score > OBJ_THRESH) {
                        // 5. 特征提取
                        double t_recog_start = get_current_time();
                        float current_feat[FEATURE_DIM];
                        extract_feature(img, w, h, fb, current_feat);
                        double t_recog_end = get_current_time();

                        // 6. 数据库对比
                        double t_search_start = get_current_time();
                        float max_sim = 0; std::string best_name = "Unknown";
                        for (auto const& item : face_database) {
                            float sim = calculate_similarity(current_feat, (float*)item.second.data());
                            if (sim > max_sim) { max_sim = sim; best_name = item.first; }
                        }
                        double t_search_end = get_current_time();

                        // 打印性能报告
                        printf("\n======= 性能分析报告 =======");
                        printf("\n[图片解码]: %.2f ms", t_decode_end - t_decode_start);
                        printf("\n[人脸检测]: %.2f ms", t_detect_end - t_detect_start);
                        printf("\n[特征提取]: %.2f ms", t_recog_end - t_recog_start);
                        printf("\n[比对搜索]: %.2f ms", t_search_end - t_search_start);
                        printf("\n[端到端总计]: %.2f ms", t_search_end - t_total_start);
                        printf("\n==========================\n");

                        // 7. 发送结果
                        if (max_sim > RECOG_THRESHOLD) {
                        // 诊断日志：打印识别成功信息
                            printf("[识别成功] 匹配人员: %s, 相似度: %.4f (大于阈值 %.2f)\n", 
                                best_name.c_str(), max_sim, RECOG_THRESHOLD);
                    
                            snprintf(response, 256, "{\"status\":\"success\", \"name\":\"%s\", \"sim\":%.2f}", best_name.c_str(), max_sim);
                        } else {
                            static int user_count = face_database.size();
                            char new_name[64];
                            snprintf(new_name, sizeof(new_name), "User_%d", ++user_count);
                    
                            // 诊断日志：打印相似度过低，开始自动注册
                            printf("[比对失败] 最大相似度仅为 %.4f (低于阈值 %.2f)，开始自动录入为 %s...\n", 
                                max_sim, RECOG_THRESHOLD, new_name);

                            char path[256]; 
                            snprintf(path, sizeof(path), "%s%s.bin", FACE_DB_DIR, new_name);
                            FILE *f = fopen(path, "wb");
                            if (f) { 
                                fwrite(current_feat, sizeof(float), FEATURE_DIM, f); 
                                fclose(f); 
                                printf("[底库更新] 成功将特征文件写入本地硬盘: %s\n", path);
                        
                                // 重新加载底库，将新注册的人脸放进内存
                                load_face_db(); 
                            } else {
                                printf("[底库错误] 无法写入特征文件 %s！请确保 %s 文件夹存在且拥有 root 读写权限！\n", path, FACE_DB_DIR);
                            }
                    
                            snprintf(response, 256, "{\"status\":\"success\", \"name\":\"%s(Reg)\", \"sim\":1.0}", new_name);
                        }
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