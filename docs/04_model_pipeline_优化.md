 `docs/04_model_pipeline_优化.md`
> **作用**：记录从 ONNX 模型转换、IR 版本降级、解决 “0.99 特征坍缩” 的数学对齐方法，以及 C++ 后处理算法（NMS、余弦相似度、边缘裁剪扩充 padding）的底层实现。

# 第四部分：AI 模型编译流水线与 C++ 推理引擎开发

本项目采用人脸应用经典的 **“检测 (RetinaFace) + 识别 (ResNet-18 ArcFace)”** 两阶段级联推理流水线，不依赖任何如 OpenCV 这样庞大的第三方库，完全使用轻量级 C++ 底层算子实现后处理及图像预处理。

---

## 1. 自动化模型转换流水线 (Model Compilation Pipeline)

针对旧版 **RKNN-Toolkit2 v1.4.0** 在解析现代深度学习模型时暴露出的算子与版本兼容性断层，本项目构建了包含三个阶段的自动化转换流水线：

```mermaid
graph TD
    A[原始 ONNX 模型] --> B[1. fix_onnx_shape.py <br> 固化动态尺寸]
    B --> C[2. downgrade_onnx.py <br> IR 协议降级 10 -> 7]
    C --> D[3. convert_facenet.py <br> 算子固化 / 注入 Monkey Patch]
    D --> E[最终 RKNPU 专有 .rknn 格式模型]
```

### 1.1 动态输入维度固化
由于硬件加速限制，RKNPU 在模型编译时不支持 `None` (Dynamic Batch Size)。通过 Python `onnx` 库加载模型后，定位第一个输入张量的 Shape，将其硬编码绑定为 `1`。

### 1.2 IR 协议版本降级
RKNN Toolkit2 v1.4.0 仅支持 `IR Version <= 7` 规格。脚本自动提取 ONNX 序列化数据并强制修改对应的 `ir_version = 7`。

### 1.3 解决 “onnx 缺少 _serialize” 的猴子补丁 (Monkey Patch)
在转换脚本中加入动态拦截机制，解决高低版本 ONNX 库的方法冲突：
```python
import onnx
if not hasattr(onnx, '_serialize'):
    def _serialize(model): 
        return model.SerializeToString()
    onnx._serialize = _serialize
```

### 1.4 解决“所有人相似度均为 0.99”的特征坍缩
* **原因分析**：在开发调试初期，无论传入谁的人脸照片，系统计算的余弦相似度均恒定在 0.99 以上，失去了面部区分度。这是由于 NPU 在接收原生的 `UINT8 [0, 255]` 像素数据时，因数值过大导致深层卷积网络神经元直接过饱和，从而坍缩为固定输出。
* **物理固化方案**：在 `convert_facenet.py` 的模型转换配置（`rknn.config`）中，显式声明均值消减与归一化矩阵：
  ```python
  # 将归一化机制直接固化进 NPU 的硬件加速器中，免去了 CPU 层的高额浮点计算
  rknn.config(mean_values=[[127.5, 127.5, 127.5]], std_values=[[128.0, 128.0, 128.0]])
  ```

---

## 2. 基于 C++ 的轻量化 AI 推理引擎实现

为了在嵌入式平台上追求高效率，弃用了臃肿的 OpenCV，采用单头文件静态图像处理库 **`stb_image.h`**。

### 2.1 图像等比例缩放 (Letterbox 映射)
在 RetinaFace 检测前，为了避免非等比例直接缩放（Resize）造成的人脸非线性拉伸，手动实现 Letterbox 填充。在 320x320 画面外围自动扩充黑色 Padding，并精确记录偏移参数以用于后续后处理反向映射。

### 2.2 坐标回归解码与 NMS (非极大值抑制)
由于没有第三方库的支持，手动用 C++ 实现了坐标框 IOU 重合计算，并基于非极大值抑制（NMS）逻辑滤除多余重叠框，提取最高分的人脸区域。

### 2.3 面部裁剪扩展与全黑 Padding 贴图
* **问题**：当人脸运动至画面边缘时，1.4倍扩边裁剪会导致计算框越界，进而导致内存段错误（Segmentation Fault）。
* **解决**：分配一个全黑的 `112x112` 图像块，利用 `std::max` 截断越界像素，将截取到的有效面部贴入中心位置，其余部分用零像素值（全黑）填充，解决了越界崩溃并极大提高了侧面边缘场景下的识别率。

### 2.4 数学对齐：L2 范数归一化与余弦相似度计算
计算 ArcFace 模型输出的 512 维特征向量，将其投影至单位球面上：

$$v'_{i} = \frac{v_i}{\sqrt{\sum_{j=1}^{512} v_j^2 + \epsilon}}$$

在 C++ 中通过向量点积（Dot Product）快速获得两张人脸特征的余弦夹角：
```cpp
float calculate_similarity(float *feat1, float *feat2, int dim) {
    float dot_product = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot_product += feat1[i] * feat2[i]; // L2 归一化后，点积即为余弦相似度
    }
    return dot_product;
}
```
当计算出的相似度大于判定阈值时，即识别成功。
```

---