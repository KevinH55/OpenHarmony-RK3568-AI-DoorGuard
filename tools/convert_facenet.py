import os
import onnx  # <--- 导入 onnx
from rknn.api import RKNN

# ==============================================
# 加上同样的猴子补丁
if not hasattr(onnx, '_serialize'):
    def _serialize(model):
        return model.SerializeToString()
    onnx._serialize = _serialize
    print("--> Patching onnx._serialize success!")
# ==============================================

# --- 配置 ---
ONNX_MODEL = 'resnet18_arcface_fixed.onnx'
RKNN_MODEL = 'mobilefacenet_int8.rknn'
PLATFORM   = 'rk3568'

if __name__ == '__main__':
    if not os.path.exists(ONNX_MODEL):
        print(f'Error: {ONNX_MODEL} not found!')
        exit(-1)

    rknn = RKNN()

    # 1. 配置
    print('--> Config')
    rknn.config(mean_values=[[127.5, 127.5, 127.5]], 
                std_values=[[128.0, 128.0, 128.0]], 
                target_platform=PLATFORM)

    # 2. 加载
    print('--> Loading model')
    ret = rknn.load_onnx(model=ONNX_MODEL)
    if ret != 0:
        print('Load model failed!')
        exit(ret)

    # 3. 构建
    print('--> Building model')
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt') #声明开启量化并指定数据库
    if ret != 0:
        print('Build model failed!')
        exit(ret)

    # 4. 导出
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)

    print(f'Done! Model saved to {RKNN_MODEL}')
