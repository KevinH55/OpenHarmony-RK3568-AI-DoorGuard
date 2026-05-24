import onnx

def fix_shape(model_path, save_path):
    # 加载模型
    model = onnx.load(model_path)
    
    # 获取输入张量
    inputs = model.graph.input
    for input_tensor in inputs:
        # 找到第一个维度 (Batch Size)
        dim1 = input_tensor.type.tensor_type.shape.dim[0]
        # 如果是动态维度 (dim_param 或 None)，强制设为 1
        if dim1.HasField('dim_param') or dim1.dim_value == 0:
            print(f"--> Fixing dynamic shape for {input_tensor.name}...")
            dim1.dim_value = 1
            
    # 保存修复后的模型
    onnx.save(model, save_path)
    print(f"--> Done! Fixed model saved to {save_path}")

if __name__ == '__main__':
    fix_shape('resnet18_arcface.onnx', 'resnet18_arcface_fixed.onnx')
