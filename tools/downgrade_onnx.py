import onnx

# 原始文件名
INPUT_MODEL = "RetinaFace_mobile320.onnx"
# 修复后的文件名
OUTPUT_MODEL = "RetinaFace_mobile320_fixed.onnx"

print(f"Loading {INPUT_MODEL}...")
model = onnx.load(INPUT_MODEL)

print(f"Current IR Version: {model.ir_version}")

# --- 强制降级 ---
# IR Version 7 对应 ONNX 1.7.0 左右，兼容性极好
model.ir_version = 7
print(f"New IR Version: {model.ir_version}")

print(f"Saving to {OUTPUT_MODEL}...")
onnx.save(model, OUTPUT_MODEL)
print("Done!")