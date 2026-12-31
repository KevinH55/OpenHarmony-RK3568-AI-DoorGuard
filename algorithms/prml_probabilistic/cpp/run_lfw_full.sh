#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${PRML_DATA_DIR:-$SCRIPT_DIR/../data}"
PREP="$DATA_DIR/lfw_prep"
OUT_CLEAN="$DATA_DIR/lfw_clean"
OUT_DEG="$DATA_DIR/lfw_deg"
mkdir -p "$OUT_CLEAN" "$OUT_DEG"

echo "=== 1. Transfer prepared LFW tars & lists to RK3568 ==="
hdc file send "$PREP/lfw_clean_8606.tar" /data/rknn_env/lfw_clean_8606.tar
hdc file send "$PREP/clean_list_board.txt" /data/rknn_env/clean_list_board.txt
hdc file send "$PREP/lfw_deg.tar" /data/rknn_env/lfw_deg.tar
hdc file send "$PREP/deg_list_board.txt" /data/rknn_env/deg_list_board.txt

echo "=== 2. Extract tars on board ==="
hdc shell '
rm -rf /data/rknn_env/lfw_clean /data/rknn_env/lfw_deg /data/rknn_env/prml_out/clean /data/rknn_env/prml_out/deg
mkdir -p /data/rknn_env/lfw_clean /data/rknn_env/lfw_deg /data/rknn_env/prml_out/clean /data/rknn_env/prml_out/deg
tar -xf /data/rknn_env/lfw_clean_8606.tar -C /data/rknn_env/lfw_clean
tar -xf /data/rknn_env/lfw_deg.tar -C /data/rknn_env/lfw_deg
wc -l /data/rknn_env/clean_list_board.txt /data/rknn_env/deg_list_board.txt
'

echo "=== 3. Run RK3568 NPU feature extraction: CLEAN 8,606 (det + FP16 + INT8) ==="
hdc shell 'cd /data/rknn_env && ./run_glibc.sh ./prml_feat_dump retinaface_320_int8.rknn mobilefacenet.rknn mobilefacenet_int8.rknn /data/rknn_env/clean_list_board.txt /data/rknn_env/prml_out/clean'

echo "=== 4. Pull CLEAN outputs ==="
hdc file recv /data/rknn_env/prml_out/clean/meta.csv "$OUT_CLEAN/meta.csv"
hdc file recv /data/rknn_env/prml_out/clean/fp16_raw.bin "$OUT_CLEAN/fp16_raw.bin"
hdc file recv /data/rknn_env/prml_out/clean/int8_raw.bin "$OUT_CLEAN/int8_raw.bin"
ls -lh "$OUT_CLEAN"

echo "=== 5. Run RK3568 NPU feature extraction: DEGRADED 7,485 (det + INT8) ==="
hdc shell 'cd /data/rknn_env && ./run_glibc.sh ./prml_feat_dump retinaface_320_int8.rknn none mobilefacenet_int8.rknn /data/rknn_env/deg_list_board.txt /data/rknn_env/prml_out/deg'

echo "=== 6. Pull DEGRADED outputs ==="
hdc file recv /data/rknn_env/prml_out/deg/meta.csv "$OUT_DEG/meta.csv"
hdc file recv /data/rknn_env/prml_out/deg/int8_raw.bin "$OUT_DEG/int8_raw.bin"
ls -lh "$OUT_DEG"

echo "=== 7. Cleanup temporary archives on board ==="
hdc shell 'rm -f /data/rknn_env/lfw_clean_8606.tar /data/rknn_env/lfw_deg.tar'
echo "ALL_DONE"
