#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${PRML_DATA_DIR:-$SCRIPT_DIR/../data}"
OUT="$DATA_DIR/board1000"
mkdir -p "$OUT"

hdc shell '
mkdir -p /data/rknn_env/prml_out/board1000
rm -f /data/rknn_env/prml_out/board1000_list.txt
for i in $(seq 1 500); do
    echo "/data/rknn_env/lfw_test/positive_pairs/p${i}_a.jpg" >> /data/rknn_env/prml_out/board1000_list.txt
    echo "/data/rknn_env/lfw_test/positive_pairs/p${i}_b.jpg" >> /data/rknn_env/prml_out/board1000_list.txt
done
for i in $(seq 1 500); do
    echo "/data/rknn_env/lfw_test/negative_pairs/n${i}_a.jpg" >> /data/rknn_env/prml_out/board1000_list.txt
    echo "/data/rknn_env/lfw_test/negative_pairs/n${i}_b.jpg" >> /data/rknn_env/prml_out/board1000_list.txt
done
wc -l /data/rknn_env/prml_out/board1000_list.txt
cd /data/rknn_env && ./run_glibc.sh ./prml_feat_dump retinaface_320_int8.rknn mobilefacenet.rknn mobilefacenet_int8.rknn /data/rknn_env/prml_out/board1000_list.txt /data/rknn_env/prml_out/board1000
'

hdc file recv /data/rknn_env/prml_out/board1000/meta.csv "$OUT/meta.csv"
hdc file recv /data/rknn_env/prml_out/board1000/fp16_raw.bin "$OUT/fp16_raw.bin"
hdc file recv /data/rknn_env/prml_out/board1000/int8_raw.bin "$OUT/int8_raw.bin"
ls -lh "$OUT"
