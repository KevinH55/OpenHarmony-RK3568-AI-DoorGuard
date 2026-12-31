#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GCC_PATH="aarch64-linux-gnu-g++"
if [ -x "$REPO_ROOT/toolchain_dir/bin/aarch64-linux-gnu-g++" ]; then
    GCC_PATH="$REPO_ROOT/toolchain_dir/bin/aarch64-linux-gnu-g++"
elif [ -x "$HOME/AI_Workspace/toolchain_dir/bin/aarch64-linux-gnu-g++" ]; then
    GCC_PATH="$HOME/AI_Workspace/toolchain_dir/bin/aarch64-linux-gnu-g++"
fi

GLIBC_LIBS="$REPO_ROOT/glibc_libs"
STB_INC="$REPO_ROOT/server_cpp"

echo "[Build] Compiler : $GCC_PATH"
echo "[Build] RKNN Lib : $GLIBC_LIBS"

# 1. RK3568 NPU batch feature extractor (RetinaFace INT8 + FP16/INT8 unnormalized embeddings)
"$GCC_PATH" -O3 -std=c++14 \
    "$SCRIPT_DIR/prml_feat_dump.cpp" \
    -I"$GLIBC_LIBS" \
    -I"$STB_INC" \
    -L"$GLIBC_LIBS" \
    -lrknnrt -lm -lpthread -ldl \
    -Wl,-rpath=/data/rknn_env/glibc_libs \
    -o "$SCRIPT_DIR/prml_feat_dump"

# 2. RK3568 Cortex-A55 microsecond edge benchmark & VB-tLDS numerical parity verifier
"$GCC_PATH" -O3 -std=c++14 \
    "$SCRIPT_DIR/prml_infer_bench.cpp" \
    -lm -lpthread \
    -Wl,-rpath=/data/rknn_env/glibc_libs \
    -o "$SCRIPT_DIR/prml_infer_bench"

ls -lh "$SCRIPT_DIR/prml_feat_dump" "$SCRIPT_DIR/prml_infer_bench"
echo "[Success] Built prml_feat_dump and prml_infer_bench"
