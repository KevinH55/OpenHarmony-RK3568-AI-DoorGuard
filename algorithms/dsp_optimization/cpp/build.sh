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
OUT_BIN="$SCRIPT_DIR/dsp_board_eval"

echo "[Build] Compiler : $GCC_PATH"
echo "[Build] RKNN Lib : $GLIBC_LIBS"
echo "[Build] Headers  : $STB_INC"

"$GCC_PATH" -O3 -std=c++14 \
    "$SCRIPT_DIR/dsp_board_eval.cpp" \
    -I"$GLIBC_LIBS" \
    -I"$STB_INC" \
    -L"$GLIBC_LIBS" \
    -lrknnrt -lstdc++ -lm -lpthread -ldl \
    -Wl,-rpath=/data/rknn_env/glibc_libs \
    -o "$OUT_BIN"

ls -lh "$OUT_BIN"
echo "[Success] Built $OUT_BIN"
