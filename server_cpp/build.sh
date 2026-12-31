#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Auto-detect local aarch64 cross-compiler
GCC_PATH="aarch64-linux-gnu-g++"
if [ -x "$REPO_ROOT/toolchain_dir/bin/aarch64-linux-gnu-g++" ]; then
    GCC_PATH="$REPO_ROOT/toolchain_dir/bin/aarch64-linux-gnu-g++"
elif [ -x "$HOME/AI_Workspace/toolchain_dir/bin/aarch64-linux-gnu-g++" ]; then
    GCC_PATH="$HOME/AI_Workspace/toolchain_dir/bin/aarch64-linux-gnu-g++"
fi

GLIBC_LIBS_PATH="$REPO_ROOT/glibc_libs"
TARGET="${1:-v4}"

build_one() {
    local src="$1"
    local out="$2"
    echo "=================================================="
    echo "[Build] Source   : $src"
    echo "[Build] Output   : $out"
    echo "[Build] Compiler : $GCC_PATH"
    echo "[Build] Libs     : $GLIBC_LIBS_PATH"
    echo "=================================================="
    "$GCC_PATH" "$SCRIPT_DIR/$src" \
        -O3 -std=c++14 \
        -I "$GLIBC_LIBS_PATH" \
        -I "$SCRIPT_DIR" \
        -L "$GLIBC_LIBS_PATH" \
        -lrknnrt -lstdc++ -lm -lpthread -ldl \
        -Wl,-rpath=/data/rknn_env/glibc_libs \
        -o "$SCRIPT_DIR/$out"
    ls -lh "$SCRIPT_DIR/$out"
}

case "$TARGET" in
    v2)
        build_one "face_server_v2.cpp" "face_server_v2"
        ;;
    v3)
        build_one "face_server_v3.cpp" "face_server"
        ;;
    v4)
        build_one "face_server_v4.cpp" "face_server"
        ;;
    all)
        build_one "face_server_v2.cpp" "face_server_v2"
        build_one "face_server_v3.cpp" "face_server_v3"
        build_one "face_server_v4.cpp" "face_server_v4"
        ;;
    *)
        echo "Usage: $0 [v2|v3|v4|all] (default: v4 -> face_server)"
        exit 1
        ;;
esac

echo "[Success] Cross-compilation finished."
