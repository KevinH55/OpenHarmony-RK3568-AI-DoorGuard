#!/bin/sh
export LD_LIBRARY_PATH=/data/rknn_env/glibc_libs:$LD_LIBRARY_PATH
# 显式调用 Glibc Loader 运行程序
exec /data/rknn_env/glibc_libs/ld-linux-aarch64.so.1 "$@"
#
