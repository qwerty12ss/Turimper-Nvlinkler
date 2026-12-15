#!/usr/bin/env bash
# Keep the original H intact. Only the runtime is cloned, never model weights.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
src=$(realpath "${1:?Usage: build.sh BUILT_H NEW_H_STRICT}")
dst=$(realpath -m "${2:?Usage: build.sh BUILT_H NEW_H_STRICT}")
[[ -f "$src/hc75.so" && -f "$src/libdelta.so" && -f "$src/.build/libtree75.so" ]]
[[ ! -e "$src/repeat75.py" && ! -e "$dst" && ! -L "$dst" && "$dst/" != "$src/"* ]]
nvcc_bin=$(command -v nvcc)
toolkit=$(dirname "$(dirname "$(realpath "$nvcc_bin")")")
patch --batch --fuzz=0 --dry-run -d "$src" -p1 < "$here/prefill.patch"
mkdir "$dst"
cd "$dst"
cp -a "$src"/{.build,profiles,rev2,*.py,*.so,mix.json} .
printf '%s\n' "$dst/.build" > runtime
mkdir reference
cp "$src"/reference/{wide.py,gdn_conv.py} reference/
cp runtime reference/
patch --batch --fuzz=0 -p1 < "$here/prefill.patch"
cp "$here"/{repeat75.py,stable.cu} .
"$nvcc_bin" -std=c++17 -arch=sm_75 -O3 --shared -Xcompiler -fPIC \
    -I"$toolkit/include/cccl" stable.cu -o stable.so
python3 -m py_compile launch.py mixed.py repeat75.py \
    .build/site/vllm/model_executor/layers/fused_moe/experts/{fused_humming_moe,marlin_moe}.py \
    .build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
printf 'H-strict ready at %s\n' "$dst"
