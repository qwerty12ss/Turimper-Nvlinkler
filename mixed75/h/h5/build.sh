#!/usr/bin/env bash
# Build the H5 + APC runtime in a fresh directory. No checkpoint is copied.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
src=$(realpath "${1:?Usage: build.sh BUILT_H_STRICT NEW_H5 WEICJ_QSA_CU}")
dst=$(realpath -m "${2:?Missing destination}")
qsa=$(realpath "${3:?Missing pinned qsa_sm75_paged.cu}")
[[ ! -e "$dst" && ! -L "$dst" && "$dst/" != "$src/"* ]]
[[ -f "$src/stable.so" && -f "$src/hc75.so" && -f "$src/libdelta.so" && -f "$src/.build/libtree75.so" ]]
nvcc_bin=${NVCC:-$(command -v nvcc)}
toolkit=$(dirname "$(dirname "$(realpath "$nvcc_bin")")")
py=${PYTHON:-python3}
site=$("$py" -c 'from pathlib import Path; import importlib.util; print(Path(importlib.util.find_spec("torch").origin).resolve().parent)')
inc=$("$py" -c 'import sysconfig;print(sysconfig.get_path("include"))')
[[ -f "$inc/Python.h" && -f "$site/include/torch/extension.h" ]]
mkdir "$dst"
cd "$dst"
cp -a "$src"/{.build,profiles,rev2,*.py,*.so,mix.json} .
mkdir reference
cp "$src"/reference/{wide.py,gdn_conv.py} reference/
printf '%s\n' "$dst/.build" > runtime
cp runtime reference/
cp "$qsa" qsa_sm75_paged.cu
cp "$here/route75.cu" .
sha256sum -c "$here/sources.sha256"
patch --batch --fuzz=0 -p1 --dry-run < "$here/h5.patch"
patch --batch --fuzz=0 -p1 < "$here/h5.patch"
mv qsa_sm75_paged.cu qsa_h.cu
ops=.build/site/vllm/models/qwen4_exp/nvidia/ops
name=qwen4_sm75_qsa_paged
flags=(-arch=sm_75 -O3 -Xcompiler -fPIC --shared --cudart=shared -Xptxas=-v
       -L"$toolkit/lib64" -L"$toolkit/lib")
if [[ -f "$toolkit/lib/libcudart.so.13" && ! -f "$toolkit/lib/libcudart.so" ]]; then
    mkdir .h5-link
    ln -s "$toolkit/lib/libcudart.so.13" .h5-link/libcudart.so
    flags+=(-L"$dst/.h5-link")
fi
"$nvcc_bin" "${flags[@]}" -std=c++17 route75.cu -o route75.so
# Match weicj post4 flags and the C++ ABI of the pinned PyTorch package.
"$nvcc_bin" "${flags[@]}" --use_fast_math -std=c++20 --expt-relaxed-constexpr \
    -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_EXTENSION_NAME="$name" -DTORCH_API_INCLUDE_EXTENSION_H \
    -I"$site/include" -I"$site/include/torch/csrc/api/include" -I"$inc" \
    -L"$site/lib" qsa_h.cu -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python \
    -o "$name.so"
mv "$name.so" "$ops/"
"$py" -m py_compile launch.py mixed.py rev2/cache_pool.py "$ops/qsa_sm75_paged.py" \
    .build/site/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py
printf 'H5 + APC ready at %s\n' "$dst"
