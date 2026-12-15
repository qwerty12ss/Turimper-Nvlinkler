#!/usr/bin/env bash
# Build the serving delta in a new directory. No model or service is changed.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
src=$(realpath "${1:?Usage: build.sh WORKING_H5 NEW_H9}")
dst=$(realpath -m "${2:?Missing destination}")
[[ "$dst/" != "$src/"* && ! -e "$dst" && ! -L "$dst" ]]
for file in stable.so hc75.so libdelta.so libmixed2.so route75.so .build/libtree75.so .build/site/vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so; do
    test -s "$src/$file"
done
(cd "$src" && sha256sum -c "$here/sources.sha256" && patch --batch --fuzz=0 -p1 --dry-run < "$here/h9.patch")
(cd "$here" && sha256sum -c selected.sha256)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=1
py=${PYTHON:-python3}
"$CUDA_HOME/bin/nvcc" --list-gpu-code | grep -Fx sm_75
mkdir "$dst"
cd "$dst"
cp -a "$src"/{.build,profiles,rev2,*.py,*.so,mix.json} .
cp "$here/../../packs.json" ./packs.json
printf '%s\n' "$dst/.build" > runtime
patch --batch --fuzz=0 -p1 < "$here/h9.patch"
cp "$here"/src/* .
# The generic adapter is an example, configure paths and CPU binding first.
cp "$here/deploy/serve.py" serve.py
for file in offsets ready shard head7 tree7 online pre9 refresh9; do
    "$CUDA_HOME/bin/nvcc" -arch=sm_75 -std=c++17 -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared \
        -L"$CUDA_HOME/lib64" "$file.cu" -o "$file.so"
done
"$py" - <<'PY'
from pathlib import Path
from torch.utils.cpp_extension import load
from tempfile import TemporaryDirectory
import shutil
with TemporaryDirectory() as b:
    load(name='pipeline9',sources=[str(Path('pipeline9.cu').resolve())],
         build_directory=b,extra_cuda_cflags=['-O3','-DQWEN4_SM75_GDN_COLS=1','-Xptxas=-v'],
         extra_cflags=['-O3'],verbose=True)
    shutil.copyfile(Path(b)/'pipeline9.so','pipeline9.so')
PY
cmp "$src/rev2/cache_pool.py" rev2/cache_pool.py
cmp "$src/libmixed2.so" libmixed2.so
echo "H9 staged in $dst"
