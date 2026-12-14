#!/usr/bin/env bash
# Assemble a new SM75 H runtime alongside an intact D. No checkpoint is copied.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
src=$(realpath "${1:?Usage: build.sh BUILT_D NEW_H}")
dst=$(realpath -m "${2:?Usage: build.sh BUILT_D NEW_H}")
[[ -f "$src/.build/libtree75.so" && -f "$src/libmixed2.so" && -f "$src/mix.json" ]]
[[ ! -e "$dst" && ! -L "$dst" && "$dst/" != "$src/"* ]]
mkdir "$dst"
cd "$dst"
cp -a "$src"/{.build,profiles,rev2,*.py,*.so,mix.json} .
printf '%s\n' "$dst/.build" > runtime
mkdir reference
cp gdn_conv.py wide.py runtime reference/
for p in gdn-k7-sm75 hc-sm75; do
    patch --batch --fuzz=0 -p1 --dry-run < "$here/$p.patch"
    patch --batch --fuzz=0 -p1 < "$here/$p.patch"
done
cp "$here"/{hc75.cu,hcfast.py,build_hc75.sh} .
nvcc_bin=$(command -v nvcc)
toolkit=$(dirname "$(dirname "$(realpath "$nvcc_bin")")")
if [[ -f "$toolkit/lib/libcudart.so.13" && ! -f "$toolkit/lib/libcudart.so" ]]; then
    temp=$(mktemp -d .hc-link-XXXXXX)
    trap 'rm -rf -- "$temp"' EXIT
    ln -s "$toolkit/lib/libcudart.so.13" "$temp/libcudart.so"
    export LIBRARY_PATH="$PWD/$temp:${LIBRARY_PATH:-}"
fi
bash build_gdn.sh
bash build_hc75.sh
python3 -m py_compile hcfast.py gdn_conv.py wide.py rev2/k7_routes.py .build/site/vllm/models/qwen4_exp/nvidia/hyperconnection.py
printf 'H ready at %s\n' "$dst"
