#!/usr/bin/env bash
# Apply only to an offline, disposable H9 staging directory.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
dst=$(realpath "${1:?Usage: install.sh OFFLINE_H9_COPY}")
test -d "$dst"
(cd "$here/src" && sha256sum --check "$here/src.sha256")
(cd "$dst" && sha256sum --check "$here/h9.sha256")
for f in tree7.so online.so refresh9.so;do test -s "$dst/$f";done
for f in d3_k7.so d3_adapter.py draft_fit.bin; do
    if [[ -e "$dst/$f" || -L "$dst/$f" ]]; then echo "Existing $f, use a fresh H9 stage" >&2; exit 1;fi
done
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
build=$(mktemp -d "$dst/.d3-setup.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
export TMPDIR="$build"
(
   cd "$here/src"
   if [[ "${H10_PREBUILT:-0}" == 1 ]]; then
      (cd "$here/../prebuilt" && sha256sum --check d3_k7.so.sha256)
      cp "$here/../prebuilt/d3_k7.so" "$build/"
   else
      "$CUDA_HOME/bin/nvcc" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xptxas=-v \
         -Xcompiler -fPIC --shared --cudart=shared -L"$CUDA_HOME/lib64" d3_k7.cu -o "$build/d3_k7.so"
   fi
   cp d7.py reduce75.py d3_adapter.py draft_fit.bin "$build/"
)
nm -D --defined-only "$build/d3_k7.so" | awk '{ print $3 }' > "$build/symbols"
for sym in propose_tree walk_tree reset_policy online10 d3_stage d3_setup;do grep -qx "$sym" "$build/symbols";done
"${PYTHON:-python3}" -B - "$build" <<'PY'
from pathlib import Path
import sys
folder=Path(sys.argv[1])
for path in folder.glob("*.py"):
    compile(path.read_text(),path.name,"exec")
PY
# Rename, so an input hardlink or symlink never causes in-place writes into H9.
for f in d3_adapter.py d3_k7.so draft_fit.bin reduce75.py d7.py;do
    mv -fT -- "$build/$f" "$dst/$f"
done
(cd "$dst" && sha256sum d7.py reduce75.py d3_adapter.py d3_k7.so draft_fit.bin)
echo "D3 stage 3 prepared. Check the activation of both TP ranks at runtime."
