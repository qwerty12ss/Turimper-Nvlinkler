#!/usr/bin/env bash
# Offline overlay. No service is contacted or restarted.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
[[ $# == 2 ]] || { echo "Usage: bash build.sh H9 NEW_H10" >&2; exit 2; }
src=$(realpath -e "$1")
if [[ "${H10_PREBUILT:-0}" == 1 ]]; then
  (cd "$here/prebuilt" && sha256sum --check d3_k7.so.sha256 libp7.so.sha256)
fi
dst=$(realpath -m "$2")
[[ "$dst/" != "$src/"* && ! -e "$dst" && ! -L "$dst" ]]
(cd "$src" && sha256sum --quiet -c "$here/h9.sha256")
for f in pre9.so refresh9.so pipeline9.so stable.so libmixed2.so route75.so rev2/cache_pool.py;do test -s "$src/$f";done
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
pybin=$(command -v python3)
"$pybin" - "$src" "$dst" <<'PY'
from pathlib import Path
import shutil,sys,os
src,dst=map(Path,sys.argv[1:])
# Always copy patched files. Sharing large immutable CUDA libraries is opt-in.
def copy(a,b):
    if (os.getenv('H10_LINK_IMMUTABLE')=='1' and a.endswith('.so')
        and Path(a).stat().st_size>8*2**20 and not Path(a).is_symlink()):
        try:
            os.link(a,b)
            return b
        except OSError:pass
    return shutil.copy2(a,b)
def ignore(root,files):
    omit={'__pycache__','.git'}
    if Path(root)==src:omit.update({'state','runtime','engine.log','STOP','job','traces','active7.json'})
    if Path(root)==src:omit.update(x for x in files if x.startswith('state-'))
    return omit
shutil.copytree(src,dst,copy_function=copy,ignore=ignore)
(dst/'runtime').write_text(str(dst/'.build')+'\n')
serve=dst/'serve.py'
if serve.exists() and 'TP2 H9 APC=on' in serve.read_text():
    script = serve.read_text().replace('TP2 H9', 'TP2 H10')
    script = script.replace('H9 APC preflight failed', 'H10 APC preflight failed')
    script = script.replace('Missing H9 artifact', 'Missing H10 artifact')
    script = script.replace('for artifact in ("pre9.so",',
        'for artifact in ("d3_adapter.py", "draft_fit.bin", "d3_k7.so", "p7.py", "libp7.so", "pre9.so",')
    compile(script, 'serve.py', 'exec')
    serve.write_text(script)
PY
bash "$here/draft/install.sh" "$dst"
mkdir "$dst/.p7-build"
if [[ "${H10_PREBUILT:-0}" == 1 ]]; then
  cp "$here"/prebuilt/libp7.so{,.sha256} "$dst/.p7-build/"
else
  bash "$here/qsa/build.sh" "$dst/.p7-build"
fi
"$pybin" "$here/qsa/install.py" --target "$dst" --library "$dst/.p7-build/libp7.so"
"$pybin" "$here/qsa/install.py" --target "$dst" --verify
(cd "$src" && sha256sum --quiet -c "$here/h9.sha256")
for f in rev2/cache_pool.py libmixed2.so profiles/512.json packs.json;do cmp "$src/$f" "$dst/$f";done
cmp "$here/draft/src/draft_fit.bin" "$dst/draft_fit.bin"
printf 'H10 D3 + P7 prepared in %s\n' "$dst"
