#!/bin/bash
# New, private capture only. This script neither stops the stress test nor starts the server.
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
p=../qwen4-35b-sm75-tp2-20261204/performance
src="$p/tp2-window19-aux-1216"
dst="$p/tp2-qexact-1216"
test -d "$src" && test -f "$src/STOP" || exit 1
test ! -e "$dst" && test ! -e root && test ! -e results/reala128 || exit 1
mkdir -p build results data private
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_75 --cudart shared --shared -Xcompiler -fPIC src/capture.cu -o build/capture.so
mkdir "$dst"
tar -C "$src" --exclude='./engine.log' --exclude='./state' --exclude='./job' --exclude='./mode13' --exclude='./which6' --exclude='./.apc13-current' --exclude='*.log' --exclude='*.jsonl' --exclude='*.pstats' --exclude='__pycache__' -cf - . |tar -C "$dst" -xf -
mkdir "$dst/state"
touch "$dst/STOP"
mktemp -d /dev/shm/qexact.XXXXXXXX >root
cp root "$dst/trace14dir"
cp build/capture.so src/inject.py "$dst/"
sed -i 's/18776/18793/g' "$dst/serve.py"
sed -i '/^def prepare(key):/a\    if key in ("B","S"):\n        import inject\n        inject.start()' "$dst/graph14.py"
sed -i '/^        issue(q19 if move/a\        import inject\n        inject.save(window18,q,k,t,v,z,r,keys,pos,tree)' "$dst/h11qsa.py"
grep -q 'inject.save' "$dst/h11qsa.py"
grep -q 'inject.start' "$dst/graph14.py"
(cd "$dst";sha256sum -c -) <data/qsa.sha256
python3 lab/integrate.py
