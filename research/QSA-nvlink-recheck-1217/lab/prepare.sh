#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
p=../qwen4-35b-sm75-tp2-20261204/performance
src="$p/tp2-window-1216"; aux="$p/tp2-window19-aux-1216";dst="$p/tp2-qnv2-1217"
test -f "$src/STOP" && test -f "$aux/STOP"
test ! -e "$dst" && test ! -e root
mkdir -p results data private
mkdir "$dst"
tar -C "$src" --exclude='./engine.log' --exclude='./state' --exclude='./job' --exclude='./mode13' --exclude='./which6' --exclude='./.apc13-current' --exclude='*.log' --exclude='*.jsonl' --exclude='*.pstats' --exclude='__pycache__' -cf - . |tar -C "$dst" -xf -
mkdir "$dst/state"
touch "$dst/STOP"
mktemp -d /dev/shm/qnv2.XXXXXXXX >root
cp root "$dst/trace14dir"
cp "$aux/qsa19.so" "$aux/h11qsa.py" "$dst/"
cp ../QSA-exact-1216/build/exact.so "$dst/"
(cd "$dst";sha256sum -c -) <data/binaries.sha256
python3 -B - "$dst" <<'PY'
import ast,sys,json
from pathlib import Path
d=Path(sys.argv[1])
def change(f,a,b):
 p=d/f
 assert p.resolve().is_relative_to(d.resolve()) and p.stat().st_nlink==1
 t=p.read_text()
 assert t.count(a)==1,(f,a)
 t=t.replace(a,b)
 ast.parse(t);p.write_text(t)
change('serve.py','18765','18808')
change('h11qsa.py',"move=window18.arm in ('b','s')","move=window18.arm in ('B','S')")
change('active14.py','link14=cfg.get("name","").startswith("links14")','link14=cfg.get("trace_aux",False)')
change('.build/site/vllm/v1/worker/gpu/cudagraph_utils.py',"'ABSbsUV' if multi","'AVUsbSB' if multi")
p=d/'window18.json'
c=json.loads(p.read_bytes()); c['a']=c['b']
p.write_text(json.dumps(c))
print(c)
PY
python3 -B lab/b4.py
(cd "$dst";sha256sum addr75.py exact_adapter.py qsa10.py graph14.py window18.{json,py} h11qsa.py active14.py wide.py .build/site/vllm/v1/worker/gpu/cudagraph_utils.py .build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py serve.py gate.py lab.sh) >data/build.sha256
