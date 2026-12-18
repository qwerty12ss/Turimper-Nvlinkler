#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d="${TURIMPER_STATE:-$HOME/.local/state/nemo75}/sprint"
mkdir -p "$d/probe"
cp -r decode batch sm75.cu "$d/probe/"
python3 - "$d/probe/decode/retain.cuh" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
tag='    if (h) {'
assert s.count(tag)==1
p.write_text("""// Independent probe build. Histogram[width][usage count] on each rank.
__device__ unsigned long long moments[7][7];
extern "C" int get_overlap(int d,unsigned long long *dst) {
    cudaSetDevice(d);
    auto e=cudaMemcpyFromSymbol(dst,moments,sizeof(moments));
    if(e!=cudaSuccess)return int(e);
    unsigned long long zeros[7][7]={};
    return int(cudaMemcpyToSymbol(moments,zeros,sizeof(moments)));
}
"""+s.replace(tag,tag+'\n        atomicAdd(&moments[cells/T][h],1ull);'))
PY
/usr/local/cuda/bin/nvcc -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v "$d/probe/sm75.cu" -o "$d/probe.so.tmp" >"$d/compiler.log" 2>&1 || { head "$d/compiler.log";exit 1; }
mv "$d"/probe.so{.tmp,}
