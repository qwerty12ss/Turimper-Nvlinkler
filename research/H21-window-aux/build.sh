set -eu
cd "$F"
export TMPDIR=/dev/shm
python3 -B src/gen.py
/usr/local/cuda-13.0/bin/nvcc -I"$q/.build/seppia/src" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v src/route.cu -o src/route.so.tmp >src/build.log 2>&1 || { tail -18 src/build.log;exit 1; }
mv src/route.so.tmp src/route.so
sha256sum src/route.* "$N/.build/site/vllm/h12_keep.so" > data/manifest.txt
grep -E 'spill|Used [0-9]+ registers' src/build.log|tail -14
