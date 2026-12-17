set -eu
python3 -B sparse_gen.py
nvcc -std=c++20 --use_fast_math -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "$Y/d3live.cu" -o "$Y/d3live.so" >"data/d3live.build" 2>&1 || { tail -16 "data/d3live.build"; exit 1; }
