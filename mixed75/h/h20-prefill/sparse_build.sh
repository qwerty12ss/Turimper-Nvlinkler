set -eu
python3 -B sparse_gen.py
for i in 0 1 2 3 4 5; do
 nvcc -std=c++20 --use_fast_math -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "$Y/d$i.cu" -o "$Y/d$i.so" >"data/d$i.build" 2>&1 || { tail -16 "data/d$i.build"; exit 1; }
 grep 'Used' "data/d$i.build"|head -2
done
