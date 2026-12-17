set -eu
python3 sparse_gen.py
python3 group.py
for i in 0 2 3 4 5; do
 nvcc -std=c++20 --use_fast_math -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "$Y/g$i.cu" -o "$Y/g$i.so" >"data/g$i.build" 2>&1 || { tail -16 "data/g$i.build"; exit 1; }
 grep 'Used' "data/g$i.build"|head -2
done
