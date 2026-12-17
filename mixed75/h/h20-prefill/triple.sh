set -eu
python3 sparse_gen.py;python3 group.py
python3 triple.py
for i in 0 1 2 3 4 5; do
 nvcc -std=c++20 --use_fast_math -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "$Y/h$i.cu" -o "$Y/h$i.so" >"data/h$i.build" 2>&1 || { tail -16 "data/h$i.build"; exit 1; }
 grep 'Used' "data/h$i.build"|head -2
done
