set -eu
python3 sparse_gen.py;python3 group.py;python3 triple.py;python3 address.py
for i in h2 a1 a2 a3;do
nvcc -std=c++20 --use_fast_math -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "$Y/$i.cu" -o "$Y/$i.so" >"data/$i.build" 2>&1 || { tail "data/$i.build";exit 1; }
grep Used data/$i.build|head -1
done
bash colorful.sh bash tests/dual.sh address
