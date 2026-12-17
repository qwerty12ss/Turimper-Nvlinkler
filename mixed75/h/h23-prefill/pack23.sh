set -eu
python3 pack23.py
for i in c1 c2;do
nvcc -arch=sm_75 -std=c++20 -O3 -Xcompiler -fPIC --shared --cudart shared -Xptxas=-v "$Y/$i.cu" -o "$Y/$i.so" >"data/$i.build" 2>&1 || { tail "data/$i.build";exit 1; }
grep Used data/$i.build
cuobjdump -sass "$Y/$i.so" |grep -oE ' (LDS[^ ]*|SHFL[^ ]*|FFMA) ' |sort|uniq -c >data/$i.ops
done
bash colorful.sh bash tests/dual.sh pack23
