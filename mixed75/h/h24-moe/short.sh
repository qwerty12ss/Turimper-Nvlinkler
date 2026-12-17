set -eu
cd "$(dirname "$0")"
for n in 1280 1792 2048;do
 sed -e "s/4607/$((n-1))/g" -e "s/4608/$n/g" src/h17scan.cu >"$Y/short$n.cu"
 nvcc -arch=sm_75 -std=c++20 -O3 -Xcompiler -fPIC --shared --cudart shared -Xptxas=-v "$Y/short$n.cu" -o "$Y/short$n.so" >"data/short$n.build" 2>&1
 grep Used "data/short$n.build"
done
