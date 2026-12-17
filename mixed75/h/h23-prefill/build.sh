set -eu
cd "$(dirname "$0")"
for name in "$@"; do
  nvcc -std=c++17 -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "src/$name.cu" -o "$Y/$name.so" >"data/$name.build" 2>&1 || { tail -20 "data/$name.build"; exit 1; }
  grep 'Used' "data/$name.build"|head -10
done
