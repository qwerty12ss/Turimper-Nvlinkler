set -eu
for i in "$@"; do
 cat "$Y/$i.cu" tests/ncu.cuh >"$Y/ncu-$i.cu"
 nvcc -std=c++20 --use_fast_math -arch=sm_75 -O3 "$Y/ncu-$i.cu" -o "$Y/ncu-$i" || exit 1
done
bash colorful.sh bash tests/profile.sh "$@"
