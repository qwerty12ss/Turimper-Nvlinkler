set -eu
cd "$U"
if test "$1" = fuse;then sed "/^template<int MODE,bool FP32,int PARTS/,$ d" "$h/h12/cuda/hc/next/alt.cu" > src/alt18.cuh;fi
/usr/local/cuda-13.0/bin/nvcc -I "$h/h12/cuda/draftmath" -Xcompiler -fPIC -O3 --shared --cudart=shared -std=c++17 -arch=sm_75 -Xptxas=-v "src/$1.cu" -o "hw/$1.so" > "hw/$1.build" 2>&1 || { head -16 "hw/$1.build";exit 1; }
