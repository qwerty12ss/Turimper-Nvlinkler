set -eu
cd "$U"
/usr/local/cuda-13.0/bin/nvcc -O3 --cudart=shared -std=c++17 -arch=sm_75 src/driver.cu -o hw/driver -Xlinker=-rpath,/usr/local/cuda-13.0/lib64 -lcublas -ldl
