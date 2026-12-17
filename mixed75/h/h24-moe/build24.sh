set -eu
nvcc -std=c++17 -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v src/partition.cu -o "$Y/partition.so" >data/partition.build 2>&1 || { tail data/partition.build;exit 1; }
grep Used data/partition.build
