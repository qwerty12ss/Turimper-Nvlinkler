set -eu
bash build.sh masked
nvcc -std=c++17 -arch=sm_75 --cudart shared --shared --use_fast_math -O3 -Xcompiler -fPIC -Xptxas=-v src/masked.cu -o "$Y/maskedfast.so" >data/maskedfast.build 2>&1
