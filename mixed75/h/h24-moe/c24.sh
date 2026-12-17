set -eu
python3 pack23.py
sed 's/float scale,int opt,cudaStream_t stream/float scale,cudaStream_t stream/;s/switch(opt)/switch(4)/' "$Y/c2.cu" >"$Y/c24.cu"
nvcc -arch=sm_75 -std=c++20 -O3 -Xcompiler -fPIC --shared --cudart shared -Xptxas=-v "$Y/c24.cu" -o "$Y/c24.so" >data/c24.build 2>&1
