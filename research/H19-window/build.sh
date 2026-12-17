set -eu
cd "$W"
export PATH=/usr/local/cuda-13.0/bin:/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
nvcc -I "$h/h12/cuda/draftmath" -Xcompiler -fPIC -O3 --threads 2 --shared --cudart=shared -std=c++17 -arch=sm_75 -Xptxas=-v "src/$1.cu" -o "hw/$1.so.tmp" > "hw/$1.build" 2>&1 || { head -16 "hw/$1.build";exit 1; }
mv hw/"$1.so.tmp" hw/"$1.so"
cuobjdump -sass "hw/$1.so" > "hw/$1.sass"
