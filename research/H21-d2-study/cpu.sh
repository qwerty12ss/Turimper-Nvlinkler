set -eu
cd "$C"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec taskset -c 11 nice -n 10 python3 -B online.py
