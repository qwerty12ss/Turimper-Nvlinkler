set -eu
cd "$Z"
cardlist=$CUDA_VISIBLE_DEVICES
source ../kld-fp8-tp2-20261211/env.sh
export CUDA_VISIBLE_DEVICES="$cardlist" LD_LIBRARY_PATH="$HOME/.local/share/weicj-post4-trio-20261210/engine/driver/580.178.04:$LD_LIBRARY_PATH" PYTHONPATH=$PWD/.build/site:$PWD/rev2:$PWD:$PYTHONPATH
export OPENBLAS_NUM_THREADS=1
for d in 0 1; do
  numactl -N "$d" --preferred="$d" python -u -B "$F/tests/$1.py" "$d" >"$F/data/$1-$d.log" 2>&1 &
  pid[$d]=$!
done
rc=0
for d in 0 1;do wait "${pid[$d]}" || rc=1; tail -10 "$F/data/$1-$d.log"; done
exit "$rc"
