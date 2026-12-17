set -eu
python3 sparse_gen.py
python3 group.py
python3 triple.py
for i in "$@"; do
 python3 - "$i" <<'PY'
from pathlib import Path
import os,sys
y=Path(os.environ['Y']);name=sys.argv[1]
sep='extern "C" int '
code=(y/(name+'.cu')).read_text().split(sep+'run')[0]
run=(y/'d3live.cu').read_text().split(sep+'prefill20')[1]
(y/(name+'live.cu')).write_text(code+sep+'prefill20'+run)
PY
 nvcc -std=c++20 --use_fast_math -arch=sm_75 --cudart shared --shared -O3 -Xcompiler -fPIC -Xptxas=-v "$Y/${i}live.cu" -o "$Y/${i}live.so" >"data/${i}live.build" 2>&1 || { tail -16 "data/${i}live.build"; exit 1; }
 grep 'Used' "data/${i}live.build"|head -2
done
