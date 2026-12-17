#!/bin/bash
set -euo pipefail
export lab7=$lab
cd "$eng"
tag=$1
dm=$2
shift 2
if (( $#==0 ));then set -- 128 256 512;fi
until grep -q 'Application startup complete' engine.log;do
 if grep -Eq 'Engine core initialization failed|yielding|Application startup failed|RuntimeError:|NameError:|Traceback \(most recent call last\)|RAM below|AssertionError:' engine.log || test -e STOP;then tail -6 engine.log|cut -c1-144;exit 1;fi
 sleep 2
done
printf '%s\n' "$dm" > draft_mode
printf '0\n' >draft_diag
for k in "$@"; do
 echo "$(date -Is) run $tag $k"
 bench=bench10.py
 if [ "$tag" = P7 ];then bench=p7bench.py;fi
 bash lab.sh "$lab/$bench" "$k-core-cL$tag,aL$tag"
 (cd "$lab" && "$py" -c "from audit import compare;compare($k,'L','audit$tag')")
done
echo "$tag ALL DONE $(date -Is)"
