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
 if [ "$tag" = "D1" ];then
   bash lab.sh "$lab/exp10d.py" "$k-core-cL$tag,aL$tag,aLD0"
   (cd "$lab" && "$py" -c "from audit import compare;compare($k,'L','auditD0')")
 else
   bash lab.sh "$lab/exp10.py" "$k-core-cL$tag,aL$tag"
 fi
 (cd "$lab" && "$py" -c "from audit import compare;compare($k,'L','audit$tag')")
done
echo "$tag ALL DONE $(date -Is)"
