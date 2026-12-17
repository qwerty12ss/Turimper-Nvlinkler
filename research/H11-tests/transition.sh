#!/bin/bash
set -euo pipefail
cd "$tst"
tag=$1
[[ "$eng" == */tp2-H11-tests-engine-* && -f "$eng/STOP" ]]
if test -e "$eng/state"; then
 if [ -f "$eng/state/key" ];then unlink "$eng/state/key";fi
 mv "$eng/state" "$lab/$tag-previous-state"
fi
mkdir -p "$eng/state"
mv "$eng/engine.log" "$lab/$tag-previous.engine.log"
mv "$eng/STOP" "$lab/$tag-previous-stop"
date -Is
if [ "$tag" == A2 ];then
 cp "$lab/private_path" "$eng/scale_path"
 test -s "$tst/micro2.json"
 touch "$eng/STOP"
 python3 -B install2.py
 D="$tst/draft";TRACE=$(cat "$lab/trace_path")
 python3 -B "$D/capture.py" "$eng" --dest "$TRACE" --tag TRACE
 python3 - <<'PY'
import os
from pathlib import Path
p=Path(os.environ['lab'])/'run.py'
s=p.read_text()
a=" (lab/'job').write_text(t+'-'+folder.replace('/','_'))"
assert s.count(a)==1
p.write_text(s.replace(a," logfolder=folder.replace('A2/','TRACE/') if audit else folder\n (lab/'job').write_text(t+'-'+logfolder.replace('/','_'))"))
PY
else
 touch "$eng/STOP"
fi
