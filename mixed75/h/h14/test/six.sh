#!/bin/bash
set -euo pipefail
umask 077
cd "$L"
exec 9>"$L/six.lock"
flock -n 9
for i in {1..240};do
    [[ -e sessions.ok ]] && break
    if grep -q 'Traceback' http.log || [[ -e "$Z/STOP" ]];then exit 2;fi
    sleep 1
done
test -e sessions.ok
cd "$Z"
bash lab.sh -B "$L/bench14.py"
