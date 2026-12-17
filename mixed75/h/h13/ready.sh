#!/bin/bash
set -euo pipefail
cd "$X"
for i in {1..480};do
 if [[ -e STOP ]] || grep -Eq 'Traceback \(most recent call last\)|Application startup failed|yielding|RAM below|Engine core initialization failed' engine.log;then tail -8 engine.log|cut -c1-250;exit 1;fi
 if grep -Fq 'Application startup complete' engine.log;then exec bash lab.sh -B "$@";fi
 sleep 2
done
exit 2
