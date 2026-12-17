#!/bin/bash
set -euo pipefail
export lab7=$lab
cd "$eng"
until grep -q 'Application startup complete' engine.log;do
 if grep -Eq 'Engine core initialization failed|yielding|Application startup failed|RuntimeError:|NameError:|Traceback \(most recent call last\)|RAM below|AssertionError:' engine.log || test -e STOP;then tail -6 engine.log |cut -c1-144;exit 1;fi
 sleep 3
done
printf '0\n'>draft_mode
for item in 128-guide 128-extras 256-extras;do
 if ! test -s "$lab/results/coldFit/$item-L/verified.json";then
    bash lab.sh "$lab/exp10.py" "$item-cLFit"
 fi
 "$py" "$lab/draft/check_diag.py" "$(cat "$lab/private_path")/coldFit/$item-L"
done
"$py" "$lab/draft/fit.py" -o "$eng/draft_fit.bin" "$lab/draft/128-guide.npy" "$lab/draft/128-art.npy" "$lab/draft/256-print.npy" --report "$lab/draft/trained.json"
echo FIT-DONE
