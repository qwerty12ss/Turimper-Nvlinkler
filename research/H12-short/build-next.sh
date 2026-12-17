#!/bin/bash
# New engines only. Reapply isolated winners to the original H11K, never to the router.
set -euo pipefail
cd "$home12"
[[ "$1" =~ ^round[4-9]$ ]]
d="$p/tp2-H12-$1-engine-1216"
[[ ! -e "$d" ]]
bash copy.sh "$1"
python3 -B install-local.py "$d"
python3 -B draftmath/tuned/install.py "$d"
python3 -B draftmath/installrope.py "$d"
python3 -B draftmath/installtransport.py "$d"
python3 -B kernels/install.py "$d" --sum --mem
python3 -B kernels/upgrade.py "$d" --rate --top --joint
python3 -B coop/install.py "$d"
python3 -B coop/main/both.py "$d"
if [[ "$2" = r4 ]];then
   python3 -B kernels/merge_install.py "$d"
fi
if [[ "$3" = later ]];then echo "Deferred tree";exit 0;fi
if [[ "$3" = r4 ]] && grep -q '^POLICY18 PASS' policy/witness/recent/bench.log;then
    python3 -B policy/witness/recent/install.py "$d"
    sed -i -E 's/0<=arm<=[0-9]+/0<=arm<=47/' configure.py
elif [[ "$3" = r4 ]] && grep -q '^POLICY17 PASS' policy/witness/shift/bench.log;then
    python3 -B policy/witness/shift/install.py "$d"
    sed -i -E 's/0<=arm<=[0-9]+/0<=arm<=39/' configure.py
else
    python3 -B policy/witness/install.py "$d"
fi
printf '1\n' > "$d/option13"
echo "Prepared $d"
