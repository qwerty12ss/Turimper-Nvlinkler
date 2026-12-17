#!/bin/bash
set -eu
cd "$home12"
for i in {1..900};do
 if grep -q '^ROUND ONE COMPLETE' "$h12/round1.log";then break;fi
 if test -f "$er/STOP" || grep -qE 'Error:|Traceback|failed' "$h12/round1.log";then exit 2;fi
 sleep 3
done
grep -q '^ROUND ONE COMPLETE' "$h12/round1.log"
cd "$er"
date -Is
bash lab.sh -B "$home12/brief.py" r1-fit artword,cost,trail,sql,review,color p3,p3_rank,p4,p4_cov,p4_rank,p7,p7_cov,p7_rank 1 > "$h12/r1-fit.log" 2>&1
cd "$home12"
python3 stats.py r1-fit|grep ^ALL
date -Is
touch "$er/STOP"
sleep 24
set +e
one(){
  log=$1;shift
  echo "BEGIN $* $(date -Is)"
  bash micro.sh "$@" > "$log" 2>&1
  echo "END $* $(date -Is) $?"
  tail -2 "$log"|cut -c1-144
}
one policy/v2/bench.log raw policy/benchv.py
one draftmath/stress.log raw draftmath/stress.py
one "$h12/cross.log" raw kernels/extra.py cross
one "$h12/out.log" raw kernels/extra.py out
if [ -e "$h12/slot2-extra.sh" ];then source "$h12/slot2-extra.sh";fi
echo "SLOT2 FIN $(date -Is)"
