#!/bin/bash
set -u
cd "$home12"
for i in {1..600};do
   [[ -e "$ef/STOP" ]] && break
   sleep 2
done
[[ -e "$ef/STOP" ]] || exit 3
sleep 15
one(){
  log=$1;shift
  echo "BEGIN $* $(date -Is)"
  bash micro.sh "$@" > "$log" 2>&1
  echo "END $* $(date -Is) $?"
  tail -2 "$log"|cut -c1-144
}
one policy/bench.log raw policy/bench.py
one draftmath/bench.log raw draftmath/bench.py
one "$h12/sum.log" raw kernels/run.py sum
one qsa/s1.log qsa/measure.py screen all 5219 11
if [ -e "$h12/slot1-extra.sh" ];then source "$h12/slot1-extra.sh";fi
echo "SLOT1 FIN $(date -Is)"
