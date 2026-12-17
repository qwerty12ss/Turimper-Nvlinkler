#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
export FAST_PLAN=1
for k in 128 256 512;do
   test -f "$A/$k.ok" && continue
   plan='2:cold:fox,0:audit:fox,2:verify:fox,2:audit:fox,2:time:fox,2:time:fields,2:time:text'
   plan+=',0:clean:fox,2:clean:fox,2:clean:fields,0:clean:fields,0:clean:text,2:clean:text'
   plan+=',2:clean:text,0:clean:text,0:clean:fields,2:clean:fields,2:clean:fox,0:clean:fox'
   bash "$H/ready.sh" "$A/cases.py" "p13v$k" "$k" "$plan" --new 2>&1 |tee "$A/$k.log"
   touch "$A/$k.ok"
   if [[ $k == 128 ]];then
      bash "$H/ready.sh" "$A/cancel.py" --only-cancel 2>&1 |tee "$A/cancel.log" && touch "$A/cancel.ok" || touch "$A/cancel.check"
      for order in AB BA;do
         bash "$H/apcrun.sh" 2 "$order" "main$order" 2 && touch "$A/$order.ok" || touch "$A/$order.check"
      done
   fi
done
touch "$A/done"
