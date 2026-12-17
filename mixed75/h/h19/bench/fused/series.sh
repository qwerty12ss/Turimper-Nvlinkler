set -eu
cd "$F"
while test -e "$Y/STOP"; do sleep 3; done
until grep -aq 'Application startup complete.' "$Y/engine.log";do test ! -f "$Y/STOP";sleep 2;done
for k in 128 256 512;do
   plan='18:clean:fox,18:live000:fox,18:live300:fox,18:live316carry:fox,18:live363carry:fox,18:live303carry:fox,18:live335carry:fox,18:live000win:fox,18:live303carrywin:fox,18:live335carrywin:fox,18:live363carrywin:fox,18:live311carrywin:fox,18:live327carrywin:fox,18:audit:fox,18:live316carryaudit:fox,18:live363carryaudit:fox,18:live303carrywinaudit:fox,18:live335carrywinaudit:fox,18:live363carrywinaudit:fox,18:live311carrywinaudit:fox,18:live327carrywinaudit:fox'
   bash client.sh short19 "fast$k" "$k" "$plan" --new
   bash client.sh fused/validate
done
for arm in SP SP_16 SP_63 WH15 WSP_3 WSP_11 WSP_27 WSP_35 WSP_63;do
   bash client.sh replay19 real1 fr "$arm"
   bash client.sh replay19 code1 fc "$arm"
   echo "FUSED DONE $arm $(date)"
done
bash client.sh fusedprof >fused/events.log 2>&1
echo "fused complete $(date)"
