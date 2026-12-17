set -eu
cd "$U"
until test -s data/t512-kl.csv;do
   test ! -f "$Z/STOP"
   if grep -q '^Traceback' short3.log;then exit 2;fi
   sleep 2
done
python3 -B - <<'PY'
import csv
for k in (128,256,512):
    rows=list(csv.DictReader(open(f'data/t{k}-kl.csv')))
    assert len(rows)==2
    for r in rows:assert r['positions']==r['same_bits']==r['common']==r['n']==r['m'] and not float(r['max'])
PY
cd "$Z"
bash lab.sh -B "$U/lab/six.py" S
