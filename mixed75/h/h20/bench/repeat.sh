set -eu
cd "$F"
python3 -B analyze.py select >selection.log
a=$(cat selection)
bash client.sh alternate >mixed.log 2>&1
export N20=$(cut -d_ -f2 selection) H19_MASK=11
bash client.sh monitor19 >profile.log 2>&1
for t in real1 code1; do
    suffix="a${t:0:1}"
    bash client.sh replay19 "$t" "$suffix" "H15,$a" audit >"$suffix.log" 2>&1
    if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' "$suffix.log";then exit 2;fi
    python3 -B - "$suffix" <<'PY'
from pathlib import Path
import sys
tmp=Path(Path('root').read_text().strip())
assert tmp.parent==Path('/dev/shm') and tmp.name.startswith('tp220.')
for p in tmp.glob(sys.argv[1]+'H15-[0-9][0-9][0-9]'):
    for i in [0,1]:(p/f'{i}.raw').unlink(missing_ok=True)
PY
done
python3 -B analyze.py audit >audit.log
