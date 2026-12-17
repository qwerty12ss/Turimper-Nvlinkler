#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
mode=$1
order=$2
path=$3
impl=${4:-0}
[[ "$mode" =~ ^[0123]$ && "$order" =~ ^(AB|BA|A|C|B)$ && "$impl" =~ ^[0-4]$ ]]
[[ -d "$X" && -e "$X/apc13-mode" && ! -e "$X/STOP" ]]
printf '%s\n' "$mode" > apc13-mode
echo B > state/mode
echo B > which6
echo 138 > policy12
echo '{"mode":"L","meter":false,"audit":false,"path":"'"$(cat "$H/trace-path")"'"}' > active7.json
echo '{"mode":'"$impl"',"trace":true,"fast_plan":true,"name":"'"$path"'"}' > mode13
echo "$path" >job
A="$H/apc"
bash "$H/ready.sh" "$A/probe.py" --order "$order" --marker "$PWD/.apc13-current" --out "$A/$path" 2>&1 |tee "$H/$path.log"
python3 -B "$A/verify.py" "$A/$path" --mode "$mode" |tee "$H/$path-verify.log"
