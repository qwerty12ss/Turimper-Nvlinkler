#!/bin/bash
set -euo pipefail
dst="$p/tp2-H12-$1-engine-1216"
[[ "$1" =~ ^round[1-9][0-9]?$ && ! -e "$dst" && -e "$ek/STOP" ]]
[[ $(df -k --output=avail "$p"|tail -1) -gt 540000 ]]
mkdir -m 700 "$dst"
shopt -s dotglob
for f in "$ek"/*;do
   case $(basename "$f") in STOP|state|engine.log|*.log|*.bin.bak|.h11*|__pycache__|active7.json|job) continue;;esac
   cp -a --reflink=auto "$f" "$dst/"
done
touch "$dst/STOP"
mkdir "$dst/state"
echo '{"mode":"L","audit":false,"meter":false,"path":"/dev/shm"}' > "$dst/active7.json"
echo 'boot' > "$dst/job"
echo "$dst"
du -sh "$dst"
