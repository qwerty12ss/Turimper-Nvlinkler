#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
source_root=$(realpath "${1:?Usage: test-install.sh H9_DIR}")
work=$(mktemp -d "$here/.cpu-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$source_root" && sha256sum --check "$here/h9.sha256")
while read -r digest file; do
    mkdir -p "$work/$(dirname "$file")"
    cp "$source_root/$file" "$work/$file"
done <"$here/h9.sha256"
cp "$source_root"/{tree7.so,online.so,refresh9.so} "$work/"
(cd "$work" && sha256sum tree7.so online.so refresh9.so wide.py map0.bin map1.bin method7 > old.sha256)
bash "$here/install.sh" "$work"
(cd "$work" && sha256sum -c old.sha256)
(cd "$source_root" && sha256sum --check "$here/h9.sha256")
"${PYTHON:-python3}" -B "$here/check_cpu.py" "$work" "$source_root"
