#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
build=$(mktemp -d "$Y/replay.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
mkdir "$build"/{project,y}
cp -r src *.sh *.py "$build/project/"
export Y="$build/y"
cd "$build/project"
bash rebuild.sh
for name in mix half20 mirror zero h2live d3live short1280 short1792 short2048;do
 cuobjdump -sass "$Y/$name.so" |sed -E 's/(_GLOBAL__N__)[a-zA-Z0-9_]+/\1/g' |sed 's/^[[:space:]]*//' >"$Y/$name.sass"
 cuobjdump -sass "$W/$name.so" |sed -E 's/(_GLOBAL__N__)[a-zA-Z0-9_]+/\1/g' |sed 's/^[[:space:]]*//' >"$Y/$name.ref"
 test -s "$Y/$name.sass"
 cmp "$Y/$name.sass" "$Y/$name.ref"
 echo "$name SASS pass"
done
