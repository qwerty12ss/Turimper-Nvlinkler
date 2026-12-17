#!/bin/bash
# Compare instruction lines only. Host-side code, debug information and full ELF can differ.
set -euo pipefail
export LC_ALL=C
original=${1:?original lab folder}
rebuilt=${2:?freshly compiled delta}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
hash_sass() {
    cuobjdump --dump-sass "$1" | sed -E 's/__internal_[0-9a-f]+_/__internal_FP_/g' |
        awk '/\/\*[0-9a-f]+\*\//{print}' > "$work/code"
    test -s "$work/code"
    sha256sum "$work/code" | cut -d' ' -f1
}
echo 'file,original_SASS,rebuilt_SASS'
for m in route14 pair16 qsa14_01 qsa14_10 qsa14_11 pipeline12c pipeline14;do
    left=$(hash_sass "$original/$m.so")
    right=$(hash_sass "$rebuilt/$m.so")
    echo "$m,$left,$right"
    test "$left" = "$right"
done
